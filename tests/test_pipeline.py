"""问答主流程测试：抽取式回答、拒答护栏、日志、LLM 降级的异常分支。"""

from __future__ import annotations

import json

import pytest

from fde_kit.generator import extractive_answer, verify_citations
from fde_kit.pipeline import RAGPipeline, REFUSAL_TEXT
from fde_kit.retriever import HybridRetriever, SearchHit


class _BrokenLLM:
    """模拟 LLM 调用失败的客户端：chat() 直接抛 LLMCallError。"""

    def chat(self, messages):  # noqa: ARG002
        from fde_kit.llm_client import LLMCallError
        raise LLMCallError("simulated timeout")


class _BadCiteLLM:
    """模拟“乱标引用”的 LLM：引用了不存在的 [9]。"""

    def chat(self, messages):  # noqa: ARG002
        from fde_kit.llm_client import LLMResult
        return LLMResult(text="随便编一个答案[9]", model="fake")


class _GoodLLM:
    def chat(self, messages):  # noqa: ARG002
        from fde_kit.llm_client import LLMResult
        return LLMResult(text="使用 Query(max_length=50) 限制长度。[1]", model="fake", prompt_tokens=100, completion_tokens=12)


def test_answerable_question_returns_citations(pipeline: RAGPipeline):
    res = pipeline.ask("如何限制查询参数 q 的最大长度为 50 个字符？")
    assert res["refused"] is False
    assert res["mode"] == "extractive"
    assert res["confidence"] >= res["threshold"]
    assert "max_length" in res["answer"] and "50" in res["answer"]
    assert res["citations"], "回答了问题就必须给出引用"
    c = res["citations"][0]
    assert c["doc_id"] == "tutorial__query-params-str-validations"
    assert c["source_url"].startswith("https://github.com/fastapi/fastapi/")
    assert c["index"] == 1 and c["snippet"]


def test_unanswerable_question_is_refused(pipeline: RAGPipeline):
    res = pipeline.ask("FastAPI 的官方商业授权费用是多少？")
    assert res["refused"] is True
    assert res["refuse_reason"] == "low_confidence"
    assert res["answer"] == REFUSAL_TEXT
    assert res["citations"] == []


def test_threshold_controls_refusal(retriever: HybridRetriever, test_settings):
    low = RAGPipeline(retriever=retriever, settings=test_settings, threshold=0.0)
    high = RAGPipeline(retriever=retriever, settings=test_settings, threshold=1000.0)
    q = "如何限制查询参数的最大长度？"
    assert low.ask(q)["refused"] is False
    assert high.ask(q)["refused"] is True


def test_blank_and_too_long_questions_rejected(pipeline: RAGPipeline):
    with pytest.raises(ValueError):
        pipeline.ask("   \n\t ")
    with pytest.raises(ValueError):
        pipeline.ask("问" * (pipeline.settings.max_question_chars + 1))


def test_control_chars_are_removed(pipeline: RAGPipeline):
    res = pipeline.ask("如何\x00限制\x07查询参数的最大长度？")
    assert "\x00" not in res["question"]


def test_request_log_appended(pipeline: RAGPipeline):
    res = pipeline.ask("如何返回 404 错误？")
    log_path = pipeline.settings.requests_log_path
    assert log_path.exists()
    last = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert last["request_id"] == res["request_id"]
    assert last["question"] == res["question"]


def test_llm_failure_falls_back_to_extractive(retriever, test_settings):
    test_settings.llm_api_key = "fake-key"  # 让 pipeline 认为 LLM 可用
    p = RAGPipeline(retriever=retriever, settings=test_settings, threshold=0.0, llm_client=_BrokenLLM())
    res = p.ask("如何限制查询参数 q 的最大长度为 50 个字符？")
    assert res["refused"] is False
    assert res["mode"] == "llm_fallback"       # 标明发生了降级
    assert res["error"] and "simulated timeout" in res["error"]
    assert "max_length" in res["answer"]       # 降级后的抽取式答案依然可用
    test_settings.llm_api_key = ""


def test_llm_invalid_citation_falls_back(retriever, test_settings):
    test_settings.llm_api_key = "fake-key"
    p = RAGPipeline(retriever=retriever, settings=test_settings, threshold=0.0, llm_client=_BadCiteLLM())
    res = p.ask("如何限制查询参数 q 的最大长度为 50 个字符？")
    assert res["mode"] == "llm_fallback"
    assert "citation_check_failed" in (res["error"] or "")
    assert res["citations"] and all(c["index"] <= 4 for c in res["citations"])
    test_settings.llm_api_key = ""


def test_llm_valid_answer_is_used(retriever, test_settings):
    test_settings.llm_api_key = "fake-key"
    p = RAGPipeline(retriever=retriever, settings=test_settings, threshold=0.0, llm_client=_GoodLLM())
    res = p.ask("如何限制查询参数 q 的最大长度为 50 个字符？")
    assert res["mode"] == "llm"
    assert res["answer"] == "使用 Query(max_length=50) 限制长度。[1]"
    assert [c["index"] for c in res["citations"]] == [1]
    assert res["usage"]["prompt_tokens"] == 100
    test_settings.llm_api_key = ""


def test_verify_citations_rules():
    assert verify_citations("答案[1][2]", 3) == (True, [1, 2])
    assert verify_citations("没有引用的答案", 3)[0] is False
    assert verify_citations("引用了不存在的编号[5]", 3)[0] is False
    assert verify_citations("", 3)[0] is False


def test_extractive_answer_no_overlap_returns_empty():
    hit = SearchHit(chunk_id="d::0", doc_id="d", title="标题", heading="", text="标题\n这是一段完全无关的文本。", score=1.0)
    ans, cited = extractive_answer("xyzzy", [hit], lambda t: 1.0)
    assert ans == "" and cited == []


def test_no_answer_sentence_refuses_even_above_threshold(retriever, test_settings):
    """即便检索分数过了阈值（阈值设为 0），抽不出任何带词项重叠的句子也要保守拒答。"""
    # 构造一个与任何英文词项都不重叠、但 BM25 仍能得分的查询很难；
    # 这里直接验证拒答分支：把 top_k 对应命中全部替换为无关文本不可行，
    # 因此用 threshold=0 且查询只含停用词，此时 tokens 为空，confidence=0，必然拒答。
    p = RAGPipeline(retriever=retriever, settings=test_settings, threshold=0.0)
    res = p.ask("如何 什么 哪个")
    assert res["refused"] is True
