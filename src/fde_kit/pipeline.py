"""
问答主流程（流水线）：把检索、置信度判定、生成、引用校验、日志串起来。

【零基础类比】
    像一条餐厅出餐流水线：① 检查客人点的单（输入校验）→ ② 后厨找食材（检索证据）→
    ③ 厨师长判断食材够不够做这道菜（置信度不够就礼貌拒单）→ ④ 做菜（生成答案）→
    ⑤ 摆盘核对每道菜都能追溯到食材编号（引用校验）→ ⑥ 记一笔流水账（日志）。

一次 /api/ask 的完整生命周期：
    1. 输入清洗与校验（去控制字符、超长拒绝）
    2. 混合检索 top_k 条证据（BM25 + 向量 + RRF）
    3. 置信度计算：取全库最高 BM25 原始分；低于校准阈值 -> 直接拒答，不调用生成
    4. 生成：配置了 LLM 且允许时走 LLM，否则/失败时走抽取式
    5. 引用校验：LLM 引用了不存在的编号 -> 判定不可信 -> 降级抽取式
    6. 组装引用卡片（带原文标题、小节、代码片段、来源 URL）
    7. 写请求日志（JSONL），供 /api/stats 统计与现场排障

为什么置信度用 BM25 最高分而不是 RRF 分数？
- RRF 分数只反映“排名”，量纲是 1/(60+rank)，不同问题之间不可比（排第一永远接近 0.016）；
- BM25 原始分与问题长度、词项稀有度相关，经过评测集校准后可以直接作为“是否在知识库范围内”的判据。
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .config import Settings, ensure_dirs
from .generator import build_llm_messages, extractive_answer, verify_citations
from .llm_client import LLMCallError, LLMClient
from .retriever import HybridRetriever, SearchHit
from .tokenizer import tokenize

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

REFUSAL_TEXT = (
    "抱歉，知识库中没有找到与该问题足够相关的依据。为避免给出不可靠的回答，我先不作猜测。\n"
    "建议：换一种更具体的问法（带上模块名、参数名或报错信息），或联系文档负责人补充资料。"
)


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        settings: Settings,
        threshold: Optional[float] = None,
        llm_client: Optional[LLMClient] = None,
        manifest: Optional[Dict[str, Dict]] = None,
        log_requests: bool = True,
    ) -> None:
        self.retriever = retriever
        self.settings = settings
        # 评测/自测时可以关闭请求日志，避免压测数据污染线上统计
        self.log_requests = bool(log_requests)
        ensure_dirs(settings)
        self.threshold: float = float(threshold) if threshold is not None else self._load_threshold(settings)
        if llm_client is not None:
            self.llm_client = llm_client
        elif settings.llm_enabled:
            self.llm_client = LLMClient(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                timeout_s=settings.llm_timeout_s,
            )
        else:
            self.llm_client = None
        self.manifest: Dict[str, Dict] = manifest if manifest is not None else self._load_manifest(settings)

    # ---------- 初始化辅助 ----------

    @staticmethod
    def _load_threshold(settings: Settings) -> float:
        """优先使用评测校准得到的阈值；没有校准文件时退回配置默认值。"""
        path = settings.calibration_path
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return float(data["threshold"])
            except (ValueError, KeyError, TypeError):
                pass
        return float(settings.min_confidence)

    @staticmethod
    def _load_manifest(settings: Settings) -> Dict[str, Dict]:
        """加载语料清单，用于在引用卡片里附带来源 URL 等元信息。"""
        path = settings.docs_manifest_path
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {d["doc_id"]: d for d in data.get("docs", [])}
        except (ValueError, KeyError, TypeError):
            return {}

    @classmethod
    def load_or_build(cls, settings: Optional[Settings] = None, threshold: Optional[float] = None) -> "RAGPipeline":
        """服务/CLI 的统一入口：索引不存在会自动构建，开箱即用。"""
        settings = settings or Settings.from_env()
        retriever = HybridRetriever.load_or_build(settings)
        return cls(retriever=retriever, settings=settings, threshold=threshold)

    # ---------- 对外信息 ----------

    @property
    def mode(self) -> str:
        return "llm" if self.llm_client is not None else "extractive"

    def stats(self) -> Dict:
        info = self.retriever.stats()
        info.update({
            "mode": self.mode,
            "threshold": self.threshold,
            "llm_model": self.settings.llm_model if self.llm_client is not None else None,
            "eval_set_size": self._count_eval_set(),
        })
        return info

    def _count_eval_set(self) -> int:
        path = self.settings.eval_set_path
        if not path.exists():
            return 0
        with path.open(encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    # ---------- 主流程 ----------

    def _sanitize_question(self, question: str) -> str:
        """清洗用户输入：去控制字符、压缩空白；为空或超长直接拒绝（快速失败）。"""
        if not isinstance(question, str):
            raise ValueError("question 必须是字符串")
        q = _CONTROL_RE.sub("", question)
        q = " ".join(q.split()).strip()
        if not q:
            raise ValueError("问题不能为空")
        if len(q) > self.settings.max_question_chars:
            raise ValueError(f"问题过长，最多 {self.settings.max_question_chars} 个字符")
        return q

    def _build_citations(self, hits: List[SearchHit], cited_indices: List[int]) -> List[Dict]:
        """按被引用的编号生成引用卡片；编号保持与答案中的 [n] 严格一致。"""
        citations: List[Dict] = []
        for idx in cited_indices:
            if idx < 1 or idx > len(hits):
                continue
            hit = hits[idx - 1]
            meta = self.manifest.get(hit.doc_id, {})
            # 正文里第一行是“标题 > 小节”，摘要从第二行开始取，避免卡片里重复标题
            body = hit.text.split("\n", 1)[1] if "\n" in hit.text else hit.text
            snippet = body[:180].replace("\n", " ").strip()
            citations.append({
                "index": idx,
                "chunk_id": hit.chunk_id,
                "doc_id": hit.doc_id,
                "title": hit.title,
                "heading": hit.heading,
                "snippet": snippet + ("…" if len(body) > 180 else ""),
                "source_url": meta.get("source_url"),
            })
        return citations

    def _write_log(self, record: Dict) -> None:
        """请求日志按行追加写入 JSONL；写日志失败不影响主流程返回。"""
        if not self.log_requests:
            return
        try:
            self.settings.logs_dir.mkdir(parents=True, exist_ok=True)
            with self.settings.requests_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def ask(self, question: str, top_k: Optional[int] = None, use_llm: Optional[bool] = None) -> Dict:
        """回答一个问题，返回结构化结果（字段见 README 的接口说明）。"""
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        timestamp = datetime.now(timezone.utc).isoformat()

        q = self._sanitize_question(question)
        k = int(top_k or self.settings.top_k)
        k = max(1, min(k, 10))  # 限制 1~10，防止传入超大 top_k 拖慢服务

        # 1) 混合检索
        hits: List[SearchHit] = self.retriever.search_hybrid(q, top_k=k, pool=max(20, k * 4))

        # 2) 置信度：问题词项在全库的最高 BM25 得分
        tokens = tokenize(q)
        bm25_scores = self.retriever.bm25.score_all(tokens) if tokens else []
        confidence = round(max(bm25_scores), 4) if bm25_scores else 0.0

        base = {
            "request_id": request_id,
            "question": q,
            "timestamp": timestamp,
            "confidence": confidence,
            "threshold": self.threshold,
            "top_k": k,
            "usage": None,
            "error": None,
        }

        # 3) 低置信度拒答：这是防幻觉的第一道闸门
        if not hits or confidence < self.threshold:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            result = {
                **base,
                "answer": REFUSAL_TEXT,
                "refused": True,
                "refuse_reason": "low_confidence",
                "mode": "refusal",
                "citations": [],
                "latency_ms": latency_ms,
            }
            self._write_log({k: result[k] for k in ("request_id", "timestamp", "question", "refused", "confidence", "mode", "latency_ms", "refuse_reason")})
            return result

        # 4) 生成答案：默认抽取式；显式允许且配置了 LLM 时优先 LLM
        want_llm = (self.llm_client is not None) if use_llm is None else bool(use_llm and self.llm_client is not None)
        answer = ""
        cited: List[int] = []
        mode = "extractive"
        usage: Optional[Dict] = None
        error: Optional[str] = None

        if want_llm:
            try:
                llm_result = self.llm_client.chat(build_llm_messages(q, hits))
                ok, cited_llm = verify_citations(llm_result.text, n_hits=len(hits))
                if ok:
                    answer, cited, mode = llm_result.text, cited_llm, "llm"
                    usage = {
                        "model": llm_result.model,
                        "prompt_tokens": llm_result.prompt_tokens,
                        "completion_tokens": llm_result.completion_tokens,
                        "llm_latency_ms": llm_result.latency_ms,
                    }
                else:
                    # LLM 没标引用或引用了不存在的来源 -> 不可信，记录原因并降级
                    mode = "llm_fallback"
                    error = f"citation_check_failed: cited={cited_llm}, n_hits={len(hits)}"
            except LLMCallError as exc:
                mode = "llm_fallback"
                error = str(exc)[:200]

            if mode == "llm_fallback":
                answer = ""
                cited = []

        if not answer:
            # 第一道兜底：抽取式答案（离线可用）
            answer, cited = extractive_answer(q, hits, self.retriever.bm25.idf_of, max_sentences=3)
            if not answer:
                # 极端情况：过了阈值却抽不出任何带重叠的句子 -> 保守拒答
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                result = {
                    **base,
                    "answer": REFUSAL_TEXT,
                    "refused": True,
                    "refuse_reason": "no_supported_sentence",
                    "mode": "refusal",
                    "citations": [],
                    "latency_ms": latency_ms,
                    "error": error,
                }
                self._write_log({k: result[k] for k in ("request_id", "timestamp", "question", "refused", "confidence", "mode", "latency_ms", "refuse_reason")})
                return result
            if mode != "llm_fallback":
                mode = "extractive"

        citations = self._build_citations(hits, cited)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        result = {
            **base,
            "answer": answer,
            "refused": False,
            "refuse_reason": None,
            "mode": mode,
            "citations": citations,
            "latency_ms": latency_ms,
            "usage": usage,
            "error": error,
        }
        self._write_log({
            "request_id": request_id, "timestamp": timestamp, "question": q,
            "refused": False, "confidence": confidence, "mode": mode,
            "latency_ms": latency_ms, "cited_doc_ids": [c["doc_id"] for c in citations],
        })
        return result
