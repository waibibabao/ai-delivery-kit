"""评测模块测试：指标计算、阈值校准、报告生成、全流程产物。"""

from __future__ import annotations

import json

from fde_kit.config import Settings
from fde_kit.eval import (
    calibrate_threshold,
    evaluate_pipeline,
    keyword_coverage,
    load_eval_items,
    retrieval_metrics,
    run_full_eval,
)


def test_load_eval_set(base_settings: Settings):
    items = load_eval_items(base_settings.eval_set_path)
    assert len(items) == 34
    answerable = [it for it in items if it["answerable"]]
    unanswerable = [it for it in items if not it["answerable"]]
    assert len(answerable) == 26 and len(unanswerable) == 8
    # gold_doc 统一去掉 .md 后缀，与索引 doc_id 对齐
    assert all(not str(it["gold_doc"]).endswith(".md") for it in answerable)


def test_keyword_coverage():
    assert keyword_coverage("使用 Query(max_length=50)", ["Query", "max_length", "50"]) == 1.0
    assert keyword_coverage("Using query MAX_LENGTH", ["Query", "max_length"]) == 1.0  # 不区分大小写
    assert keyword_coverage("", ["Query"]) == 0.0
    assert keyword_coverage("任意文本", []) == 0.0


def test_retrieval_metrics_shape(retriever, base_settings):
    items = load_eval_items(base_settings.eval_set_path)
    ret = retrieval_metrics(retriever, items)
    for name in ("bm25", "vector", "hybrid"):
        m = ret[name]
        for key in ("hit@1", "hit@3", "hit@5", "mrr", "avg_latency_ms", "miss_count"):
            assert key in m
        assert 0.0 <= m["hit@1"] <= m["hit@3"] <= m["hit@5"] <= 1.0
        assert 0.0 <= m["mrr"] <= 1.0
    # 真实语料上至少要有 85% 的 Top1 命中，否则说明代码或语料坏了
    assert ret["hybrid"]["hit@1"] >= 0.85


def test_calibration_returns_valid_threshold(retriever, base_settings):
    items = load_eval_items(base_settings.eval_set_path)
    cal = calibrate_threshold(retriever, items)
    assert cal["threshold"] > 0
    assert 0.0 <= cal["calibration"]["balanced_accuracy"] <= 1.0
    cm = cal["calibration"]["confusion"]
    assert cm["answered_answerable"] + cm["refused_answerable"] == 26
    assert cm["refused_unanswerable"] + cm["answered_unanswerable"] == 8


def test_evaluate_pipeline_small_subset(retriever, test_settings):
    items = load_eval_items(test_settings.eval_set_path)[:4] + load_eval_items(test_settings.eval_set_path)[-2:]
    p = evaluate_pipeline(
        __import__("fde_kit.pipeline", fromlist=["RAGPipeline"]).RAGPipeline(
            retriever=retriever, settings=test_settings, threshold=0.0
        ),
        items,
    )
    assert len(p["rows"]) == 6
    assert p["summary"]["total"] == 6
    assert all(0.0 <= r["keyword_coverage"] <= 1.0 for r in p["rows"])


def test_full_eval_writes_report(tmp_path, base_settings):
    # 用临时目录承接产物，不覆盖正式报告
    s = Settings()
    s.logs_dir = tmp_path / "logs"
    s.reports_dir = tmp_path / "reports"
    s.index_dir = tmp_path / "index"
    s.index_dir.mkdir(parents=True, exist_ok=True)
    # 复制校准文件不需要：本次评测会重新校准并写到临时 index_dir
    result = run_full_eval(s)
    report = tmp_path / "reports" / "eval_report.md"
    detail = tmp_path / "reports" / "eval_results.json"
    assert report.exists() and detail.exists()
    text = report.read_text(encoding="utf-8")
    assert "# 知识库问答引擎 · 评测报告" in text
    assert "检索方案对比" in text and "逐题明细" in text
    saved = json.loads(detail.read_text(encoding="utf-8"))
    assert saved["summary"]["total"] == 34
    assert saved["calibration"]["threshold"] == result["calibration"]["threshold"]
    # 临时 index 目录里应有校准文件，供后续服务读取
    assert (tmp_path / "index" / "calibration.json").exists()
