"""HTTP 接口测试：用 FastAPI TestClient 走真实路由、真实索引、临时日志目录。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from fde_kit.pipeline import RAGPipeline
from fde_kit.server import create_app


def _client(test_settings, retriever, threshold):
    pipe = RAGPipeline(retriever=retriever, settings=test_settings, threshold=threshold)
    app = create_app(settings=test_settings, pipeline=pipe)
    return TestClient(app)


def test_home_page_and_health(test_settings, retriever, calibrated_threshold):
    with _client(test_settings, retriever, calibrated_threshold) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "知识库智能问答" in page.text

        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["doc_count"] == 38
        assert h["chunk_count"] >= 300
        assert h["mode"] == "extractive"


def test_kb_endpoint_lists_sources(test_settings, retriever, calibrated_threshold):
    with _client(test_settings, retriever, calibrated_threshold) as client:
        kb = client.get("/api/kb").json()
        assert kb["doc_count"] == 38
        assert len(kb["documents"]) == 38
        assert all(d["source_url"].startswith("https://github.com/fastapi/fastapi/") for d in kb["documents"])


def test_ask_endpoint_success(test_settings, retriever, calibrated_threshold):
    with _client(test_settings, retriever, calibrated_threshold) as client:
        resp = client.post("/api/ask", json={"question": "如何限制查询参数 q 的最大长度为 50 个字符？"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["refused"] is False
        assert data["citations"]
        assert data["request_id"]

        resp2 = client.post("/api/ask", json={"question": "FastAPI 的官方商业授权费用是多少？"})
        data2 = resp2.json()
        assert data2["refused"] is True
        assert data2["citations"] == []


def test_ask_endpoint_validation_errors(test_settings, retriever, calibrated_threshold):
    with _client(test_settings, retriever, calibrated_threshold) as client:
        assert client.post("/api/ask", json={"question": ""}).status_code == 422
        assert client.post("/api/ask", json={"question": "问" * 501}).status_code == 422
        assert client.post("/api/ask", json={"question": "测试", "top_k": 99}).status_code == 422
        assert client.post("/api/ask", json={}).status_code == 422


def test_feedback_and_stats_flow(test_settings, retriever, calibrated_threshold):
    with _client(test_settings, retriever, calibrated_threshold) as client:
        ask = client.post("/api/ask", json={"question": "如何限制查询参数 q 的最大长度为 50 个字符？"}).json()
        fb = client.post("/api/feedback", json={"request_id": ask["request_id"], "helpful": True, "comment": " 很准 "})
        assert fb.status_code == 200 and fb.json()["ok"] is True

        # 校验：过短 request_id / 超长 comment 被拒绝
        assert client.post("/api/feedback", json={"request_id": "x", "helpful": True}).status_code == 422
        assert client.post("/api/feedback", json={"request_id": ask["request_id"], "helpful": True, "comment": "x" * 501}).status_code == 422

        stats = client.get("/api/stats").json()
        assert stats["requests_total"] == 1
        assert stats["feedback_total"] == 1
        assert stats["feedback_helpful"] == 1
        assert stats["helpful_rate"] == 1.0
        assert stats["latency_p95_ms"] >= 0
        assert stats["mode_counts"].get("extractive") == 1


def test_feedback_persisted_as_jsonl(test_settings, retriever, calibrated_threshold):
    with _client(test_settings, retriever, calibrated_threshold) as client:
        ask = client.post("/api/ask", json={"question": "如何限制查询参数 q 的最大长度为 50 个字符？"}).json()
        client.post("/api/feedback", json={"request_id": ask["request_id"], "helpful": False})
        lines = test_settings.feedback_log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert '"helpful": false' in lines[0]
