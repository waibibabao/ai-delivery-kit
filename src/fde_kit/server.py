"""
FastAPI 服务层：把 RAG 引擎包装成 HTTP 接口，并提供单页 Web 演示界面。

接口一览（均返回 JSON）：
    GET  /                 Web 演示页（static/index.html）
    GET  /health           健康检查：服务、索引、模式、阈值
    GET  /api/kb           知识库概况：文档清单、来源链接、切块数
    POST /api/ask          提问：{"question": "...", "top_k": 4}
    POST /api/feedback     点赞/点踩：{"request_id": "...", "helpful": true, "comment": ""}
    GET  /api/stats        运行统计：请求量、拒答率、延迟 P50/P95、反馈好评率

工程要点：
- 输入长度、top_k 范围由 Pydantic 校验，非法请求自动返回 422，不进入业务逻辑；
- 异常分成“用户输入错误（422）”和“服务内部错误（500）”，500 不把堆栈返回给前端；
- 每次提问写一行 JSONL 访问日志，/api/stats 实时从日志聚合，方便现场排障和验收。
"""

from __future__ import annotations

import json
import logging
import statistics
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, ensure_dirs
from .pipeline import RAGPipeline

logger = logging.getLogger("fde_kit.server")


# ---------- 请求 / 响应模型（Pydantic 负责字段校验） ----------

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    top_k: int = Field(default=4, ge=1, le=10, description="返回的证据条数，1~10")
    use_llm: Optional[bool] = Field(default=None, description="是否用大模型生成；不传则按服务端配置")


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=4, max_length=64, description="/api/ask 返回的请求 ID")
    helpful: bool = Field(..., description="回答是否有帮助")
    comment: str = Field(default="", max_length=500, description="可选文字反馈")


# ---------- 日志读取辅助 ----------

def _read_jsonl(path: Path) -> List[Dict]:
    """读取 JSONL 日志；文件不存在或某行损坏都跳过，保证统计接口永远可用。"""
    rows: List[Dict] = []
    if not path.exists():
        return rows
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return rows
    return rows


def _percentile(sorted_values: List[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    k = max(1, min(len(sorted_values), int(round(pct / 100.0 * len(sorted_values) + 0.4999))))
    return round(float(sorted_values[k - 1]), 2)


def compute_stats(settings: Settings) -> Dict:
    """从访问日志与反馈日志实时聚合运行指标（无状态服务，重启不丢历史统计）。"""
    requests = _read_jsonl(settings.requests_log_path)
    feedback = _read_jsonl(settings.feedback_log_path)

    latencies = sorted(float(r.get("latency_ms", 0.0)) for r in requests)
    total = len(requests)
    refused = sum(1 for r in requests if r.get("refused"))
    modes: Dict[str, int] = {}
    for r in requests:
        m = str(r.get("mode", "unknown"))
        modes[m] = modes.get(m, 0) + 1

    helpful = sum(1 for f in feedback if f.get("helpful") is True)
    feedback_total = len(feedback)

    return {
        "requests_total": total,
        "refused_total": refused,
        "refusal_rate": round(refused / total, 4) if total else 0.0,
        "latency_avg_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "mode_counts": modes,
        "feedback_total": feedback_total,
        "feedback_helpful": helpful,
        "helpful_rate": round(helpful / feedback_total, 4) if feedback_total else None,
    }


# ---------- 应用工厂 ----------

def create_app(settings: Optional[Settings] = None, pipeline: Optional[RAGPipeline] = None) -> FastAPI:
    """
    创建 FastAPI 实例。

    参数：
        settings: 配置对象；默认从环境变量读取。
        pipeline: 可注入现成的问答管线（测试时注入可避免重复建索引）。
    """
    settings = settings or Settings.from_env()
    ensure_dirs(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 启动阶段：加载（必要时自动构建）索引。放在 lifespan 里只执行一次，被所有请求共享。
        if getattr(app.state, "pipeline", None) is None:
            app.state.pipeline = pipeline or RAGPipeline.load_or_build(settings)
        app.state.started_at = datetime.now(timezone.utc).isoformat()
        yield
        # 关闭阶段：本项目没有需要显式释放的连接，保留位置给后续扩展（如关闭 HTTP 客户端）

    app = FastAPI(
        title="FDE 交付助手 · 知识库问答 API",
        description="基于真实文档的 RAG 知识库问答演示：混合检索 + 拒答护栏 + 引用溯源 + 运行统计。",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.pipeline = pipeline  # 允许外部注入；为 None 时由 lifespan 加载

    # 演示环境放开跨域，方便前端页面独立部署调试；生产环境应改为客户白名单域名
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def get_pipeline() -> RAGPipeline:
        pipe = getattr(app.state, "pipeline", None)
        if pipe is None:  # 理论上 lifespan 已加载；兜底防止直接调用未触发 lifespan 的场景
            pipe = RAGPipeline.load_or_build(settings)
            app.state.pipeline = pipe
        return pipe

    # ---------- 页面与健康检查 ----------

    @app.get("/", include_in_schema=False)
    def index_page():
        page = settings.static_dir / "index.html"
        if not page.exists():
            return JSONResponse({"message": "演示页面不存在，请访问 /docs 查看接口文档"}, status_code=200)
        return FileResponse(page)

    @app.get("/health", summary="健康检查")
    def health():
        pipe = get_pipeline()
        return {"status": "ok", "version": __version__, "started_at": app.state.started_at, **pipe.stats()}

    @app.get("/api/kb", summary="知识库概况与文档清单")
    def kb_info():
        pipe = get_pipeline()
        manifest = pipe.manifest
        documents = [
            {
                "doc_id": doc_id,
                "title": meta.get("title", doc_id),
                "source_url": meta.get("source_url"),
                "license": meta.get("license"),
                "chars": meta.get("chars"),
            }
            for doc_id, meta in sorted(manifest.items(), key=lambda kv: str(kv[1].get("title", "")))
        ]
        stats = pipe.retriever.stats()
        return {
            "corpus_name": "FastAPI 官方文档（简体中文）节选" if manifest else "本地文档",
            "doc_count": stats["doc_count"],
            "chunk_count": stats["chunk_count"],
            "vocab_size": stats["vocab_size"],
            "built_at": stats["built_at"],
            "documents": documents,
        }

    # ---------- 问答 ----------

    @app.post("/api/ask", summary="知识库问答")
    def ask(req: AskRequest):
        pipe = get_pipeline()
        try:
            return pipe.ask(req.question, top_k=req.top_k, use_llm=req.use_llm)
        except ValueError as exc:
            # 业务校验失败（如清洗后为空）：返回 422，提示用户改问法
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            # 未预期异常：记录堆栈到服务端日志，但只向前端返回笼统提示，避免泄露内部细节
            logger.exception("ask failed: %s", exc)
            raise HTTPException(status_code=500, detail="服务内部错误，请稍后重试") from exc

    # ---------- 反馈 ----------

    @app.post("/api/feedback", summary="提交回答反馈（赞/踩）")
    def feedback(req: FeedbackRequest):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": req.request_id,
            "helpful": req.helpful,
            "comment": req.comment.strip(),
        }
        try:
            settings.logs_dir.mkdir(parents=True, exist_ok=True)
            with settings.feedback_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.exception("feedback write failed: %s", exc)
            raise HTTPException(status_code=500, detail="反馈保存失败，请稍后重试") from exc
        return {"ok": True, "request_id": req.request_id}

    # ---------- 运行统计 ----------

    @app.get("/api/stats", summary="运行统计（请求量、拒答率、延迟、好评率）")
    def stats():
        data = compute_stats(settings)
        data["uptime_since"] = app.state.started_at
        return data

    return app


# uvicorn 通过字符串导入时使用这个模块级实例（默认配置）
app = create_app()
