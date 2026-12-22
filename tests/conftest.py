"""pytest 公共夹具：把 src 加入路径，并提供可复用的真实索引与临时配置。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fde_kit.config import Settings  # noqa: E402
from fde_kit.pipeline import RAGPipeline  # noqa: E402
from fde_kit.retriever import HybridRetriever  # noqa: E402


@pytest.fixture(scope="session")
def base_settings() -> Settings:
    return Settings()


@pytest.fixture(scope="session")
def retriever(base_settings: Settings) -> HybridRetriever:
    """整个测试会话只加载一次真实索引（38 篇真实文档）。"""
    return HybridRetriever.load_or_build(base_settings)


@pytest.fixture()
def test_settings(base_settings: Settings, tmp_path: Path) -> Settings:
    """日志/报告写到 pytest 临时目录，避免污染项目的 logs/ 与 reports/。"""
    s = Settings()
    s.logs_dir = tmp_path / "logs"
    s.reports_dir = tmp_path / "reports"
    s.index_dir = base_settings.index_dir   # 复用真实索引与校准文件
    s.data_dir = base_settings.data_dir
    s.docs_dir = base_settings.docs_dir
    return s


@pytest.fixture(scope="session")
def calibrated_threshold(retriever: HybridRetriever, base_settings: Settings) -> float:
    """按评测集现场校准拒答阈值（与生产环境 run_demo.py eval 写出的值一致）。"""
    from fde_kit.eval import calibrate_threshold, load_eval_items

    items = load_eval_items(base_settings.eval_set_path)
    return float(calibrate_threshold(retriever, items)["threshold"])


@pytest.fixture()
def pipeline(test_settings: Settings, retriever: HybridRetriever, calibrated_threshold: float) -> RAGPipeline:
    return RAGPipeline(retriever=retriever, settings=test_settings, threshold=calibrated_threshold)
