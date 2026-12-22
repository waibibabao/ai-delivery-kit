"""
全局配置。

设计原则：
1. 所有路径都从项目根目录推导，保证在任意工作目录下启动都能找到数据；
2. 所有可调参数都能用环境变量覆盖，方便在客户现场（容器/服务器）不改代码调参；
3. 不在代码里硬编码任何密钥，LLM 的 API Key 只从环境变量读取。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# config.py 位于 <项目根>/src/fde_kit/config.py，向上三级即项目根目录
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def _env_int(name: str, default: int) -> int:
    """读取整型环境变量；非法值回退到默认值，避免因配置错误导致服务起不来。"""
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """读取浮点型环境变量；非法值回退到默认值。"""
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


@dataclass
class Settings:
    """运行期配置。默认值即“开箱即用”的本地演示配置。"""

    # ---------- 目录 ----------
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    logs_dir: Path = PROJECT_ROOT / "logs"
    reports_dir: Path = PROJECT_ROOT / "reports"
    static_dir: Path = PROJECT_ROOT / "static"

    # ---------- 检索与切块 ----------
    chunk_max_chars: int = 520       # 单个切块的最大字符数
    chunk_overlap_chars: int = 80    # 相邻切块的重叠字符数，避免答案被切断
    top_k: int = 4                   # 默认返回的证据条数
    rrf_k: int = 60                  # RRF 融合公式中的平滑常数，常用 60
    bm25_k1: float = 1.5             # BM25 词频饱和参数
    bm25_b: float = 0.75             # BM25 长度归一化参数
    # 未经评测校准时的默认拒答阈值（真实值以 data/index/calibration.json 为准）
    min_confidence: float = 6.0

    # ---------- LLM（可选） ----------
    # 任意 OpenAI 兼容接口均可：OpenAI、DeepSeek、通义千问兼容模式、vLLM、Ollama 等
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: int = 30

    # ---------- 服务 ----------
    max_question_chars: int = 500    # 单次提问最大长度，防止超长输入拖垮服务

    # 运行期创建的派生路径（不参与初始化参数）
    extra: dict = field(default_factory=dict)

    @property
    def docs_manifest_path(self) -> Path:
        return self.data_dir / "docs_manifest.json"

    @property
    def eval_set_path(self) -> Path:
        return self.data_dir / "eval_set.jsonl"

    @property
    def index_path(self) -> Path:
        return self.index_dir / "index.json"

    @property
    def calibration_path(self) -> Path:
        return self.index_dir / "calibration.json"

    @property
    def requests_log_path(self) -> Path:
        return self.logs_dir / "requests.jsonl"

    @property
    def feedback_log_path(self) -> Path:
        return self.logs_dir / "feedback.jsonl"

    @property
    def llm_enabled(self) -> bool:
        """只有显式配置了 API Key 才启用 LLM，否则走纯离线的抽取式回答。"""
        return bool(self.llm_api_key.strip())

    @classmethod
    def from_env(cls) -> "Settings":
        """从环境变量构造配置。未设置的环境变量使用默认值。"""
        s = cls()
        s.chunk_max_chars = _env_int("FDE_CHUNK_MAX_CHARS", s.chunk_max_chars)
        s.chunk_overlap_chars = _env_int("FDE_CHUNK_OVERLAP_CHARS", s.chunk_overlap_chars)
        s.top_k = _env_int("FDE_TOP_K", s.top_k)
        s.min_confidence = _env_float("FDE_MIN_CONFIDENCE", s.min_confidence)
        s.llm_base_url = os.environ.get("FDE_LLM_BASE_URL", s.llm_base_url).strip()
        s.llm_api_key = os.environ.get("FDE_LLM_API_KEY", "").strip()
        s.llm_model = os.environ.get("FDE_LLM_MODEL", s.llm_model).strip()
        s.llm_timeout_s = _env_int("FDE_LLM_TIMEOUT_S", s.llm_timeout_s)
        return s


def ensure_dirs(settings: Settings) -> None:
    """确保运行所需目录存在（幂等）。"""
    for d in (settings.index_dir, settings.logs_dir, settings.reports_dir):
        d.mkdir(parents=True, exist_ok=True)
