"""
项目统一入口脚本（免安装、免配环境变量）。

用法（在 ai-delivery-kit 目录下）：
    .venv\\Scripts\\python.exe run_demo.py serve
    .venv\\Scripts\\python.exe run_demo.py ask "如何限制查询参数的最大长度？"
    .venv\\Scripts\\python.exe run_demo.py eval
    .venv\\Scripts\\python.exe run_demo.py ingest

作用：把 src 目录加入模块搜索路径，这样不用 pip install -e . 也能 import fde_kit。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fde_kit.cli import main  # noqa: E402  （必须在 sys.path 设置之后导入）

if __name__ == "__main__":
    raise SystemExit(main())
