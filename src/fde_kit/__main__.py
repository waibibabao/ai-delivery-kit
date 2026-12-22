"""python -m fde_kit 等价入口（需先配置 PYTHONPATH=src 或安装为包）。"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
