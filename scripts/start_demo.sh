#!/usr/bin/env bash
# ============================================================
# Git Bash / macOS / Linux 启动脚本
# 用法：bash scripts/start_demo.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x ".venv/Scripts/python.exe" ]; then
  PY=".venv/Scripts/python.exe"      # Windows（Git Bash）
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"              # macOS / Linux
else
  echo "没找到 .venv 虚拟环境，请先按 README 创建环境并安装依赖。" >&2
  exit 1
fi

exec "$PY" run_demo.py serve --host 127.0.0.1 --port 8000
