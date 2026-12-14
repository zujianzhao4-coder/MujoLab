#!/bin/zsh
cd "$(dirname "$0")" || exit 1
./.venv/bin/mjpython run_sim.py
echo "按任意键关闭本窗口…"
read -k 1
