#!/bin/zsh
cd "$(dirname "$0")" || exit 1

if [ ! -x "./.venv/bin/python" ]; then
  echo "[MujoLab] 未检测到 .venv，正在启动浏览器部署向导…"
  python3 scripts/bootstrap.py --serve-setup --open-browser
else
  ./.venv/bin/python -m studio.cli serve --open-browser
fi

EXIT_CODE=$?
if [ "$EXIT_CODE" -ne 0 ]; then
  echo ""
  echo "[MujoLab] 进程已退出 (code=$EXIT_CODE)，按任意键关闭窗口…"
  read -k 1
fi
