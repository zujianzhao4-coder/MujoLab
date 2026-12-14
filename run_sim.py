#!/usr/bin/env python3
"""One-click MuJoCo launcher and interactive model browser."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.core.registry import CATEGORY_LABELS, MODEL_BY_ID, MODELS, ModelSpec  # noqa: E402


def _ensure_mjpython_on_macos(argv: list[str]) -> None:
    """Re-exec under .venv/bin/mjpython on macOS when GUI viewer is requested."""
    if platform.system() != "Darwin":
        return
    if os.environ.get("MJPYTHON_BIN"):
        return
    mjpython = ROOT_DIR / ".venv/bin/mjpython"
    if not mjpython.exists():
        raise SystemExit(
            f"未找到 mjpython: {mjpython}\n请先创建并安装项目虚拟环境。"
        )
    os.execv(str(mjpython), [str(mjpython), str(Path(__file__).resolve()), *argv])


def print_model_list() -> None:
    idx_map: dict[str, int] = {m.model_id: i for i, m in enumerate(MODELS, 1)}
    print("\n=== Robotera & Embodied AI MuJoCo 模型库 ===")
    for cat_key, cat_title in CATEGORY_LABELS.items():
        items = [m for m in MODELS if m.category == cat_key]
        if not items:
            continue
        print(f"\n[{cat_title}]")
        for spec in items:
            num = idx_map[spec.model_id]
            exists = "✓" if spec.path.exists() else "✗"
            print(
                f"  {num:2d}. [{exists}] {spec.model_id:<22s}  {spec.name:<30s}  "
                f"({spec.vendor} | {spec.license_name})"
            )
    print()


def resolve_selection(raw: str) -> ModelSpec | None:
    choice = raw.strip()
    if not choice:
        return None
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(MODELS):
            return MODELS[idx - 1]
        return None
    return MODEL_BY_ID.get(choice)


def launch_viewer(spec: ModelSpec) -> None:
    import time
    import mujoco
    import mujoco.viewer

    if not spec.path.exists():
        raise SystemExit(
            f"模型文件不存在: {spec.path}\n"
            f"如为预处理模型，请先运行: ./.venv/bin/python scripts/prepare_models.py"
        )

    print(f"正在加载 [{spec.model_id}] {spec.name}")
    print(f"来源: {spec.source_url} ({spec.license_name})")
    print(f"文件: {spec.rel_path}")
    if spec.notes:
        print(f"说明: {spec.notes}")

    model = mujoco.MjModel.from_xml_path(str(spec.path))
    data = mujoco.MjData(model)

    def reset_state() -> None:
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        else:
            mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)

    reset_state()

    # XHAND1 Pro-U 外壳为深黑碳纤质感，稍微提亮背景光照以清晰观察关节细节
    if spec.model_id.startswith("robotera_xhand"):
        model.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
        model.vis.headlight.diffuse[:] = [0.85, 0.85, 0.85]

    paused = {"value": False}
    reset_requested = {"value": False}

    def key_callback(keycode: int) -> None:
        if keycode == 32:  # Space
            paused["value"] = not paused["value"]
        elif keycode == 259:  # Backspace
            reset_requested["value"] = True

    print("提示: 空格键暂停/继续，Backspace 重置，左键旋转，右键平移，滚轮缩放，关闭窗口退出。")
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            with viewer.lock():
                if reset_requested["value"]:
                    reset_state()
                    reset_requested["value"] = False
                elif not paused["value"]:
                    mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.perf_counter() - step_start)
            if dt > 0:
                time.sleep(dt)


def interactive_menu() -> ModelSpec | None:
    print_model_list()
    while True:
        try:
            raw = input("请输入模型编号 (1-21) 或模型 ID（输入 q 退出）: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if raw.lower() in {"q", "quit", "exit"}:
            return None
        spec = resolve_selection(raw)
        if spec is not None:
            return spec
        print(f"无效选择: {raw!r}，请重新输入。")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Robotera & Embodied AI MuJoCo 一键仿真启动器"
    )
    parser.add_argument(
        "-m", "--model",
        help="直接指定模型 ID 或编号启动交互式 Viewer（例如 robotera_l7 或 1）",
    )
    parser.add_argument(
        "-l", "--list",
        action="store_true",
        help="列出所有已收录模型及状态",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="批量运行 MjModel.from_xml_path + mj_step 验收测试",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="重新生成 generated/ 预处理模型文件",
    )
    args = parser.parse_args()

    if args.prepare:
        from scripts import prepare_models

        prepare_models.main()
        if not (args.list or args.verify or args.model):
            return 0

    if args.list:
        print_model_list()
        return 0

    if args.verify:
        from scripts import verify_all

        return verify_all.verify_all()

    _ensure_mjpython_on_macos(sys.argv[1:])

    if args.model:
        spec = resolve_selection(args.model)
        if spec is None:
            print(f"未找到模型: {args.model}", file=sys.stderr)
            print_model_list()
            return 2
        launch_viewer(spec)
        return 0

    spec = interactive_menu()
    if spec is None:
        return 0
    launch_viewer(spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
