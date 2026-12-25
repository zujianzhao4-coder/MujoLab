"""Hand retargeting live demo.

Three entry points, all sharing :class:`studio.teleop.hand_tracker.HandTracker` and
:class:`studio.retarget.hand_retarget.HandRetargeter`:

1. **native 3D window (default)** - ``mjpython -m studio.teleop.hand_live_viewer`` opens
   a MuJoCo interactive viewer (hand driven live by MediaPipe frames) plus a
   small camera/landmark window. macOS needs ``mjpython`` because MuJoCo's
   viewer wants the Cocoa main thread.
2. **offscreen demo** - ``--offscreen --duration 6 --save-video out.mp4`` renders
   the retargeted hand head-lessly and writes a video (used by the API/CI).
3. **headless stream** - ``--headless`` prints the joint state, used by tests.

The tracker never blocks startup: with no camera (or no permission) it silently
switches to the simulated gesture stream, so the demo always runs.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import HandRetargetConfig, ROOT_DIR, VENV_MJPYTHON
from studio.retarget.hand_model import SUPPORTED_HANDS, load_hand_layout
from studio.retarget.hand_retarget import HandRetargeter
from .hand_tracker import HandTracker, TrackerConfig, draw_landmarks_2d, pick_camera, put_text


def _reexec_under_mjpython(argv: list[str]) -> None:
    """macOS: MuJoCo viewer needs mjpython (Cocoa main thread)."""
    if platform.system() != "Darwin" or os.environ.get("MUJOLAB_MJPYTHON") or os.environ.get("ROBOTERA_MJPYTHON"):
        return
    if os.environ.get("MJPYTHON_BIN"):
        return
    mjpython = Path(VENV_MJPYTHON)
    if not mjpython.exists():
        raise SystemExit(f"未找到 mjpython: {mjpython}")
    env_set = list(argv)
    os.environ["MUJOLAB_MJPYTHON"] = "1"
    os.execv(str(mjpython), [str(mjpython), "-m", "studio.teleop.hand_live_viewer", *env_set])


def _camera_overlay(model_id: str, status: dict[str, Any], state: dict[str, Any],
                    size: tuple[int, int] = (480, 360)) -> np.ndarray:
    import cv2

    w, h = size
    canvas = np.full((h, w, 3), 22, dtype=np.uint8)
    mode = status.get("mode", "idle")
    lines = [
        f"model : {model_id}",
        f"mode  : {mode}  ({status.get('requested_mode', 'auto')})",
        f"camera: #{status.get('camera_index')}  ok={status.get('camera_ok')}",
        f"fps   : {status.get('fps', 0):.1f}   detect={status.get('detection_rate', 0) * 100:.0f}%",
    ]
    for i, line in enumerate(lines):
        put_text(canvas, line, (12, 24 + 20 * i), 0.5, (120, 220, 255))
    joints = state.get("joints", {})
    order = ("index.mcp1", "index.pip", "mid.mcp1", "ring.mcp1", "pinky.mcp1",
             "thumb.mcp0", "thumb.mcp1", "thumb.pip", "palm")
    base_y = 130
    for i, axis in enumerate(order):
        item = joints.get(axis)
        if not item:
            continue
        travel = float(item.get("travel", 0.0))
        y = base_y + 24 * i
        put_text(canvas, f"{axis:11s}", (12, y + 12), 0.42, (220, 220, 220))
        bar_x, bar_w = 130, int(w * 0.55)
        cv2.rectangle(canvas, (bar_x, y), (bar_x + bar_w, y + 12), (55, 55, 55), -1)
        cv2.rectangle(canvas, (bar_x, y), (bar_x + int(bar_w * np.clip(travel, 0, 1)), y + 12), (60, 180, 120), -1)
        put_text(canvas, f"{travel * 100:5.1f}%", (bar_x + bar_w + 8, y + 11), 0.4, (200, 240, 200))
    if mode != "camera":
        put_text(canvas, "SIMULATED GESTURE MODE", (12, h - 18), 0.55, (0, 200, 255), 2)
    return canvas


def run_native(args: argparse.Namespace) -> int:
    import cv2
    import mujoco
    import mujoco.viewer

    layout = load_hand_layout(args.model)
    retargeter = HandRetargeter(args.model, HandRetargetConfig(smoothing=args.smoothing), layout=layout)
    model, data = layout.model, mujoco.MjData(layout.model)
    data.qpos[:] = retargeter.qpos_from_norm()
    mujoco.mj_forward(model, data)
    if args.model.startswith("robotera_xhand"):
        model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
        model.vis.headlight.diffuse[:] = [0.9, 0.9, 0.9]

    tracker = HandTracker(TrackerConfig(mode=args.mode, fps=args.fps, simulated_side=layout.side))
    tracker.start()
    print(f"[hand_live_viewer] model={args.model} mode={tracker.status.mode} ({tracker.status.reason})")
    print("提示：在摄像头前张开手掌点按 'c' 进行标定；'q' 或关闭 3D 窗口退出。")

    paused = {"v": False}
    calibrating = {"frames": [], "want": 24}
    cv2.namedWindow("Hand Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand Camera", 640, 480)

    def key_cb(keycode: int) -> None:
        if keycode == 32:
            paused["v"] = not paused["v"]
        elif keycode in (ord("c"), ord("C")):
            calibrating["frames"] = []
        elif keycode in (27, ord("q")):
            raise SystemExit(0)

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=key_cb) as viewer:
            while viewer.is_running():
                payload, annotated = tracker.latest()
                if payload and payload.get("world_landmarks"):
                    world = np.asarray(payload["world_landmarks"], dtype=float)
                    if len(calibrating["frames"]) < calibrating["want"]:
                        calibrating["frames"].append(world)
                        if len(calibrating["frames"]) == calibrating["want"]:
                            report = retargeter.calibrate(np.asarray(calibrating["frames"]))
                            print(f"[hand_live_viewer] 标定完成（开手基准）: {report['mcp1_base']}")
                    joints = retargeter.update(payload.get("landmarks"), world)
                    if not paused["v"]:
                        data.qpos[:] = retargeter.qpos_from_norm()
                        mujoco.mj_forward(model, data)
                    viewer.sync()
                elif annotated is not None and annotated.size:
                    put_text(annotated, "等待手部进入画面... (按 c 标定)", (16, 32), 0.7, (0, 220, 255), 2)
                if annotated is not None and annotated.size:
                    cv2.imshow("Hand Camera", annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
                time.sleep(1.0 / 60.0)
    finally:
        cv2.destroyAllWindows()
        tracker.stop()
    return 0


def run_offscreen(args: argparse.Namespace) -> int:
    """Head-less render of the retargeted hand (video/PNG), no GUI at all."""
    import cv2
    import mujoco

    from studio.core.render import OffscreenRenderer

    layout = load_hand_layout(args.model)
    retargeter = HandRetargeter(args.model, HandRetargetConfig(smoothing=args.smoothing), layout=layout)
    model, data = layout.model, mujoco.MjData(layout.model)
    data.qpos[:] = retargeter.qpos_from_norm()
    mujoco.mj_forward(model, data)
    offscreen = OffscreenRenderer(model, height=args.height, width=args.width)
    tracker = HandTracker(TrackerConfig(mode="simulated" if args.mode == "auto" else args.mode,
                                        fps=args.fps, simulated_side=layout.side))
    tracker.start()
    out_path = Path(args.save_video).resolve() if args.save_video else None
    writer = None
    frames_written = 0
    t_end = time.perf_counter() + max(args.duration, 0.5)
    try:
        while time.perf_counter() < t_end:
            payload, _annotated = tracker.latest()
            if payload and payload.get("world_landmarks"):
                retargeter.update(payload.get("landmarks"), payload["world_landmarks"])
                data.qpos[:] = retargeter.qpos_from_norm()
            frame = offscreen.render(data, azimuth=0.0, elevation=-30.0, distance_scale=2.4)
            if out_path is not None:
                if writer is None:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                             (args.width, args.height))
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                frames_written += 1
            if args.save_png:
                cv2.imwrite(str(Path(args.save_png).resolve()), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                args.save_png = None
            if args.verbose:
                print({k: round(v, 3) for k, v in list(retargeter.state()["joints"].items())[:4]})
            time.sleep(1.0 / max(args.fps, 1.0))
    finally:
        if writer is not None:
            writer.release()
        tracker.stop()
        offscreen.close()
    print(f"[offscreen] frames={frames_written} out={out_path} qpos_ok={np.all(np.isfinite(data.qpos))}")
    return 0


def run_headless(args: argparse.Namespace) -> int:
    tracker = HandTracker(TrackerConfig(mode="simulated" if args.mode == "auto" else args.mode,
                                        fps=args.fps))
    tracker.start()
    ret = HandRetargeter(args.model, HandRetargetConfig(smoothing=args.smoothing))
    seen = 0
    t_end = time.perf_counter() + max(args.duration, 0.2)
    last: dict[str, Any] = {}
    while time.perf_counter() < t_end:
        payload, _ = tracker.latest()
        if payload and payload.get("world_landmarks"):
            last = ret.update(payload.get("landmarks"), payload["world_landmarks"])
            seen += 1
        time.sleep(1.0 / max(args.fps, 1.0))
    tracker.stop()
    finite = all(np.isfinite(list(last.values()))) if last else False
    print(f"[headless] frames={seen} joints={len(last)} finite={finite} model={args.model}")
    print(f"[headless] sample={ {k: round(v, 3) for k, v in list(last.items())[:6]} }")
    return 0 if seen and finite else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MediaPipe 手部追踪 -> MuJoCo 灵巧手实时映射演示")
    parser.add_argument("--model", default="robotera_xhand_right",
                        help=f"灵巧手模型 ID，支持 {', '.join(SUPPORTED_HANDS[:3])}")
    parser.add_argument("--mode", default="auto", choices=("auto", "camera", "simulated"),
                        help="auto=有摄像头就用，否则自动模拟；camera=强制摄像头（失败自动降级）；simulated=模拟手势")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--smoothing", type=float, default=0.45, help="指数平滑 alpha（0.05~1.0）")
    parser.add_argument("--offscreen", action="store_true", help="无头离屏渲染（不弹 3D 窗口）")
    parser.add_argument("--headless", action="store_true", help="只跑重定向并打印关节状态")
    parser.add_argument("--duration", type=float, default=6.0, help="离屏/无头模式运行秒数")
    parser.add_argument("--save-video", default="", help="离屏模式输出 mp4 路径")
    parser.add_argument("--save-png", default="", help="离屏模式保存首帧 png")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--probe-camera", action="store_true", help="只探测摄像头设备并退出")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.probe_camera:
        results = pick_camera()
        idx, probes = results
        for p in probes:
            print(f"device {p.index}: opened={p.opened} frame_ok={p.frame_ok} "
                  f"luma={p.mean_luma:.1f} {p.reason}")
        print(f"选用设备: {idx}")
        return 0 if idx is not None else 3
    if args.headless:
        return run_headless(args)
    if args.offscreen:
        return run_offscreen(args)
    _reexec_under_mjpython(argv)
    return run_native(args)


if __name__ == "__main__":
    raise SystemExit(main())
