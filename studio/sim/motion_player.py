"""Motion replay: kinematic (default, never falls) or PD tracking.

CLI::

    mjpython -m studio.sim.motion_player --motion motions/<id> --mode kinematic|pd_control --speed 1.0 --loop

* **kinematic** - write every frame straight into ``data.qpos`` (root pose
  included, already ground-aligned) and call ``mujoco.mj_forward``. The sim is
  frozen so a hand-authored sidestep cannot topple, which is what makes a
  reproduced "闪身步" come back exactly as recorded.
* **pd_control** - initialise from the first frame and then run
  ``mj_step`` with ``data.ctrl = qpos_target`` clipped to ``ctrlrange`` (a PD
  position-tracking attempt; a free-floating robot may fall, which is expected).

Both modes are available head-less (``--offscreen``) so tests and the API can
replay without a window.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from studio.core.config import ROOT_DIR, VENV_MJPYTHON
from .motion_library import load_metadata, load_trajectory

REPLAY_MODES = ("kinematic", "pd_control")


@dataclass
class ReplayConfig:
    mode: str = "kinematic"
    speed: float = 1.0
    loop: bool = False
    use_qvel: bool = False


@dataclass
class ReplayStats:
    frames: int = 0
    steps: int = 0
    sim_time: float = 0.0
    max_abs_error: float = 0.0
    ctrl_clipped: int = 0
    fell: bool = False
    min_trunk_z: float = 0.0
    wall_seconds: float = 0.0
    finite: bool = True
    initial_trunk_z: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "steps": self.steps,
            "sim_time": round(self.sim_time, 4),
            "max_abs_error": round(self.max_abs_error, 5),
            "ctrl_clipped": self.ctrl_clipped,
            "fell": self.fell,
            "min_trunk_z": round(self.min_trunk_z, 4),
            "wall_seconds": round(self.wall_seconds, 3),
            "finite": self.finite,
        }


class MotionReplayer:
    def __init__(self, motion_dir: Path | str, config: ReplayConfig | None = None) -> None:
        import mujoco

        self.dir = Path(motion_dir)
        self.config = config or ReplayConfig()
        if self.config.mode not in REPLAY_MODES:
            raise ValueError(f"未知回放模式: {self.config.mode}")
        self.meta = load_metadata(self.dir)
        self.data_npz = load_trajectory(self.dir)
        model_path = Path(self.meta["model_path"])
        if not model_path.is_absolute():
            model_path = ROOT_DIR / model_path
        self.model_path = model_path
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.qpos = np.asarray(self.data_npz["qpos"], dtype=float)
        self.ctrl = np.asarray(self.data_npz["ctrl"], dtype=float) if "ctrl" in self.data_npz else np.zeros((len(self.qpos), self.model.nu))
        self.timestamps = np.asarray(self.data_npz["timestamps"], dtype=float)
        self.fps = float(self.data_npz.get("fps", 30.0))
        if self.qpos.shape[1] != self.model.nq:
            raise ValueError(f"轨迹 nq={self.qpos.shape[1]} 与模型 nq={self.model.nq} 不一致")
        self.trunk_id = self._trunk_body()
        self.names = [n for n in self.data_npz.get("joint_names", [])]

    def _trunk_body(self) -> int:
        """Body whose height tells whether the robot is standing.

        The freejoint's own body is the floating base (pelvis / base_link), which
        is exactly what a fall test wants. Name lookups are only a fallback: the
        same identifier can mean a geom in another model file.
        """
        import mujoco

        for j in range(self.model.njnt):
            if int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return int(self.model.jnt_bodyid[j])
        for cand in ("pelvis", "base_link", "torso_link"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, cand)
            if bid >= 0:
                return bid
        return 1 if self.model.nbody > 1 else 0

    # -- kinematic ---------------------------------------------------------
    def apply_kinematic(self, frame: int) -> None:
        import mujoco

        self.data.qpos[:] = self.qpos[frame]
        mujoco.mj_forward(self.model, self.data)

    # -- pd tracking -------------------------------------------------------
    def init_pd(self, frame: int = 0) -> None:
        import mujoco

        self.data.qpos[:] = self.qpos[frame]
        if self.model.nkey > 0:
            pass  # keyframes are skipped: the trajectory start wins
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def step_pd(self, frame: int) -> float:
        import mujoco

        target = self.ctrl[frame] if self.model.nu else np.zeros(0)
        if self.model.nu:
            lo = self.model.actuator_ctrlrange[:, 0]
            hi = self.model.actuator_ctrlrange[:, 1]
            limited = self.model.actuator_ctrllimited.astype(bool)
            clipped = np.clip(target, np.where(limited, lo, -np.inf), np.where(limited, hi, np.inf))
            self.data.ctrl[:] = clipped
        mujoco.mj_step(self.model, self.data)
        return float(np.max(np.abs(self.data.qpos - self.qpos[frame]))) if self.model.nq else 0.0

    # -- frame selection ---------------------------------------------------
    def frame_at_time(self, t: float) -> int:
        if t <= 0:
            return 0
        idx = int(np.searchsorted(self.timestamps, t, side="right") - 1)
        return int(np.clip(idx, 0, self.qpos.shape[0] - 1))

    def total_duration(self) -> float:
        return float(self.timestamps[-1] - self.timestamps[0]) if len(self.timestamps) else 0.0


def replay_headless(motion_dir: Path | str, config: ReplayConfig | None = None,
                    render_every: int = 0, frame_cb: Callable[[int, np.ndarray], None] | None = None) -> ReplayStats:
    """Run the whole motion without a window and return verification stats."""
    config = config or ReplayConfig()
    rp = MotionReplayer(motion_dir, config)
    stats = ReplayStats()
    t0 = time.perf_counter()
    n = rp.qpos.shape[0]
    if config.mode == "pd_control":
        rp.init_pd(0)
        stats.initial_trunk_z = float(rp.data.xpos[rp.trunk_id, 2])
        dt = float(rp.model.opt.timestep)
        for i in range(n):
            k = rp.step_pd(i)
            stats.steps += 1
            stats.max_abs_error = max(stats.max_abs_error, k)
            if frame_cb and render_every and i % render_every == 0:
                frame_cb(i, rp.data.qpos.copy())
        stats.fell = bool(rp.data.xpos[rp.trunk_id, 2] < 0.55 * max(stats.initial_trunk_z, 1e-6))
    else:
        for i in range(n):
            rp.apply_kinematic(i)
            stats.frames += 1
            if frame_cb and render_every and i % render_every == 0:
                frame_cb(i, rp.data.qpos.copy())
    stats.sim_time = float(rp.data.time)
    stats.min_trunk_z = float(rp.data.xpos[rp.trunk_id, 2]) if config.mode == "pd_control" else (
        float(np.min([_trunk_z(rp, i) for i in range(0, n, max(1, n // 20))])) if n else 0.0)
    stats.finite = bool(np.all(np.isfinite(rp.data.qpos)) and np.all(np.isfinite(rp.data.qvel)))
    stats.wall_seconds = time.perf_counter() - t0
    return stats


def _nominal_height(rp: MotionReplayer) -> float:
    return float(np.max(rp.data.xpos[: rp.model.nbody, 2])) if rp.model.nbody else 1.0


def _trunk_z(rp: MotionReplayer, frame: int) -> float:
    import mujoco

    rp.data.qpos[:] = rp.qpos[frame]
    mujoco.mj_forward(rp.model, rp.data)
    return float(rp.data.xpos[rp.trunk_id, 2])


def render_preview_frames(motion_dir: Path | str, count: int = 6, height: int = 360, width: int = 480,
                          azimuth: float = 135.0, elevation: float = -12.0) -> list[np.ndarray]:
    """Render ``count`` evenly spaced frames of the motion (offscreen)."""
    from studio.core.render import OffscreenRenderer

    rp = MotionReplayer(motion_dir, ReplayConfig(mode="kinematic"))
    renderer = OffscreenRenderer(rp.model, height=height, width=width)
    n = rp.qpos.shape[0]
    idx = np.linspace(0, n - 1, max(1, count)).round().astype(int).tolist()
    frames = []
    try:
        for i in idx:
            rp.apply_kinematic(i)
            frames.append(renderer.render(rp.data, azimuth=azimuth, elevation=elevation, distance_scale=2.1))
    finally:
        renderer.close()
    return frames


# --------------------------------------------------------------------------
# interactive viewer
# --------------------------------------------------------------------------
def _reexec_under_mjpython(argv: list[str]) -> None:
    import os
    import platform

    if platform.system() != "Darwin" or os.environ.get("MJPYTHON_BIN") or os.environ.get("ROBOTERA_MJPYTHON"):
        return
    mjpython = Path(VENV_MJPYTHON)
    if not mjpython.exists():
        raise SystemExit(f"未找到 mjpython: {mjpython}")
    os.environ["ROBOTERA_MJPYTHON"] = "1"
    os.execv(str(mjpython), [str(mjpython), "-m", "studio.sim.motion_player", *argv])


def run_viewer(motion_dir: Path | str, config: ReplayConfig) -> int:
    import mujoco
    import mujoco.viewer

    from studio.core.render import brighten, scene_bounds, set_freetrack_camera

    rp = MotionReplayer(motion_dir, config)
    brighten(rp.model)
    mode = config.mode
    if mode == "pd_control":
        rp.init_pd(0)
    speed = max(config.speed, 0.05)
    info = {"t": 0.0, "running": True}
    print(f"[motion_player] {rp.meta['name']} @ {rp.meta['model_id']} | mode={mode} speed={speed} loop={config.loop}")
    print(f"[motion_player] frames={rp.qpos.shape[0]} duration={rp.total_duration():.2f}s nq={rp.model.nq} nu={rp.model.nu}")
    print("提示：Space 暂停/继续，Backspace 回到开头，Q 退出。")

    def key_cb(keycode: int) -> None:
        if keycode == 32:
            info["running"] = not info["running"]
        elif keycode == 259:
            info["t"] = 0.0
            if mode == "pd_control":
                rp.init_pd(0)
        elif keycode in (ord("q"), ord("Q"), 27):
            info["t"] = -1.0

    with mujoco.viewer.launch_passive(rp.model, rp.data, key_callback=key_cb) as viewer:
        mujoco.mjv_defaultFreeCamera(rp.model, viewer.cam)
        c, r = scene_bounds(rp.data, rp.model)
        set_freetrack_camera(viewer.cam, c, r, azimuth=135.0, elevation=-10.0, scale=1.2)
        last = time.perf_counter()
        duration = max(rp.total_duration(), 1e-3)
        while viewer.is_running() and info["t"] >= 0:
            now = time.perf_counter()
            dt = now - last
            last = now
            if info["running"]:
                info["t"] += dt * speed
                if info["t"] > duration:
                    if config.loop:
                        info["t"] -= duration
                        if mode == "pd_control":
                            rp.init_pd(0)
                    else:
                        info["t"] = duration
            frame = rp.frame_at_time(max(info["t"], 0.0))
            with viewer.lock():
                if mode == "pd_control":
                    rp.step_pd(frame)
                else:
                    rp.apply_kinematic(frame)
            viewer.sync()
            time.sleep(rp.model.opt.timestep if mode == "pd_control" else 1.0 / 60.0)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="重定向动作回放（运动学精准 / PD 物理跟踪）")
    p.add_argument("--motion", required=False, default="", help="动作目录 motions/<motion_id>")
    p.add_argument("--mode", default="kinematic", choices=REPLAY_MODES)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--offscreen", action="store_true", help="无头回放并打印校验统计")
    p.add_argument("--list", action="store_true", help="列出动作库")
    p.add_argument("--json", action="store_true", help="以 JSON 输出统计")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.list:
        from .motion_library import list_motions

        for meta in list_motions():
            print(f"{meta['motion_id']:<40s} {meta['model_id']:<16s} "
                  f"{meta['frame_count']:5d} frames {meta['duration']:6.2f}s mode={meta['playback_mode']}")
        return 0
    if not args.motion:
        print("请通过 --motion motions/<motion_id> 指定动作目录", file=sys.stderr)
        return 2
    config = ReplayConfig(mode=args.mode, speed=args.speed, loop=args.loop)
    if args.offscreen:
        stats = replay_headless(args.motion, config)
        print(json.dumps(stats.as_dict(), ensure_ascii=False) if args.json else
              f"[headless] mode={config.mode} {stats.as_dict()}")
        return 0 if stats.finite else 1
    _reexec_under_mjpython(argv)
    return run_viewer(args.motion, config)


if __name__ == "__main__":
    raise SystemExit(main())
