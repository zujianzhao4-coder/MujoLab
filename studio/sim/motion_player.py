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
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from studio.core.config import ROOT_DIR, VENV_MJPYTHON, clamp
from .motion_library import load_metadata, load_trajectory

REPLAY_MODES = ("kinematic", "pd_control")


@dataclass
class ReplayConfig:
    mode: str = "kinematic"
    speed: float = 1.0
    loop: bool = False
    use_qvel: bool = False
    kp_scale: float = 1.0
    kd_scale: float = 1.0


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
        self.qvel = (
            np.asarray(self.data_npz["qvel"], dtype=float)
            if "qvel" in self.data_npz
            else None
        )
        self.ctrl = np.asarray(self.data_npz["ctrl"], dtype=float) if "ctrl" in self.data_npz else np.zeros((len(self.qpos), self.model.nu))
        self.timestamps = np.asarray(self.data_npz["timestamps"], dtype=float)
        self.fps = float(self.data_npz.get("fps", 30.0))
        if self.qpos.shape[1] != self.model.nq:
            raise ValueError(f"轨迹 nq={self.qpos.shape[1]} 与模型 nq={self.model.nq} 不一致")
        self.trunk_id = self._trunk_body()
        self.names = [n for n in self.data_npz.get("joint_names", [])]
        self._joint_qpos_indices = self._discover_joint_qpos_indices()
        self._actuators = self._discover_actuators()

    def _discover_joint_qpos_indices(self) -> np.ndarray:
        """Indices of hinge/slide joints only (excludes freejoint xyz+quat and ball quats)."""
        import mujoco

        idxs: list[int] = []
        for j in range(self.model.njnt):
            jt = int(self.model.jnt_type[j])
            if jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                idxs.append(int(self.model.jnt_qposadr[j]))
        return np.array(idxs, dtype=np.int64)

    def _discover_actuators(self) -> list[dict[str, Any]]:
        """Classify each actuator as ``position`` (<position>) vs ``torque`` (<motor>)."""
        import mujoco

        m = self.model
        acts: list[dict[str, Any]] = []
        for a in range(m.nu):
            is_joint = int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)
            jid = int(m.actuator_trnid[a, 0]) if is_joint else -1
            gain_fixed = int(m.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
            bias_affine = int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            is_position = bool(gain_fixed and bias_affine and float(m.actuator_biasprm[a, 1]) < 0.0)
            limited = bool(m.actuator_ctrllimited[a])
            lo = float(m.actuator_ctrlrange[a, 0]) if limited else -np.inf
            hi = float(m.actuator_ctrlrange[a, 1]) if limited else np.inf
            qadr = int(m.jnt_qposadr[jid]) if 0 <= jid < m.njnt else -1
            dadr = int(m.jnt_dofadr[jid]) if 0 <= jid < m.njnt else -1
            jname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or "").lower() if 0 <= jid < m.njnt else ""
            if any(k in jname for k in ("hip", "knee", "ankle")):
                kp, kd = 240.0, 16.0
            elif "waist" in jname or "torso" in jname:
                kp, kd = 180.0, 12.0
            elif "shoulder" in jname or "elbow" in jname or "arm" in jname:
                kp, kd = 70.0, 5.0
            else:
                kp, kd = 40.0, 3.5
            acts.append(
                {
                    "index": a,
                    "jid": jid,
                    "qadr": qadr,
                    "dadr": dadr,
                    "mode": "position" if is_position else "torque",
                    "limited": limited,
                    "lo": lo,
                    "hi": hi,
                    "kp": kp,
                    "kd": kd,
                }
            )
        return acts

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
    def _clamp_frame(self, frame: int) -> int:
        n = int(self.qpos.shape[0])
        if n <= 0:
            return 0
        return int(np.clip(int(frame), 0, n - 1))

    def apply_kinematic(self, frame: int) -> None:
        import mujoco

        idx = self._clamp_frame(frame)
        self.data.qpos[:] = self.qpos[idx]
        mujoco.mj_forward(self.model, self.data)

    # -- pd tracking -------------------------------------------------------
    def init_pd(self, frame: int = 0) -> None:
        import mujoco

        idx = self._clamp_frame(frame)
        self.data.qpos[:] = self.qpos[idx]
        if self.model.nkey > 0:
            pass  # keyframes are skipped: the trajectory start wins
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def step_pd(self, frame: int) -> float:
        """Advance one physics step using proper torque PD + ``qfrc_bias`` vs position servo."""
        import mujoco

        frame = self._clamp_frame(frame)
        if self.model.nu:
            mujoco.mj_forward(self.model, self.data)
            raw_kp_scale = float(getattr(self.config, "kp_scale", 1.0))
            raw_kd_scale = float(getattr(self.config, "kd_scale", 1.0))
            kp_scale = clamp(raw_kp_scale, 0.0, 5.0) if math.isfinite(raw_kp_scale) else 1.0
            kd_scale = clamp(raw_kd_scale, 0.0, 5.0) if math.isfinite(raw_kd_scale) else 1.0
            use_qd_ref = bool(
                self.config.use_qvel
                and self.qvel is not None
                and self.qvel.ndim == 2
                and self.qvel.shape[1] == self.model.nv
                and frame < self.qvel.shape[0]
            )
            q_ref_row = self.qpos[frame]
            for info in self._actuators:
                a = info["index"]
                qadr = info["qadr"]
                dadr = info["dadr"]
                if info["mode"] == "position":
                    cmd = float(q_ref_row[qadr]) if qadr >= 0 else float(self.ctrl[frame, a])
                elif qadr >= 0 and dadr >= 0:
                    q_ref = float(q_ref_row[qadr])
                    qd_ref = float(self.qvel[frame, dadr]) if use_qd_ref else 0.0
                    q_cur = float(self.data.qpos[qadr])
                    qd_cur = float(self.data.qvel[dadr])
                    ff = float(self.data.qfrc_bias[dadr])
                    kp = info["kp"] * kp_scale
                    kd = info["kd"] * kd_scale
                    cmd = ff + kp * (q_ref - q_cur) + kd * (qd_ref - qd_cur)
                else:
                    cmd = float(self.ctrl[frame, a])
                if info["limited"]:
                    cmd = float(np.clip(cmd, info["lo"], info["hi"]))
                self.data.ctrl[a] = cmd
        mujoco.mj_step(self.model, self.data)
        if self._joint_qpos_indices.size > 0:
            return float(
                np.max(
                    np.abs(
                        self.data.qpos[self._joint_qpos_indices]
                        - self.qpos[frame, self._joint_qpos_indices]
                    )
                )
            )
        return 0.0

    # -- frame selection ---------------------------------------------------
    def frame_at_time(self, t: float) -> int:
        try:
            tv = float(t)
        except (TypeError, ValueError):
            return 0
        if math.isnan(tv) or tv <= 0:
            return 0
        if math.isinf(tv):
            return max(0, self.qpos.shape[0] - 1)
        idx = int(np.searchsorted(self.timestamps, tv, side="right") - 1)
        return int(np.clip(idx, 0, max(0, self.qpos.shape[0] - 1)))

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
        min_z = stats.initial_trunk_z
        for i in range(n):
            k = rp.step_pd(i)
            stats.steps += 1
            stats.max_abs_error = max(stats.max_abs_error, k)
            cur_z = float(rp.data.xpos[rp.trunk_id, 2])
            if cur_z < min_z:
                min_z = cur_z
            if frame_cb and render_every and i % render_every == 0:
                frame_cb(i, rp.data.qpos.copy())
        stats.min_trunk_z = min_z
        stats.fell = bool(min_z < 0.55 * max(stats.initial_trunk_z, 1e-6))
    else:
        for i in range(n):
            rp.apply_kinematic(i)
            stats.frames += 1
            if frame_cb and render_every and i % render_every == 0:
                frame_cb(i, rp.data.qpos.copy())
        stats.min_trunk_z = (
            float(np.min([_trunk_z(rp, i) for i in range(0, n, max(1, n // 20))])) if n else 0.0
        )
    stats.sim_time = float(rp.data.time)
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


def _auto_front_azimuth(model: Any, offset_deg: float = -22.0) -> float:
    """Compute a front-3/4 MuJoCo free-camera azimuth facing the robot's front."""
    import math

    try:
        from studio.retarget.ik_solver import DifferentialIKSolver, IKConfig
        from studio.retarget.smplx_importer import _robot_heading_matrix

        solver = DifferentialIKSolver(model, IKConfig(backend="dls_ik", max_iters=1, ground_align=False))
        R_head, _ = _robot_heading_matrix(model, solver)
        fwd = R_head[:, 0]
        # MuJoCo azimuth is the camera look direction; facing robot front looks along -fwd
        front_az = math.degrees(math.atan2(-float(fwd[1]), -float(fwd[0])))
        return float((front_az + offset_deg) % 360.0)
    except Exception:
        return 155.0


def render_preview_frames(motion_dir: Path | str, count: int = 6, height: int = 360, width: int = 480,
                          azimuth: float | None = None, elevation: float = -10.0,
                          distance_scale: float = 2.55) -> list[np.ndarray]:
    """Render ``count`` evenly spaced frames of the motion (offscreen) from a front-3/4 view."""
    from studio.core.render import OffscreenRenderer

    rp = MotionReplayer(motion_dir, ReplayConfig(mode="kinematic"))
    az = float(azimuth) if azimuth is not None else _auto_front_azimuth(rp.model)
    renderer = OffscreenRenderer(rp.model, height=height, width=width)
    n = rp.qpos.shape[0]
    idx = np.linspace(0, n - 1, max(1, count)).round().astype(int).tolist()
    frames = []
    try:
        for i in idx:
            rp.apply_kinematic(i)
            frames.append(
                renderer.render(rp.data, azimuth=az, elevation=elevation, distance_scale=distance_scale)
            )
    finally:
        renderer.close()
    return frames


# --------------------------------------------------------------------------
# interactive viewer
# --------------------------------------------------------------------------
def _reexec_under_mjpython(argv: list[str]) -> None:
    import os
    import platform

    if (
        platform.system() != "Darwin"
        or os.environ.get("MJPYTHON_BIN")
        or os.environ.get("MUJOLAB_MJPYTHON")
        or os.environ.get("ROBOTERA_MJPYTHON")
    ):
        return
    mjpython = Path(VENV_MJPYTHON)
    if not mjpython.exists():
        raise SystemExit(f"未找到 mjpython: {mjpython}")
    os.environ["MUJOLAB_MJPYTHON"] = "1"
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
