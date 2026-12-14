"""Process-wide singleton state and single-thread MuJoCo GL coordinator."""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import (
    EXPORTS_DIR,
    LOG,
    MOTIONS_DIR,
    POLICIES_DIR,
    ROOT_DIR,
    VENV_MJPYTHON,
    VENV_PYTHON,
    HandRetargetConfig,
    ensure_dir,
    mjpython_env,
)
from studio.core.registry import CATEGORY_LABELS
from studio.core.studio_look import StudioLookConfig

CATEGORY_TITLES = {
    "robotera": "星动纪元",
    "humanoid": "人形双足",
    "hand_arm": "灵巧手与机械臂",
    "quadruped_fun": "四足与飞行器",
}
HAND_MODELS = ("robotera_xhand_right", "robotera_xhand_left", "shadow_hand")
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi"}


def short_category(cat: str) -> str:
    return CATEGORY_TITLES.get(cat, CATEGORY_LABELS.get(cat, cat))


def describe_model(spec: Any) -> dict[str, Any]:
    entry = {
        "id": spec.model_id,
        "name": spec.name,
        "category": spec.category,
        "category_title": short_category(spec.category),
        "vendor": spec.vendor,
        "dof": None,
        "nq": None,
        "nu": None,
        "description": spec.notes or f"{spec.vendor} · {spec.license_name}",
        "model_path": spec.rel_path,
        "source_url": spec.source_url,
        "license": spec.license_name,
        "exists": spec.path.exists(),
    }
    if spec.path.exists():
        try:
            import mujoco

            model = mujoco.MjModel.from_xml_path(str(spec.path))
            entry["nq"] = int(model.nq)
            entry["nu"] = int(model.nu)
            entry["dof"] = int(model.nv)
            entry["nbody"] = int(model.nbody)
        except Exception as exc:  # pragma: no cover - broken asset
            entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


@dataclass
class MotionJob:
    job_id: str
    status: str = "queued"
    progress: float = 0.0
    stage: str = "排队中"
    model_id: str = "robotera_l7"
    motion_name: str = ""
    motion_id: str = ""
    example_name: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress": round(self.progress, 4),
            "stage": self.stage,
            "model_id": self.model_id,
            "motion_name": self.motion_name,
            "motion_id": self.motion_id,
            "example_name": self.example_name,
            "error": self.error,
            "stats": self.stats,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class AppState:
    """Process-wide singletons: tracker, retargeter, studio, arena, policy, jobs, children."""

    def __init__(
        self,
        motions_dir: Path | None = None,
        exports_dir: Path | None = None,
        policies_dir: Path | None = None,
    ) -> None:
        self.hand_lock = threading.RLock()
        self._init_lock = threading.RLock()
        self.tracker: Any = None
        self.retargeter: Any = None
        self.hand_config = HandRetargetConfig()
        self.hand_model_id = "robotera_xhand_right"
        self.calib_buffer: list[np.ndarray] = []
        self.calib_target = 24
        self.motions_dir = Path(motions_dir) if motions_dir else MOTIONS_DIR
        self.exports_dir = Path(exports_dir) if exports_dir else EXPORTS_DIR
        self.policies_dir = Path(policies_dir) if policies_dir else POLICIES_DIR
        self.studio: Any = None
        self.nl: Any = None
        self.arena: Any = None
        self.policy: Any = None
        self.grasp: Any = None
        self.look = StudioLookConfig()
        self.render_lock = threading.Lock()
        self._gl_q: queue.Queue = queue.Queue(maxsize=8)
        self._gl_thread: threading.Thread | None = None
        self._hand_jpeg: str = ""
        self._sim_jpeg: str = ""
        self._hand_seq: int = 0
        self._sim_seq: int = 0
        self._last_sim_t: float = 0.0
        self.gl_error: str = ""
        self.jobs: dict[str, MotionJob] = {}
        self.jobs_lock = threading.Lock()
        self.children: list[subprocess.Popen] = []
        self.last_hand_state: dict[str, Any] = {}

    def launch_child(
        self,
        argv: list[str],
        cwd: Path | None = None,
        log_name: str = "viewer",
    ) -> dict[str, Any]:
        """Spawn a 3D viewer in its own session, detached from the event loop."""
        exe = VENV_MJPYTHON if VENV_MJPYTHON.exists() else VENV_PYTHON
        if not exe.exists():
            raise FileNotFoundError(f"未找到虚拟环境解释器: {exe}")
        log_dir = ensure_dir(ROOT_DIR / "logs")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        log_path = log_dir / f"{log_name}-{stamp}-{os.getpid()}.log"
        self.children = [p for p in self.children if p.poll() is None]
        with open(log_path, "ab", buffering=0) as log_file:
            proc = subprocess.Popen(
                [str(exe), *argv],
                cwd=str(cwd or ROOT_DIR),
                env=mjpython_env(),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        self.children.append(proc)
        return {
            "pid": proc.pid,
            "argv": [str(exe), *argv],
            "running": True,
            "log": str(log_path),
        }

    def stop_children(self, join_timeout: float = 3.0) -> None:
        procs, self.children = self.children, []
        for proc in procs:
            if proc.poll() is not None:
                continue
            try:
                proc.terminate()
            except OSError:  # pragma: no cover
                continue
        deadline = time.perf_counter() + join_timeout
        for proc in procs:
            if proc.poll() is not None:
                continue
            try:
                proc.wait(timeout=max(0.1, deadline - time.perf_counter()))
            except subprocess.TimeoutExpired:  # pragma: no cover
                try:
                    proc.kill()
                except OSError:
                    pass

    def running_children(self) -> list[dict[str, Any]]:
        self.children = [p for p in self.children if p.poll() is None]
        return [{"pid": p.pid, "alive": p.poll() is None} for p in self.children]

    def ensure_studio(self) -> Any:
        from studio.sim.engine import SimStudio

        with self._init_lock:
            if self.studio is None:
                self.studio = SimStudio(motions_dir=self.motions_dir, look=self.look)
            return self.studio

    def ensure_nl(self) -> Any:
        from studio.nl.controller import NLController

        with self._init_lock:
            if self.nl is None:
                self.nl = NLController(
                    None,
                    motions_dir=self.motions_dir,
                    studio_getter=self.ensure_studio,
                )
            return self.nl

    def ensure_arena(self) -> Any:
        from studio.sim.arena import MultiRobotArena

        with self._init_lock:
            if self.arena is None:
                self.arena = MultiRobotArena(motions_dir=self.motions_dir, look=self.look)
            return self.arena

    def ensure_policy(self) -> Any:
        from studio.policy.runner import PolicyRunner

        with self._init_lock:
            if self.policy is None:
                self.policy = PolicyRunner(policies_dir=self.policies_dir, look=self.look)
            return self.policy

    def ensure_grasp(self) -> Any:
        from studio.teleop.grasp_scene import GraspSceneManager

        with self._init_lock:
            if self.grasp is None:
                self.grasp = GraspSceneManager(look=self.look)
            return self.grasp

    def ensure_retargeter(self, model_id: str | None = None) -> Any:
        from studio.retarget.hand_retarget import HandRetargeter

        with self._init_lock:
            mid = model_id or self.hand_model_id
            if self.retargeter is None or self.retargeter.model_id != mid:
                self.retargeter = HandRetargeter(mid, self.hand_config)
                self.hand_model_id = mid
            else:
                self.retargeter.config = self.hand_config
            return self.retargeter

    def ensure_tracker(self, mode: str = "auto") -> Any:
        from studio.teleop.hand_tracker import HandTracker, TrackerConfig

        with self._init_lock:
            if self.tracker is None:
                self.tracker = HandTracker(
                    TrackerConfig(
                        mode=mode,
                        fps=30.0,
                        simulated_side=self._side(),
                        mirror=self.hand_config.mirror,
                    )
                )
            else:
                self.tracker.config.mirror = bool(self.hand_config.mirror)
            return self.tracker

    def _side(self) -> str:
        try:
            from studio.retarget.hand_model import load_hand_layout

            return load_hand_layout(self.hand_model_id).side
        except Exception:  # pragma: no cover
            return "right"

    def _ensure_gl_thread(self) -> None:
        if self._gl_thread is not None and self._gl_thread.is_alive():
            return
        self._gl_q = queue.Queue(maxsize=8)
        self._gl_thread = threading.Thread(target=self._gl_loop, name="mujoco-gl", daemon=True)
        self._gl_thread.start()

    def _gl_loop(self) -> None:
        """Own every OffscreenRenderer for the whole process."""
        from studio.core.render import OffscreenRenderer, encode_jpeg_b64, scene_bounds

        hand_renderer: Any = None
        hand_model_key: int | None = None
        sim_renderer: Any = None
        sim_model_key: int | None = None
        sim_look_epoch: int | None = None
        try:
            while True:
                try:
                    item = self._gl_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    return
                kind, payload = item
                try:
                    if kind == "hand":
                        ret = payload
                        if ret is None:
                            continue
                        hand_key = id(ret.layout.model)
                        if hand_renderer is None or hand_model_key != hand_key:
                            if hand_renderer is not None:
                                hand_renderer.close()
                            hand_renderer = OffscreenRenderer(
                                ret.layout.model, height=360, width=480, look=self.look
                            )
                            hand_model_key = hand_key
                        import mujoco

                        data = mujoco.MjData(ret.layout.model)
                        data.qpos[:] = ret.qpos_from_norm()
                        mujoco.mj_forward(ret.layout.model, data)
                        center, radius = scene_bounds(data, ret.layout.model)
                        rgb = hand_renderer.render(
                            data,
                            center=center,
                            radius=radius,
                            azimuth=0.0,
                            elevation=-30.0,
                            distance_scale=2.4,
                            look=self.look,
                        )
                        self._hand_jpeg = encode_jpeg_b64(rgb, quality=72)
                        self._hand_seq += 1
                    elif kind == "sim":
                        studio = payload
                        if studio is None:
                            continue
                        now = time.perf_counter()
                        dt = now - self._last_sim_t if self._last_sim_t else 0.05
                        self._last_sim_t = now
                        with studio.lock:
                            if studio.recording and self._sim_jpeg:
                                self._sim_seq += 1
                                continue
                            sim_key = id(studio.model)
                            if sim_renderer is None or sim_model_key != sim_key:
                                if sim_renderer is not None:
                                    sim_renderer.close()
                                sim_renderer = OffscreenRenderer(
                                    studio.model,
                                    height=studio.height,
                                    width=studio.width,
                                    look=studio.look,
                                )
                                sim_model_key = sim_key
                                sim_look_epoch = getattr(studio, "_look_epoch", 0)
                            cur_epoch = getattr(studio, "_look_epoch", 0)
                            if sim_look_epoch != cur_epoch:
                                sim_renderer._applied_look_key = None
                                sim_look_epoch = cur_epoch
                            studio.advance(min(max(dt, 1.0 / 60.0), 0.25))
                            rgb = studio.render_rgb(sim_renderer)
                        self._sim_jpeg = encode_jpeg_b64(rgb, quality=78)
                        self._sim_seq += 1
                except Exception as exc:  # pragma: no cover - GL hiccup
                    self.gl_error = f"{type(exc).__name__}: {exc}"
                    LOG.warning("GL 渲染失败：%s", self.gl_error)
                    if kind == "hand":
                        self._hand_jpeg = ""
                    else:
                        self._sim_jpeg = ""
        finally:
            for renderer in (hand_renderer, sim_renderer):
                if renderer is not None:
                    try:
                        renderer.close()
                    except Exception:  # pragma: no cover
                        pass

    def _gl_request(self, kind: str, payload: Any) -> None:
        self._ensure_gl_thread()
        try:
            self._gl_q.put_nowait((kind, payload))
        except queue.Full:
            pass

    def render_hand_jpeg(self, timeout: float = 1.5) -> str:
        self._ensure_gl_thread()
        seq = self._hand_seq
        self._gl_request("hand", self.retargeter)
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline and self._hand_seq == seq:
            time.sleep(0.01)
        return self._hand_jpeg

    def render_sim_jpeg(self, timeout: float = 2.0) -> str:
        studio = self.ensure_studio()
        self._ensure_gl_thread()
        seq = self._sim_seq
        self._gl_request("sim", studio)
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline and self._sim_seq == seq:
            time.sleep(0.01)
        return self._sim_jpeg

    def close(self) -> None:
        if self.tracker is not None:
            self.tracker.stop()
            self.tracker = None
        if self._gl_thread is not None:
            try:
                self._gl_q.put_nowait(None)
            except Exception:  # pragma: no cover
                pass
            self._gl_thread.join(timeout=3.0)
            self._gl_thread = None
        if self.studio is not None:
            try:
                self.studio.close()
            except Exception:  # pragma: no cover
                pass
        if self.arena is not None:
            try:
                self.arena.close()
            except Exception:  # pragma: no cover
                pass
        if self.policy is not None:
            try:
                self.policy.close()
            except Exception:  # pragma: no cover
                pass
        if self.grasp is not None:
            try:
                self.grasp.close()
            except Exception:  # pragma: no cover
                pass
        for proc in self.children:
            if proc.poll() is None:
                proc.terminate()


STATE = AppState()
