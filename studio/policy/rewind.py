"""Time-travel MuJoCo 4.x state ring-buffer & per-channel anomaly debugger for Sim2Sim."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RewindSnapshot:
    step_index: int
    sim_time: float
    mj_state: np.ndarray
    substep_count: int
    obs: np.ndarray
    obs_labels: list[str]
    action: np.ndarray
    target_q: np.ndarray
    torques: np.ndarray
    hist_obs: list[np.ndarray]
    lstm_h: np.ndarray | None
    lstm_c: np.ndarray | None
    base_z: float
    tilt_deg: float
    torque_sat_pct: float
    fell: bool
    anomalies: list[dict[str, Any]] = field(default_factory=list)


class PolicyRewindBuffer:
    """Fixed-capacity ring buffer capturing bit-exact MuJoCo physics states for rewind & inspection."""

    def __init__(self, max_steps: int = 600) -> None:
        self.max_steps = max(20, int(max_steps))
        self._buf: deque[RewindSnapshot] = deque(maxlen=self.max_steps)
        self.cursor: int = -1
        self.breakpoints: dict[str, bool] = {
            "on_fall": True,
            "on_nan": True,
            "on_torque_sat": False,
            "on_obs_clip": False,
        }
        self.last_hit: dict[str, Any] | None = None

    def clear(self) -> None:
        self._buf.clear()
        self.cursor = -1
        self.last_hit = None

    @staticmethod
    def _state_spec() -> int:
        import mujoco

        return int(
            mujoco.mjtState.mjSTATE_FULLPHYSICS
            | mujoco.mjtState.mjSTATE_CTRL
            | mujoco.mjtState.mjSTATE_HISTORY
        )

    def record(
        self,
        model: Any,
        data: Any,
        *,
        step_index: int,
        sim_time: float,
        substep_count: int,
        obs: np.ndarray,
        obs_labels: list[str],
        action: np.ndarray,
        target_q: np.ndarray,
        torques: np.ndarray,
        hist_obs: list[np.ndarray],
        lstm_h: np.ndarray | None,
        lstm_c: np.ndarray | None,
        base_z: float,
        tilt_deg: float,
        torque_sat_pct: float,
        fell: bool,
        clip_obs: float = 18.0,
        clip_act: float = 10.0,
    ) -> tuple[RewindSnapshot, dict[str, Any] | None]:
        import mujoco

        spec = self._state_spec()
        nstate = int(mujoco.mj_stateSize(model, spec))
        mj_state = np.empty(nstate, dtype=np.float64)
        mujoco.mj_getState(model, data, mj_state, spec)

        # If user scrubbed back and then steps forward, truncate future branch
        if 0 <= self.cursor < len(self._buf) - 1:
            kept = list(self._buf)[: self.cursor + 1]
            self._buf = deque(kept, maxlen=self.max_steps)

        anomalies: list[dict[str, Any]] = []
        obs_arr = np.asarray(obs, dtype=np.float32).copy()
        act_arr = np.asarray(action, dtype=np.float32).copy()
        tau_arr = np.asarray(torques, dtype=np.float32).copy()

        has_nan = (
            not bool(np.all(np.isfinite(obs_arr)))
            or not bool(np.all(np.isfinite(act_arr)))
            or not bool(np.all(np.isfinite(data.qpos)))
            or not bool(np.all(np.isfinite(data.qvel)))
        )
        if has_nan:
            anomalies.append({"kind": "nan", "severity": "error", "detail": "检测到 NaN/Inf 数值发散"})

        if fell:
            anomalies.append({"kind": "fall", "severity": "error", "detail": f"机器人失衡倒地 (z={base_z:.3f}m, tilt={tilt_deg:.1f}°)"})

        if torque_sat_pct >= 95.0:
            anomalies.append({"kind": "torque_sat", "severity": "warn", "detail": f"关节力矩饱和 ({torque_sat_pct:.1f}%)"})

        obs_clip_thresh = max(1.0, float(clip_obs) * 0.96)
        clipped_idx = np.where(np.abs(obs_arr) >= obs_clip_thresh)[0]
        if clipped_idx.size > 0:
            top_names = [
                obs_labels[int(i)] if int(i) < len(obs_labels) else f"obs[{int(i)}]"
                for i in clipped_idx[:4]
            ]
            anomalies.append(
                {
                    "kind": "obs_clip",
                    "severity": "warn",
                    "detail": f"{int(clipped_idx.size)} 维观测触及限幅: {', '.join(top_names)}",
                    "indices": [int(i) for i in clipped_idx[:8]],
                }
            )

        snap = RewindSnapshot(
            step_index=int(step_index),
            sim_time=float(sim_time),
            mj_state=mj_state,
            substep_count=int(substep_count),
            obs=obs_arr,
            obs_labels=list(obs_labels),
            action=act_arr,
            target_q=np.asarray(target_q, dtype=np.float64).copy(),
            torques=tau_arr,
            hist_obs=[np.asarray(h, dtype=np.float32).copy() for h in hist_obs],
            lstm_h=lstm_h.copy() if lstm_h is not None else None,
            lstm_c=lstm_c.copy() if lstm_c is not None else None,
            base_z=float(base_z),
            tilt_deg=float(tilt_deg),
            torque_sat_pct=float(torque_sat_pct),
            fell=bool(fell),
            anomalies=anomalies,
        )
        self._buf.append(snap)
        self.cursor = len(self._buf) - 1

        hit: dict[str, Any] | None = None
        if self.breakpoints.get("on_nan") and has_nan:
            hit = {"reason": "on_nan", "buffer_index": self.cursor, "step_index": snap.step_index, "sim_time": snap.sim_time}
        elif self.breakpoints.get("on_fall") and fell:
            hit = {"reason": "on_fall", "buffer_index": self.cursor, "step_index": snap.step_index, "sim_time": snap.sim_time}
        elif self.breakpoints.get("on_torque_sat") and torque_sat_pct >= 95.0:
            hit = {"reason": "on_torque_sat", "buffer_index": self.cursor, "step_index": snap.step_index, "sim_time": snap.sim_time}
        elif self.breakpoints.get("on_obs_clip") and clipped_idx.size > 0:
            hit = {"reason": "on_obs_clip", "buffer_index": self.cursor, "step_index": snap.step_index, "sim_time": snap.sim_time}

        if hit is not None:
            self.last_hit = hit
        return snap, hit

    def restore(self, model: Any, data: Any, buffer_index: int) -> RewindSnapshot:
        import mujoco

        if not self._buf:
            raise ValueError("回放缓冲区为空，请先运行至少 1 步策略")
        idx = max(0, min(int(buffer_index), len(self._buf) - 1))
        snap = self._buf[idx]
        spec = self._state_spec()
        mujoco.mj_setState(model, data, snap.mj_state, spec)
        mujoco.mj_forward(model, data)
        self.cursor = idx
        return snap

    def current(self) -> RewindSnapshot | None:
        if 0 <= self.cursor < len(self._buf):
            return self._buf[self.cursor]
        return self._buf[-1] if self._buf else None

    def status(self) -> dict[str, Any]:
        anomaly_indices = [
            {
                "buffer_index": i,
                "step_index": s.step_index,
                "sim_time": round(s.sim_time, 3),
                "kinds": [a["kind"] for a in s.anomalies],
            }
            for i, s in enumerate(self._buf)
            if s.anomalies
        ]
        cur = self.current()
        return {
            "count": len(self._buf),
            "max_steps": self.max_steps,
            "cursor": self.cursor,
            "current_step": cur.step_index if cur else 0,
            "current_time": round(cur.sim_time, 3) if cur else 0.0,
            "start_time": round(self._buf[0].sim_time, 3) if self._buf else 0.0,
            "end_time": round(self._buf[-1].sim_time, 3) if self._buf else 0.0,
            "breakpoints": dict(self.breakpoints),
            "last_hit": self.last_hit,
            "anomaly_frames": anomaly_indices[-60:],
        }

    def channel_debug(self, buffer_index: int | None = None, window: int = 40) -> dict[str, Any]:
        """Inspect per-channel obs / action / torque values + mini sparkline series around ``buffer_index``."""
        if not self._buf:
            return {"ok": True, "empty": True, "obs_channels": [], "action_channels": [], "anomalies": []}
        idx = self.cursor if buffer_index is None else max(0, min(int(buffer_index), len(self._buf) - 1))
        snap = self._buf[idx]
        lo = max(0, idx - max(5, int(window)) + 1)
        win_snaps = list(self._buf)[lo : idx + 1]

        obs_mat = np.stack([s.obs for s in win_snaps], axis=0)  # (W, D_obs)
        act_mat = np.stack([s.action for s in win_snaps], axis=0)  # (W, D_act)
        tau_mat = np.stack([s.torques for s in win_snaps], axis=0) if snap.torques.size else np.zeros((len(win_snaps), 0))

        obs_channels: list[dict[str, Any]] = []
        for i in range(int(snap.obs.size)):
            lbl = snap.obs_labels[i] if i < len(snap.obs_labels) else f"obs[{i}]"
            val = float(snap.obs[i])
            col = obs_mat[:, i]
            finite = bool(np.all(np.isfinite(col)))
            obs_channels.append(
                {
                    "index": i,
                    "label": lbl,
                    "value": round(val, 4) if np.isfinite(val) else None,
                    "min": round(float(np.nanmin(col)), 4) if finite else None,
                    "max": round(float(np.nanmax(col)), 4) if finite else None,
                    "flag": "nan" if not np.isfinite(val) else ("clip" if abs(val) >= 15.0 else "ok"),
                    "series": [round(float(x), 3) if np.isfinite(x) else 0.0 for x in col[-24:]],
                }
            )

        action_channels: list[dict[str, Any]] = []
        for i in range(int(snap.action.size)):
            val = float(snap.action[i])
            tau = float(snap.torques[i]) if i < snap.torques.size else 0.0
            tq = float(snap.target_q[i]) if i < snap.target_q.size else 0.0
            action_channels.append(
                {
                    "index": i,
                    "action": round(val, 4) if np.isfinite(val) else None,
                    "target_q": round(tq, 4) if np.isfinite(tq) else None,
                    "torque_nm": round(tau, 2) if np.isfinite(tau) else None,
                    "series": [round(float(x), 3) if np.isfinite(x) else 0.0 for x in act_mat[-24:, i]],
                }
            )

        return {
            "ok": True,
            "empty": False,
            "buffer_index": idx,
            "step_index": snap.step_index,
            "sim_time": round(snap.sim_time, 4),
            "base_z": round(snap.base_z, 4),
            "tilt_deg": round(snap.tilt_deg, 2),
            "torque_sat_pct": round(snap.torque_sat_pct, 1),
            "fell": snap.fell,
            "anomalies": snap.anomalies,
            "obs_channels": obs_channels,
            "action_channels": action_channels,
        }
