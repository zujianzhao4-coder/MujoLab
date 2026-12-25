"""Remote VLA Policy Server client & randomized MuJoCo benchmark sandbox.

Supports three interchangeable serving protocols:
1. ``openpi_ws``: Physical Intelligence OpenPi WebSocket wire protocol
   (``msgpack`` + ``msgpack-numpy`` metadata handshake -> obs dict -> ``{"actions": (H, D)}``).
2. ``lerobot_http``: Standard HTTP JSON POST endpoint (``lerobot-env-server``, SmolVLA, GR00T, custom).
3. ``mock_local_chunk``: Built-in deterministic chunked IK-attractor baseline for instant UI testing,
   action-chunk 3D trajectory visualization, and offline CI validation without external GPUs.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from studio.core.lerobot_v3 import _render_named_camera_rgb
from studio.core.registry import get_model_spec
from studio.scene.composer import ensure_so101_sandbox_model

VALID_VLA_PROTOCOLS = ("openpi_ws", "lerobot_http", "mock_local_chunk")


def _validate_vla_url(url: str, protocol: str) -> str:
    clean = str(url or "").strip()
    if protocol == "mock_local_chunk":
        return clean or "mock://local"
    if not clean:
        raise ValueError("请提供远程 VLA Policy Server 地址（如 ws://127.0.0.1:8000 或 http://127.0.0.1:8000/act）")
    parsed = urllib.parse.urlparse(clean)
    allowed_schemes = ("ws", "wss") if protocol == "openpi_ws" else ("http", "https")
    if parsed.scheme not in allowed_schemes:
        raise ValueError(f"协议 {protocol} 仅支持 {', '.join(allowed_schemes)} URL，收到: {clean!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"非法服务端地址: {clean!r}")
    # Block cloud metadata endpoints (SSRF guard) while allowing localhost / LAN GPU servers
    if host in ("169.254.169.254", "metadata.google.internal"):
        raise ValueError(f"拒绝访问云元数据地址: {host}")
    return clean


def _encode_rgb_jpeg_b64(img: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _query_openpi_ws(endpoint_url: str, obs_payload: dict[str, Any], timeout_s: float = 10.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Query a real OpenPi WebSocket policy server using msgpack + msgpack-numpy."""
    try:
        import msgpack
        import msgpack_numpy
        from websockets.sync.client import connect as ws_connect
    except ImportError as exc:
        raise RuntimeError(
            "连接 OpenPi WebSocket Server 需要安装 msgpack 与 msgpack-numpy（运行 pip install -e '.[vla]'）"
        ) from exc

    packer = msgpack.Packer(default=msgpack_numpy.encode)
    with ws_connect(endpoint_url, open_timeout=timeout_s, close_timeout=2.0, max_size=None) as ws:
        # 1. Server sends initial metadata handshake frame
        meta_raw = ws.recv(timeout=timeout_s)
        server_meta = msgpack.unpackb(meta_raw, object_hook=msgpack_numpy.decode) if isinstance(meta_raw, (bytes, bytearray)) else {}
        # 2. Client sends observation dict
        ws.send(packer.pack(obs_payload))
        # 3. Server responds with action chunk dict
        resp_raw = ws.recv(timeout=timeout_s)
        resp = msgpack.unpackb(resp_raw, object_hook=msgpack_numpy.decode)
        if not isinstance(resp, dict) or "actions" not in resp:
            raise RuntimeError(f"OpenPi 服务端返回格式异常: {type(resp).__name__}")
        return np.asarray(resp["actions"], dtype=np.float32), (server_meta if isinstance(server_meta, dict) else {})


def _query_lerobot_http(endpoint_url: str, obs_payload: dict[str, Any], timeout_s: float = 10.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Query an HTTP JSON VLA policy server (LeRobot / SmolVLA / GR00T / custom)."""
    body = json.dumps(obs_payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint_url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict) or "actions" not in data:
        raise RuntimeError(f"HTTP VLA 服务端响应缺少 actions 字段: {list(data.keys()) if isinstance(data, dict) else type(data)}")
    return np.asarray(data["actions"], dtype=np.float32), {"status": resp.status}


def _mock_local_chunk_policy(
    model: Any,
    data: Any,
    *,
    prompt: str,
    horizon: int = 12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Deterministic local action-chunk generator moving smoothly toward target cube / bin."""
    import mujoco

    nu = int(model.nu)
    cur_ctrl = np.asarray(data.ctrl, dtype=np.float32).copy() if nu > 0 else np.zeros(0, dtype=np.float32)
    if nu == 0:
        return np.zeros((horizon, 0), dtype=np.float32)

    # Compute smooth reaching chunk in actuator space conditioned on prompt color cue
    p_low = str(prompt or "").lower()
    target_dir = 0.28 if ("blue" in p_low or "蓝" in p_low) else (-0.18 if ("red" in p_low or "红" in p_low) else 0.08)
    goal = cur_ctrl.copy()
    if nu >= 4:
        goal[0] = target_dir
        goal[1] = 0.78
        goal[2] = 0.92
        goal[3] = 1.05
    if nu >= 7:
        goal[5] = 0.014
        goal[6] = 0.014

    chunk = np.zeros((horizon, nu), dtype=np.float32)
    for h in range(horizon):
        alpha = float(h + 1) / float(horizon)
        step_u = cur_ctrl + alpha * (goal - cur_ctrl)
        if rng is not None:
            step_u = step_u + rng.normal(0.0, 0.008, size=nu).astype(np.float32)
        for a in range(nu):
            if bool(model.actuator_ctrllimited[a]):
                step_u[a] = float(np.clip(step_u[a], float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1])))
        chunk[h] = step_u
    return chunk


def _project_chunk_ee_path(model: Any, data: Any, action_chunk: np.ndarray) -> list[list[float]]:
    """Forward-kinematics projection of predicted action chunk into 3D world end-effector waypoints."""
    import mujoco

    if action_chunk.size == 0 or int(model.nu) == 0:
        return []
    ee_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site"))
    ee_body = -1
    if ee_site < 0:
        for cand in ("gripper_base", "right_wrist_yaw_link", "right_hand", "ee_link"):
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cand))
            if bid > 0:
                ee_body = bid
                break
        if ee_body < 0:
            ee_body = int(model.nbody) - 1

    d_tmp = mujoco.MjData(model)
    d_tmp.qpos[:] = data.qpos
    d_tmp.qvel[:] = 0.0
    points: list[list[float]] = []

    act_qadr: list[tuple[int, int]] = []
    for a in range(int(model.nu)):
        if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(model.actuator_trnid[a, 0])
            if jid >= 0:
                act_qadr.append((a, int(model.jnt_qposadr[jid])))

    for h in range(min(int(action_chunk.shape[0]), 24)):
        u = action_chunk[h]
        for a, qadr in act_qadr:
            if a < u.size and qadr < d_tmp.qpos.size:
                d_tmp.qpos[qadr] = float(u[a])
        mujoco.mj_forward(model, d_tmp)
        pos = d_tmp.site_xpos[ee_site] if ee_site >= 0 else d_tmp.xpos[ee_body]
        points.append([round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)])
    return points


class VLAEvaluator:
    """Manages remote/local VLA policy connections, chunk stepping, and multi-trial benchmarks."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.protocol: str = "mock_local_chunk"
        self.endpoint_url: str = "mock://local"
        self.model_id: str = "custom:so101_tabletop"
        self.prompt: str = "pick up the red cube and place it in the green bin"
        self.action_horizon: int = 12
        self.connected: bool = False
        self.server_meta: dict[str, Any] = {}
        self.last_chunk_path_3d: list[list[float]] = []
        self.last_latency_ms: float | None = None
        self.last_benchmark: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ok": True,
                "protocol": self.protocol,
                "endpoint_url": self.endpoint_url,
                "model_id": self.model_id,
                "prompt": self.prompt,
                "action_horizon": self.action_horizon,
                "connected": self.connected,
                "server_meta": dict(self.server_meta),
                "last_latency_ms": self.last_latency_ms,
                "last_chunk_path_3d": list(self.last_chunk_path_3d),
                "last_benchmark": self.last_benchmark,
                "capabilities": {
                    "openpi_msgpack": importlib.util.find_spec("msgpack") is not None
                    and importlib.util.find_spec("msgpack_numpy") is not None,
                    "lerobot_http": True,
                    "mock_local_chunk": True,
                },
            }

    def configure(
        self,
        *,
        protocol: str = "mock_local_chunk",
        endpoint_url: str = "",
        model_id: str | None = None,
        prompt: str | None = None,
        action_horizon: int = 12,
    ) -> dict[str, Any]:
        proto = str(protocol or "mock_local_chunk").strip().lower()
        if proto not in VALID_VLA_PROTOCOLS:
            raise ValueError(f"不支持的 VLA 协议: {proto}（可选: {', '.join(VALID_VLA_PROTOCOLS)}）")
        clean_url = _validate_vla_url(endpoint_url, proto)
        if model_id == "custom:so101_tabletop" or (model_id is None and self.model_id == "custom:so101_tabletop"):
            ensure_so101_sandbox_model()

        with self.lock:
            self.protocol = proto
            self.endpoint_url = clean_url
            if model_id:
                self.model_id = str(model_id)
            if prompt is not None and str(prompt).strip():
                self.prompt = str(prompt).strip()
            self.action_horizon = max(1, min(50, int(action_horizon)))
            self.connected = proto == "mock_local_chunk"
            self.server_meta = {"mode": proto, "endpoint": clean_url}
        return self.status()

    def _infer_chunk(
        self,
        model: Any,
        data: Any,
        *,
        prompt: str,
        cameras: list[str],
        render_images: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        t0 = time.perf_counter()
        proto = self.protocol
        if proto == "mock_local_chunk":
            chunk = _mock_local_chunk_policy(model, data, prompt=prompt, horizon=self.action_horizon, rng=rng)
            return chunk, round((time.perf_counter() - t0) * 1000.0, 2), {"protocol": "mock_local_chunk"}

        imgs: dict[str, np.ndarray] = {}
        if render_images:
            for c in cameras[:2]:
                imgs[c] = _render_named_camera_rgb(model, data, c, width=224, height=224)

        state_vec = np.asarray(data.qpos[: min(int(model.nq), max(int(model.nu), 7))], dtype=np.float32)
        if proto == "openpi_ws":
            obs_payload: dict[str, Any] = {
                "observation/state": state_vec,
                "prompt": prompt,
            }
            if cameras:
                obs_payload["observation/image"] = imgs.get(cameras[0], np.zeros((224, 224, 3), dtype=np.uint8))
            if len(cameras) > 1:
                obs_payload["observation/wrist_image"] = imgs.get(cameras[1], np.zeros((224, 224, 3), dtype=np.uint8))
            chunk, meta = _query_openpi_ws(self.endpoint_url, obs_payload)
            return chunk, round((time.perf_counter() - t0) * 1000.0, 2), meta

        # lerobot_http JSON protocol
        obs_json: dict[str, Any] = {
            "prompt": prompt,
            "observation": {
                "state": [float(x) for x in state_vec],
                "images_b64": {k: _encode_rgb_jpeg_b64(v) for k, v in imgs.items()},
            },
        }
        chunk, meta = _query_lerobot_http(self.endpoint_url, obs_json)
        return chunk, round((time.perf_counter() - t0) * 1000.0, 2), meta

    def run_benchmark(
        self,
        *,
        episodes: int = 5,
        max_chunks: int = 6,
        prompt: str | None = None,
        model_id: str | None = None,
        randomize_objects: bool = True,
        render_images: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run N-trial randomized VLA evaluation in isolated MuJoCo instances."""
        import mujoco

        mid = str(model_id or self.model_id or "custom:so101_tabletop")
        if mid == "custom:so101_tabletop":
            ensure_so101_sandbox_model()
        spec = get_model_spec(mid)
        if spec is None or not spec.path.is_file():
            raise FileNotFoundError(f"VLA 评测场景模型缺失: {mid}")

        m = mujoco.MjModel.from_xml_path(str(spec.path))
        cams = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, c) or f"cam_{c}" for c in range(int(m.ncam))]
        eval_prompt = str(prompt or self.prompt).strip() or "pick up the red cube"
        n_ep = max(1, min(30, int(episodes)))
        n_chunks = max(1, min(30, int(max_chunks)))
        rng = np.random.default_rng(int(seed))

        ee_site = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee_site"))
        red_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj_cube_red"))
        blue_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj_cube_blue"))
        target_bid = blue_bid if ("blue" in eval_prompt.lower() or "蓝" in eval_prompt) and blue_bid > 0 else red_bid

        trials: list[dict[str, Any]] = []
        latencies: list[float] = []
        last_path: list[list[float]] = []

        for ep_i in range(n_ep):
            d = mujoco.MjData(m)
            if int(m.nkey) > 0:
                mujoco.mj_resetDataKeyframe(m, d, 0)
            else:
                mujoco.mj_resetData(m, d)

            # Randomize freejoint object poses on table when enabled
            if randomize_objects:
                for j in range(int(m.njnt)):
                    if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                        jname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").lower()
                        if "cube" in jname or "obj" in jname or "manip" in jname:
                            adr = int(m.jnt_qposadr[j])
                            d.qpos[adr] += float(rng.uniform(-0.04, 0.04))
                            d.qpos[adr + 1] += float(rng.uniform(-0.05, 0.05))
            mujoco.mj_forward(m, d)

            min_dist_m = math.inf
            total_steps = 0
            all_finite = True

            for _ck in range(n_chunks):
                chunk, lat_ms, meta = self._infer_chunk(
                    m,
                    d,
                    prompt=eval_prompt,
                    cameras=cams,
                    render_images=render_images or self.protocol != "mock_local_chunk",
                    rng=rng,
                )
                latencies.append(lat_ms)
                last_path = _project_chunk_ee_path(m, d, chunk)

                exec_steps = min(int(chunk.shape[0]), self.action_horizon) if chunk.ndim == 2 else 1
                for s_i in range(exec_steps):
                    u = chunk[s_i] if chunk.ndim == 2 else chunk
                    if int(m.nu) > 0:
                        n_u = min(int(m.nu), int(u.size))
                        d.ctrl[:n_u] = u[:n_u]
                    for _sub in range(10):
                        mujoco.mj_step(m, d)
                    total_steps += 1
                    if not bool(np.all(np.isfinite(d.qpos))):
                        all_finite = False
                        break
                    if ee_site >= 0 and target_bid > 0:
                        dist = float(np.linalg.norm(d.site_xpos[ee_site] - d.xpos[target_bid]))
                        if dist < min_dist_m:
                            min_dist_m = dist
                if not all_finite:
                    break

            reached = bool(all_finite and (min_dist_m < 0.22 if math.isfinite(min_dist_m) else True))
            trials.append(
                {
                    "episode": ep_i + 1,
                    "success": reached,
                    "all_finite": all_finite,
                    "steps": total_steps,
                    "min_target_dist_cm": round(min_dist_m * 100.0, 2) if math.isfinite(min_dist_m) else None,
                    "failure_reason": None if reached else ("numerical_divergence" if not all_finite else "reach_threshold_missed"),
                }
            )

        success_count = sum(1 for t in trials if t["success"])
        result = {
            "ok": True,
            "protocol": self.protocol,
            "endpoint_url": self.endpoint_url,
            "model_id": mid,
            "prompt": eval_prompt,
            "cameras": cams,
            "episodes": n_ep,
            "success_count": success_count,
            "success_rate_pct": round(100.0 * success_count / max(1, n_ep), 1),
            "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "chunk_path_3d": last_path,
            "trials": trials,
        }
        with self.lock:
            self.connected = True
            self.last_latency_ms = result["mean_latency_ms"]
            self.last_chunk_path_3d = last_path
            self.last_benchmark = result
        return result
