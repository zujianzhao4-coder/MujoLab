"""Ecosystem interoperability exporters: Rerun (.rrd / replay bundle), MCAP (.mcap / Foxglove), and .mjz."""

from __future__ import annotations

import importlib.util
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from studio.assets.compiler import export_clean_asset_zip, sanitize_slug
from studio.core.config import EXPORTS_DIR, ensure_dir


def _collect_rollout_snapshot(studio: Any, duration_sec: float = 2.0, fps: float = 30.0) -> dict[str, Any]:
    """Capture a lightweight deterministic trajectory rollout from an isolated copy of ``studio``."""
    import mujoco

    with studio.lock:
        mid = str(studio.model_id)
        spec_path = Path(studio.model_path) if getattr(studio, "model_path", None) else None
    if spec_path is None or not spec_path.is_file():
        from studio.core.registry import get_model_spec

        sp = get_model_spec(mid)
        if sp is None or not sp.path.is_file():
            raise FileNotFoundError(f"模型文件缺失: {mid}")
        spec_path = sp.path

    m = mujoco.MjModel.from_xml_path(str(spec_path))
    d = mujoco.MjData(m)
    if int(m.nkey) > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    else:
        mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)

    n_frames = max(10, min(300, int(round(float(duration_sec) * float(fps)))))
    sim_dt = float(m.opt.timestep)
    substeps = max(1, int(round((1.0 / max(5.0, float(fps))) / max(sim_dt, 1e-5))))

    jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}" for j in range(int(m.njnt))]
    qpos_list, qvel_list, ctrl_list, ts_list = [], [], [], []
    for k in range(n_frames):
        ts_list.append(k / float(fps))
        qpos_list.append(d.qpos.copy())
        qvel_list.append(d.qvel.copy())
        ctrl_list.append(d.ctrl.copy() if int(m.nu) > 0 else np.zeros(0))
        for _ in range(substeps):
            mujoco.mj_step(m, d)

    return {
        "model_id": mid,
        "fps": float(fps),
        "joint_names": jnames,
        "timestamps": np.asarray(ts_list, dtype=np.float64),
        "qpos": np.stack(qpos_list, axis=0),
        "qvel": np.stack(qvel_list, axis=0),
        "ctrl": np.stack(ctrl_list, axis=0),
    }


def export_mcap_or_foxglove(
    studio: Any,
    *,
    duration_sec: float = 2.0,
    fps: float = 30.0,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Export simulation telemetry as an MCAP (.mcap) log for Foxglove Studio (with JSON-schema fallback)."""
    rollout = _collect_rollout_snapshot(studio, duration_sec=duration_sec, fps=fps)
    out_dir = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_id = sanitize_slug(rollout["model_id"].replace(":", "_"))

    has_mcap = importlib.util.find_spec("mcap") is not None
    if has_mcap:
        from mcap.writer import Writer

        fname = f"foxglove_{safe_id}_{stamp}.mcap"
        out_path = out_dir / fname
        with out_path.open("wb") as fh:
            writer = Writer(fh)
            writer.start(profile="mujolab", library="MujoLab")
            schema_id = writer.register_schema(
                name="mujolab.JointState",
                encoding="jsonschema",
                data=json.dumps(
                    {
                        "type": "object",
                        "properties": {
                            "timestamp": {"type": "number"},
                            "qpos": {"type": "array", "items": {"type": "number"}},
                            "qvel": {"type": "array", "items": {"type": "number"}},
                            "ctrl": {"type": "array", "items": {"type": "number"}},
                        },
                    }
                ).encode("utf-8"),
            )
            ch_id = writer.register_channel(schema_id=schema_id, topic="/mujolab/joint_states", message_encoding="json")
            for k in range(len(rollout["timestamps"])):
                t_ns = int(round(float(rollout["timestamps"][k]) * 1e9))
                msg = {
                    "timestamp": float(rollout["timestamps"][k]),
                    "qpos": [round(float(x), 5) for x in rollout["qpos"][k]],
                    "qvel": [round(float(x), 5) for x in rollout["qvel"][k]],
                    "ctrl": [round(float(x), 5) for x in rollout["ctrl"][k]],
                }
                writer.add_message(channel_id=ch_id, log_time=t_ns, publish_time=t_ns, data=json.dumps(msg).encode("utf-8"))
            writer.finish()
        return {
            "ok": True,
            "format": "mcap",
            "native_mcap": True,
            "model_id": rollout["model_id"],
            "frames": len(rollout["timestamps"]),
            "filename": fname,
            "path": str(out_path),
            "download_url": f"/api/exports/{fname}",
            "size_bytes": int(out_path.stat().st_size),
        }

    # Zero-dependency fallback: Foxglove-ready JSONL + schema zip
    fname = f"foxglove_jsonl_{safe_id}_{stamp}.zip"
    out_path = out_dir / fname
    lines = []
    for k in range(len(rollout["timestamps"])):
        lines.append(
            json.dumps(
                {
                    "topic": "/mujolab/joint_states",
                    "log_time_ns": int(round(float(rollout["timestamps"][k]) * 1e9)),
                    "qpos": [round(float(x), 5) for x in rollout["qpos"][k]],
                    "qvel": [round(float(x), 5) for x in rollout["qvel"][k]],
                    "ctrl": [round(float(x), 5) for x in rollout["ctrl"][k]],
                }
            )
        )
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("joint_states.jsonl", ("\n".join(lines) + "\n").encode("utf-8"))
        zf.writestr("meta.json", json.dumps({"model_id": rollout["model_id"], "joint_names": rollout["joint_names"], "note": "Install `pip install -e '.[interop]'` for native binary .mcap export"}, indent=2).encode("utf-8"))
    return {
        "ok": True,
        "format": "foxglove_jsonl_zip",
        "native_mcap": False,
        "install_hint": "pip install -e '.[interop]' 启用原生二进制 .mcap 导出",
        "model_id": rollout["model_id"],
        "frames": len(rollout["timestamps"]),
        "filename": fname,
        "path": str(out_path),
        "download_url": f"/api/exports/{fname}",
        "size_bytes": int(out_path.stat().st_size),
    }


def export_rerun_artifact(
    studio: Any,
    *,
    duration_sec: float = 2.0,
    fps: float = 30.0,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Export rollout as native Rerun ``.rrd`` (if ``rerun-sdk`` installed) or a 1-command replay bundle."""
    rollout = _collect_rollout_snapshot(studio, duration_sec=duration_sec, fps=fps)
    out_dir = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_id = sanitize_slug(rollout["model_id"].replace(":", "_"))

    if importlib.util.find_spec("rerun") is not None:
        import rerun as rr

        fname = f"rerun_{safe_id}_{stamp}.rrd"
        out_path = out_dir / fname
        rec = rr.RecordingStream(f"mujolab_{safe_id}")
        rec.save(str(out_path))
        for k in range(len(rollout["timestamps"])):
            rec.set_time_seconds("sim_time", float(rollout["timestamps"][k]))
            for j_i in range(min(12, rollout["qpos"].shape[1])):
                rec.log(f"joints/qpos_{j_i}", rr.Scalar(float(rollout["qpos"][k, j_i])))
        rec.flush()
        return {
            "ok": True,
            "format": "rrd",
            "native_rrd": True,
            "model_id": rollout["model_id"],
            "frames": len(rollout["timestamps"]),
            "filename": fname,
            "path": str(out_path),
            "download_url": f"/api/exports/{fname}",
            "size_bytes": int(out_path.stat().st_size),
        }

    # Zero-dependency fallback: self-contained Rerun replay script + npz
    fname = f"rerun_bundle_{safe_id}_{stamp}.zip"
    out_path = out_dir / fname
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        timestamps=rollout["timestamps"],
        qpos=rollout["qpos"],
        qvel=rollout["qvel"],
        ctrl=rollout["ctrl"],
    )
    script = (
        "#!/usr/bin/env python3\n"
        "\"\"\"Run: uvx --with numpy rerun-sdk python rerun_replay.py\"\"\"\n"
        "import numpy as np, rerun as rr\n"
        "d = np.load('rollout.npz')\n"
        f"rr.init('mujolab_{safe_id}', spawn=True)\n"
        "for k, t in enumerate(d['timestamps']):\n"
        "    rr.set_time_seconds('sim_time', float(t))\n"
        "    for j in range(min(16, d['qpos'].shape[1])):\n"
        "        rr.log(f'joints/qpos_{j}', rr.Scalar(float(d['qpos'][k, j])))\n"
    )
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rollout.npz", npz_buf.getvalue())
        zf.writestr("rerun_replay.py", script.encode("utf-8"))
    return {
        "ok": True,
        "format": "rerun_replay_zip",
        "native_rrd": False,
        "install_hint": "pip install -e '.[interop]' 启用原生 .rrd 导出，或直接运行包内 rerun_replay.py",
        "model_id": rollout["model_id"],
        "frames": len(rollout["timestamps"]),
        "filename": fname,
        "path": str(out_path),
        "download_url": f"/api/exports/{fname}",
        "size_bytes": int(out_path.stat().st_size),
    }


def export_live_mjz(model_id: str, *, exports_dir: Path | None = None) -> dict[str, Any]:
    """Export self-contained ``.mjz`` archive ready to drag onto Google's ``live.mujoco.org``."""
    return export_clean_asset_zip(model_id, exports_dir=exports_dir, as_mjz=True)
