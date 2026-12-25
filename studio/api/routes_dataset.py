"""LeRobot v2.1 / v3.0 dataset format info, quality check, and export routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException

from studio.core.config import finite_float
from studio.core.lerobot_export import (
    DEFAULT_LEROBOT_VERSION,
    LEROBOT_FORMAT_VERSIONS,
    check_trajectory_quality,
    export_lerobot_dataset,
    load_motion_arrays,
    pyarrow_available,
)

from .state import AppState


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/dataset/lerobot/formats")
    def lerobot_formats() -> dict[str, Any]:
        has_pa = pyarrow_available()
        data_ext = "parquet" if has_pa else "jsonl"
        return {
            "ok": True,
            "default_version": DEFAULT_LEROBOT_VERSION,
            "versions": list(LEROBOT_FORMAT_VERSIONS),
            "pyarrow_available": has_pa,
            "active_data_format": "parquet" if has_pa else "jsonl+npz",
            "formats": [
                {
                    "version": "v2.1",
                    "label": "LeRobot v2.1",
                    "description": "标准 LeRobot v2.1 归档结构，包含 meta/info.json、episodes.jsonl、tasks.jsonl、stats.json 与 episodes_stats.jsonl。",
                    "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{data_ext}",
                },
                {
                    "version": "v3.0",
                    "label": "LeRobot v3.0",
                    "description": "面向 LeRobot v3.0 分片规范的数据集结构，包含统一 stats.json、分片配置及轨迹质量报告。",
                    "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{data_ext}",
                },
            ],
            "schema_notes": (
                "已检测到 pyarrow，导出的压缩包将直接写入 Apache Parquet 数据文件。"
                if has_pa
                else "当前环境未安装 pyarrow，导出将自动使用 JSONL + NPZ 数据文件并保留完整 LeRobot meta/ 结构；如需 Parquet 格式，可在环境管理面板安装 PyArrow 可选组件。"
            ),
            "required_meta_files": [
                "meta/info.json",
                "meta/episodes.jsonl",
                "meta/tasks.jsonl",
                "meta/stats.json",
                "meta/episodes_stats.jsonl",
                "quality_report.json",
                "README.md",
            ],
        }

    @router.post("/api/dataset/lerobot/check")
    def lerobot_check(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        motion_id = str(payload.get("motion_id") or "").strip()
        if not motion_id:
            raise HTTPException(status_code=400, detail="请提供有效的 motion_id")
        try:
            loaded = load_motion_arrays(motion_id, st.motions_dir)
            quality = check_trajectory_quality(
                loaded["qpos"],
                qvel=loaded["qvel"],
                ctrl=loaded["ctrl"],
                fps=loaded["fps"],
                joint_limits=loaded.get("joint_limits"),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "ok": True,
            "motion_id": loaded["motion_id"],
            "model_id": loaded["model_id"],
            "name": loaded["name"],
            "quality": quality,
        }

    @router.post("/api/dataset/lerobot/export")
    def lerobot_export(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        raw_motion = data.get("motion_id")
        motion_id = str(raw_motion).strip() if raw_motion is not None and str(raw_motion).strip() else None

        raw_action = data.get("action_id")
        action_id = str(raw_action).strip() if raw_action is not None and str(raw_action).strip() else None

        raw_ds_name = data.get("dataset_name")
        dataset_name = str(raw_ds_name).strip() if raw_ds_name is not None and str(raw_ds_name).strip() else None

        raw_task = data.get("task_description")
        task_description = str(raw_task).strip() if raw_task is not None and str(raw_task).strip() else None

        format_version = str(data.get("format_version") or DEFAULT_LEROBOT_VERSION).strip()

        try:
            duration_sec = finite_float(data.get("duration_sec", 2.5), "duration_sec", lo=0.2, hi=30.0)
            fps = finite_float(data.get("fps", 30.0), "fps", lo=5.0, hi=120.0)
            studio = None if motion_id else st.ensure_studio()
            return export_lerobot_dataset(
                motion_id=motion_id,
                studio=studio,
                action_id=action_id,
                duration_sec=duration_sec,
                fps=fps,
                dataset_name=dataset_name,
                format_version=format_version,
                task_description=task_description,
                motions_dir=st.motions_dir,
                exports_dir=st.exports_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
