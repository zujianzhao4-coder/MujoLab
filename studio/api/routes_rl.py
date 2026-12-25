"""RL training cockpit, Colab GPU session, Eureka NL planning, and Sim2Sim eval routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import Response

from studio.core.config import finite_float
from studio.rl.compute import (
    DEFAULT_RL_FRAMEWORK,
    ComputeTargetNotFoundError,
    list_rl_frameworks,
)
from studio.rl.manager import TrainingConflictError

from .state import AppState


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/rl/overview")
    def rl_overview(force: bool = Query(default=False)) -> dict[str, Any]:
        return st.ensure_rl().overview(force_colab=bool(force))

    @router.get("/api/rl/contract")
    def rl_contract() -> dict[str, Any]:
        return st.ensure_rl().get_contract_info()

    @router.get("/api/rl/frameworks")
    def rl_frameworks() -> dict[str, Any]:
        return {
            "ok": True,
            "default_framework": DEFAULT_RL_FRAMEWORK,
            "frameworks": list_rl_frameworks(),
        }

    @router.get("/api/rl/runs/{run_id:path}")
    def rl_run_detail(run_id: str) -> dict[str, Any]:
        try:
            return st.ensure_rl().get_run_detail(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.delete("/api/rl/runs/{run_id:path}")
    def rl_delete_run(run_id: str, delete_installed_policy: bool = True) -> dict[str, Any]:
        try:
            res = st.ensure_rl().delete_run(
                run_id,
                delete_installed_policy=bool(delete_installed_policy),
            )
            # Ensure live PolicyRunner unloads if the deleted policy was active in Studio
            if delete_installed_policy and st.policy is not None and st.policy.state().get("policy_id") == run_id:
                st.policy.unload()
            return res
        except TrainingConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _run_nl_plan(payload: dict[str, Any]) -> dict[str, Any]:
        instruction = str(payload.get("instruction") or "").strip()
        if not instruction:
            raise HTTPException(status_code=400, detail="请提供自然语言 instruction")
        run_id_raw = payload.get("run_id")
        run_id = str(run_id_raw).strip() if run_id_raw is not None and str(run_id_raw).strip() else None
        planner_agent_raw = payload.get("planner_agent_id")
        planner_agent_id = (
            str(planner_agent_raw).strip()
            if planner_agent_raw is not None and str(planner_agent_raw).strip()
            else None
        )
        try:
            if planner_agent_id is not None:
                from rl_lab.eureka_coach import planner_agent_context

                with planner_agent_context(planner_agent_id):
                    return st.ensure_rl().nl_plan(instruction=instruction, run_id=run_id)
            return st.ensure_rl().nl_plan(instruction=instruction, run_id=run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/rl/nl_plan")
    def rl_nl_plan(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return _run_nl_plan(payload)

    @router.post("/api/rl/plan")
    def rl_plan_alias(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return _run_nl_plan(payload)

    @router.post("/api/rl/train/start")
    def rl_train_start(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        try:
            return st.ensure_rl().start_training(payload or {})
        except TrainingConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/rl/train/stop")
    def rl_train_stop(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        stop_session = bool(data.get("stop_session", False))
        return st.ensure_rl().stop_training(stop_session=stop_session)

    @router.post("/api/rl/colab/stop_session")
    def rl_colab_stop_session(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        session = str(payload.get("session") or "").strip()
        if not session:
            raise HTTPException(status_code=400, detail="请提供 session 名称")
        try:
            return st.ensure_rl().stop_colab_session(session)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

    @router.post("/api/rl/eval/{run_id:path}")
    def rl_eval_run(
        run_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        data = payload or {}
        try:
            vx = finite_float(data.get("vx", 0.0), "vx", lo=-2.0, hi=2.0)
            vy = finite_float(data.get("vy", 0.0), "vy", lo=-1.5, hi=1.5)
            yaw_rate = finite_float(data.get("yaw_rate", 0.0), "yaw_rate", lo=-2.0, hi=2.0)
            duration_sec = finite_float(data.get("duration_sec", 5.0), "duration_sec", lo=0.5, hi=30.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        export_mp4 = bool(data.get("export_mp4", False))
        try:
            return st.ensure_rl().run_sim2sim_eval(
                run_id,
                vx=vx,
                vy=vy,
                yaw_rate=yaw_rate,
                duration_sec=duration_sec,
                export_mp4=export_mp4,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.post("/api/rl/install/{run_id:path}")
    def rl_install_run(
        run_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        data = payload or {}
        policy_id_raw = data.get("policy_id")
        policy_id = str(policy_id_raw).strip() if policy_id_raw is not None and str(policy_id_raw).strip() else None
        try:
            return st.ensure_rl().install_run_policy(run_id, policy_id=policy_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/rl/prepare_motion")
    def rl_prepare_motion(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        motion_id = str(payload.get("motion_id") or "").strip()
        if not motion_id:
            raise HTTPException(status_code=400, detail="请提供 motion_id")
        try:
            return st.ensure_rl().prepare_motion_for_rl(motion_id, motions_dir=st.motions_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/rl/compute/targets")
    def rl_compute_targets() -> dict[str, Any]:
        reg = st.ensure_rl().compute_registry
        return {
            "ok": True,
            "default_target_id": "local",
            "targets": reg.list_targets(),
            "providers": reg.list_providers(),
        }

    @router.post("/api/rl/compute/targets")
    def rl_compute_upsert_target(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            target = st.ensure_rl().compute_registry.upsert_target(payload)
            return {"ok": True, "target": target}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/api/rl/compute/targets/{target_id}")
    def rl_compute_delete_target(target_id: str) -> dict[str, Any]:
        try:
            deleted = st.ensure_rl().compute_registry.delete_target(target_id)
            return {"ok": True, "deleted": deleted}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ComputeTargetNotFoundError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/rl/compute/probe")
    def rl_compute_probe(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        target_id = str(data.get("target_id") or "").strip()
        reg = st.ensure_rl().compute_registry
        if target_id:
            try:
                res = reg.probe_target(target_id)
            except (ComputeTargetNotFoundError, KeyError, FileNotFoundError) as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"ok": True, "results": [res.as_dict()]}
        results = reg.probe_all()
        return {"ok": True, "results": [r.as_dict() for r in results]}

    @router.post("/api/rl/scaffold_mjlab")
    def rl_scaffold_mjlab(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        from studio.rl.scaffold import generate_mjlab_scaffold

        model_id = str(payload.get("model_id") or st.ensure_studio().model_id or "unitree_g1").strip()
        try:
            return generate_mjlab_scaffold(
                model_id=model_id,
                task_type=str(payload.get("task_type") or "velocity_flat"),
                package_name=payload.get("package_name"),
                num_envs=int(payload.get("num_envs", 4096)),
                max_iterations=int(payload.get("max_iterations", 500)),
                sysid_dr_bounds=payload.get("sysid_dr_bounds"),
                exports_dir=st.exports_dir,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/interop/export")
    def interop_export(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        from studio.core.interop_export import export_live_mjz, export_mcap_or_foxglove, export_rerun_artifact

        fmt = str(payload.get("format") or "rerun").strip().lower()
        duration_sec = float(payload.get("duration_sec", 2.0))
        fps = float(payload.get("fps", 30.0))
        try:
            if fmt in ("rerun", "rrd"):
                return export_rerun_artifact(st.ensure_studio(), duration_sec=duration_sec, fps=fps, exports_dir=st.exports_dir)
            if fmt in ("mcap", "foxglove"):
                return export_mcap_or_foxglove(st.ensure_studio(), duration_sec=duration_sec, fps=fps, exports_dir=st.exports_dir)
            if fmt == "mjz":
                mid = str(payload.get("model_id") or st.ensure_studio().model_id)
                return export_live_mjz(mid, exports_dir=st.exports_dir)
            raise ValueError(f"不支持的生态导出格式: {fmt}（可选: rerun, mcap, mjz）")
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/rl/export/{run_id:path}")
    def rl_export_bundle(run_id: str) -> Response:
        try:
            filename, content = st.ensure_rl().export_deploy_bundle(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=content,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return router
