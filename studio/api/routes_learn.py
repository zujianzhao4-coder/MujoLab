"""Embodied AI Learning Lab routes: curriculum, A/B runner & DeepSeek lab tutor."""

from __future__ import annotations

from typing import Any, Iterator

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse

from studio.nl.controller import redact_secrets
from studio.sim.curriculum import (
    MODULE_BY_ID,
    apply_environment_to_studio,
    list_learning_modules,
    run_ab_experiment,
)

from .routes_nl import SSE_HEADERS, _format_sse, _normalize_chat_messages
from .state import AppState


def build_router(st: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/learn/modules")
    def learn_modules() -> dict[str, Any]:
        return list_learning_modules()

    @router.post("/api/learn/launch/{module_id}")
    def learn_launch(module_id: str) -> dict[str, Any]:
        mod = MODULE_BY_ID.get(module_id)
        if mod is None:
            raise HTTPException(status_code=404, detail=f"未知学习实验模块: {module_id}")
        cfg = mod.get("sim_config") or {}
        applied: dict[str, Any] = {
            "module_id": module_id,
            "target_view": mod["target_view"],
            "interaction_mode": mod.get("interaction_mode", "orbit"),
        }
        # Pre-configure SimStudio when sim_config specifies a model
        model_id = cfg.get("model_id")
        if model_id:
            studio = st.ensure_studio()
            with studio.lock:
                studio.load_model(str(model_id), control_mode=str(cfg.get("control_mode", "standing_hold")))
                if cfg.get("params"):
                    studio.set_params(**cfg["params"])
                if cfg.get("environment"):
                    apply_environment_to_studio(studio, cfg["environment"])
                if cfg.get("overlays"):
                    studio.set_overlays(**cfg["overlays"])
                if cfg.get("camera_preset"):
                    studio.set_camera_preset(str(cfg["camera_preset"]))
            applied["sim_state"] = studio.state(light=True)

        # Optionally initialize tabletop GraspScene for the Dexterous Hand lab
        if cfg.get("enable_grasp_scene"):
            grasp = st.ensure_grasp()
            grasp.set_enabled(True, model_id=str(model_id or "robotera_xhand_right"))
            grasp.reset()
            applied["grasp_state"] = grasp.status()

        return {"ok": True, "module": mod, **applied}

    @router.post("/api/learn/ab_run")
    def learn_ab_run(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        module_id = payload.get("module_id")
        if module_id is not None:
            mod_str = str(module_id).strip()
            if mod_str and mod_str != "custom" and mod_str not in MODULE_BY_ID:
                raise HTTPException(status_code=404, detail=f"未知学习实验模块: {mod_str}")
            module_id = mod_str or None

        experiment_id = str(payload["experiment_id"]).strip() if payload.get("experiment_id") else None
        variant_a = payload.get("variant_a") if isinstance(payload.get("variant_a"), dict) else None
        variant_b = payload.get("variant_b") if isinstance(payload.get("variant_b"), dict) else None
        apply_to_live = bool(payload.get("apply_to_live", False))

        try:
            result = run_ab_experiment(
                module_id=module_id,
                experiment_id=experiment_id,
                variant_a=variant_a,
                variant_b=variant_b,
                apply_winner_to=st.ensure_studio() if apply_to_live else None,
                motions_dir=st.motions_dir,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if apply_to_live:
            result["sim_state"] = st.ensure_studio().state(light=True)
        return result

    @router.post("/api/learn/coach")
    def learn_coach(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        module_id = str(payload.get("module_id") or "").strip() or None
        if module_id is not None and module_id not in MODULE_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知学习实验模块: {module_id}")
        messages = _normalize_chat_messages(payload)
        if not messages:
            raise HTTPException(status_code=400, detail="请提供 message 字段（向 AI 导师提问的内容）")
        use_llm = payload.get("use_llm")
        try:
            max_rounds = max(1, min(int(payload.get("max_rounds") or 10), 16))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="max_rounds 必须为整数") from exc
        workspace_context = (
            payload.get("workspace_context")
            if isinstance(payload.get("workspace_context"), dict)
            else None
        )
        exp_result = payload.get("experiment_result") if isinstance(payload.get("experiment_result"), dict) else None
        if exp_result is None and isinstance(workspace_context, dict):
            cand = workspace_context.get("experiment_result") or workspace_context.get("latest_ab_result")
            if isinstance(cand, dict):
                exp_result = cand
        res = st.ensure_nl().chat_with_tools(
            messages=messages,
            state=st,
            module_id=module_id,
            use_llm=True if use_llm is None else bool(use_llm),
            max_rounds=max_rounds,
            experiment_result=exp_result,
            workspace_context=workspace_context,
        )
        return {"module_id": module_id, **res}

    @router.post("/api/learn/coach/stream")
    def learn_coach_stream(payload: dict[str, Any] = Body(...)) -> StreamingResponse:
        module_id = str(payload.get("module_id") or "").strip() or None
        if module_id is not None and module_id not in MODULE_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知学习实验模块: {module_id}")
        messages = _normalize_chat_messages(payload)
        if not messages:
            raise HTTPException(status_code=400, detail="请提供 message 字段（向 AI 导师提问的内容）")
        use_llm = payload.get("use_llm")
        try:
            max_rounds = max(1, min(int(payload.get("max_rounds") or 10), 16))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="max_rounds 必须为整数") from exc
        workspace_context = (
            payload.get("workspace_context")
            if isinstance(payload.get("workspace_context"), dict)
            else None
        )
        exp_result = payload.get("experiment_result") if isinstance(payload.get("experiment_result"), dict) else None
        if exp_result is None and isinstance(workspace_context, dict):
            cand = workspace_context.get("experiment_result") or workspace_context.get("latest_ab_result")
            if isinstance(cand, dict):
                exp_result = cand
        nl = st.ensure_nl()

        def _event_gen() -> Iterator[str]:
            try:
                for ev in nl.stream_chat_with_tools(
                    messages=messages,
                    state=st,
                    module_id=module_id,
                    use_llm=True if use_llm is None else bool(use_llm),
                    max_rounds=max_rounds,
                    experiment_result=exp_result,
                    workspace_context=workspace_context,
                ):
                    yield _format_sse(ev)
            except Exception as exc:  # pragma: no cover - defensive stream guard
                safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                yield _format_sse({"type": "error", "message": safe_msg, "recoverable": False})

        return StreamingResponse(_event_gen(), media_type="text/event-stream", headers=SSE_HEADERS)

    return router
