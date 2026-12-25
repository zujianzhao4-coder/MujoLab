"""Routes for MjSpec Scene Composer, Multi-Modal Teleop Hub, LeRobot v3.0 Factory & VLA Sandbox."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException

from studio.scene.composer import compose_scene_mjcf, ensure_so101_sandbox_model, list_scene_presets

from .state import AppState


def build_router(state: AppState) -> APIRouter:
    router = APIRouter()

    # ------------------------------------------------------------------
    # MjSpec Scene, Terrain & Virtual Multi-Camera Composer
    # ------------------------------------------------------------------
    @router.get("/api/scene/presets")
    def api_scene_presets() -> dict[str, Any]:
        return {"ok": True, "presets": list_scene_presets()}

    @router.post("/api/scene/compose")
    def api_scene_compose(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        preset_id = str(payload.get("preset_id") or "so101_tabletop").strip()
        base_model_id = str(payload.get("base_model_id") or state.ensure_studio().model_id)
        load_into_studio = bool(payload.get("load_into_studio", True))
        try:
            res = compose_scene_mjcf(
                base_model_id=base_model_id,
                preset_id=preset_id,
                scene_name=payload.get("scene_name"),
                seed=int(payload.get("seed", 42)),
                step_height_m=float(payload.get("step_height_m", 0.08)),
                num_steps=int(payload.get("num_steps", 5)),
                table_height_m=float(payload.get("table_height_m", 0.72)),
            )
            if load_into_studio:
                studio = state.ensure_studio()
                sim_state = studio.load_model(res["model_id"])
                return {**res, "loaded": True, "sim_state": sim_state}
            return {**res, "loaded": False}
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    # ------------------------------------------------------------------
    # Multi-Modal Browser / XR / Gamepad Teleop Hub
    # ------------------------------------------------------------------
    @router.get("/api/teleop/status")
    def api_teleop_status() -> dict[str, Any]:
        return state.ensure_teleop().status()

    @router.post("/api/teleop/command")
    def api_teleop_command(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return state.ensure_teleop().apply_command(
                studio=state.ensure_studio(),
                policy_runner=state.policy,
                payload=payload,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    # ------------------------------------------------------------------
    # Spec-Compliant Multi-Episode Multi-Camera LeRobot v3.0 + GR00T Factory
    # ------------------------------------------------------------------
    @router.get("/api/lerobot/v3/session")
    def api_lerobot_v3_status() -> dict[str, Any]:
        return state.ensure_lerobot_v3().status()

    @router.post("/api/lerobot/v3/session/configure")
    def api_lerobot_v3_configure(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return state.ensure_lerobot_v3().configure_session(
            dataset_name=payload.get("dataset_name"),
            model_id=payload.get("model_id"),
            fps=payload.get("fps"),
            camera_names=payload.get("camera_names"),
            task_description=payload.get("task_description"),
            clear_episodes=bool(payload.get("clear_episodes", False)),
        )

    @router.post("/api/lerobot/v3/session/record_demo")
    def api_lerobot_v3_record_demo(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        try:
            if bool(data.get("ensure_so101", False)):
                so = ensure_so101_sandbox_model()
                state.ensure_studio().load_model(so["model_id"])
            return state.ensure_lerobot_v3().record_demo_episode(
                state.ensure_studio(),
                duration_sec=float(data.get("duration_sec", 1.5)),
                task_description=data.get("task_description"),
                outcome=str(data.get("outcome", "success")),
                camera_names=data.get("camera_names"),
                render_cameras=bool(data.get("render_cameras", True)),
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @router.post("/api/lerobot/v3/session/finish_episode")
    def api_lerobot_v3_finish(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        return state.ensure_lerobot_v3().finish_episode(
            outcome=str(data.get("outcome", "success")),
            task_description=data.get("task_description"),
            discard=bool(data.get("discard", False)),
        )

    @router.delete("/api/lerobot/v3/session/episodes/{episode_index}")
    def api_lerobot_v3_delete_ep(episode_index: int) -> dict[str, Any]:
        return state.ensure_lerobot_v3().delete_episode(episode_index)

    @router.post("/api/lerobot/v3/session/export")
    def api_lerobot_v3_export(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        try:
            return state.ensure_lerobot_v3().export_v3_zip(
                dataset_name=data.get("dataset_name"),
                include_groot_modality=bool(data.get("include_groot_modality", True)),
                exports_dir=state.exports_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    # ------------------------------------------------------------------
    # Remote VLA Policy Server Evaluator (OpenPi WS / LeRobot HTTP / Mock)
    # ------------------------------------------------------------------
    @router.get("/api/vla/status")
    def api_vla_status() -> dict[str, Any]:
        return state.ensure_vla().status()

    @router.post("/api/vla/connect")
    def api_vla_connect(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return state.ensure_vla().configure(
                protocol=str(payload.get("protocol") or "mock_local_chunk"),
                endpoint_url=str(payload.get("endpoint_url") or ""),
                model_id=payload.get("model_id"),
                prompt=payload.get("prompt"),
                action_horizon=int(payload.get("action_horizon", 12)),
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/vla/benchmark")
    def api_vla_benchmark(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        data = payload or {}
        try:
            vla = state.ensure_vla()
            if data.get("protocol") or data.get("endpoint_url"):
                vla.configure(
                    protocol=str(data.get("protocol") or vla.protocol),
                    endpoint_url=str(data.get("endpoint_url") or vla.endpoint_url),
                    model_id=data.get("model_id") or vla.model_id,
                    prompt=data.get("prompt") or vla.prompt,
                    action_horizon=int(data.get("action_horizon", vla.action_horizon)),
                )
            return vla.run_benchmark(
                episodes=int(data.get("episodes", 5)),
                max_chunks=int(data.get("max_chunks", 6)),
                prompt=data.get("prompt"),
                model_id=data.get("model_id"),
                randomize_objects=bool(data.get("randomize_objects", True)),
                render_images=bool(data.get("render_images", False)),
                seed=int(data.get("seed", 42)),
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return router
