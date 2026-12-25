"""BYOR (Bring Your Own Robot) ingestion, 3D asset diagnostics, and MjSpec auto-fix routes."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile

from studio.assets.compiler import (
    compile_clean_mjcf,
    delete_custom_robot,
    export_clean_asset_zip,
    import_custom_robot,
    inspect_asset_diagnostics,
    list_custom_asset_records,
    sanitize_slug,
)
from studio.core.config import ROOT_DIR, ensure_dir
from studio.core.registry import CUSTOM_MODELS_DIR, get_model_spec, invalidate_model_desc_cache

from .state import AppState


def build_router(state: AppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/assets/custom")
    def api_assets_custom_list() -> dict[str, Any]:
        records = list_custom_asset_records()
        return {"ok": True, "count": len(records), "assets": records}

    @router.post("/api/assets/import")
    async def api_assets_import(
        file: UploadFile | None = File(default=None),
        name: str | None = Form(default=None),
        vendor: str = Form(default="User BYOR"),
        auto_fix: bool = Form(default=True),
        collision_mode: str = Form(default="primitive_capsule"),
        actuator_type: str = Form(default="position"),
        kp: float = Form(default=120.0),
        kd: float = Form(default=6.0),
        scale_factor: float = Form(default=1.0),
        xml_text: str | None = Form(default=None),
    ) -> dict[str, Any]:
        try:
            file_bytes = await file.read() if file is not None else None
            fname = file.filename if file is not None else None
            return import_custom_robot(
                filename=fname,
                file_bytes=file_bytes,
                xml_text=xml_text,
                name=name,
                vendor=vendor,
                auto_fix=bool(auto_fix),
                fix_options={
                    "collision_mode": collision_mode,
                    "actuator_type": actuator_type,
                    "kp": kp,
                    "kd": kd,
                    "scale_factor": scale_factor,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @router.post("/api/assets/import_json")
    def api_assets_import_json(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return import_custom_robot(
                filename=payload.get("filename"),
                xml_text=payload.get("xml_text"),
                name=payload.get("name"),
                vendor=str(payload.get("vendor") or "User BYOR"),
                auto_fix=bool(payload.get("auto_fix", True)),
                fix_options=payload.get("fix_options") or {},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @router.get("/api/assets/inspect/{model_id:path}")
    def api_assets_inspect(model_id: str) -> dict[str, Any]:
        try:
            return inspect_asset_diagnostics(model_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @router.post("/api/assets/autofix/{model_id:path}")
    def api_assets_autofix(
        model_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        opts = payload or {}
        spec = get_model_spec(model_id)
        if spec is None or not spec.path.is_file():
            raise HTTPException(status_code=404, detail=f"未找到模型或模型文件缺失: {model_id}")

        is_custom = model_id.startswith("custom:")
        slug = model_id[len("custom:") :] if is_custom else sanitize_slug(f"{model_id}_clean")
        asset_dir = ensure_dir(CUSTOM_MODELS_DIR / slug)
        compiled_dir = ensure_dir(asset_dir / "compiled")
        display_name = str(opts.get("name") or (spec.name if is_custom else f"{spec.name} (Clean MJCF)"))

        try:
            res = compile_clean_mjcf(
                spec.path,
                compiled_dir,
                slug=slug,
                display_name=display_name,
                fix_inertia=bool(opts.get("fix_inertia", True)),
                separate_visual_collision=bool(opts.get("separate_visual_collision", True)),
                collision_mode=str(opts.get("collision_mode", "primitive_capsule")),
                exclude_self_contacts=bool(opts.get("exclude_self_contacts", True)),
                add_actuators=bool(opts.get("add_actuators", True)),
                actuator_type=str(opts.get("actuator_type", "position")),
                kp=float(opts.get("kp", 120.0)),
                kd=float(opts.get("kd", 6.0)),
                armature=float(opts.get("armature", 0.02)),
                damping=float(opts.get("damping", 0.5)),
                add_floor=bool(opts.get("add_floor", True)),
                add_home_keyframe=bool(opts.get("add_home_keyframe", True)),
                scale_factor=float(opts.get("scale_factor", 1.0)),
            )
            rel_path = (compiled_dir / "robot_clean.xml").resolve().relative_to(ROOT_DIR.resolve()).as_posix()
            manifest = {
                "slug": slug,
                "model_id": f"custom:{slug}",
                "name": display_name,
                "vendor": spec.vendor,
                "category": "custom",
                "rel_path": rel_path,
                "source_entry": str(spec.rel_path),
                "license": spec.license_name,
                "notes": f"MjSpec 洁净编译 · 评分 {res['after_audit'].get('score', 0)}/100 ({res['after_audit'].get('grade', '?')})",
                "fixes_applied": res["fixes_applied"],
                "audit_summary": {
                    "score": res["after_audit"].get("score"),
                    "grade": res["after_audit"].get("grade"),
                    "rest_self_contact_count": res["after_audit"].get("rest_self_contact_count"),
                    "stats": res["after_audit"].get("stats"),
                },
            }
            (asset_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            (asset_dir / "audit_report.json").write_text(
                json.dumps(res["after_audit"], ensure_ascii=False, indent=2), encoding="utf-8"
            )
            invalidate_model_desc_cache(f"custom:{slug}")
            return {**res, "manifest": manifest}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @router.post("/api/assets/export/{model_id:path}")
    def api_assets_export(
        model_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        opts = payload or {}
        try:
            return export_clean_asset_zip(
                model_id,
                exports_dir=state.exports_dir,
                as_mjz=bool(opts.get("as_mjz", False)),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @router.delete("/api/assets/custom/{slug}")
    def api_assets_custom_delete(slug: str) -> dict[str, Any]:
        try:
            return delete_custom_robot(slug)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
