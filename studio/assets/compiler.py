"""BYOR (Bring Your Own Robot) compiler: URDF / XML / MJZ / USD -> Clean MJCF via MjSpec.

Automates the core Menagerie-grade asset preparation pipeline:
1. Multi-format ingestion (raw XML/URDF, mesh zip/mjz archives, optional USD).
2. Path flattening & ROS ``package://`` URI resolution + DAE/GLB -> OBJ conversion.
3. Static & dynamic physics diagnostics (inertia sanity, convex hulls, rest
   self-contacts with 3D world markers, 1.0s passive stability probe).
4. Deterministic ``mujoco.MjSpec`` auto-repair:
   - Fix ``mjMINVAL`` / zero mass & inertia bodies.
   - Separate visual (group=2, contype=0) vs collision (group=3, contype=1, condim=4).
   - Fit slim primitive capsules/boxes or run optional CoACD convex decomposition.
   - Insert minimal ``<contact><exclude>`` pairs for resting overlaps.
   - Inject calibrated ``<position>`` / ``<motor>`` actuators, floor, & home keyframe.
"""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, ROOT_DIR, ensure_dir, safe_float
from studio.core.registry import (
    CUSTOM_MODELS_DIR,
    get_model_spec,
    invalidate_model_desc_cache,
)

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_PACKAGE_URI_RE = re.compile(r"package://([^/\"'\s]+)/(.*)")
_SUPPORTED_MODEL_EXTS = (".xml", ".mjcf", ".urdf", ".usd", ".usda", ".usdc")
_CONVERTIBLE_MESH_EXTS = (".dae", ".glb", ".gltf")
_MESH_EXTS = (".stl", ".obj", ".msh", ".dae", ".glb", ".gltf")


def sanitize_slug(raw: str, fallback: str = "custom_robot") -> str:
    clean = _SAFE_SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("_-")
    if len(clean) > 48:
        clean = clean[:48].strip("_-")
    return clean or fallback


def _custom_root(root_dir: Path | None = None) -> Path:
    if root_dir is not None:
        return Path(root_dir) / "models" / "custom"
    return CUSTOM_MODELS_DIR


def _safe_extract_zip(archive_bytes: bytes, dest_dir: Path) -> list[Path]:
    """Safely extract zip/mjz archive preventing Zip-Slip path traversal."""
    dest_resolved = dest_dir.resolve()
    ensure_dir(dest_resolved)
    extracted: list[Path] = []
    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if name.startswith("__MACOSX/") or "/__MACOSX/" in name or Path(name).name.startswith("._"):
                continue
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"压缩包包含非法路径: {info.filename!r}")
            target = (dest_resolved / rel).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"压缩包路径越界: {info.filename!r}")
            ensure_dir(target.parent)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def _find_entry_model_file(source_dir: Path) -> Path:
    """Pick the primary scene/robot MJCF, URDF, or USD file inside ``source_dir``."""
    candidates: list[Path] = []
    for p in sorted(source_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() in _SUPPORTED_MODEL_EXTS:
            candidates.append(p)
    if not candidates:
        raise ValueError("未找到可用的机器人描述文件（支持 .xml / .mjcf / .urdf / .usd）")

    def _priority(p: Path) -> tuple[int, int, str]:
        low = p.name.lower()
        ext = p.suffix.lower()
        depth = len(p.relative_to(source_dir).parts)
        if ext in (".xml", ".mjcf"):
            if "scene" in low:
                return (0, depth, low)
            if "robot" in low or "clean" in low:
                return (1, depth, low)
            return (2, depth, low)
        if ext == ".urdf":
            return (3, depth, low)
        return (4, depth, low)

    candidates.sort(key=_priority)
    return candidates[0]


def _resolve_mesh_file(ref: str, base_dir: Path, source_root: Path) -> Path | None:
    """Locate a referenced mesh file even when URDF uses ``package://`` or shifted subdirs."""
    raw = str(ref or "").strip()
    if not raw:
        return None
    m = _PACKAGE_URI_RE.match(raw)
    if m:
        raw = m.group(2)
    raw = raw.replace("\\", "/").lstrip("/")
    direct = (base_dir / raw).resolve()
    if direct.is_file() and direct.is_relative_to(source_root.resolve()):
        return direct
    from_root = (source_root / raw).resolve()
    if from_root.is_file() and from_root.is_relative_to(source_root.resolve()):
        return from_root
    # Fallback: match by basename anywhere under source_root
    target_name = Path(raw).name.lower()
    for p in source_root.rglob("*"):
        if p.is_file() and p.name.lower() == target_name:
            return p.resolve()
    return None


def _convert_mesh_to_obj(mesh_path: Path, out_dir: Path) -> Path | None:
    """Convert .dae/.glb/.gltf to .obj via trimesh so MuJoCo can compile it reliably."""
    try:
        import trimesh

        loaded = trimesh.load(str(mesh_path), force="mesh")
        if loaded is None or getattr(loaded, "vertices", None) is None or len(loaded.vertices) == 0:
            return None
        ensure_dir(out_dir)
        out_path = out_dir / f"{mesh_path.stem}.obj"
        loaded.export(str(out_path))
        return out_path
    except Exception:
        return None


def _sanitize_xml_or_urdf(
    entry_file: Path,
    source_root: Path,
    converted_mesh_dir: Path,
    *,
    fix_zero_inertia_xml: bool = True,
) -> tuple[Path, list[str], dict[str, Any]]:
    """Pre-sanitize URDF/XML text so ``MjSpec.from_file`` can load even broken CAD exports.

    - Rewrites ``package://`` mesh URIs to relative local paths.
    - Converts ``.dae`` / ``.glb`` / ``.gltf`` meshes to ``.obj`` when referenced.
    - Patches missing/zero ``<inertial>`` tags in URDFs that otherwise trigger ``mjMINVAL``.
    - Detects millimeter-vs-meter scale anomalies on meshes.
    """
    notes: list[str] = []
    meta: dict[str, Any] = {
        "is_urdf": entry_file.suffix.lower() == ".urdf",
        "converted_meshes": 0,
        "patched_package_uris": 0,
        "patched_inertias": 0,
        "scale_warning": None,
        "max_mesh_extent_m": 0.0,
    }

    if entry_file.suffix.lower() in (".usd", ".usda", ".usdc"):
        return entry_file, notes, meta

    text = entry_file.read_text(encoding="utf-8", errors="replace")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"XML/URDF 解析失败: {exc}") from exc

    is_urdf = root.tag.lower() == "robot" or entry_file.suffix.lower() == ".urdf"
    meta["is_urdf"] = is_urdf
    base_dir = entry_file.parent

    # 1. Inspect mesh paths, resolve package://, convert unsupported formats, check scale
    max_extent = 0.0
    for elem in root.iter():
        tag = elem.tag.lower()
        attr_key = "filename" if tag == "mesh" and "filename" in elem.attrib else ("file" if tag == "mesh" and "file" in elem.attrib else None)
        if attr_key is None:
            continue
        orig_ref = elem.attrib.get(attr_key, "")
        if not orig_ref:
            continue
        had_pkg = "package://" in orig_ref
        resolved = _resolve_mesh_file(orig_ref, base_dir, source_root)
        if resolved is None:
            continue
        final_mesh = resolved
        if resolved.suffix.lower() in _CONVERTIBLE_MESH_EXTS:
            conv = _convert_mesh_to_obj(resolved, converted_mesh_dir)
            if conv is not None:
                final_mesh = conv
                meta["converted_meshes"] += 1
        # Check mesh extent for mm vs m bug
        try:
            import trimesh

            tm = trimesh.load(str(final_mesh), force="mesh")
            if tm is not None and hasattr(tm, "extents"):
                ext = float(np.max(tm.extents))
                scale_attr = elem.attrib.get("scale", "")
                scale_mult = 1.0
                if scale_attr:
                    vals = [abs(float(x)) for x in scale_attr.split() if x.strip()]
                    if vals:
                        scale_mult = max(vals)
                max_extent = max(max_extent, ext * scale_mult)
        except Exception:
            pass

        rel_ref = Path(final_mesh).relative_to(base_dir).as_posix() if final_mesh.is_relative_to(base_dir) else str(final_mesh)
        if rel_ref != orig_ref:
            elem.attrib[attr_key] = rel_ref
            if had_pkg:
                meta["patched_package_uris"] += 1

    meta["max_mesh_extent_m"] = round(max_extent, 4)
    if max_extent > 15.0:
        meta["scale_warning"] = (
            f"检测到网格最大尺寸为 {max_extent:.1f} m（疑似毫米导出未乘 0.001），建议在自动修复中开启缩放修正。"
        )

    # 2. Patch URDF links missing inertial or with zero/near-zero mass/inertia (prevents mjMINVAL)
    if is_urdf and fix_zero_inertia_xml:
        for link in root.findall("link"):
            inertial = link.find("inertial")
            if inertial is None:
                inertial = ET.SubElement(link, "inertial")
                ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
                ET.SubElement(inertial, "mass", {"value": "0.1"})
                ET.SubElement(
                    inertial,
                    "inertia",
                    {"ixx": "1e-4", "iyy": "1e-4", "izz": "1e-4", "ixy": "0", "ixz": "0", "iyz": "0"},
                )
                meta["patched_inertias"] += 1
            else:
                mass_el = inertial.find("mass")
                if mass_el is None:
                    ET.SubElement(inertial, "mass", {"value": "0.1"})
                    meta["patched_inertias"] += 1
                else:
                    try:
                        mv = float(mass_el.attrib.get("value", "0"))
                    except ValueError:
                        mv = 0.0
                    if not math.isfinite(mv) or mv < 1e-4:
                        mass_el.attrib["value"] = "0.1"
                        meta["patched_inertias"] += 1
                in_el = inertial.find("inertia")
                if in_el is None:
                    ET.SubElement(
                        inertial,
                        "inertia",
                        {"ixx": "1e-4", "iyy": "1e-4", "izz": "1e-4", "ixy": "0", "ixz": "0", "iyz": "0"},
                    )
                    meta["patched_inertias"] += 1
                else:
                    changed = False
                    for diag in ("ixx", "iyy", "izz"):
                        try:
                            val = float(in_el.attrib.get(diag, "0"))
                        except ValueError:
                            val = 0.0
                        if not math.isfinite(val) or val < 1e-6:
                            in_el.attrib[diag] = "1e-4"
                            changed = True
                    if changed:
                        meta["patched_inertias"] += 1

        # Ensure <mujoco><compiler strippath="false" discardvisual="false"/></mujoco> exists for URDF
        mj_el = root.find("mujoco")
        if mj_el is None:
            mj_el = ET.SubElement(root, "mujoco")
        comp_el = mj_el.find("compiler")
        if comp_el is None:
            comp_el = ET.SubElement(mj_el, "compiler")
        comp_el.attrib.setdefault("strippath", "false")
        comp_el.attrib.setdefault("discardvisual", "false")
        comp_el.attrib.setdefault("balanceinertia", "true")

    if meta["patched_package_uris"]:
        notes.append(f"已解析 {meta['patched_package_uris']} 处 ROS package:// 网格路径")
    if meta["converted_meshes"]:
        notes.append(f"已将 {meta['converted_meshes']} 个 DAE/GLB 网格转换为 OBJ")
    if meta["patched_inertias"]:
        notes.append(f"已修复 {meta['patched_inertias']} 处缺失或零惯量连杆（避免 mjMINVAL 编译崩溃）")

    sanitized_path = base_dir / f"_sanitized_{entry_file.name}"
    ET.ElementTree(root).write(sanitized_path, encoding="utf-8", xml_declaration=True)
    return sanitized_path, notes, meta


def compute_inertia_ellipsoids(model: Any, data: Any) -> list[dict[str, Any]]:
    """Compute equivalent uniform-density inertia ellipsoid semi-axes for every moving body."""
    import mujoco

    ellipsoids: list[dict[str, Any]] = []
    for b in range(1, int(model.nbody)):
        mass = float(model.body_mass[b])
        inert = np.asarray(model.body_inertia[b], dtype=np.float64)
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
        suspect = False
        if not math.isfinite(mass) or mass < 1e-4 or not np.all(np.isfinite(inert)):
            radii = [0.02, 0.02, 0.02]
            suspect = True
        else:
            # Principal moments of a solid ellipsoid: I_x = (m/5)(b^2 + c^2)
            # => a^2 = (5 / (2m)) * (I_y + I_z - I_x)
            ix, iy, iz = float(inert[0]), float(inert[1]), float(inert[2])
            s = 2.5 / max(mass, 1e-6)
            a2 = max(1e-6, s * (iy + iz - ix))
            b2 = max(1e-6, s * (ix + iz - iy))
            c2 = max(1e-6, s * (ix + iy - iz))
            radii = [
                float(np.clip(math.sqrt(a2), 0.008, 1.5)),
                float(np.clip(math.sqrt(b2), 0.008, 1.5)),
                float(np.clip(math.sqrt(c2), 0.008, 1.5)),
            ]
            # Flag implausible inertia (triangle inequality violated or huge ratio)
            if (iy + iz < ix * 0.98) or (ix + iz < iy * 0.98) or (ix + iy < iz * 0.98) or max(radii) > 1.2:
                suspect = True
        ellipsoids.append(
            {
                "body_id": b,
                "body_name": bname,
                "mass": safe_float(mass, 0.0, 4),
                "pos": [safe_float(v, 0.0, 4) for v in data.xipos[b]],
                "mat": [safe_float(v, 0.0, 4) for v in data.ximat[b]],
                "radii": [safe_float(r, 0.02, 4) for r in radii],
                "suspect": suspect,
            }
        )
    return ellipsoids


def inspect_asset_diagnostics(
    model_id_or_path: str,
    *,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run comprehensive 3D asset diagnostics (audit + inertia ellipsoids + 3D self-contact points)."""
    import mujoco

    from studio.sim.sweep import audit_mjcf_asset

    raw = str(model_id_or_path or "").strip()
    spec = get_model_spec(raw)
    if spec is not None:
        xml_path = spec.path
        resolved_id = spec.model_id
    else:
        cand = Path(raw)
        xml_path = cand if cand.is_absolute() else (Path(root_dir) if root_dir else ROOT_DIR) / cand
        resolved_id = xml_path.stem

    if not xml_path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {model_id_or_path}")

    audit = audit_mjcf_asset(str(xml_path), allow_external_path=True)
    audit["model_id"] = resolved_id

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    if int(model.nkey) > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    ellipsoids = compute_inertia_ellipsoids(model, data)
    suspect_inertia = [e for e in ellipsoids if e["suspect"]]

    # 3D markers for resting self-collisions
    self_contact_markers: list[dict[str, Any]] = []
    for i in range(int(data.ncon)):
        con = data.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        if b1 == 0 or b2 == 0:
            continue
        bn1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"body_{b1}"
        bn2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"body_{b2}"
        gn1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
        gn2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
        self_contact_markers.append(
            {
                "body1": bn1,
                "body2": bn2,
                "geom1": gn1,
                "geom2": gn2,
                "pos": [safe_float(v, 0.0, 4) for v in con.pos],
                "depth_mm": round(max(0.0, -float(con.dist)) * 1000.0, 2),
            }
        )

    # Joint & actuator inventory
    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    actuated_jids = {
        int(model.actuator_trnid[a, 0])
        for a in range(int(model.nu))
        if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)
    }
    unactuated_joints: list[str] = []
    for j in range(int(model.njnt)):
        if int(model.jnt_type[j]) in hinge_slide and j not in actuated_jids:
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
            unactuated_joints.append(jn)

    has_floor = any(
        int(model.geom_bodyid[g]) == 0 and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        for g in range(int(model.ngeom))
    )

    audit.update(
        {
            "inertia_ellipsoids": ellipsoids,
            "suspect_inertia_count": len(suspect_inertia),
            "self_contact_markers": self_contact_markers,
            "unactuated_joints": unactuated_joints,
            "has_floor": has_floor,
            "has_keyframe": int(model.nkey) > 0,
            "coacd_available": _has_module("coacd"),
            "urdf2mjcf_available": _has_module("urdf2mjcf"),
        }
    )
    return audit


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _default_pd_for_joint(joint_name: str, base_kp: float, base_kd: float) -> tuple[float, float, float]:
    low = joint_name.lower()
    if any(k in low for k in ("finger", "thumb", "index", "middle", "ring", "pinky", "mcp", "pip", "dip", "gripper")):
        return (min(base_kp, 18.0), min(base_kd, 1.2), 15.0)
    if any(k in low for k in ("hip", "knee", "thigh", "calf")):
        return (max(base_kp, 180.0), max(base_kd, 8.0), 250.0)
    if any(k in low for k in ("ankle", "foot")):
        return (min(max(base_kp * 0.5, 40.0), 80.0), max(base_kd * 0.5, 3.0), 60.0)
    if any(k in low for k in ("shoulder", "elbow", "arm", "waist", "torso", "wrist")):
        return (min(max(base_kp * 0.7, 60.0), 120.0), max(base_kd * 0.6, 4.0), 100.0)
    return (base_kp, base_kd, 120.0)


def compile_clean_mjcf(
    source_xml_path: Path,
    output_dir: Path,
    *,
    slug: str,
    display_name: str,
    fix_inertia: bool = True,
    separate_visual_collision: bool = True,
    collision_mode: str = "primitive_capsule",
    exclude_self_contacts: bool = True,
    add_actuators: bool = True,
    actuator_type: str = "position",
    kp: float = 120.0,
    kd: float = 6.0,
    armature: float = 0.02,
    damping: float = 0.5,
    add_floor: bool = True,
    add_home_keyframe: bool = True,
    scale_factor: float = 1.0,
    shrink_ratio: float = 0.88,
) -> dict[str, Any]:
    """Deterministically compile any URDF/MJCF into a Menagerie-grade clean MJCF via ``MjSpec``."""
    import mujoco

    ensure_dir(output_dir)
    compiled_meshes_dir = ensure_dir(output_dir / "meshes")
    fixes_applied: list[str] = []

    # Pre-sanitize URDF/XML (fixes package://, DAE/GLB, zero inertial tags)
    sanitized_path, pre_notes, pre_meta = _sanitize_xml_or_urdf(
        source_xml_path,
        source_xml_path.parent.parent if source_xml_path.parent.name == "source" else source_xml_path.parent,
        compiled_meshes_dir,
        fix_zero_inertia_xml=fix_inertia,
    )
    fixes_applied.extend(pre_notes)

    # Capture BEFORE diagnostics (graceful if raw file couldn't compile before sanitation)
    before_audit: dict[str, Any] | None = None
    try:
        before_audit = inspect_asset_diagnostics(str(sanitized_path))
    except Exception as exc:
        before_audit = {"ok": False, "score": 0.0, "grade": "F", "rest_self_contact_count": -1, "error": str(exc)}

    # Load into MjSpec
    spec = mujoco.MjSpec.from_file(str(sanitized_path))
    spec.modelname = slug

    # Copy referenced mesh assets into compiled/meshes so clean XML is 100% portable
    copied_meshes = 0
    for mesh in spec.meshes:
        mfile = str(getattr(mesh, "file", "") or "").strip()
        if not mfile:
            continue
        src_cand = Path(mfile)
        if not src_cand.is_absolute():
            meshdir = str(getattr(spec, "meshdir", "") or "").strip()
            src_cand = (sanitized_path.parent / meshdir / mfile).resolve() if meshdir else (sanitized_path.parent / mfile).resolve()
        if not src_cand.is_file():
            found = _resolve_mesh_file(mfile, sanitized_path.parent, sanitized_path.parent)
            if found is not None:
                src_cand = found
        if src_cand.is_file():
            dst = compiled_meshes_dir / src_cand.name
            if not dst.exists() or dst.resolve() != src_cand.resolve():
                shutil.copy2(src_cand, dst)
            mesh.file = f"meshes/{src_cand.name}"
            copied_meshes += 1
        if abs(scale_factor - 1.0) > 1e-6:
            cur_scale = list(getattr(mesh, "scale", [1.0, 1.0, 1.0]))
            mesh.scale = [float(s) * float(scale_factor) for s in cur_scale]

    if copied_meshes > 0:
        spec.meshdir = ""
        fixes_applied.append(f"已扁平化并打包 {copied_meshes} 个网格至 compiled/meshes/")

    # Ensure sensible compiler & solver options
    spec.option.timestep = min(max(float(spec.option.timestep or 0.002), 0.0005), 0.005)
    spec.option.gravity = [0.0, 0.0, -9.81]

    # 1. Fix body inertias and joint dynamics
    def _spec_scalar(val: Any, default: float = 0.0) -> float:
        if val is None:
            return default
        if isinstance(val, (int, float)):
            return float(val) if math.isfinite(float(val)) else default
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return default
        v = float(arr[0])
        return v if math.isfinite(v) else default

    def _set_joint_damping(jnt: Any, val: float) -> None:
        cur = getattr(jnt, "damping", None)
        if isinstance(cur, (np.ndarray, list, tuple)):
            arr = np.asarray(cur, dtype=np.float64).copy()
            if arr.size > 0:
                arr[0] = float(val)
                jnt.damping = arr
                return
        jnt.damping = float(val)

    fixed_body_inertias = 0
    fixed_joint_dyn = 0
    for body in spec.bodies:
        if body.name == "world":
            continue
        if fix_inertia:
            mass = _spec_scalar(getattr(body, "mass", 0.0))
            inert = [float(v) for v in np.asarray(getattr(body, "inertia", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)]
            full_i = [float(v) for v in np.asarray(getattr(body, "fullinertia", [math.nan] * 6), dtype=np.float64).reshape(-1)]
            has_full = len(full_i) >= 3 and math.isfinite(full_i[0])
            if (not math.isfinite(mass)) or mass < 1e-4:
                body.mass = 0.1
                fixed_body_inertias += 1
            if has_full:
                if any((not math.isfinite(v)) or v < 1e-6 for v in full_i[:3]):
                    body.fullinertia = [math.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
                    body.inertia = [max(v if math.isfinite(v) else 0.0, 1e-4) for v in full_i[:3]]
                    fixed_body_inertias += 1
            elif any((not math.isfinite(v)) or v < 1e-6 for v in inert):
                body.fullinertia = [math.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
                body.inertia = [max(v if math.isfinite(v) else 0.0, 1e-4) for v in inert]
                fixed_body_inertias += 1
        for jnt in body.joints:
            jtype = int(jnt.type)
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                if _spec_scalar(getattr(jnt, "armature", 0.0)) <= 0.0 and armature > 0.0:
                    jnt.armature = float(armature)
                    fixed_joint_dyn += 1
                if _spec_scalar(getattr(jnt, "damping", 0.0)) <= 0.0 and damping > 0.0:
                    _set_joint_damping(jnt, float(damping))
                    fixed_joint_dyn += 1

    if fixed_body_inertias:
        fixes_applied.append(f"MjSpec 修复 {fixed_body_inertias} 处非法刚体质量/惯量")
    if fixed_joint_dyn:
        fixes_applied.append(f"注入关节数值稳定阻尼/转子惯量 (armature={armature}, damping={damping})")

    # 2. Separate visual (group=2, contype=0) vs collision (group=3, contype=1, condim=4)
    vis_col_count = 0
    capsule_count = 0
    coacd_count = 0
    coacd_available = _has_module("coacd")
    mesh_file_map: dict[str, Path] = {}
    for mesh in spec.meshes:
        mfile = str(getattr(mesh, "file", "") or "").strip()
        if mfile:
            p = (output_dir / mfile).resolve()
            if p.is_file():
                mesh_file_map[mesh.name] = p

    if separate_visual_collision:
        for body in spec.bodies:
            if body.name == "world":
                continue
            orig_geoms = list(body.geoms)
            has_col = any(int(g.contype) != 0 or int(g.conaffinity) != 0 for g in orig_geoms)
            for idx, g in enumerate(orig_geoms):
                is_mesh = int(g.type) == int(mujoco.mjtGeom.mjGEOM_MESH)
                is_colliding = int(g.contype) != 0 or int(g.conaffinity) != 0
                if not is_mesh:
                    if is_colliding:
                        g.condim = max(int(g.condim or 3), 4)
                    continue
                if not is_colliding and has_col:
                    # Pure visual mesh -> put cleanly in group=2
                    g.group = 2
                    continue

                # Mesh is currently acting as both visual and collision -> split!
                g.group = 2
                g.contype = 0
                g.conaffinity = 0
                vis_col_count += 1

                if collision_mode == "keep":
                    # Add a duplicate convex mesh collision in group=3
                    cg = body.add_geom()
                    cg.name = f"{g.name or f'{body.name}_g{idx}'}_col"
                    cg.type = mujoco.mjtGeom.mjGEOM_MESH
                    cg.meshname = g.meshname
                    cg.pos = list(g.pos)
                    cg.quat = list(g.quat)
                    cg.group = 3
                    cg.contype = 1
                    cg.conaffinity = 1
                    cg.condim = 4
                    cg.rgba = [0.2, 0.55, 0.9, 0.35]
                    continue

                mpath = mesh_file_map.get(g.meshname)
                used_coacd = False
                if collision_mode == "coacd" and coacd_available and mpath is not None:
                    try:
                        import coacd
                        import trimesh

                        tm = trimesh.load(str(mpath), force="mesh")
                        if tm is not None and len(tm.vertices) >= 4:
                            cm = coacd.Mesh(tm.vertices, tm.faces)
                            parts = coacd.run_coacd(cm, threshold=0.06, max_convex_hull=8)
                            for p_idx, (p_verts, p_faces) in enumerate(parts[:8]):
                                part_name = f"{g.meshname}_coacd_{p_idx}"
                                part_obj = compiled_meshes_dir / f"{part_name}.obj"
                                trimesh.Trimesh(vertices=p_verts, faces=p_faces).export(str(part_obj))
                                nm = spec.add_mesh()
                                nm.name = part_name
                                nm.file = f"meshes/{part_obj.name}"
                                if abs(scale_factor - 1.0) > 1e-6:
                                    nm.scale = [float(scale_factor)] * 3
                                cg = body.add_geom()
                                cg.name = f"{body.name}_coacd_{idx}_{p_idx}"
                                cg.type = mujoco.mjtGeom.mjGEOM_MESH
                                cg.meshname = part_name
                                cg.pos = list(g.pos)
                                cg.quat = list(g.quat)
                                cg.group = 3
                                cg.contype = 1
                                cg.conaffinity = 1
                                cg.condim = 4
                                cg.rgba = [0.15, 0.72, 0.52, 0.35]
                            used_coacd = True
                            coacd_count += 1
                    except Exception:
                        used_coacd = False

                if not used_coacd and mpath is not None:
                    # Fit slim primitive box/capsule from mesh bounding box
                    try:
                        import trimesh

                        tm = trimesh.load(str(mpath), force="mesh")
                        if tm is not None and hasattr(tm, "bounds"):
                            bounds = np.asarray(tm.bounds, dtype=np.float64) * float(scale_factor)
                            center = 0.5 * (bounds[0] + bounds[1])
                            half_ext = np.maximum(0.5 * (bounds[1] - bounds[0]) * float(shrink_ratio), 0.004)
                            cg = body.add_geom()
                            cg.name = f"{g.name or f'{body.name}_g{idx}'}_col"
                            cg.type = mujoco.mjtGeom.mjGEOM_BOX
                            cg.pos = [float(g.pos[k] + center[k]) for k in range(3)]
                            cg.quat = list(g.quat)
                            cg.size = [float(half_ext[0]), float(half_ext[1]), float(half_ext[2])]
                            cg.group = 3
                            cg.contype = 1
                            cg.conaffinity = 1
                            cg.condim = 4
                            cg.rgba = [0.15, 0.65, 0.9, 0.32]
                            capsule_count += 1
                            continue
                    except Exception:
                        pass
                    # Fallback if trimesh failed: keep convex mesh in group=3
                    cg = body.add_geom()
                    cg.name = f"{g.name or f'{body.name}_g{idx}'}_col"
                    cg.type = mujoco.mjtGeom.mjGEOM_MESH
                    cg.meshname = g.meshname
                    cg.pos = list(g.pos)
                    cg.quat = list(g.quat)
                    cg.group = 3
                    cg.contype = 1
                    cg.conaffinity = 1
                    cg.condim = 4

        if vis_col_count:
            fixes_applied.append(
                f"视觉/碰撞分流完成：{vis_col_count} 个视觉网格移至 group=2"
                + (f"，生成 {coacd_count} 组 CoACD 凸分解" if coacd_count else "")
                + (f"，拟合 {capsule_count} 个精简碰撞基元 (group=3, condim=4)" if capsule_count else "")
            )

    # 3. Ensure floor plane exists if requested
    has_floor = any(
        int(g.type) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        for g in spec.worldbody.geoms
    )
    if add_floor and not has_floor:
        fl = spec.worldbody.add_geom()
        fl.name = "floor"
        fl.type = mujoco.mjtGeom.mjGEOM_PLANE
        fl.size = [0.0, 0.0, 0.05]
        fl.condim = 4
        fl.friction = [0.9, 0.05, 0.005]
        fl.rgba = [0.88, 0.90, 0.93, 1.0]
        fixes_applied.append("自动补充标准物理地面 (condim=4)")

    # 4. Inject actuators for unactuated hinge/slide joints
    added_actuators = 0
    if add_actuators:
        existing_act_targets = {
            str(getattr(a, "target", "") or "")
            for a in spec.actuators
            if int(a.trntype) == int(mujoco.mjtTrn.mjTRN_JOINT)
        }
        for body in spec.bodies:
            if body.name == "world":
                continue
            for jnt in body.joints:
                if int(jnt.type) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    continue
                if not jnt.name or jnt.name in existing_act_targets:
                    continue
                j_kp, j_kd, j_force = _default_pd_for_joint(jnt.name, float(kp), float(kd))
                act = spec.add_actuator()
                act.name = f"{jnt.name}_act"
                act.trntype = mujoco.mjtTrn.mjTRN_JOINT
                act.target = jnt.name
                act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                act.forcerange = [-j_force, j_force]
                if actuator_type == "position":
                    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                    act.gainprm = [j_kp] + [0.0] * 9
                    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                    act.biasprm = [0.0, -j_kp, -j_kd] + [0.0] * 7
                    if bool(jnt.limited) and jnt.range[1] > jnt.range[0]:
                        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
                        act.ctrlrange = [float(jnt.range[0]), float(jnt.range[1])]
                else:
                    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                    act.gainprm = [1.0] + [0.0] * 9
                    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
                    act.ctrlrange = [-j_force, j_force]
                added_actuators += 1
        if added_actuators:
            fixes_applied.append(f"自动补全 {added_actuators} 个 {actuator_type} 关节执行器")

    # 5. Iterative compile -> detect resting self-collisions -> insert <contact><exclude>
    added_excludes = 0
    if exclude_self_contacts:
        tmp_model = spec.compile()
        tmp_data = mujoco.MjData(tmp_model)
        mujoco.mj_forward(tmp_model, tmp_data)
        existing_pairs = {
            tuple(sorted((str(ex.bodyname1), str(ex.bodyname2))))
            for ex in spec.excludes
        }
        seen_new: set[tuple[str, str]] = set()
        for i in range(int(tmp_data.ncon)):
            con = tmp_data.contact[i]
            b1 = int(tmp_model.geom_bodyid[int(con.geom1)])
            b2 = int(tmp_model.geom_bodyid[int(con.geom2)])
            if b1 == 0 or b2 == 0 or b1 == b2:
                continue
            bn1 = mujoco.mj_id2name(tmp_model, mujoco.mjtObj.mjOBJ_BODY, b1)
            bn2 = mujoco.mj_id2name(tmp_model, mujoco.mjtObj.mjOBJ_BODY, b2)
            if not bn1 or not bn2:
                continue
            pair = tuple(sorted((bn1, bn2)))
            if pair in existing_pairs or pair in seen_new:
                continue
            ex = spec.add_exclude()
            ex.name = f"exclude_{pair[0]}_{pair[1]}"[:60]
            ex.bodyname1 = pair[0]
            ex.bodyname2 = pair[1]
            seen_new.add(pair)
            added_excludes += 1
        if added_excludes:
            fixes_applied.append(f"自动排除 {added_excludes} 对静置自碰撞刚体 (<contact><exclude>)")

    # 6. Compute ground-aligned home keyframe if requested
    if add_home_keyframe and len(spec.keys) == 0:
        tmp_model = spec.compile()
        tmp_data = mujoco.MjData(tmp_model)
        mujoco.mj_forward(tmp_model, tmp_data)
        qpos0 = np.asarray(tmp_data.qpos, dtype=np.float64).copy()
        has_free = int(tmp_model.njnt) > 0 and int(tmp_model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
        if has_free and tmp_model.nq >= 7:
            # Find lowest non-floor geom Z
            min_z = math.inf
            for g in range(int(tmp_model.ngeom)):
                if int(tmp_model.geom_bodyid[g]) == 0:
                    continue
                r = float(tmp_model.geom_rbound[g])
                gz = float(tmp_data.geom_xpos[g, 2]) - (r if math.isfinite(r) else 0.0)
                if gz < min_z:
                    min_z = gz
            if math.isfinite(min_z) and abs(min_z) < 5.0:
                qpos0[2] = float(qpos0[2] - min_z + 0.005)
        key = spec.add_key()
        key.name = "home"
        key.qpos = qpos0.tolist()
        if int(tmp_model.nu) > 0:
            key.ctrl = [0.0] * int(tmp_model.nu)
        fixes_applied.append("自动生成贴地对齐的 home 关键帧")

    # Write final clean XML (MuJoCo 4.x requires spec.compile() before spec.to_file())
    clean_xml = output_dir / "robot_clean.xml"
    spec.compile()
    spec.to_file(str(clean_xml))

    # Verify compiled XML loads cleanly and audit AFTER
    after_audit = inspect_asset_diagnostics(str(clean_xml))

    # Cleanup temporary sanitized file
    if sanitized_path.name.startswith("_sanitized_") and sanitized_path.exists():
        try:
            sanitized_path.unlink()
        except OSError:
            pass

    return {
        "ok": True,
        "slug": slug,
        "model_id": f"custom:{slug}",
        "name": display_name,
        "clean_xml_path": str(clean_xml),
        "fixes_applied": fixes_applied,
        "before_audit": before_audit,
        "after_audit": after_audit,
        "pre_meta": pre_meta,
    }


def import_custom_robot(
    *,
    filename: str | None = None,
    file_bytes: bytes | None = None,
    xml_text: str | None = None,
    name: str | None = None,
    vendor: str = "User BYOR",
    auto_fix: bool = True,
    fix_options: dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Ingest a user-provided robot (.urdf, .xml, .zip, .mjz, .usd) into ``models/custom/<slug>/``."""
    if file_bytes is None and not (xml_text and xml_text.strip()):
        raise ValueError("请上传机器人模型文件（.urdf/.xml/.zip/.mjz/.usd）或提供 XML 文本")

    base_name = name or (Path(filename).stem if filename else "custom_robot")
    slug = sanitize_slug(base_name, fallback=f"robot_{int(time.time()) % 100000}")
    display_name = str(name or base_name).strip() or slug

    custom_root = ensure_dir(_custom_root(root_dir))
    asset_dir = (custom_root / slug).resolve()
    if asset_dir.parent != custom_root.resolve():
        raise ValueError(f"非法自定义模型标识: {slug!r}")
    source_dir = ensure_dir(asset_dir / "source")
    compiled_dir = ensure_dir(asset_dir / "compiled")

    # Clear previous source/compiled on re-import of same slug
    for sub in (source_dir, compiled_dir):
        if sub.exists():
            shutil.rmtree(sub)
        ensure_dir(sub)

    if file_bytes is not None:
        fname = Path(filename or "robot.xml").name
        ext = Path(fname).suffix.lower()
        if ext in (".zip", ".mjz"):
            _safe_extract_zip(file_bytes, source_dir)
            entry_file = _find_entry_model_file(source_dir)
        elif ext in _SUPPORTED_MODEL_EXTS:
            entry_file = source_dir / fname
            entry_file.write_bytes(file_bytes)
        else:
            raise ValueError(f"不支持的文件类型: {ext}（支持 .xml, .mjcf, .urdf, .zip, .mjz, .usd）")
    else:
        fname = Path(filename or f"{slug}.xml").name
        if Path(fname).suffix.lower() not in _SUPPORTED_MODEL_EXTS:
            fname = f"{slug}.xml"
        entry_file = source_dir / fname
        entry_file.write_text(str(xml_text), encoding="utf-8")

    opts = dict(fix_options or {})
    if auto_fix:
        compile_res = compile_clean_mjcf(
            entry_file,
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
        active_rel_path = Path(compile_res["clean_xml_path"]).resolve().relative_to(
            (Path(root_dir) if root_dir else ROOT_DIR).resolve()
        ).as_posix()
        audit_after = compile_res["after_audit"]
        fixes = compile_res["fixes_applied"]
        before_audit = compile_res["before_audit"]
    else:
        # Try direct inspection without auto-fix
        active_rel_path = entry_file.resolve().relative_to(
            (Path(root_dir) if root_dir else ROOT_DIR).resolve()
        ).as_posix()
        audit_after = inspect_asset_diagnostics(str(entry_file))
        before_audit = audit_after
        fixes = []

    manifest = {
        "slug": slug,
        "model_id": f"custom:{slug}",
        "name": display_name,
        "vendor": str(vendor or "User BYOR"),
        "category": "custom",
        "rel_path": active_rel_path,
        "source_entry": entry_file.relative_to(asset_dir).as_posix(),
        "license": "User-Provided",
        "notes": f"BYOR 导入 · 物理检查 {audit_after.get('score', 0)}/100 ({audit_after.get('grade', '?')})",
        "created_at": time.time(),
        "fixes_applied": fixes,
        "audit_summary": {
            "score": audit_after.get("score"),
            "grade": audit_after.get("grade"),
            "rest_self_contact_count": audit_after.get("rest_self_contact_count"),
            "stats": audit_after.get("stats"),
        },
    }
    (asset_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (asset_dir / "audit_report.json").write_text(
        json.dumps(audit_after, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    invalidate_model_desc_cache(f"custom:{slug}")

    return {
        "ok": True,
        "slug": slug,
        "model_id": f"custom:{slug}",
        "manifest": manifest,
        "fixes_applied": fixes,
        "before_audit": before_audit,
        "after_audit": audit_after,
    }


def list_custom_asset_records(*, root_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return metadata & last audit summary for all user-imported BYOR robots."""
    root = _custom_root(root_dir)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith(("_", ".")):
            continue
        mf = entry / "manifest.json"
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out.append(data)
        except Exception:
            continue
    return out


def delete_custom_robot(slug: str, *, root_dir: Path | None = None) -> dict[str, Any]:
    """Safely remove a user-imported custom robot workspace."""
    raw = str(slug or "").strip()
    if raw.startswith("custom:"):
        raw = raw[len("custom:") :]
    clean = sanitize_slug(raw, fallback="")
    if not clean or clean != raw:
        raise ValueError(f"非法自定义模型标识: {slug!r}")
    root = _custom_root(root_dir).resolve()
    target = (root / clean).resolve()
    if target.parent != root or not target.is_dir():
        raise FileNotFoundError(f"未找到自定义机器人: {clean}")
    shutil.rmtree(target)
    invalidate_model_desc_cache(f"custom:{clean}")
    return {"ok": True, "slug": clean, "model_id": f"custom:{clean}", "deleted": True}


def export_clean_asset_zip(
    model_id: str,
    *,
    exports_dir: Path | None = None,
    as_mjz: bool = False,
) -> dict[str, Any]:
    """Package a self-contained clean MJCF + meshes bundle (.zip or live.mujoco.org .mjz)."""
    spec = get_model_spec(model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"模型不存在或文件缺失: {model_id}")

    out_root = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    ext = "mjz" if as_mjz else "zip"
    safe_id = sanitize_slug(model_id.replace(":", "_"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    fname = f"asset_{safe_id}_{stamp}.{ext}"
    out_path = out_root / fname

    model_dir = spec.path.parent
    included: list[str] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(spec.path, spec.path.name)
        included.append(spec.path.name)
        for f in sorted(model_dir.rglob("*")):
            if not f.is_file() or f.resolve() == spec.path.resolve():
                continue
            if f.name.startswith(".") or f.suffix.lower() not in (".xml", ".stl", ".obj", ".msh", ".png", ".jpg", ".json"):
                continue
            rel = f.relative_to(model_dir).as_posix()
            zf.write(f, rel)
            included.append(rel)

    return {
        "ok": True,
        "model_id": model_id,
        "filename": fname,
        "path": str(out_path),
        "download_url": f"/api/exports/{fname}",
        "format": ext,
        "size_bytes": int(out_path.stat().st_size),
        "files": included,
    }
