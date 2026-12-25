"""Three.js 60fps scene manifest, binary mesh packer, and CPU-only frame exporter.

Extracts all 7 MuJoCo geom primitives + compiled triangle meshes directly from
``MjModel`` / ``MjData`` with zero external asset URLs and zero OpenGL calls.
"""

from __future__ import annotations

import base64
import gzip
import math
import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from .config import safe_float
from .studio_look import (
    COLOR_SCHEMES,
    VISUAL_PRESETS,
    StudioLookConfig,
    _is_excluded_env_geom,
    classify_robot_geom,
)

_MESH_CACHE_LOCK = threading.Lock()
_MESH_CACHE: OrderedDict[tuple[str, int, int, int], bytes] = OrderedDict()
_MESH_CACHE_MAX = 24

_GEOM_TYPE_NAMES: dict[int, str] = {}
_JOINT_TYPE_NAMES: dict[int, str] = {}


def _ensure_mujoco_maps() -> None:
    if _GEOM_TYPE_NAMES:
        return
    import mujoco

    _GEOM_TYPE_NAMES.update(
        {
            int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
            int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            int(mujoco.mjtGeom.mjGEOM_BOX): "box",
            int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
        }
    )
    _JOINT_TYPE_NAMES.update(
        {
            int(mujoco.mjtJoint.mjJNT_FREE): "free",
            int(mujoco.mjtJoint.mjJNT_BALL): "ball",
            int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
            int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
        }
    )


def classify_geom_roles(model: Any) -> list[str]:
    """Classify every geom in ``model`` into ``floor | prop | collision | visual``.

    Verified across all 21 registered models, including vendor models where
    ``group=0`` carries collision hulls and ``group=1/2`` carries visual meshes
    (``robotera_l7``, ``robotera_xbot_l``, ``fourier_gr2``, ``leap_hand``).
    """
    import mujoco

    plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
    ngeom = int(model.ngeom)
    vis_bodies: set[int] = {
        int(model.geom_bodyid[i])
        for i in range(ngeom)
        if int(model.geom_group[i]) in (1, 2) and int(model.geom_type[i]) != plane_t
    }

    roles: list[str] = []
    for i in range(ngeom):
        gt = int(model.geom_type[i])
        if gt == plane_t:
            roles.append("floor")
            continue
        bid = int(model.geom_bodyid[i])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith("ball_proj_") or bname.startswith("obstacle_ramp_"):
            roles.append("prop")
            continue
        grp = int(model.geom_group[i])
        if grp >= 3:
            roles.append("collision")
            continue
        if grp == 0 and bid in vis_bodies:
            roles.append("collision")
            continue
        roles.append("visual")
    return roles


def _resolve_geom_material(
    model: Any,
    geom_id: int,
    role: str,
    look: StudioLookConfig,
) -> tuple[list[float], float, float]:
    """Compute ``(rgba, metalness, roughness)`` honoring studio PBR look rules."""
    mat_id = int(model.geom_matid[geom_id])
    if mat_id >= 0:
        base_rgba = np.asarray(model.mat_rgba[mat_id], dtype=float).copy()
        spec = float(model.mat_specular[mat_id])
        shin = float(model.mat_shininess[mat_id])
        refl = float(model.mat_reflectance[mat_id])
    else:
        base_rgba = np.asarray(model.geom_rgba[geom_id], dtype=float).copy()
        spec = 0.35
        shin = 0.50
        refl = 0.0

    # Clamp alpha cleanly for visible geoms
    if base_rgba.shape[0] < 4:
        base_rgba = np.array([0.8, 0.8, 0.85, 1.0], dtype=float)
    preset = VISUAL_PRESETS.get(look.visual_preset, VISUAL_PRESETS["gallery_light"])
    scheme = COLOR_SCHEMES.get(look.color_scheme, COLOR_SCHEMES["star_titanium"])

    if role == "floor":
        if look.visual_preset != "classic_raw" and "floor_rgba" in preset:
            rgba = [float(c) for c in preset["floor_rgba"]]
            refl_p = float(preset.get("floor_reflectance", 0.09))
            return rgba, round(min(0.25, refl_p * 0.6), 3), round(max(0.30, 0.78 - refl_p * 0.9), 3)
        return [float(c) for c in base_rgba], 0.06, 0.72

    if role == "prop":
        # Preserve bright coral/orange/amber/cobalt projectile balls & ramp colors
        return [float(c) for c in base_rgba], 0.08, 0.36

    if _is_excluded_env_geom(model, geom_id):
        return [float(c) for c in base_rgba], 0.10, 0.45

    if look.material_override and look.visual_preset != "classic_raw":
        part = classify_robot_geom(model, geom_id, orig_rgba=base_rgba)
        mat_cfg = scheme.get(part, scheme["shell"])
        rgba = [float(c) for c in mat_cfg["rgba"]]
        if part == "shell":
            metal = 0.52 if look.color_scheme == "space_silver" else 0.14
            rough = 0.32 if look.color_scheme == "space_silver" else 0.38
        elif part == "joint":
            metal = 0.70
            rough = 0.30
        else:  # accent
            metal = 0.28
            rough = 0.28
        return rgba, metal, rough

    metal = float(np.clip(spec * 0.55 + refl * 0.45, 0.05, 0.85))
    rough = float(np.clip(1.0 - shin * 0.65, 0.18, 0.88))
    return [float(c) for c in base_rgba], metal, rough


def _compute_robot_bounds(model: Any, data: Any, roles: list[str]) -> dict[str, Any]:
    """Compute world-space bounding box & sphere of non-floor, non-prop geoms."""
    import mujoco

    mins = np.array([math.inf, math.inf, math.inf], dtype=float)
    maxs = np.array([-math.inf, -math.inf, -math.inf], dtype=float)
    mesh_t = int(mujoco.mjtGeom.mjGEOM_MESH)
    found = False
    for pass_roles in ({"visual"}, {"visual", "collision"}):
        for g in range(int(model.ngeom)):
            if roles[g] not in pass_roles:
                continue
            pos = np.asarray(data.geom_xpos[g], dtype=float)
            if not np.all(np.isfinite(pos)):
                continue
            if int(model.geom_type[g]) == mesh_t:
                r = float(model.geom_rbound[g])
            else:
                r = float(np.max(model.geom_size[g]))
            r = max(r, 0.01)
            mins = np.minimum(mins, pos - r)
            maxs = np.maximum(maxs, pos + r)
            found = True
        if found:
            break

    if not found or not (np.all(np.isfinite(mins)) and np.all(np.isfinite(maxs))):
        return {
            "center": [0.0, 0.0, 0.8],
            "radius": 1.0,
            "min": [-0.5, -0.5, 0.0],
            "max": [0.5, 0.5, 1.6],
        }
    center = 0.5 * (mins + maxs)
    radius = float(max(0.5 * np.linalg.norm(maxs - mins), 0.15))
    return {
        "center": [safe_float(v, 0.0, 4) for v in center],
        "radius": safe_float(radius, 1.0, 4),
        "min": [safe_float(v, 0.0, 4) for v in mins],
        "max": [safe_float(v, 0.0, 4) for v in maxs],
    }


def export_scene_manifest(
    model: Any,
    model_id: str,
    look_cfg: StudioLookConfig | None = None,
    data: Any = None,
    scene_epoch: int = 0,
) -> dict[str, Any]:
    """Export the full Three.js scene manifest for ``model``."""
    import mujoco

    _ensure_mujoco_maps()
    look = look_cfg if look_cfg is not None else StudioLookConfig()
    if data is None:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

    roles = classify_geom_roles(model)
    ngeom = int(model.ngeom)
    nmesh = int(model.nmesh)
    njnt = int(model.njnt)

    geoms: list[dict[str, Any]] = []
    for i in range(ngeom):
        gt = int(model.geom_type[i])
        gtype = _GEOM_TYPE_NAMES.get(gt, "box")
        bid = int(model.geom_bodyid[i])
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        role = roles[i]
        rgba, metalness, roughness = _resolve_geom_material(model, i, role, look)
        mesh_id = int(model.geom_dataid[i]) if gtype == "mesh" else -1
        geoms.append(
            {
                "id": i,
                "name": gname,
                "body_id": bid,
                "body_name": bname,
                "role": role,
                "group": int(model.geom_group[i]),
                "type": gtype,
                "size": [safe_float(v, 0.01, 6) for v in model.geom_size[i]],
                "mesh_id": mesh_id,
                "rgba": [safe_float(c, 1.0, 4) for c in rgba],
                "metalness": safe_float(metalness, 0.2, 3),
                "roughness": safe_float(roughness, 0.5, 3),
                "pos": [safe_float(v, 0.0, 5) for v in data.geom_xpos[i]],
                "mat": [safe_float(v, 0.0, 5) for v in data.geom_xmat[i]],
            }
        )

    meshes: list[dict[str, Any]] = []
    vert_cursor = 0
    face_cursor = 0
    for mid in range(nmesh):
        v_count = int(model.mesh_vertnum[mid])
        f_count = int(model.mesh_facenum[mid])
        mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh_{mid}"
        meshes.append(
            {
                "id": mid,
                "name": mname,
                "vert_offset": vert_cursor,
                "vert_count": v_count,
                "face_offset": face_cursor,
                "face_count": f_count,
            }
        )
        vert_cursor += v_count
        face_cursor += f_count

    verts_bytes = vert_cursor * 3 * 4
    faces_bytes = face_cursor * 3 * 4

    joints: list[dict[str, Any]] = []
    for j in range(njnt):
        jt = int(model.jnt_type[j])
        jtype = _JOINT_TYPE_NAMES.get(jt, "hinge")
        bid = int(model.jnt_bodyid[j])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        if bool(model.jnt_limited[j]):
            lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        else:
            lo, hi = (-3.14159, 3.14159) if jtype == "hinge" else (-1.0, 1.0)
        joints.append(
            {
                "id": j,
                "name": jname,
                "body_id": bid,
                "body_name": bname,
                "type": jtype,
                "limited": bool(model.jnt_limited[j]),
                "range": [safe_float(lo, -3.14159, 5), safe_float(hi, 3.14159, 5)],
                "qpos_adr": int(model.jnt_qposadr[j]),
                "dof_adr": int(model.jnt_dofadr[j]),
            }
        )

    from studio.assets.compiler import compute_inertia_ellipsoids

    return {
        "model_id": str(model_id),
        "ngeom": ngeom,
        "nbody": int(model.nbody),
        "njnt": njnt,
        "nmesh": nmesh,
        "scene_epoch": int(scene_epoch),
        "robot_bounds": _compute_robot_bounds(model, data, roles),
        "visual": look.as_dict(),
        "geoms": geoms,
        "meshes": meshes,
        "mesh_buffer": {
            "total_verts": vert_cursor,
            "total_faces": face_cursor,
            "verts_byte_length": verts_bytes,
            "faces_byte_offset": verts_bytes,
            "faces_byte_length": faces_bytes,
            "url": f"/api/sim/meshes/{model_id}.bin",
        },
        "joints": joints,
        "inertia_ellipsoids": compute_inertia_ellipsoids(model, data),
    }


def export_scene_meshes_bin(model: Any, model_id: str) -> bytes:
    """Pack all compiled meshes into gzip-compressed ``float32`` verts + ``uint32`` faces."""
    nmesh = int(model.nmesh)
    nvert = int(getattr(model, "nmeshvert", 0))
    nface = int(getattr(model, "nmeshface", 0))
    cache_key = (str(model_id), nmesh, nvert, nface)

    with _MESH_CACHE_LOCK:
        cached = _MESH_CACHE.get(cache_key)
        if cached is not None:
            _MESH_CACHE.move_to_end(cache_key)
            return cached

    if nmesh == 0:
        gz = gzip.compress(b"", compresslevel=6)
    else:
        vert_chunks: list[np.ndarray] = []
        face_chunks: list[np.ndarray] = []
        mesh_vert = model.mesh_vert
        mesh_face = model.mesh_face
        for mid in range(nmesh):
            va = int(model.mesh_vertadr[mid])
            vn = int(model.mesh_vertnum[mid])
            fa = int(model.mesh_faceadr[mid])
            fn = int(model.mesh_facenum[mid])
            if vn > 0:
                vert_chunks.append(np.ascontiguousarray(mesh_vert[va : va + vn], dtype="<f4"))
            if fn > 0:
                face_chunks.append(np.ascontiguousarray(mesh_face[fa : fa + fn], dtype="<u4"))

        raw_verts = b"".join(c.tobytes() for c in vert_chunks)
        raw_faces = b"".join(c.tobytes() for c in face_chunks)
        gz = gzip.compress(raw_verts + raw_faces, compresslevel=6)

    with _MESH_CACHE_LOCK:
        _MESH_CACHE[cache_key] = gz
        _MESH_CACHE.move_to_end(cache_key)
        while len(_MESH_CACHE) > _MESH_CACHE_MAX:
            _MESH_CACHE.popitem(last=False)
    return gz


def _classify_foot_side(body_name: str) -> str:
    low = body_name.lower()
    if any(tok in low for tok in ("left", "l_foot", "lfoot", "fl_", "rl_")):
        return "left"
    if any(tok in low for tok in ("right", "r_foot", "rfoot", "fr_", "rr_")):
        return "right"
    return "other"


def extract_3d_frame(studio: Any) -> dict[str, Any]:
    """Ultra-fast CPU-only (<1 ms) pose, contact, joint, and telemetry snapshot for Three.js."""
    import mujoco

    with studio.lock:
        m = studio.model
        d = studio.data
        mujoco.mj_subtreeVel(m, d)

        xpos_safe = np.nan_to_num(
            np.asarray(d.geom_xpos, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        xmat_safe = np.nan_to_num(
            np.asarray(d.geom_xmat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        xpos_b64 = base64.b64encode(
            np.ascontiguousarray(xpos_safe, dtype="<f4").tobytes()
        ).decode("ascii")
        xmat_b64 = base64.b64encode(
            np.ascontiguousarray(xmat_safe, dtype="<f4").tobytes()
        ).decode("ascii")

        root_bid = getattr(studio, "_wbc_root_bid", 1 if m.nbody > 1 else 0)
        if root_bid < 0 or root_bid >= m.nbody:
            root_bid = 1 if m.nbody > 1 else 0
        com_xyz = [safe_float(v, 0.0, 4) for v in d.subtree_com[root_bid]]
        com_vel_xyz = [safe_float(v, 0.0, 4) for v in d.subtree_linvel[root_bid]]

        # Active contacts (up to 24) + force-weighted Center of Pressure (CoP)
        contacts: list[dict[str, Any]] = []
        cop_num = np.zeros(2, dtype=float)
        cop_den = 0.0
        cf = np.zeros(6, dtype=np.float64)
        plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
        prop_ids = getattr(studio, "_prop_body_ids", set())

        ncon = min(int(d.ncon), 24)
        for i in range(ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 in prop_ids and b2 in prop_ids:
                continue
            mujoco.mj_contactForce(m, d, i, cf)
            R = np.asarray(con.frame, dtype=float).reshape(3, 3)
            # Contact force acting on geom2 in world frame; flip if geom2 is world/floor
            fw = R.T @ cf[:3]
            is_floor_1 = b1 == 0 or int(m.geom_type[g1]) == plane_t
            is_floor_2 = b2 == 0 or int(m.geom_type[g2]) == plane_t
            if is_floor_2 and not is_floor_1:
                fw = -fw
                other_b = b1
            else:
                other_b = b2
            normal_n = safe_float(max(0.0, float(cf[0])) if math.isfinite(float(cf[0])) else 0.0, 0.0, 2)
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or ""
            foot = _classify_foot_side(bname) if (is_floor_1 or is_floor_2) else "other"
            pos = [safe_float(v, 0.0, 4) for v in con.pos]
            contacts.append(
                {
                    "pos": pos,
                    "force": [safe_float(v, 0.0, 2) for v in fw],
                    "normal_n": normal_n,
                    "foot": foot,
                }
            )
            if (is_floor_1 or is_floor_2) and other_b not in prop_ids and normal_n > 1e-3:
                cpos = np.asarray(con.pos[:2], dtype=float)
                if np.all(np.isfinite(cpos)):
                    cop_num += cpos * normal_n
                    cop_den += normal_n

        cop_xyz: list[float] | None = (
            [safe_float(cop_num[0] / cop_den, 0.0, 4), safe_float(cop_num[1] / cop_den, 0.0, 4), 0.0]
            if cop_den > 1e-3 and np.all(np.isfinite(cop_num))
            else None
        )

        # Non-free robot joint states for 3D inspection & joint-axis overlay
        free_t = int(mujoco.mjtJoint.mjJNT_FREE)
        joint_states: list[dict[str, Any]] = []
        for j in range(int(m.njnt)):
            if int(m.jnt_type[j]) == free_t:
                continue
            bid = int(m.jnt_bodyid[j])
            if bid in prop_ids:
                continue
            jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            qadr = int(m.jnt_qposadr[j])
            dadr = int(m.jnt_dofadr[j])
            if bool(m.jnt_limited[j]):
                lo, hi = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])
            else:
                lo, hi = -3.14159, 3.14159
            torque = float(d.qfrc_actuator[dadr]) if dadr < d.qfrc_actuator.size else 0.0
            joint_states.append(
                {
                    "id": j,
                    "name": jname,
                    "body_id": bid,
                    "body_name": bname,
                    "anchor": [safe_float(v, 0.0, 4) for v in d.xanchor[j]],
                    "axis": [safe_float(v, 0.0, 4) for v in d.xaxis[j]],
                    "q": safe_float(d.qpos[qadr], 0.0, 5),
                    "lo": safe_float(lo, -3.14159, 4),
                    "hi": safe_float(hi, 3.14159, 4),
                    "torque": safe_float(torque, 0.0, 2),
                }
            )

        # Perturbation / push vector arrow state
        perturb_info = {"active": False, "pos": [0.0, 0.0, 0.0], "force": [0.0, 0.0, 0.0]}
        active_src = getattr(studio, "_perturb_state", None) or getattr(studio, "_push_state", None)
        if active_src is not None and safe_float(active_src.get("remaining_s", 0.0), 0.0) > 0.0:
            pbid = int(active_src.get("body_id", root_bid))
            if 0 <= pbid < m.nbody:
                perturb_info = {
                    "active": True,
                    "pos": [safe_float(v, 0.0, 4) for v in d.xpos[pbid]],
                    "force": [safe_float(v, 0.0, 2) for v in active_src.get("force", [0.0, 0.0, 0.0])],
                }

        telemetry = studio.telemetry()
        return {
            "t": time.time(),
            "model_id": studio.model_id,
            "scene_epoch": int(getattr(studio, "_scene_epoch", 0)),
            "ngeom": int(m.ngeom),
            "geom_xpos_b64": xpos_b64,
            "geom_xmat_b64": xmat_b64,
            "com_xyz": com_xyz,
            "com_vel_xyz": com_vel_xyz,
            "cop_xyz": cop_xyz,
            "contacts": contacts,
            "joint_states": joint_states,
            "perturb": perturb_info,
            "telemetry": telemetry,
        }


__all__ = [
    "classify_geom_roles",
    "export_scene_manifest",
    "export_scene_meshes_bin",
    "extract_3d_frame",
]
