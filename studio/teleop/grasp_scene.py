"""XHAND tabletop cube-grasping MuJoCo scene generator and physics stepper."""

from __future__ import annotations

import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from studio.core.config import EXPORTS_DIR, clamp
from studio.core.registry import MODEL_BY_ID
from studio.core.render import OffscreenRenderer, resolve_aspect_size, scene_bounds
from studio.core.studio_look import StudioLookConfig, apply_model_look, compute_studio_camera
from studio.core.video_export import VideoExporter, reveal_in_finder


@dataclass
class GraspObject:
    name: str
    shape: str
    pos: list[float]
    size: list[float] = field(default_factory=lambda: [0.022, 0.022, 0.022])

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": self.shape,
            "pos": [round(float(v), 4) for v in self.pos],
        }


@dataclass
class GraspSceneConfig:
    enabled: bool = False
    model_id: str = "robotera_xhand_right"


def _default_objects(side: str = "right") -> list[GraspObject]:
    sign = 1.0 if side == "right" else -1.0
    # Table top surface sits at z = 0.00; hand palm hovers over z = 0.035..0.115
    # facing +X (tilted forward-down), placing cube_red squarely in the opposition
    # grasp envelope between thumb and index/middle/ring fingers.
    return [
        GraspObject(name="cube_red", shape="box", pos=[0.066, 0.014 * sign, 0.022], size=[0.022, 0.022, 0.022]),
        GraspObject(name="cube_teal", shape="box", pos=[0.122, -0.058 * sign, 0.020], size=[0.020, 0.020, 0.020]),
        GraspObject(name="ball_cyan", shape="sphere", pos=[0.122, 0.074 * sign, 0.022], size=[0.022]),
    ]


DEFAULT_OBJECTS: tuple[GraspObject, ...] = tuple(_default_objects("right"))


def build_grasp_scene_model(model_id: str) -> tuple[Any, list[GraspObject]]:
    """Build a composite MuJoCo ``MjModel`` with hand + tabletop + graspable objects.

    Does not touch ``models/``; exports the URDF/MJCF to a temporary XML in memory
    and injects the physical table, freejoint objects, and PD position actuators.
    """
    import mujoco

    spec = MODEL_BY_ID.get(model_id)
    if spec is None or not spec.path.exists():
        raise KeyError(f"未知手部模型: {model_id}")

    side = "left" if "left" in model_id else "right"
    objects = _default_objects(side)

    base_model = mujoco.MjModel.from_xml_path(str(spec.path))
    with tempfile.TemporaryDirectory() as td:
        tmp_xml = Path(td) / "hand_base.xml"
        mujoco.mj_saveLastXML(str(tmp_xml), base_model)
        xml_text = tmp_xml.read_text(encoding="utf-8")

    root = ET.fromstring(xml_text)

    # Portable MJCFs store relative meshdir/assetdir paths relative to spec.path.parent;
    # resolve them in memory so from_xml_string() locates assets regardless of cwd.
    compiler_el = root.find("compiler")
    if compiler_el is not None:
        for attr in ("meshdir", "texturedir", "assetdir"):
            raw_dir = compiler_el.get(attr)
            if raw_dir and not Path(raw_dir).is_absolute():
                compiler_el.set(attr, str((spec.path.parent / raw_dir).resolve()))

    # Ensure gravity and stable elliptic friction-cone contact solver
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("iterations", "50")
    opt.set("solver", "Newton")
    opt.set("cone", "elliptic")
    opt.set("noslip_iterations", "3")
    opt.set("gravity", "0 0 -9.81")

    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    # Move hand elements into a movable wrist body above z = 0.00 tabletop.
    # Skip scene floor planes, lights, cameras, and free-floating props (e.g. shadow_hand's cube)
    # because MuJoCo forbids plane geoms and freejoints outside <worldbody>.
    def _is_non_hand_world_child(el: ET.Element) -> bool:
        if el.tag in ("light", "camera"):
            return True
        if el.tag == "geom" and str(el.get("type") or "").strip().lower() == "plane":
            return True
        if el.tag == "body":
            if el.find("freejoint") is not None:
                return True
            for j in el.findall("joint"):
                if str(j.get("type") or "").strip().lower() == "free":
                    return True
        return False

    existing_children = [c for c in list(worldbody) if not _is_non_hand_world_child(c)]
    for child in list(worldbody):
        worldbody.remove(child)

    is_xhand = "xhand" in model_id
    wrist_pos = "-0.062 0.0 0.066" if is_xhand else "0.0 0.0 0.05"
    wrist_euler = "0 1.00 0" if is_xhand else "0 0 0"
    wrist_body = ET.SubElement(
        worldbody,
        "body",
        {"name": "hand_wrist_base", "pos": wrist_pos, "euler": wrist_euler},
    )
    for tag, name, axis, rng in (
        ("slide", "wrist_x", "1 0 0", "-0.12 0.14"),
        ("slide", "wrist_y", "0 1 0", "-0.12 0.12"),
        ("slide", "wrist_z", "0 0 1", "-0.04 0.16"),
    ):
        ET.SubElement(
            wrist_body,
            "joint",
            {"name": name, "type": tag, "axis": axis, "limited": "true", "range": rng, "damping": "6.0"},
        )
    for child in existing_children:
        wrist_body.append(child)

    # Add lighting & tabletop (top surface cleanly at z = 0.000)
    ET.SubElement(
        worldbody,
        "light",
        {"directional": "true", "diffuse": "0.85 0.85 0.88", "pos": "0.2 -0.2 0.8", "dir": "-0.2 0.2 -1"},
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "grasp_table",
            "type": "box",
            "size": "0.32 0.32 0.015",
            "pos": "0.04 0.0 -0.015",
            "rgba": "0.17 0.20 0.25 1",
            "friction": "1.2 0.05 0.01",
            "condim": "4",
        },
    )

    # Add graspable physics objects resting squarely on z = 0.000
    obj_rgba = {
        "cube_red": "0.90 0.28 0.22 1",
        "cube_teal": "0.14 0.72 0.65 1",
        "ball_cyan": "0.24 0.74 0.94 1",
    }
    for obj in objects:
        b = ET.SubElement(
            worldbody,
            "body",
            {"name": obj.name, "pos": " ".join(f"{v:.4f}" for v in obj.pos)},
        )
        ET.SubElement(b, "freejoint", {"name": f"{obj.name}_free"})
        geom_attrib: dict[str, str] = {
            "name": f"{obj.name}_geom",
            "type": obj.shape,
            "size": " ".join(f"{v:.4f}" for v in obj.size),
            "rgba": obj_rgba.get(obj.name, "0.9 0.5 0.2 1"),
            "mass": "0.06",
            "friction": "1.6 0.08 0.02",
            "condim": "4",
            "solref": "0.008 1",
            "solimp": "0.95 0.99 0.001",
        }
        ET.SubElement(b, "geom", geom_attrib)

    # Build/ensure position actuators for wrist + all hand joints
    actuator_el = root.find("actuator")
    if actuator_el is None:
        actuator_el = ET.SubElement(root, "actuator")
    existing_act_joints = {
        a.get("joint") for a in actuator_el if a.get("joint")
    }
    for wj, rng in (
        ("wrist_x", "-0.12 0.14"),
        ("wrist_y", "-0.12 0.12"),
        ("wrist_z", "-0.04 0.16"),
    ):
        if wj not in existing_act_joints:
            ET.SubElement(
                actuator_el,
                "position",
                {"name": f"act_{wj}", "joint": wj, "kp": "140", "kv": "18", "ctrllimited": "true", "ctrlrange": rng},
            )
    for j_el in root.iter("joint"):
        jname = j_el.get("name")
        if not jname or jname in ("wrist_x", "wrist_y", "wrist_z") or jname.endswith("_free"):
            continue
        if jname in existing_act_joints:
            continue
        rng = j_el.get("range", "-3.14 3.14")
        ET.SubElement(
            actuator_el,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": "2.6",
                "kv": "0.35",
                "ctrllimited": "true",
                "ctrlrange": rng,
                "forcelimited": "true",
                "forcerange": "-1.2 1.2",
            },
        )

    composite_xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(composite_xml)
    return model, objects


class GraspSceneManager:
    """Manages the XHAND desktop grasping scene state, physics stepping, and MP4 export."""

    def __init__(self, look: StudioLookConfig | None = None) -> None:
        self.lock = threading.RLock()
        self._export_lock = threading.Lock()
        self.look = look if look is not None else StudioLookConfig()
        self.config = GraspSceneConfig()
        self.recording: bool = False
        self.objects: list[GraspObject] = _default_objects("right")
        self.contacts: int = 0
        self.finger_forces: dict[str, float] = {
            "thumb": 0.0, "index": 0.0, "mid": 0.0, "ring": 0.0, "pinky": 0.0, "palm": 0.0
        }
        self._geom_finger: dict[int, str] = {}
        self.model: Any = None
        self.data: Any = None
        self._hand_joint_names: list[str] = []
        self._joint_qadr: dict[str, int] = {}
        self._joint_act: dict[str, int] = {}
        self._obj_body_ids: dict[str, int] = {}
        self._obj_geom_ids: set[int] = set()
        self._hand_geom_ids: set[int] = set()
        self._wrist_target = np.zeros(3, dtype=float)
        self._gl_pool: ThreadPoolExecutor | None = None
        self._gl_renderer: OffscreenRenderer | None = None
        self._loaded_model_id: str | None = None

    def _ensure_scene_loaded(self, model_id: str | None = None) -> None:
        import mujoco

        target_mid = str(model_id or self.config.model_id)
        if self.model is not None and self._loaded_model_id == target_mid:
            self.config.model_id = target_mid
            return
        model, objs = build_grasp_scene_model(target_mid)
        apply_model_look(model, self.look, renderer=None)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        self.model = model
        self.data = data
        self.objects = objs
        self._loaded_model_id = target_mid
        self.config.model_id = target_mid
        self._joint_qadr = {}
        self._joint_act = {}
        for j in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jname:
                self._joint_qadr[jname] = int(model.jnt_qposadr[j])
        for a in range(model.nu):
            if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                jid = int(model.actuator_trnid[a, 0])
                jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                if jname:
                    self._joint_act[jname] = a

        self._obj_body_ids = {}
        self._obj_geom_ids = set()
        self._hand_geom_ids = set()
        self._geom_finger = {}
        obj_names = {o.name for o in objs}
        for o in objs:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, o.name)
            if bid >= 0:
                self._obj_body_ids[o.name] = bid
        table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "grasp_table")
        for g in range(model.ngeom):
            gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
            bid = int(model.geom_bodyid[g])
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            if bid in self._obj_body_ids.values():
                self._obj_geom_ids.add(g)
            elif g != table_gid and "table" not in gname:
                self._hand_geom_ids.add(g)
                joined = f"{gname} {bname}"
                for fkey, toks in (
                    ("thumb", ("thumb", "th")),
                    ("index", ("index", "ff")),
                    ("mid", ("mid", "mf")),
                    ("ring", ("ring", "rf")),
                    ("pinky", ("pinky", "lf")),
                ):
                    if any(t in joined for t in toks):
                        self._geom_finger[g] = fkey
                        break
                else:
                    self._geom_finger[g] = "palm"
        self._wrist_target = np.zeros(3, dtype=float)
        self.contacts = 0
        self.finger_forces = {"thumb": 0.0, "index": 0.0, "mid": 0.0, "ring": 0.0, "pinky": 0.0, "palm": 0.0}

    def set_enabled(self, enabled: bool, model_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            self.config.enabled = bool(enabled)
            if model_id:
                self.config.model_id = str(model_id)
            if self.config.enabled:
                self._ensure_scene_loaded(self.config.model_id)
                self._sync_objects_from_data()
            else:
                self.contacts = 0
            return self.status()

    def reset(self) -> dict[str, Any]:
        import mujoco

        with self.lock:
            if self.model is not None and self.data is not None:
                mujoco.mj_resetData(self.model, self.data)
                mujoco.mj_forward(self.model, self.data)
                self._wrist_target = np.zeros(3, dtype=float)
                self._sync_objects_from_data()
            else:
                side = "left" if "left" in self.config.model_id else "right"
                self.objects = _default_objects(side)
            self.contacts = 0
            return self.status()

    def set_wrist_target(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        with self.lock:
            self._wrist_target = np.array(
                [clamp(x, -0.10, 0.10), clamp(y, -0.10, 0.10), clamp(z, -0.05, 0.12)],
                dtype=float,
            )

    def step_with_retargeter(
        self,
        ret: Any,
        substeps: int = 8,
        wrist_offset: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        """Drive the grasp scene hand actuators with ``ret`` and step real physics."""
        import mujoco

        with self.lock:
            if not self.config.enabled:
                self.config.enabled = True
            self._ensure_scene_loaded(getattr(ret, "model_id", None) or self.config.model_id)
            if wrist_offset is not None:
                self.set_wrist_target(*wrist_offset)

            m, d = self.model, self.data
            joints = ret.norm_to_joints(ret._smoothed)
            for axis, val in joints.items():
                slot = ret.layout.slots.get(axis)
                if slot is None:
                    continue
                act = self._joint_act.get(slot.joint_name)
                if act is not None:
                    lo, hi = float(m.actuator_ctrlrange[act, 0]), float(m.actuator_ctrlrange[act, 1])
                    d.ctrl[act] = clamp(float(val), lo, hi)
            for idx, wj in enumerate(("wrist_x", "wrist_y", "wrist_z")):
                act = self._joint_act.get(wj)
                if act is not None:
                    lo, hi = float(m.actuator_ctrlrange[act, 0]), float(m.actuator_ctrlrange[act, 1])
                    d.ctrl[act] = clamp(float(self._wrist_target[idx]), lo, hi)

            peak_cnt = 0
            forces = {"thumb": 0.0, "index": 0.0, "mid": 0.0, "ring": 0.0, "pinky": 0.0, "palm": 0.0}
            c_force = np.zeros(6, dtype=float)
            for _ in range(max(1, int(substeps))):
                mujoco.mj_step(m, d)
                sub_cnt = 0
                for i in range(d.ncon):
                    con = d.contact[i]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    hand_g = g1 if (g1 in self._hand_geom_ids and g2 in self._obj_geom_ids) else (
                        g2 if (g2 in self._hand_geom_ids and g1 in self._obj_geom_ids) else -1
                    )
                    if hand_g >= 0:
                        sub_cnt += 1
                        mujoco.mj_contactForce(m, d, i, c_force)
                        fn = float(np.linalg.norm(c_force[:3]))
                        fkey = self._geom_finger.get(hand_g, "palm")
                        forces[fkey] = max(forces[fkey], fn)
                if sub_cnt > peak_cnt:
                    peak_cnt = sub_cnt
            self.contacts = int(peak_cnt)
            self.finger_forces = {k: round(float(v), 3) for k, v in forces.items()}
            self._sync_objects_from_data()
            return self.status()

    def _sync_objects_from_data(self) -> None:
        if self.data is None:
            return
        for obj in self.objects:
            bid = self._obj_body_ids.get(obj.name)
            if bid is not None:
                obj.pos = [float(v) for v in self.data.xpos[bid]]

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ok": True,
                "grasp_scene": self.config.enabled,
                "model_id": self.config.model_id,
                "objects": [o.as_dict() for o in self.objects],
                "grasp_contacts": int(self.contacts),
                "finger_forces": dict(self.finger_forces),
                "wrist_target": [round(float(v), 4) for v in self._wrist_target],
            }

    # ------------------------------------------------------------------
    # offscreen render & MP4 export
    # ------------------------------------------------------------------
    def _ensure_gl_pool(self) -> ThreadPoolExecutor:
        if self._gl_pool is None:
            self._gl_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grasp-gl")
        return self._gl_pool

    def _render_on_gl(
        self,
        model: Any,
        qpos: np.ndarray,
        width: int = 480,
        height: int = 360,
        aspect_ratio: str | None = None,
        look_override: StudioLookConfig | None = None,
        elapsed_sec: float = 0.0,
    ) -> np.ndarray:
        import mujoco

        active_look = look_override if look_override is not None else self.look
        if (
            self._gl_renderer is None
            or self._gl_renderer.model is not model
            or self._gl_renderer.width != int(width)
            or self._gl_renderer.height != int(height)
        ):
            if self._gl_renderer is not None:
                self._gl_renderer.close()
            self._gl_renderer = OffscreenRenderer(
                model,
                height=int(height),
                width=int(width),
                look=active_look,
                inject_floor_if_missing=False,
            )
        d = mujoco.MjData(model)
        d.qpos[:] = qpos
        mujoco.mj_forward(model, d)
        center, radius = scene_bounds(d, model)
        side_az = 225.0 if "left" in self.config.model_id else 132.0
        base_cam = {"azimuth": side_az, "elevation": -24.0, "distance_scale": 1.65, "pan": [0.0, 0.0]}
        lookat, az, el, dist_scale, _ = compute_studio_camera(
            active_look.camera_mode,
            base_cam,
            center,
            max(radius, 0.16),
            elapsed_sec,
            model=model,
            data=d,
            aspect_ratio=aspect_ratio,
        )
        return self._gl_renderer.render(
            d,
            center=lookat,
            radius=max(radius, 0.16),
            azimuth=az,
            elevation=el,
            distance_scale=dist_scale,
            look=active_look,
            inject_floor_if_missing=False,
        )

    def render_rgb(
        self,
        *,
        width: int = 480,
        height: int = 360,
        aspect_ratio: str | None = None,
        look_override: StudioLookConfig | None = None,
        elapsed_sec: float = 0.0,
    ) -> np.ndarray:
        with self.lock:
            self._ensure_scene_loaded(self.config.model_id)
            model = self.model
            qpos = self.data.qpos.copy()
        return self._ensure_gl_pool().submit(
            self._render_on_gl,
            model,
            qpos,
            width,
            height,
            aspect_ratio,
            look_override,
            elapsed_sec,
        ).result(timeout=8.0)

    def export_mp4(
        self,
        ret: Any,
        duration_sec: float = 5.0,
        fps: float = 24.0,
        exports_dir: Path | None = None,
        reveal_finder: bool = False,
        aspect_ratio: str = "16:9",
        camera_mode: str | None = None,
        visual_preset: str | None = None,
        color_scheme: str | None = None,
        material_override: bool | None = None,
    ) -> dict[str, Any]:
        """Record a synthetic grasp-and-lift demonstration clip to ``exports/hand_<ts>.mp4``."""
        from studio.core.config import finite_float
        from studio.retarget.hand_retarget import HandRetargeter
        from studio.teleop.synthetic_hand import SyntheticPose, pose_to_landmarks

        w, h = resolve_aspect_size(aspect_ratio)
        fps_val = finite_float(fps, "fps", lo=5.0, hi=60.0)
        dur = finite_float(duration_sec, "duration_sec", lo=0.5, hi=30.0)
        n_frames = max(2, int(round(dur * fps_val)))
        target_model_id = getattr(ret, "model_id", self.config.model_id)
        iso_ret = HandRetargeter(target_model_id, getattr(ret, "config", None))
        side = getattr(iso_ret, "side", "right")
        dt = 1.0 / fps_val

        with self._export_lock:
            exporter: VideoExporter | None = None
            try:
                with self.lock:
                    self.recording = True
                    self.set_enabled(True, model_id=target_model_id)
                    self.reset()
                    exp_look = self.look.copy().update(
                        visual_preset=visual_preset,
                        color_scheme=color_scheme,
                        material_override=material_override,
                        camera_mode=camera_mode,
                    )

                exporter = VideoExporter(
                    prefix="hand",
                    fps=fps_val,
                    exports_dir=exports_dir or EXPORTS_DIR,
                )
                t_now = time.monotonic()
                for i in range(n_frames):
                    phase = i / max(n_frames - 1, 1)
                    # 0..0.3: open approach, 0.3..0.65: close around cube_red, 0.65..0.85: lift, 0.85..1.0: release
                    if phase < 0.30:
                        flex = 0.1 * (phase / 0.30)
                        wz = -0.01 * (phase / 0.30)
                        wx = 0.015 * (phase / 0.30)
                    elif phase < 0.65:
                        k = (phase - 0.30) / 0.35
                        flex = 0.1 + 0.85 * k
                        wz = -0.01
                        wx = 0.015
                    elif phase < 0.85:
                        k = (phase - 0.65) / 0.20
                        flex = 0.95
                        wz = -0.01 + 0.06 * k
                        wx = 0.015
                    else:
                        k = (phase - 0.85) / 0.15
                        flex = 0.95 * (1.0 - k)
                        wz = 0.05 * (1.0 - k)
                        wx = 0.015 * (1.0 - k)

                    pose = SyntheticPose(
                        mcp1={f: 75.0 * flex for f in ("index", "mid", "ring", "pinky")},
                        pip={f: 80.0 * flex for f in ("index", "mid", "ring", "pinky")},
                        dip={f: 55.0 * flex for f in ("index", "mid", "ring", "pinky")},
                        thumb_opposition=0.8 * flex,
                        thumb_mcp1=45.0 * flex,
                        thumb_pip=50.0 * flex,
                    )
                    world = pose_to_landmarks(pose, side=side)
                    iso_ret.update(None, world_landmarks=world, side=side, timestamp=t_now + i / fps_val)
                    self.step_with_retargeter(iso_ret, substeps=6, wrist_offset=(wx, 0.0, wz))
                    rgb = self.render_rgb(
                        width=w,
                        height=h,
                        aspect_ratio=aspect_ratio,
                        look_override=exp_look,
                        elapsed_sec=i * dt,
                    )
                    exporter.write_frame(rgb)

                res = exporter.close()
                exporter = None
                if reveal_finder:
                    reveal_in_finder(res.path)
                out = res.as_dict()
                out.update({"aspect_ratio": aspect_ratio, **exp_look.as_dict()})
                return out
            finally:
                if exporter is not None:
                    try:
                        exporter.close()
                    except Exception:
                        pass
                with self.lock:
                    self.recording = False
                    if self.model is not None:
                        apply_model_look(self.model, self.look, renderer=None)

    def close(self) -> None:
        if self._gl_pool is not None:
            pool, self._gl_pool = self._gl_pool, None
            if self._gl_renderer is not None:
                r, self._gl_renderer = self._gl_renderer, None
                try:
                    pool.submit(r.close).result(timeout=2.0)
                except Exception:
                    pass
            pool.shutdown(wait=False)
