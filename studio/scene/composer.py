"""Declarative MjSpec scene, rough terrain, manipulation tabletop, and virtual camera composer."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from studio.assets.compiler import sanitize_slug
from studio.core.config import ROOT_DIR, ensure_dir
from studio.core.registry import CUSTOM_MODELS_DIR, get_model_spec, invalidate_model_desc_cache

#: Zero-external-mesh procedural SO-101-inspired 6-DoF tabletop manipulation & VLA sandbox
SO101_TABLETOP_XML = """<mujoco model="so101_tabletop_vla">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.32 0.32 0.35" specular="0.2 0.2 0.2"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.95 0.98" rgb2="0.87 0.90 0.94" width="512" height="512"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" roughness="0.8"/>
    <material name="table_mat" rgba="0.84 0.80 0.74 1" roughness="0.7"/>
    <material name="arm_base" rgba="0.18 0.22 0.28 1" roughness="0.4" metallic="0.3"/>
    <material name="arm_link" rgba="0.95 0.42 0.14 1" roughness="0.35" metallic="0.15"/>
    <material name="arm_joint" rgba="0.14 0.17 0.22 1" roughness="0.45" metallic="0.4"/>
    <material name="cube_red" rgba="0.86 0.22 0.24 1" roughness="0.4"/>
    <material name="cube_blue" rgba="0.16 0.46 0.88 1" roughness="0.4"/>
    <material name="bin_green" rgba="0.12 0.62 0.42 0.85" roughness="0.6"/>
  </asset>
  <worldbody>
    <light pos="0.6 -0.6 2.2" dir="-0.25 0.25 -1" diffuse="0.85 0.85 0.88"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="floor_mat" condim="4"/>
    <camera name="top" pos="0.38 0.0 1.48" xyaxes="0 -1 0 1 0 0" fovy="46"/>
    <camera name="front" pos="0.98 0.0 1.05" xyaxes="0 1 0 -0.45 0 0.89" fovy="45"/>
    <body name="worktable" pos="0.32 0.0 0.36">
      <geom name="table_top" type="box" size="0.42 0.48 0.02" pos="0 0 0.34" material="table_mat" condim="4" friction="0.9 0.05 0.005"/>
      <geom name="table_leg1" type="cylinder" size="0.025 0.34" pos="0.36 0.40 0" material="arm_base"/>
      <geom name="table_leg2" type="cylinder" size="0.025 0.34" pos="-0.36 0.40 0" material="arm_base"/>
      <geom name="table_leg3" type="cylinder" size="0.025 0.34" pos="0.36 -0.40 0" material="arm_base"/>
      <geom name="table_leg4" type="cylinder" size="0.025 0.34" pos="-0.36 -0.40 0" material="arm_base"/>
    </body>
    <body name="target_bin" pos="0.44 0.18 0.725">
      <geom name="bin_base" type="box" size="0.075 0.075 0.004" material="bin_green" contype="1" conaffinity="1"/>
      <geom name="bin_w1" type="box" size="0.075 0.005 0.022" pos="0 0.072 0.022" material="bin_green"/>
      <geom name="bin_w2" type="box" size="0.075 0.005 0.022" pos="0 -0.072 0.022" material="bin_green"/>
      <geom name="bin_w3" type="box" size="0.005 0.075 0.022" pos="0.072 0 0.022" material="bin_green"/>
      <geom name="bin_w4" type="box" size="0.005 0.075 0.022" pos="-0.072 0 0.022" material="bin_green"/>
      <site name="goal_site" pos="0 0 0.025" size="0.015" rgba="0.1 0.8 0.4 0.4"/>
    </body>
    <body name="so101_base" pos="0.05 0.0 0.72">
      <geom name="base_pedestal" type="cylinder" size="0.055 0.03" pos="0 0 0.03" material="arm_base"/>
      <body name="shoulder_pan_link" pos="0 0 0.06">
        <inertial pos="0 0 0.03" mass="0.35" diaginertia="0.0004 0.0004 0.0004"/>
        <joint name="shoulder_pan" type="hinge" axis="0 0 1" range="-2.4 2.4" damping="0.8" armature="0.02"/>
        <geom name="shoulder_hub" type="cylinder" size="0.038 0.032" pos="0 0 0.032" material="arm_joint"/>
        <body name="upper_arm_link" pos="0 0 0.064">
          <inertial pos="0 0 0.11" mass="0.42" diaginertia="0.0018 0.0018 0.0004"/>
          <joint name="shoulder_lift" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="0.8" armature="0.02"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0 0 0 0.22" size="0.022" material="arm_link"/>
          <body name="forearm_link" pos="0 0 0.22">
            <inertial pos="0 0 0.095" mass="0.32" diaginertia="0.0012 0.0012 0.0003"/>
            <joint name="elbow_flex" type="hinge" axis="0 1 0" range="-2.2 2.2" damping="0.6" armature="0.015"/>
            <geom name="elbow_hub" type="sphere" size="0.025" material="arm_joint"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0 0 0 0.19" size="0.018" material="arm_link"/>
            <body name="wrist_pitch_link" pos="0 0 0.19">
              <inertial pos="0 0 0.035" mass="0.18" diaginertia="0.0003 0.0003 0.0002"/>
              <joint name="wrist_flex" type="hinge" axis="0 1 0" range="-2.1 2.1" damping="0.4" armature="0.01"/>
              <geom name="wrist_geom" type="cylinder" size="0.018 0.028" pos="0 0 0.028" material="arm_joint"/>
              <body name="gripper_base" pos="0 0 0.056">
                <inertial pos="0 0 0.03" mass="0.16" diaginertia="0.0002 0.0002 0.0002"/>
                <joint name="wrist_roll" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="0.3" armature="0.008"/>
                <geom name="gripper_palm" type="box" size="0.018 0.032 0.018" pos="0 0 0.018" material="arm_base"/>
                <camera name="wrist" pos="0.038 0.0 0.02" xyaxes="0 -1 0 0.35 0 0.93" fovy="58"/>
                <site name="ee_site" pos="0 0 0.085" size="0.009" rgba="0.1 0.5 1.0 0.8"/>
                <body name="jaw_left" pos="0 0.022 0.036">
                  <inertial pos="0 0 0.028" mass="0.05" diaginertia="2e-5 2e-5 2e-5"/>
                  <joint name="gripper_left" type="slide" axis="0 -1 0" range="0.0 0.022" damping="0.4" armature="0.005"/>
                  <geom name="jaw_left_geom" type="box" size="0.008 0.006 0.032" pos="0 0 0.032" material="arm_link" condim="4" friction="1.4 0.05 0.005"/>
                </body>
                <body name="jaw_right" pos="0 -0.022 0.036">
                  <inertial pos="0 0 0.028" mass="0.05" diaginertia="2e-5 2e-5 2e-5"/>
                  <joint name="gripper_right" type="slide" axis="0 1 0" range="0.0 0.022" damping="0.4" armature="0.005"/>
                  <geom name="jaw_right_geom" type="box" size="0.008 0.006 0.032" pos="0 0 0.032" material="arm_link" condim="4" friction="1.4 0.05 0.005"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="obj_cube_red" pos="0.34 -0.06 0.742">
      <freejoint name="cube_red_free"/>
      <inertial pos="0 0 0" mass="0.06" diaginertia="1.8e-5 1.8e-5 1.8e-5"/>
      <geom name="cube_red_geom" type="box" size="0.021 0.021 0.021" material="cube_red" condim="4" friction="1.2 0.04 0.004"/>
    </body>
    <body name="obj_cube_blue" pos="0.42 -0.14 0.742">
      <freejoint name="cube_blue_free"/>
      <inertial pos="0 0 0" mass="0.06" diaginertia="1.8e-5 1.8e-5 1.8e-5"/>
      <geom name="cube_blue_geom" type="box" size="0.021 0.021 0.021" material="cube_blue" condim="4" friction="1.2 0.04 0.004"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_shoulder_pan" joint="shoulder_pan" kp="55" kv="5" ctrlrange="-2.4 2.4" forcerange="-25 25"/>
    <position name="act_shoulder_lift" joint="shoulder_lift" kp="65" kv="6" ctrlrange="-1.8 1.8" forcerange="-25 25"/>
    <position name="act_elbow_flex" joint="elbow_flex" kp="55" kv="5" ctrlrange="-2.2 2.2" forcerange="-20 20"/>
    <position name="act_wrist_flex" joint="wrist_flex" kp="35" kv="3" ctrlrange="-2.1 2.1" forcerange="-15 15"/>
    <position name="act_wrist_roll" joint="wrist_roll" kp="25" kv="2" ctrlrange="-2.8 2.8" forcerange="-10 10"/>
    <position name="act_gripper_left" joint="gripper_left" kp="80" kv="6" ctrlrange="0.0 0.022" forcerange="-12 12"/>
    <position name="act_gripper_right" joint="gripper_right" kp="80" kv="6" ctrlrange="0.0 0.022" forcerange="-12 12"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0.0 0.55 1.05 0.95 0.0 0.0 0.0  0.34 -0.06 0.742 1 0 0 0  0.42 -0.14 0.742 1 0 0 0" ctrl="0.0 0.55 1.05 0.95 0.0 0.0 0.0"/>
  </keyframe>
</mujoco>
"""


SCENE_PRESETS: dict[str, dict[str, Any]] = {
    "so101_tabletop": {
        "id": "so101_tabletop",
        "name": "SO-101 桌面抓取与 VLA 评测台",
        "category": "manipulation",
        "description": "零外部网格依赖的 6-DoF 机械臂 + 双指夹爪 + 彩色方块/收纳盒 + 俯拍/手腕双相机，开箱即录 LeRobot v3.0 与测 OpenPi/SmolVLA。",
        "cameras": ["top", "front", "wrist"],
        "objects": ["obj_cube_red", "obj_cube_blue", "target_bin"],
    },
    "stairs_course": {
        "id": "stairs_course",
        "name": "阶梯与爬坡地形 (Stairs)",
        "category": "locomotion",
        "description": "使用 MjSpec 在当前机器人前方自动生成 5 级标准台阶（高度 8cm）与着陆平台，并挂载俯视/侧视追踪相机。",
        "cameras": ["top_cam", "side_cam"],
        "objects": ["stair_1", "stair_2", "stair_3", "stair_4", "stair_5"],
    },
    "rough_cobble": {
        "id": "rough_cobble",
        "name": "崎岖碎石与起伏路面 (Rough Terrain)",
        "category": "locomotion",
        "description": "通过 MjSpec 生成随机起伏凸块与低矮路缘石，验证人形/四足策略在非平坦地形的落脚鲁棒性。",
        "cameras": ["top_cam", "side_cam"],
        "objects": ["cobble_field"],
    },
    "tabletop_manipulation": {
        "id": "tabletop_manipulation",
        "name": "通用机器人前向操作台 (Tabletop)",
        "category": "manipulation",
        "description": "在任意人形或机械臂前方挂载工作台、可抓取方块、目标托盘以及 top/ego 双虚拟相机传感器。",
        "cameras": ["top_cam", "ego_cam"],
        "objects": ["manip_table", "manip_cube_red", "manip_cube_blue", "manip_tray"],
    },
}


def list_scene_presets() -> list[dict[str, Any]]:
    return [dict(v) for v in SCENE_PRESETS.values()]


def ensure_so101_sandbox_model(*, root_dir: Path | None = None) -> dict[str, Any]:
    """Materialize the zero-mesh SO-101 manipulation sandbox as ``custom:so101_tabletop``."""
    base = Path(root_dir) if root_dir is not None else ROOT_DIR
    slug = "so101_tabletop"
    asset_dir = ensure_dir(base / "models" / "custom" / slug)
    compiled_dir = ensure_dir(asset_dir / "compiled")
    xml_path = compiled_dir / "robot_clean.xml"
    xml_path.write_text(SO101_TABLETOP_XML, encoding="utf-8")
    rel_path = xml_path.resolve().relative_to(base.resolve()).as_posix()
    manifest = {
        "slug": slug,
        "model_id": f"custom:{slug}",
        "name": "SO-101 桌面操作与 VLA 沙盒 (6-DoF + 夹爪 + 双相机)",
        "vendor": "MujoLab Built-in Scene",
        "category": "custom",
        "rel_path": rel_path,
        "source_entry": rel_path,
        "license": "MIT",
        "notes": "内置零网格依赖 SO-101 风格操作台，自带 top/front/wrist 虚拟相机、双色方块与收纳盒",
        "scene_preset": "so101_tabletop",
        "cameras": ["top", "front", "wrist"],
        "created_at": time.time(),
    }
    (asset_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    invalidate_model_desc_cache(f"custom:{slug}")
    return {
        "ok": True,
        "model_id": f"custom:{slug}",
        "xml_path": str(xml_path),
        "cameras": ["top", "front", "wrist"],
        "manifest": manifest,
    }


def compose_scene_mjcf(
    *,
    base_model_id: str,
    preset_id: str,
    scene_name: str | None = None,
    seed: int = 42,
    step_height_m: float = 0.08,
    num_steps: int = 5,
    table_height_m: float = 0.72,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Procedurally compose a terrain, tabletop, and multi-camera scene onto any robot via ``MjSpec``."""
    import mujoco

    if preset_id == "so101_tabletop":
        return ensure_so101_sandbox_model(root_dir=root_dir)

    spec_meta = get_model_spec(base_model_id, root_dir=root_dir)
    if spec_meta is None or not spec_meta.path.is_file():
        raise FileNotFoundError(f"基准模型不存在或未就绪: {base_model_id}")

    base_root = Path(root_dir) if root_dir is not None else ROOT_DIR
    mj_spec = mujoco.MjSpec.from_file(str(spec_meta.path))
    rng = np.random.default_rng(int(seed))
    added_cameras: list[str] = []
    added_objects: list[str] = []

    # Add standardized named cameras if absent
    existing_cams = {c.name for c in mj_spec.cameras}
    if "top_cam" not in existing_cams:
        cam = mj_spec.worldbody.add_camera()
        cam.name = "top_cam"
        cam.pos = [0.6, 0.0, 2.2]
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0]
        cam.fovy = 50.0
        added_cameras.append("top_cam")
    if "side_cam" not in existing_cams:
        cam = mj_spec.worldbody.add_camera()
        cam.name = "side_cam"
        cam.pos = [0.6, -2.0, 1.0]
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = [1.0, 0.0, 0.0, 0.0, 0.25, 0.96]
        cam.fovy = 45.0
        added_cameras.append("side_cam")

    if preset_id == "stairs_course":
        sh = max(0.03, min(0.22, float(step_height_m)))
        n_st = max(2, min(10, int(num_steps)))
        depth = 0.30
        width = 1.4
        start_x = 0.85
        for i in range(n_st):
            h = sh * (i + 1)
            g = mj_spec.worldbody.add_geom()
            g.name = f"stair_{i + 1}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = [start_x + i * depth + depth * 0.5, 0.0, h * 0.5]
            g.size = [depth * 0.5, width * 0.5, h * 0.5]
            g.rgba = [0.76 - 0.03 * i, 0.80 - 0.02 * i, 0.86, 1.0]
            g.condim = 4
            g.friction = [0.95, 0.05, 0.005]
            added_objects.append(g.name)
        # Landing platform
        plat = mj_spec.worldbody.add_geom()
        plat.name = "stair_landing"
        plat.type = mujoco.mjtGeom.mjGEOM_BOX
        plat_h = sh * n_st
        plat.pos = [start_x + n_st * depth + 0.6, 0.0, plat_h * 0.5]
        plat.size = [0.6, width * 0.5, plat_h * 0.5]
        plat.rgba = [0.68, 0.74, 0.82, 1.0]
        plat.condim = 4
        added_objects.append(plat.name)

    elif preset_id == "rough_cobble":
        # Procedural cobble/bump field ahead of robot
        for idx in range(28):
            bx = float(rng.uniform(0.55, 3.2))
            by = float(rng.uniform(-1.1, 1.1))
            bh = float(rng.uniform(0.015, 0.055))
            bw = float(rng.uniform(0.08, 0.20))
            bl = float(rng.uniform(0.08, 0.22))
            g = mj_spec.worldbody.add_geom()
            g.name = f"cobble_{idx:02d}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = [bx, by, bh * 0.5]
            g.size = [bl * 0.5, bw * 0.5, bh * 0.5]
            g.rgba = [0.72, 0.76, 0.81, 1.0]
            g.condim = 4
            g.friction = [0.85, 0.04, 0.004]
            added_objects.append(g.name)

    elif preset_id == "tabletop_manipulation":
        th = max(0.35, min(1.05, float(table_height_m)))
        tx = 0.58
        t_geom = mj_spec.worldbody.add_geom()
        t_geom.name = "manip_table"
        t_geom.type = mujoco.mjtGeom.mjGEOM_BOX
        t_geom.pos = [tx, 0.0, th * 0.5]
        t_geom.size = [0.28, 0.45, th * 0.5]
        t_geom.rgba = [0.85, 0.81, 0.76, 1.0]
        t_geom.condim = 4
        t_geom.friction = [0.9, 0.05, 0.005]
        added_objects.append("manip_table")

        # Add two graspable cubes with freejoints
        for cname, rgba, off_y in (
            ("manip_cube_red", [0.88, 0.24, 0.24, 1.0], -0.10),
            ("manip_cube_blue", [0.18, 0.48, 0.90, 1.0], 0.10),
        ):
            cb = mj_spec.worldbody.add_body()
            cb.name = cname
            cb.pos = [tx - 0.05 + float(rng.uniform(-0.04, 0.04)), off_y + float(rng.uniform(-0.04, 0.04)), th + 0.03]
            cb.mass = 0.08
            cb.inertia = [2e-5, 2e-5, 2e-5]
            fj = cb.add_freejoint()
            fj.name = f"{cname}_free"
            cg = cb.add_geom()
            cg.name = f"{cname}_geom"
            cg.type = mujoco.mjtGeom.mjGEOM_BOX
            cg.size = [0.024, 0.024, 0.024]
            cg.rgba = rgba
            cg.condim = 4
            cg.friction = [1.2, 0.04, 0.004]
            added_objects.append(cname)

        # Ego camera facing the table
        if "ego_cam" not in existing_cams:
            ec = mj_spec.worldbody.add_camera()
            ec.name = "ego_cam"
            ec.pos = [0.15, 0.0, th + 0.52]
            ec.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
            ec.alt.xyaxes = [0.0, -1.0, 0.0, 0.55, 0.0, 0.83]
            ec.fovy = 55.0
            added_cameras.append("ego_cam")
    else:
        raise ValueError(f"未知场景预设: {preset_id}")

    # Rewrite relative meshdir so composed scene under models/custom/<slug>/compiled/ resolves original meshes!
    slug = sanitize_slug(scene_name or f"scene_{base_model_id.replace(':', '_')}_{preset_id}")
    asset_dir = ensure_dir(base_root / "models" / "custom" / slug)
    compiled_dir = ensure_dir(asset_dir / "compiled")

    orig_meshdir = str(getattr(mj_spec, "meshdir", "") or "").strip()
    src_mesh_base = (spec_meta.path.parent / orig_meshdir).resolve() if orig_meshdir else spec_meta.path.parent.resolve()
    try:
        rel_meshdir = Path(src_mesh_base).relative_to(compiled_dir.resolve())
        mj_spec.meshdir = rel_meshdir.as_posix()
    except ValueError:
        import os

        mj_spec.meshdir = Path(os.path.relpath(src_mesh_base, compiled_dir.resolve())).as_posix()

    out_xml = compiled_dir / "robot_clean.xml"
    compiled_model = mj_spec.compile()
    mj_spec.to_file(str(out_xml))
    # Verify composed scene reloads cleanly from disk in MuJoCo 4.x
    compiled_model = mujoco.MjModel.from_xml_path(str(out_xml))
    all_cams = [
        mujoco.mj_id2name(compiled_model, mujoco.mjtObj.mjOBJ_CAMERA, c) or f"cam_{c}"
        for c in range(int(compiled_model.ncam))
    ]

    rel_path = out_xml.resolve().relative_to(base_root.resolve()).as_posix()
    disp_name = scene_name or f"{spec_meta.name} · {SCENE_PRESETS[preset_id]['name']}"
    manifest = {
        "slug": slug,
        "model_id": f"custom:{slug}",
        "name": disp_name,
        "vendor": f"Scene ({spec_meta.vendor})",
        "category": "custom",
        "rel_path": rel_path,
        "source_entry": spec_meta.rel_path,
        "license": spec_meta.license_name,
        "notes": f"MjSpec 组合场景 · {preset_id} · {len(all_cams)} 虚拟相机",
        "scene_preset": preset_id,
        "base_model_id": base_model_id,
        "cameras": all_cams,
        "objects": added_objects,
        "created_at": time.time(),
    }
    (asset_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    invalidate_model_desc_cache(f"custom:{slug}")
    return {
        "ok": True,
        "model_id": f"custom:{slug}",
        "name": disp_name,
        "xml_path": str(out_xml),
        "cameras": all_cams,
        "added_cameras": added_cameras,
        "added_objects": added_objects,
        "manifest": manifest,
    }
