"""MJCF augmentation loader for ``SimStudio`` (skybox, floor, ramp, ball pool)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from studio.core.config import LOG
from studio.core.studio_look import load_model_with_studio_skybox

BALL_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.93, 0.27, 0.24, 1.0),  # coral red
    (0.96, 0.52, 0.14, 1.0),  # vivid orange
    (0.94, 0.72, 0.12, 1.0),  # amber gold
    (0.18, 0.45, 0.94, 1.0),  # cobalt blue
)
BALL_POOL_SIZE = 4
BALL_PARK_Z = -8.0
RAMP_PARK_Z = -5.0


def load_augmented_model(xml_path: str | Path, robot_type: str, *, inject_balls: bool = False) -> Any:
    """Compile model with studio skybox, guaranteed collision floor, ramp, and optional ball pool.

    ``hand`` models stay untouched so dexterous hand rest self-contact tests
    (``ncon == 0``, ``nu == 20``) remain strictly clean.
    """
    import mujoco

    path_str = str(xml_path)
    if robot_type == "hand":
        return load_model_with_studio_skybox(path_str)

    try:
        spec = mujoco.MjSpec.from_file(path_str)
        # 1) Studio daylight skybox if missing
        has_sky = any(
            int(getattr(t, "type", -1)) == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX)
            for t in spec.textures
        )
        if not has_sky:
            tex = spec.add_texture()
            tex.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
            tex.rgb1 = [0.95, 0.96, 0.98]
            tex.rgb2 = [0.90, 0.92, 0.95]
            tex.width = 128
            tex.height = 768

        # 2) Guaranteed physical collision floor (e.g. star1, fourier_gr2)
        has_plane = any(
            int(getattr(g, "type", -1)) == int(mujoco.mjtGeom.mjGEOM_PLANE)
            for g in spec.geoms
        )
        if not has_plane:
            fg = spec.worldbody.add_geom()
            fg.name = "studio_floor"
            fg.type = mujoco.mjtGeom.mjGEOM_PLANE
            fg.size = [0.0, 0.0, 0.05]
            fg.rgba = [0.945, 0.950, 0.962, 1.0]
            fg.friction = [0.90, 0.005, 0.0001]
            fg.priority = 1

        # 3) Hideable static ramp body (0 joints -> never changes model.njnt)
        rb = spec.worldbody.add_body()
        rb.name = "obstacle_ramp_0"
        rb.pos = [0.0, 0.0, RAMP_PARK_Z]
        rg = rb.add_geom()
        rg.name = "obstacle_ramp_0_geom"
        rg.type = mujoco.mjtGeom.mjGEOM_BOX
        rg.size = [1.8, 1.8, 0.04]
        rg.rgba = [0.78, 0.82, 0.88, 1.0]
        rg.contype = 1
        rg.conaffinity = 1
        rg.priority = 1

        # 4) Parked pool of 4 freejoint softballs when enabled
        if inject_balls:
            ball_r = 0.12
            ball_m = 3.0
            ball_i = 0.4 * ball_m * (ball_r ** 2)
            park_qpos_ext: list[float] = []
            for idx in range(BALL_POOL_SIZE):
                px = -1.5 + idx * 1.0
                bb = spec.worldbody.add_body()
                bb.name = f"ball_proj_{idx}"
                bb.pos = [px, 0.0, BALL_PARK_Z]
                bb.mass = ball_m
                bb.inertia = [ball_i, ball_i, ball_i]
                bj = bb.add_freejoint()
                bj.name = f"ball_proj_{idx}_free"
                bg = bb.add_geom()
                bg.name = f"ball_proj_{idx}_geom"
                bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
                bg.size = [ball_r, 0.0, 0.0]
                bg.mass = ball_m
                bg.contype = 1
                bg.conaffinity = 1
                bg.friction = [0.60, 0.01, 0.001]
                bg.rgba = list(BALL_COLORS[idx % len(BALL_COLORS)])
                park_qpos_ext.extend([px, 0.0, BALL_PARK_Z, 1.0, 0.0, 0.0, 0.0])

            for key in spec.keys:
                if len(key.qpos) > 0:
                    key.qpos = list(key.qpos) + park_qpos_ext
                if len(key.qvel) > 0:
                    key.qvel = list(key.qvel) + [0.0] * (BALL_POOL_SIZE * 6)

        model = spec.compile()
    except Exception as exc:
        LOG.warning("场景增强编译回退 (%s): %s", xml_path, exc)
        model = load_model_with_studio_skybox(path_str)

    # Guarantee floor geoms take friction precedence (MuJoCo defaults to max() on equal priority)
    plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
    for g in range(int(model.ngeom)):
        if int(model.geom_type[g]) == plane_t:
            model.geom_priority[g] = 1
    return model
