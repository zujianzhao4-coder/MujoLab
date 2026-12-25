"""Cross-robot mjlab (MuJoCo Warp + rsl_rl) task package scaffold generator.

Breaks the single-robot L7 lock-in by auto-generating complete, installable
``mujocolab/mjlab`` task packages (``EntityCfg``, ``ManagerBasedRlEnvCfg``,
``rsl_rl`` PPO config, and a pre-aligned MujoLab ``deploy_contract.yaml``)
for ANY of the 21 built-in robots or BYOR ``custom:<slug>`` robots.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Any

import yaml

from studio.assets.compiler import sanitize_slug
from studio.core.config import EXPORTS_DIR, ensure_dir
from studio.core.registry import get_model_spec
from studio.policy.contract import ObsTermSpec, PolicyContractSpec
from studio.sim.joint_semantics import group_for, parse_joint

VALID_SCAFFOLD_TASKS = ("velocity_flat", "velocity_rough", "motion_tracking")


def _inspect_robot_for_scaffold(model_id: str) -> dict[str, Any]:
    import mujoco

    spec = get_model_spec(model_id)
    if spec is None or not spec.path.is_file():
        raise FileNotFoundError(f"模型不存在或文件缺失: {model_id}")

    m = mujoco.MjModel.from_xml_path(str(spec.path))
    d = mujoco.MjData(m)
    if int(m.nkey) > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    else:
        mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)

    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    joints: list[dict[str, Any]] = []
    for j in range(int(m.njnt)):
        if int(m.jnt_type[j]) not in hinge_slide:
            continue
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        sem = parse_joint(jn)
        qadr = int(m.jnt_qposadr[j])
        lo = float(m.jnt_range[j, 0]) if bool(m.jnt_limited[j]) else -3.14
        hi = float(m.jnt_range[j, 1]) if bool(m.jnt_limited[j]) else 3.14
        kp, kd, effort = 120.0, 6.0, 150.0
        low = jn.lower()
        if any(k in low for k in ("hip", "knee", "thigh", "calf")):
            kp, kd, effort = 200.0, 10.0, 250.0
        elif any(k in low for k in ("ankle", "foot")):
            kp, kd, effort = 50.0, 4.0, 60.0
        elif any(k in low for k in ("finger", "thumb", "gripper")):
            kp, kd, effort = 20.0, 1.5, 15.0
        joints.append(
            {
                "name": jn,
                "group": group_for(sem),
                "default_q": round(float(d.qpos[qadr]), 4),
                "range": [round(lo, 4), round(hi, 4)],
                "kp": kp,
                "kd": kd,
                "effort": effort,
            }
        )

    foot_bodies: list[str] = []
    for b in range(1, int(m.nbody)):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if any(tok in bn.lower() for tok in ("ankle_roll", "foot", "calf", "toe")):
            foot_bodies.append(bn)

    has_free = int(m.njnt) > 0 and int(m.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    base_z = round(float(d.qpos[2]), 4) if (has_free and m.nq >= 3) else 0.0

    return {
        "spec": spec,
        "joints": joints,
        "foot_bodies": foot_bodies[:4],
        "has_free_root": has_free,
        "base_z": base_z,
        "nbody": int(m.nbody),
        "nv": int(m.nv),
        "nu": int(m.nu),
    }


def generate_mjlab_scaffold(
    *,
    model_id: str,
    task_type: str = "velocity_flat",
    package_name: str | None = None,
    num_envs: int = 4096,
    max_iterations: int = 500,
    sysid_dr_bounds: dict[str, Any] | None = None,
    exports_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a self-contained, installable ``mjlab`` (MuJoCo Warp + rsl_rl) task package zip."""
    task = str(task_type or "velocity_flat").strip().lower()
    if task not in VALID_SCAFFOLD_TASKS:
        raise ValueError(f"不支持的 mjlab 任务模板: {task}（可选: {', '.join(VALID_SCAFFOLD_TASKS)}）")

    info = _inspect_robot_for_scaffold(model_id)
    spec = info["spec"]
    joints = info["joints"]
    if not joints:
        raise ValueError(f"模型 {model_id} 无可控铰链/滑动关节，无法生成 mjlab 任务包")

    slug = sanitize_slug(package_name or f"mjlab_{model_id.replace(':', '_')}_{task}")
    task_id = f"Mjlab-{''.join(w.capitalize() for w in slug.split('_'))}"
    joint_names = [j["name"] for j in joints]
    default_q = [j["default_q"] for j in joints]
    kps = [j["kp"] for j in joints]
    kds = [j["kd"] for j in joints]
    dr = dict(sysid_dr_bounds or {})

    # 1. pyproject.toml with mjlab.tasks entry-point
    pyproject_toml = f"""[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "{slug}"
version = "0.1.0"
description = "Auto-generated mjlab (MuJoCo Warp) RL task package for {spec.name} ({model_id})"
requires-python = ">=3.11"
dependencies = [
    "mujoco>=3.3.0",
    "mjlab",
    "rsl-rl-lib",
]

[project.entry-points."mjlab.tasks"]
{slug} = "{slug}"
"""

    # 2. robot_constants.py (EntityCfg + BuiltinPositionActuatorCfg)
    joint_pos_dict_lines = "\n".join(f'            "{j["name"]}": {j["default_q"]},' for j in joints)
    robot_constants_py = f'''"""Auto-generated mjlab EntityCfg for {spec.name} ({model_id})."""

from __future__ import annotations

from pathlib import Path
import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import BuiltinPositionActuatorCfg

ROBOT_XML = Path(__file__).parent / "assets" / "{spec.path.name}"

JOINT_NAMES = {json.dumps(joint_names, indent=4)}
DEFAULT_DOF_POS = {json.dumps(default_q)}
DEFAULT_KPS = {json.dumps(kps)}
DEFAULT_KDS = {json.dumps(kds)}
FOOT_BODIES = {json.dumps(info["foot_bodies"])}


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(ROBOT_XML))


def get_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, {max(0.05, info["base_z"]) if info["has_free_root"] else 0.0}),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={{
{joint_pos_dict_lines}
            }},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    joint_names_expr=[".*"],
                    effort_limit={max(j["effort"] for j in joints)},
                    velocity_limit=18.0,
                    stiffness={round(sum(kps) / len(kps), 1)},
                    damping={round(sum(kds) / len(kds), 1)},
                ),
            ),
        ),
    )
'''

    # 3. env_cfgs.py (ManagerBasedRlEnvCfg + optional SysID ±2σ DR bounds)
    dr_comment = json.dumps(dr, ensure_ascii=False, indent=2) if dr else "{}"
    env_cfgs_py = f'''"""Auto-generated mjlab ManagerBasedRlEnvCfg ({task}) for {model_id}."""

from __future__ import annotations

from mjlab.tasks.velocity import make_velocity_env_cfg
from mjlab.tasks.velocity.env_cfgs import VelocityEnvCfg

from .robot_constants import get_robot_cfg

# Optional Real2Sim SysID ±2σ Domain Randomization bounds exported from MujoLab
SYSID_DR_BOUNDS = {dr_comment}


def make_env_cfg(*, play: bool = False) -> VelocityEnvCfg:
    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {{"robot": get_robot_cfg()}}
    cfg.scene.num_envs = 64 if play else {int(num_envs)}
    cfg.sim.dt = 0.005
    cfg.decimation = 4  # 50 Hz control policy
    if "{task}" == "velocity_rough" and hasattr(cfg.scene, "terrain"):
        cfg.scene.terrain.terrain_type = "generator"
    return cfg
'''

    # 4. rl_cfg.py & __init__.py
    rl_cfg_py = f'''"""RSL-RL PPO hyperparameters for {task_id}."""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


def make_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations={int(max_iterations)},
        save_interval=50,
        experiment_name="{slug}",
        policy=RslRlPpoActorCriticCfg(
            actor_hidden_dims=(256, 128, 64),
            critic_hidden_dims=(256, 128, 64),
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            learning_rate=1e-3,
            num_learning_epochs=5,
            num_mini_batches=4,
            gamma=0.99,
            lam=0.95,
            clip_param=0.2,
            entropy_coef=0.01,
        ),
    )
'''

    init_py = f'''"""Register {task_id} into mjlab's task registry."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import make_env_cfg
from .rl_cfg import make_rl_cfg

register_mjlab_task(
    task_id="{task_id}",
    env_cfg=make_env_cfg(play=False),
    play_env_cfg=make_env_cfg(play=True),
    rl_cfg=make_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
'''

    # 5. Pre-aligned MujoLab deploy_contract.yaml (drop trained ONNX right back into MujoLab!)
    contract = PolicyContractSpec(
        policy_id=slug,
        source_framework="mjlab",
        model_id=model_id,
        sim_dt=0.005,
        decimation=4,
        frame_stack=1,
        quat_order="wxyz",
        source_joint_names=joint_names,
        default_dof_pos=default_q,
        kp=kps,
        kd=kds,
        action_scale=0.25,
        observations=[
            ObsTermSpec("base_lin_vel", 1.0),
            ObsTermSpec("base_ang_vel", 0.25),
            ObsTermSpec("projected_gravity", 1.0),
            ObsTermSpec("cmd_vel", [1.0, 1.0, 1.0]),
            ObsTermSpec("joint_pos_rel", 1.0),
            ObsTermSpec("joint_vel", 0.05),
            ObsTermSpec("last_action", 1.0),
        ],
    )
    deploy_contract_yaml = contract.to_yaml()

    readme_md = f"""# {task_id} — MujoLab Auto-Generated `mjlab` (MuJoCo Warp) Package

- **Robot**: `{spec.name}` (`{model_id}`)
- **Task Template**: `{task}`
- **Joints**: `{len(joint_names)}` DoF · Control `50 Hz` (`dt=0.005`, `decimation=4`)
- **SysID DR Bounds**: `{"included" if dr else "default"}`

## Quick Start on any NVIDIA GPU Workstation / SSH Node

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
uv run train {task_id} --env.scene.num-envs {int(num_envs)}
```

## Verify Trained ONNX Back in MujoLab

Drop the exported `policy.onnx` + `deploy_contract.yaml` into MujoLab **策略 → 契约调试器**, or run headless CI:

```bash
mujolab verify --policy policy.onnx --contract deploy_contract.yaml
```
"""

    out_dir = ensure_dir(Path(exports_dir) if exports_dir else EXPORTS_DIR)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    fname = f"mjlab_scaffold_{slug}_{stamp}.zip"
    out_path = out_dir / fname

    files: list[str] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        text_files = {
            f"{slug}/pyproject.toml": pyproject_toml,
            f"{slug}/README.md": readme_md,
            f"{slug}/deploy_contract.yaml": deploy_contract_yaml,
            f"{slug}/{slug}/__init__.py": init_py,
            f"{slug}/{slug}/robot_constants.py": robot_constants_py,
            f"{slug}/{slug}/env_cfgs.py": env_cfgs_py,
            f"{slug}/{slug}/rl_cfg.py": rl_cfg_py,
        }
        for arc, content in text_files.items():
            zf.writestr(arc, content.encode("utf-8"))
            files.append(arc)
        # Bundle robot XML inside assets/
        xml_arc = f"{slug}/{slug}/assets/{spec.path.name}"
        zf.write(spec.path, xml_arc)
        files.append(xml_arc)

    return {
        "ok": True,
        "model_id": model_id,
        "task_type": task,
        "task_id": task_id,
        "package_name": slug,
        "joint_count": len(joint_names),
        "foot_bodies": info["foot_bodies"],
        "filename": fname,
        "path": str(out_path),
        "download_url": f"/api/exports/{fname}",
        "size_bytes": int(out_path.stat().st_size),
        "files": files,
        "deploy_contract_yaml": deploy_contract_yaml,
        "preview_entity_cfg": robot_constants_py[:1600],
    }
