"""Central registry of verified URDF/MJCF simulation models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    vendor: str
    category: str
    rel_path: str
    source_repo: str
    source_url: str
    license_name: str
    notes: str = ""

    @property
    def path(self) -> Path:
        return ROOT_DIR / self.rel_path


CATEGORY_LABELS: dict[str, str] = {
    "robotera": "星动纪元 Robotera 官方开源",
    "humanoid": "人形与双足机器人",
    "hand_arm": "灵巧手与操作臂",
    "quadruped_fun": "四足与飞行器模型",
    "custom": "自定义导入资产 (BYOR)",
}

CUSTOM_MODELS_DIR: Path = ROOT_DIR / "models" / "custom"

MODELS: tuple[ModelSpec, ...] = (
    # --- 星动纪元 Robotera ---
    ModelSpec(
        model_id="robotera_l7",
        name="星动纪元 L7 (29-DoF 人形)",
        vendor="Robotera 星动纪元",
        category="robotera",
        rel_path="models/robotera/l7/l7_29dof_neck_fixed.xml",
        source_repo="roboterax/humanoid-lab",
        source_url="https://github.com/roboterax/humanoid-lab",
        license_name="Apache-2.0",
        notes="官方 deploy MJCF 模型，含全身 29 自由度及完整 STL 网格",
    ),
    ModelSpec(
        model_id="robotera_star1",
        name="星动纪元 STAR1 (55-DoF 含手人形)",
        vendor="Robotera 星动纪元",
        category="robotera",
        rel_path="generated/star1_clean.urdf",
        source_repo="roboterax/models",
        source_url="https://github.com/roboterax/models",
        license_name="BSD-3-Clause",
        notes="官方 STAR1 (l3_with_hand_fixedpin_xml.urdf) 预处理版，含双臂与双手 55 自由度",
    ),
    ModelSpec(
        model_id="robotera_xbot_l",
        name="星动纪元 XBot-L (全尺寸双足)",
        vendor="Robotera 星动纪元",
        category="robotera",
        rel_path="generated/xbot_l_clean.xml",
        source_repo="roboterax/humanoid-gym",
        source_url="https://github.com/roboterax/humanoid-gym",
        license_name="BSD-3-Clause",
        notes="适配 MuJoCo 4.x（移除已废弃的 sensornoise 属性）",
    ),
    ModelSpec(
        model_id="robotera_xhand_left",
        name="星动纪元 XHAND1 Pro-U 左手",
        vendor="Robotera 星动纪元",
        category="robotera",
        rel_path="generated/xhand1_pro_u_left_clean.xml",
        source_repo="roboterax/xhand1-pro-u",
        source_url="https://github.com/roboterax/xhand1-pro-u",
        license_name="MIT",
        notes="物理洁净 MJCF（独立视觉网格 + 非重叠胶囊碰撞体 + 20 伺服执行器 + 零自碰）",
    ),
    ModelSpec(
        model_id="robotera_xhand_right",
        name="星动纪元 XHAND1 Pro-U 右手",
        vendor="Robotera 星动纪元",
        category="robotera",
        rel_path="generated/xhand1_pro_u_right_clean.xml",
        source_repo="roboterax/xhand1-pro-u",
        source_url="https://github.com/roboterax/xhand1-pro-u",
        license_name="MIT",
        notes="物理洁净 MJCF（独立视觉网格 + 非重叠胶囊碰撞体 + 20 伺服执行器 + 零自碰）",
    ),
    # --- 人形与双足机器人 ---
    ModelSpec(
        model_id="unitree_g1",
        name="宇树 Unitree G1",
        vendor="Unitree 宇树科技",
        category="humanoid",
        rel_path="models/menagerie/unitree_g1/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1",
        license_name="BSD-3-Clause",
    ),
    ModelSpec(
        model_id="unitree_h1",
        name="宇树 Unitree H1",
        vendor="Unitree 宇树科技",
        category="humanoid",
        rel_path="models/menagerie/unitree_h1/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_h1",
        license_name="BSD-3-Clause",
    ),
    ModelSpec(
        model_id="booster_t1",
        name="加速进化 Booster T1",
        vendor="Booster Robotics 加速进化",
        category="humanoid",
        rel_path="models/menagerie/booster_t1/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/booster_t1",
        license_name="Apache-2.0",
    ),
    ModelSpec(
        model_id="fourier_n1",
        name="傅利叶 Fourier N1",
        vendor="Fourier 傅利叶",
        category="humanoid",
        rel_path="models/menagerie/fourier_n1/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/fourier_n1",
        license_name="Apache-2.0",
    ),
    ModelSpec(
        model_id="fourier_gr2",
        name="傅利叶 Fourier GR2",
        vendor="Fourier 傅利叶",
        category="humanoid",
        rel_path="generated/fourier_gr2_clean.xml",
        source_repo="FFTAI/Wiki-GRx-Models",
        source_url="https://github.com/FFTAI/Wiki-GRx-Models",
        license_name="GPL-3.0",
        notes="官方 gr2v3_8_7 MJCF（已修复上游重复 ../meshes/ 路径）",
    ),
    ModelSpec(
        model_id="agibot_x2",
        name="智元灵犀 AgiBot X2-Ultra",
        vendor="AgiBot 智元机器人",
        category="humanoid",
        rel_path="models/community_vendors/agibot_x2/scene.xml",
        source_repo="AgibotTech/agibot_x2_urdf",
        source_url="https://github.com/AgibotTech/agibot_x2_urdf",
        license_name="MulanPSL-2.0",
    ),
    ModelSpec(
        model_id="agility_cassie",
        name="Agility Cassie 双足",
        vendor="Agility Robotics",
        category="humanoid",
        rel_path="models/menagerie/agility_cassie/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/agility_cassie",
        license_name="BSD-3-Clause",
    ),
    # --- 灵巧手与操作臂 ---
    ModelSpec(
        model_id="shadow_hand",
        name="Shadow Dexterous Hand (右手)",
        vendor="Shadow Robot",
        category="hand_arm",
        rel_path="models/menagerie/shadow_hand/scene_right.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/shadow_hand",
        license_name="Apache-2.0",
    ),
    ModelSpec(
        model_id="allegro_hand",
        name="Wonik Allegro Hand (右手)",
        vendor="Wonik Robotics",
        category="hand_arm",
        rel_path="models/menagerie/wonik_allegro/scene_right.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/wonik_allegro",
        license_name="BSD-2-Clause",
    ),
    ModelSpec(
        model_id="leap_hand",
        name="LEAP Hand (右手)",
        vendor="CMU / LEAP",
        category="hand_arm",
        rel_path="models/menagerie/leap_hand/scene_right.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/leap_hand",
        license_name="MIT",
    ),
    ModelSpec(
        model_id="aloha",
        name="ALOHA 双臂操作工作站",
        vendor="Google DeepMind / Stanford",
        category="hand_arm",
        rel_path="models/menagerie/aloha/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha",
        license_name="BSD-3-Clause",
    ),
    ModelSpec(
        model_id="franka_panda",
        name="Franka Emika Panda 机械臂",
        vendor="Franka Robotics",
        category="hand_arm",
        rel_path="models/menagerie/franka_emika_panda/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda",
        license_name="Apache-2.0",
    ),
    # --- 四足与趣味模型 ---
    ModelSpec(
        model_id="unitree_go2",
        name="宇树 Unitree Go2 四足",
        vendor="Unitree 宇树科技",
        category="quadruped_fun",
        rel_path="models/menagerie/unitree_go2/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2",
        license_name="BSD-3-Clause",
    ),
    ModelSpec(
        model_id="spot",
        name="Boston Dynamics Spot 四足",
        vendor="Boston Dynamics",
        category="quadruped_fun",
        rel_path="models/menagerie/boston_dynamics_spot/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/boston_dynamics_spot",
        license_name="BSD-3-Clause",
    ),
    ModelSpec(
        model_id="anymal_c",
        name="ANYbotics ANYmal C 四足",
        vendor="ANYbotics",
        category="quadruped_fun",
        rel_path="models/menagerie/anybotics_anymal_c/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/anybotics_anymal_c",
        license_name="BSD-3-Clause",
    ),
    ModelSpec(
        model_id="crazyflie_2",
        name="Bitcraze Crazyflie 2 无人机",
        vendor="Bitcraze",
        category="quadruped_fun",
        rel_path="models/menagerie/bitcraze_crazyflie_2/scene.xml",
        source_repo="google-deepmind/mujoco_menagerie",
        source_url="https://github.com/google-deepmind/mujoco_menagerie/tree/main/bitcraze_crazyflie_2",
        license_name="MIT",
    ),
)

MODEL_BY_ID: dict[str, ModelSpec] = {m.model_id: m for m in MODELS}

BUILTIN_SANDBOX_MODEL_ID = "mujolab_sandbox_biped"
BUILTIN_SANDBOX_SPEC = ModelSpec(
    model_id=BUILTIN_SANDBOX_MODEL_ID,
    name="MujoLab 内置双足沙盒 (21-DoF 零依赖)",
    vendor="MujoLab Built-in",
    category="humanoid",
    rel_path="models/builtin/mujolab_sandbox_biped.xml",
    source_repo="builtin",
    source_url="",
    license_name="MIT",
    notes="纯 MuJoCo 原语构建的 21 自由度双足人形，零外部网格依赖，支持冷启动即开即用与闭环物理平衡",
)

SHORT_CATEGORY_TITLES: dict[str, str] = {
    "robotera": "星动纪元",
    "humanoid": "人形双足",
    "hand_arm": "灵巧手与机械臂",
    "quadruped_fun": "四足与飞行器",
    "custom": "自定义资产",
}

MESH_SUFFIXES: frozenset[str] = frozenset({".stl", ".obj", ".dae", ".msh"})

#: Source asset directory under ``models/`` for models compiled into ``generated/``.
GENERATED_MODEL_SOURCE_DIRS: dict[str, str] = {
    "robotera_star1": "models/robotera/star1",
    "robotera_xbot_l": "models/robotera/xbot_l",
    "robotera_xhand_left": "models/robotera/xhand1_pro_u/xhand_left",
    "robotera_xhand_right": "models/robotera/xhand1_pro_u/xhand_right",
    "fourier_gr2": "models/community_vendors/fourier_gr2",
}

#: Prefix-to-upstream-source mapping matching ``UPSTREAM_SOURCES[i]["name"]`` in ``scripts/fetch_assets.py``.
_FETCH_SOURCE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("models/robotera/l7", "robotera_humanoid_lab"),
    ("models/robotera/star1", "robotera_models"),
    ("models/robotera/xbot_l", "robotera_humanoid_gym"),
    ("models/robotera/xhand1_pro_u", "robotera_xhand1_pro_u"),
    ("models/menagerie", "mujoco_menagerie"),
    ("models/community_vendors/fourier_gr2", "fourier_gr2"),
    ("models/community_vendors/agibot_x2", "agibot_x2"),
)

_MODEL_DESC_CACHE: dict[tuple[str, int, bool], dict[str, Any]] = {}
_MODEL_DESC_LOCK = threading.Lock()


def list_custom_models(root_dir: Path | None = None) -> tuple[ModelSpec, ...]:
    """Discover user-imported BYOR robots under ``models/custom/*/manifest.json``."""
    import json as _json

    base = Path(root_dir) if root_dir is not None else ROOT_DIR
    custom_dir = base / "models" / "custom"
    if not custom_dir.is_dir():
        return ()
    specs: list[ModelSpec] = []
    for entry in sorted(custom_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith(("_", ".")):
            continue
        mf = entry / "manifest.json"
        if not mf.is_file():
            continue
        try:
            meta = _json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        slug = str(meta.get("slug") or entry.name).strip()
        rel_path = str(meta.get("rel_path") or "").strip()
        if not slug or not rel_path:
            continue
        specs.append(
            ModelSpec(
                model_id=f"custom:{slug}",
                name=str(meta.get("name") or slug),
                vendor=str(meta.get("vendor") or "User BYOR"),
                category="custom",
                rel_path=rel_path,
                source_repo="local:byor",
                source_url="",
                license_name=str(meta.get("license") or "User-Provided"),
                notes=str(meta.get("notes") or "用户导入 BYOR 资产"),
            )
        )
    return tuple(specs)


def list_all_models(root_dir: Path | None = None) -> tuple[ModelSpec, ...]:
    """Return built-in 21 registry models plus any user-imported BYOR custom models."""
    return MODELS + list_custom_models(root_dir)


def get_model_spec(model_id: str, root_dir: Path | None = None) -> ModelSpec | None:
    """Resolve a model spec for built-in sandbox, 21 registered models, or ``custom:<slug>``."""
    if model_id == BUILTIN_SANDBOX_MODEL_ID:
        return BUILTIN_SANDBOX_SPEC
    found = MODEL_BY_ID.get(model_id)
    if found is not None:
        return found
    if str(model_id or "").startswith("custom:"):
        for spec in list_custom_models(root_dir):
            if spec.model_id == model_id:
                return spec
    return None


def model_fetch_source_name(spec: ModelSpec) -> str:
    """Map ``spec`` to its exact ``UPSTREAM_SOURCES[i]['name']`` in ``scripts/fetch_assets.py``."""
    if spec.model_id == BUILTIN_SANDBOX_MODEL_ID or spec.rel_path.startswith("models/builtin/"):
        return ""
    src_rel = GENERATED_MODEL_SOURCE_DIRS.get(spec.model_id, spec.rel_path).replace("\\", "/")
    for prefix, source_name in _FETCH_SOURCE_PREFIXES:
        if src_rel == prefix or src_rel.startswith(prefix + "/"):
            return source_name
    return ""


def model_mesh_dir(spec: ModelSpec, root_dir: Path | None = None) -> Path:
    """Return the directory expected to contain binary mesh files for ``spec``."""
    base = Path(root_dir) if root_dir is not None else ROOT_DIR
    rel_dir = GENERATED_MODEL_SOURCE_DIRS.get(spec.model_id)
    if rel_dir:
        return base / rel_dir
    return (base / spec.rel_path).parent


def has_mesh_assets(directory: Path) -> bool:
    """True when ``directory`` contains at least one binary 3D mesh file."""
    if not directory.is_dir():
        return False
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in MESH_SUFFIXES:
            return True
    return False


def model_asset_ready(spec: ModelSpec, root_dir: Path | None = None) -> bool:
    """True when the model XML/URDF exists and (for upstream models) mesh binaries exist."""
    base = Path(root_dir) if root_dir is not None else ROOT_DIR
    xml_path = base / spec.rel_path
    if spec.model_id == BUILTIN_SANDBOX_MODEL_ID:
        return xml_path.is_file() or BUILTIN_SANDBOX_SPEC.path.is_file()
    if spec.model_id.startswith("custom:"):
        return xml_path.is_file()
    return xml_path.is_file() and has_mesh_assets(model_mesh_dir(spec, base))


def invalidate_model_desc_cache(model_id: str | None = None) -> None:
    """Clear cached ``describe_model`` entries (all or for one ``model_id``)."""
    with _MODEL_DESC_LOCK:
        if model_id is None:
            _MODEL_DESC_CACHE.clear()
        else:
            for key in [k for k in _MODEL_DESC_CACHE if k[0] == model_id]:
                _MODEL_DESC_CACHE.pop(key, None)


def describe_model(spec: ModelSpec, *, category_title: str | None = None) -> dict[str, Any]:
    """Return UI/API metadata for ``spec``, including asset readiness and fetch source."""
    is_builtin = spec.model_id == BUILTIN_SANDBOX_MODEL_ID
    exists = spec.path.exists()
    ready = model_asset_ready(spec)
    mtime_ns = spec.path.stat().st_mtime_ns if exists else -1
    cache_key = (str(spec.model_id), int(mtime_ns), bool(ready))
    with _MODEL_DESC_LOCK:
        cached = _MODEL_DESC_CACHE.get(cache_key)
        if cached is not None:
            out = dict(cached)
            if category_title is not None:
                out["category_title"] = category_title
            return out

    cat_title = category_title or SHORT_CATEGORY_TITLES.get(
        spec.category, CATEGORY_LABELS.get(spec.category, spec.category)
    )
    entry: dict[str, Any] = {
        "id": spec.model_id,
        "name": spec.name,
        "category": spec.category,
        "category_title": cat_title,
        "vendor": spec.vendor,
        "dof": None,
        "nq": None,
        "nu": None,
        "description": spec.notes or f"{spec.vendor} · {spec.license_name}",
        "model_path": spec.rel_path,
        "source_url": spec.source_url,
        "license": spec.license_name,
        "exists": exists,
        "asset_ready": ready,
        "fetch_source": model_fetch_source_name(spec),
        "builtin": is_builtin,
    }
    if exists and ready:
        try:
            import mujoco

            model = mujoco.MjModel.from_xml_path(str(spec.path))
            entry["nq"] = int(model.nq)
            entry["nu"] = int(model.nu)
            entry["dof"] = int(model.nv)
            entry["nbody"] = int(model.nbody)
        except Exception as exc:  # pragma: no cover - broken asset
            entry["error"] = f"{type(exc).__name__}: {exc}"
    with _MODEL_DESC_LOCK:
        _MODEL_DESC_CACHE[cache_key] = dict(entry)
    return entry
