"""Central registry of verified URDF/MJCF simulation models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
}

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
        rel_path="generated/xhand1_pro_u_left_clean.urdf",
        source_repo="roboterax/xhand1-pro-u",
        source_url="https://github.com/roboterax/xhand1-pro-u",
        license_name="MIT",
        notes="官方 URDF V1.2（已将 package:// 重写为本地路径）",
    ),
    ModelSpec(
        model_id="robotera_xhand_right",
        name="星动纪元 XHAND1 Pro-U 右手",
        vendor="Robotera 星动纪元",
        category="robotera",
        rel_path="generated/xhand1_pro_u_right_clean.urdf",
        source_repo="roboterax/xhand1-pro-u",
        source_url="https://github.com/roboterax/xhand1-pro-u",
        license_name="MIT",
        notes="官方 URDF V1.2（已将 package:// 重写为本地路径）",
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
        license_name="MIT",
    ),
    ModelSpec(
        model_id="fourier_gr2",
        name="傅利叶 Fourier GR2",
        vendor="Fourier 傅利叶",
        category="humanoid",
        rel_path="generated/fourier_gr2_clean.xml",
        source_repo="FFTAI/Wiki-GRx-Models",
        source_url="https://github.com/FFTAI/Wiki-GRx-Models",
        license_name="MIT",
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
        license_name="Apache-2.0",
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
