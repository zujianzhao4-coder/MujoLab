# Open-Source Research Benchmarks & Design References

MujoLab v2.0 was designed by surveying state-of-the-art open-source robotics projects, tools, and community learning ecosystems on GitHub:

| Category | Reference Project / Author | Key Principle Adopted in Studio v2.0 |
| :--- | :--- | :--- |
| **Motion Retargeting** | [`YanjieZe/GMR`](https://github.com/YanjieZe/GMR) (Yanjie Ze, Stanford) | Two-stage anatomical bone-length scaling + Mink whole-body IK without subtracting initial frame posture; quantitative foot-skating & tracking-error auditing. |
| **Differential IK** | [`kevinzakka/mink`](https://github.com/kevinzakka/mink) (Kevin Zakka, DeepMind/Berkeley) | Task-space SE(3) QP-IK (`daqp`) with `ConfigurationLimit` & `PostureTask` for both offline motion baking and live interactive 3D end-effector dragging. |
| **Robot Assets & RL** | [`roboterax/humanoid-gym`](https://github.com/roboterax/humanoid-gym) & [`roboterax/xhand1-pro-u`](https://github.com/roboterax/xhand1-pro-u) | Official Robotera XBot-L Sim2Sim ONNX rollout conventions and XHand1 Pro-U kinematic specifications (rebuilt with clean primitive collisions). |
| **MJCF Standards & GPU RL** | [`google-deepmind/mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) & [`mujoco_playground`](https://github.com/google-deepmind/mujoco_playground) | Strict separation of visual meshes (`group=2, contype=0`) and slim primitive collision capsules (`group=3, contype=1, condim=4`) with explicit `<contact><exclude>` rules. |
| **3D Robotics UX** | [`nerfstudio-project/viser`](https://github.com/nerfstudio-project/viser) & [`mujocolab/mjviser`](https://github.com/mujocolab/mjviser) | Viewport-first ergonomic cockpit, non-intrusive HUD overlays, raycast body inspection, camera presets, and live MuJoCo visual debug toggles (contact forces, CoM, joint axes, collision hulls). |
| **Monocular 3D Pose** | [`open-mmlab/rtmlib`](https://github.com/Tau-J/rtmlib) (RTMW3D) & [`zju3dv/GVHMR`](https://github.com/zju3dv/GVHMR) | Pluggable 133-pt ONNX whole-body 3D pose estimation with primary-person locking alongside MediaPipe Heavy and cloud GVHMR `.npz` import. |
| **Dexterous Teleop** | [`dexsuite/dex-retargeting`](https://github.com/dexsuite/dex-retargeting) | Decoupled finger abduction (`mcp0`) vs flexion (`mcp1/pip/dip`) semantics and calibrated grasp-envelope tabletop contact evaluation (implemented natively on `numpy 1.26` to protect `mediapipe 0.10.21`). |
| **Embodied Learning & Datasets** | [`huggingface/lerobot`](https://github.com/huggingface/lerobot) & [`datawhalechina/every-embodied`](https://github.com/datawhalechina/every-embodied) | Standardized `.npz`/`.csv` episode trajectory export and structured theory-to-live-physics Embodied AI curriculum (`view-learn`). |
