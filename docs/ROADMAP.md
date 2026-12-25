# Roadmap — MujoLab

## Completed (v2.0)
- [x] Menagerie-grade zero-self-contact XHand1 Pro-U MJCF & tabletop tactile grasp physics
- [x] Pluggable 3D video pose backends (`MediaPipe Heavy` + `RTMW3D ONNX`) + `skeleton_strip.png` diagnostics
- [x] GMR-style absolute anatomical bone-scaled Mink IK + anti-foot-skating lock + auto-front framing
- [x] Direct 3D viewport interaction: right-drag pan, raycast body picking, live physical perturbation, live Mink EE IK dragging, MuJoCo physics overlays
- [x] Research episode dataset export (`.npz` / `.csv`)
- [x] Precision Robotics Atelier UI (Dark/Light themes, 4-tab ergonomic cockpit, keyboard shortcuts)
- [x] Interactive Embodied AI Learning Lab (6 live-launched theory-to-physics curriculum modules)
- [x] Open-source governance, CI workflow, bilingual README & architecture docs

## Next Milestone (v2.1 — Research & Dataset Ecosystem)
- [ ] **LeRobot v2 Parquet/Video Dataset Exporter**: One-click export from teleop/IK demos directly into HuggingFace LeRobot v2 dataset directory format.
- [ ] **Real-Time Vectorized Hand Optimization (`SLSQP` / `pinocchio`-free fingertip IK)**: Match fingertip pinch distances in 3D space (inspired by `dex-retargeting`) while staying compatible with `numpy==1.26.4`.
- [ ] **Multi-View Camera Sync & Recording**: Simultaneous 3rd-person + wrist-mounted RGB-D virtual camera streams for VLA policy training data collection.
- [ ] **Bimanual Manipulation Lab**: Dual-arm ALOHA + XHand1 Pro-U tabletop bimanual pick-and-place scene.

## Future Horizon (v3.0 — WebGPU / WASM & GPU RL)
- [ ] **Client-Side 60Hz Interactive Viewport (`Viser` / MuJoCo WASM)**: Optional zero-latency browser WebGL/WebGPU scene graph streaming body poses (`xquat`/`xpos`) instead of JPEG frames.
- [ ] **MuJoCo Playground / MJX Local & Cloud Training Bridge**: Launch and monitor GPU-accelerated RL training runs directly from the Studio UI with live TensorBoard / reward curves.
- [ ] **VLA Policy Evaluation Sandbox**: Drop-in evaluation harness for OpenVLA / Pi0 / SmolVLA policies on standardized tabletop & humanoid benchmarks.
