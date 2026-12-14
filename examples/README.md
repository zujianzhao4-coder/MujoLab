# 示例视频与动作源说明

## `shanshenbu_original.mp4`
- **动作名称**：闪身步原版（北舞花鼓灯）
- **原视频来源**：`https://www.youtube.com/watch?v=nW9MFuXlhmc`
- **完整原片归档**：`assets/videos/raw_shanshenbu.mp4`（已由 `.gitignore` 忽略）
- **裁剪区间**：`[00:02.45, 00:09.65]`（`7.20s`，`1702×1288 @ 60fps`，`432` 帧，单人正面全身完整入镜，包含两次完整快速横向滑步急停）

## `sidestep_demo.mp4`
- **动作名称**：内置合成闪身步演示视频（单人正面全身）
- **用途**：用于无外部视频时的管线回归测试与基础功能演示

## `sample_smplx_sidestep.npz`
- **格式**：SMPL-X / GVHMR `.npz` 动作包示例
- **用途**：测试微分 IK（`mink` / `dls_ik`）直接重定向导入链路
