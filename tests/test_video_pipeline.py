"""Video pose extraction -> humanoid retargeting -> burn -> replay tests.

Runs the whole chain head-lessly on ``examples/sidestep_demo.mp4`` for all five
core humanoids and asserts the artefacts and both replay modes are sound.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from studio.retarget.video_retarget import (
    CORE_HUMANOIDS,
    HumanoidRetargeter,
    build_pose_track,
    build_trajectory,
    extract_pose_from_video,
    load_humanoid_layout,
    retarget_video,
)
from studio.sim.motion_library import (
    KEYFRAME_FILE,
    METADATA_FILE,
    TRAJECTORY_FILE,
    list_motions,
    load_metadata,
    load_trajectory,
    save_motion,
)
from studio.sim.motion_player import MotionReplayer, ReplayConfig, render_preview_frames, replay_headless

MPLOUD = ("I0000", "W0000", "INFO:", "WARNING:")


@pytest.fixture(scope="module")
def extraction(demo_video: Path):
    return extract_pose_from_video(demo_video)


def test_demo_video_detection_rate(extraction) -> None:
    assert extraction.frame_count > 60
    assert extraction.detection_rate >= 0.9, extraction.as_dict()
    assert extraction.source_fps > 0


def test_pose_track_resample_and_clean(extraction) -> None:
    track = build_pose_track(extraction)
    assert track.n_frames >= 60
    assert track.fps == pytest.approx(30.0, rel=1e-3)
    assert np.all(np.isfinite(track.world))
    assert np.all(np.isfinite(track.image))
    # hip centre in the image genuinely moves (a sidestep must translate)
    hip_x = (track.image[:, 23, 0] + track.image[:, 24, 0]) / 2
    assert float(hip_x.max() - hip_x.min()) > 0.03


@pytest.mark.parametrize("model_id", CORE_HUMANOIDS)
def test_retarget_joints_inside_ranges(model_id: str, extraction) -> None:
    track = build_pose_track(extraction)
    layout = load_humanoid_layout(model_id)
    result = HumanoidRetargeter(model_id, layout=layout).retarget(track)
    assert result.angles.shape[0] == track.n_frames
    assert result.joint_names
    assert np.all(np.isfinite(result.angles))
    for c, name in enumerate(result.joint_names):
        lo, hi = layout.ranges[layout.names[name]]
        assert np.all(result.angles[:, c] >= lo - 1e-6)
        assert np.all(result.angles[:, c] <= hi + 1e-6)
    assert np.all(np.isfinite(result.root_quat))
    norms = np.linalg.norm(result.root_quat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


@pytest.mark.parametrize("model_id", CORE_HUMANOIDS)
def test_burn_and_replay(model_id: str, extraction, tmp_motions: Path) -> None:
    track = build_pose_track(extraction)
    layout = load_humanoid_layout(model_id)
    result = HumanoidRetargeter(model_id, layout=layout).retarget(track)
    trajectory = build_trajectory(model_id, result, layout=layout, fps=track.fps)
    assert np.all(np.isfinite(trajectory.qpos))
    assert np.all(np.isfinite(trajectory.qvel))
    assert np.all(np.isfinite(trajectory.ctrl))
    meta = save_motion(result, trajectory, extraction, track, "sidestep demo", model_id,
                       layout.path, motions_dir=tmp_motions)

    target = tmp_motions / meta.motion_id
    for name in (TRAJECTORY_FILE, METADATA_FILE, KEYFRAME_FILE):
        assert (target / name).is_file(), f"缺少 {name}"
    data = load_trajectory(target)
    assert data["qpos"].shape[1] == layout.nq
    meta_json = json.loads((target / METADATA_FILE).read_text(encoding="utf-8"))
    for key in ("motion_id", "name", "model_id", "source_video", "source_fps", "target_fps",
                "frame_count", "duration", "joint_names", "joint_mapping", "created_at",
                "playback_mode"):
        assert key in meta_json, f"metadata 缺少 {key}"
    keyframe_xml = (target / KEYFRAME_FILE).read_text(encoding="utf-8")
    assert "<keyframe>" in keyframe_xml and "qpos=" in keyframe_xml
    # the keyframe fragment must be well-formed and carry nq-long qpos vectors
    import xml.etree.ElementTree as ET

    root = ET.fromstring(keyframe_xml.split("-->", 1)[-1].strip())
    assert root.tag == "keyframe"
    keys = root.findall("key")
    assert len(keys) >= 2
    for key in keys:
        values = [float(v) for v in key.get("qpos", "").split()]
        assert len(values) == layout.nq, f"keyframe {key.get('name')} 长度 {len(values)} != nq {layout.nq}"
        assert np.all(np.isfinite(values))

    kinematic = replay_headless(target, ReplayConfig(mode="kinematic"))
    assert kinematic.finite
    assert kinematic.frames == data["qpos"].shape[0]
    pd = replay_headless(target, ReplayConfig(mode="pd_control"))
    assert pd.finite
    assert pd.steps == data["qpos"].shape[0]


def test_kinematic_keeps_robot_upright(demo_video: Path, tmp_motions: Path) -> None:
    """The default replay must not tip the robot over."""
    ex = extract_pose_from_video(demo_video, max_frames=60)
    track = build_pose_track(ex)
    layout = load_humanoid_layout("robotera_l7")
    result = HumanoidRetargeter("robotera_l7", layout=layout).retarget(track)
    trajectory = build_trajectory("robotera_l7", result, layout=layout, fps=track.fps)
    meta = save_motion(result, trajectory, ex, track, "upright check", "robotera_l7",
                       layout.path, motions_dir=tmp_motions)
    stats = replay_headless(tmp_motions / meta.motion_id, ReplayConfig(mode="kinematic"))
    assert stats.min_trunk_z > 0.6, stats.as_dict()
    assert not stats.fell


def test_preview_render_and_listing(demo_video: Path, tmp_motions: Path) -> None:
    ex = extract_pose_from_video(demo_video, max_frames=30)
    track = build_pose_track(ex)
    layout = load_humanoid_layout("unitree_g1")
    result = HumanoidRetargeter("unitree_g1", layout=layout).retarget(track)
    trajectory = build_trajectory("unitree_g1", result, layout=layout, fps=track.fps)
    meta = save_motion(result, trajectory, ex, track, "preview check", "unitree_g1",
                       layout.path, motions_dir=tmp_motions)
    frames = render_preview_frames(tmp_motions / meta.motion_id, count=3, height=180, width=240)
    assert len(frames) == 3
    assert frames[0].shape == (180, 240, 3)
    items = list_motions(tmp_motions)
    assert [m["motion_id"] for m in items] == [meta.motion_id]


def test_sliding_window_replay_frames() -> None:
    """Replayer frame lookup is monotonic and clamped."""
    from studio.core.config import MOTIONS_DIR

    if not MOTIONS_DIR.exists() or not list_motions(MOTIONS_DIR):
        pytest.skip("motions/ 还没有烧录动作")
    meta = list_motions(MOTIONS_DIR)[0]
    rp = MotionReplayer(MOTIONS_DIR / meta["dir"], ReplayConfig(mode="kinematic"))
    duration = rp.total_duration()
    assert rp.frame_at_time(-1) == 0
    assert rp.frame_at_time(duration + 5) == rp.qpos.shape[0] - 1
