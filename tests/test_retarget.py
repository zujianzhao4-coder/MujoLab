"""Hand retargeting unit tests (no camera, no GUI).

Covers the 3D hand-retargeting contract: joint-angle mapping for the three supported
hands, jnt_range legality, DIP coupling, exponential smoothing, calibration and
the "no camera -> simulated gesture" fallback.
"""

from __future__ import annotations

import numpy as np
import pytest

from studio.core.config import HandRetargetConfig
from studio.retarget.hand_model import CANONICAL_AXES, FINGERS, load_hand_layout
from studio.retarget.hand_retarget import HandRetargeter, extract_features
from studio.teleop.hand_tracker import HandTracker, TrackerConfig, probe_cameras
from studio.teleop.synthetic_hand import synthetic_hand_frame, synthetic_landmarks

HANDS = ("robotera_xhand_right", "robotera_xhand_left", "shadow_hand")


@pytest.mark.parametrize("model_id", HANDS)
def test_layout_maps_every_core_axis(model_id: str) -> None:
    layout = load_hand_layout(model_id)
    assert layout.nq > 0
    # thumb + four fingers + palm must all be bound for the three core hands
    for axis in ("thumb.mcp0", "thumb.mcp1", "thumb.pip", "palm"):
        assert axis in layout.slots, f"{model_id} 缺少 {axis}"
    for finger in FINGERS:
        for seg in ("mcp0", "mcp1", "pip"):
            assert f"{finger}.{seg}" in layout.slots, f"{model_id} 缺少 {finger}.{seg}"
    # every slot must reference a real joint inside its own range
    for axis, slot in layout.slots.items():
        assert slot.lo <= slot.hi
        assert 0.0 <= slot.neutral_frac <= 1.0


@pytest.mark.parametrize("model_id", HANDS)
@pytest.mark.parametrize("pose", ["open", "half", "fist", "pinch", "spread"])
def test_outputs_are_legal_and_finite(model_id: str, pose: str) -> None:
    layout = load_hand_layout(model_id)
    ret = HandRetargeter(model_id, HandRetargetConfig(), layout=layout)
    side = layout.side
    ret.calibrate(np.array([synthetic_landmarks("open", side) for _ in range(3)]))
    joints = None
    for _ in range(10):  # let the exponential filter settle
        joints = ret.update(None, world_landmarks=synthetic_landmarks(pose, side))
    assert joints, "retargeter returned no joints"
    for axis, value in joints.items():
        slot = layout.slots[axis]
        assert np.isfinite(value), f"{axis} is not finite"
        assert slot.lo - 1e-9 <= value <= slot.hi + 1e-9, f"{axis}={value} outside [{slot.lo}, {slot.hi}]"
    qpos = ret.qpos_from_norm()
    assert qpos.shape == (layout.nq,)
    assert np.all(np.isfinite(qpos))
    for axis, slot in layout.slots.items():
        assert slot.lo - 1e-9 <= qpos[slot.qpos_adr] <= slot.hi + 1e-9


@pytest.mark.parametrize("model_id", HANDS)
def test_dip_couples_with_pip(model_id: str) -> None:
    """ch.6 4.2: a model's independent dip joint must mirror the pip travel."""
    layout = load_hand_layout(model_id)
    if not any(f"{f}.dip" in layout.slots for f in FINGERS):
        pytest.skip(f"{model_id} 没有独立 dip 关节")
    ret = HandRetargeter(model_id, layout=layout)
    ret.calibrate(np.array([synthetic_landmarks("open", layout.side) for _ in range(3)]))
    for _ in range(15):
        ret.update(None, world_landmarks=synthetic_landmarks("fist", layout.side))
    state = ret.state()["joints"]
    for finger in FINGERS:
        if f"{finger}.dip" not in state:
            continue
        pip_travel = state[f"{finger}.pip"]["travel"]
        dip_travel = state[f"{finger}.dip"]["travel"]
        assert abs(pip_travel - dip_travel) < 1e-6, f"{finger}: pip={pip_travel} dip={dip_travel}"


def test_fist_is_more_flexed_than_open() -> None:
    layout = load_hand_layout("robotera_xhand_right")
    ret = HandRetargeter("robotera_xhand_right", layout=layout)
    ret.calibrate(np.array([synthetic_landmarks("open", "right") for _ in range(3)]))

    def flex(pose: str) -> float:
        for _ in range(15):
            ret.update(None, world_landmarks=synthetic_landmarks(pose, "right"))
        state = ret.state()["joints"]
        return float(np.mean([state[f"{f}.mcp1"]["travel"] for f in FINGERS]))

    open_flex = flex("open")
    fist_flex = flex("fist")
    assert open_flex < 0.2
    assert fist_flex > 0.6
    assert fist_flex > open_flex + 0.4


def test_exponential_smoothing_alpha_limits_step() -> None:
    layout = load_hand_layout("robotera_xhand_right")
    cfg = HandRetargetConfig(smoothing=0.25)
    ret = HandRetargeter("robotera_xhand_right", config=cfg, layout=layout)
    ret.calibrate(np.array([synthetic_landmarks("open", "right") for _ in range(3)]))
    for _ in range(10):
        ret.update(None, world_landmarks=synthetic_landmarks("open", "right"))
    before = ret.state()["joints"]["index.mcp1"]["travel"]
    ret.update(None, world_landmarks=synthetic_landmarks("fist", "right"))
    after = ret.state()["joints"]["index.mcp1"]["travel"]
    # one step of a 0.25-alpha filter can only move a fraction of the gap
    assert after - before < 0.35
    assert after > before


def test_mediapipe_guard_reports_missing_solutions(monkeypatch: pytest.MonkeyPatch) -> None:
    """A mediapipe without `.solutions` must raise a readable error, not AttributeError."""
    import studio.core.config as common

    class FakeMP:
        __version__ = "1.0.0"

    monkeypatch.setitem(sys_modules := __import__("sys").modules, "mediapipe", FakeMP())
    with pytest.raises(common.MediaPipeUnavailable) as exc:
        common.load_mediapipe()
    message = str(exc.value)
    assert "solutions" in message
    assert "0.10.21" in message
    monkeypatch.undo()


def test_features_are_physically_consistent() -> None:
    open_feat = extract_features(synthetic_landmarks("open", "right"), "right")
    fist_feat = extract_features(synthetic_landmarks("fist", "right"), "right")
    for finger in FINGERS:
        assert fist_feat.mcp1_deg[finger] > open_feat.mcp1_deg[finger]
        assert fist_feat.pip_deg[finger] > open_feat.pip_deg[finger]
    assert fist_feat.thumb_opposition > open_feat.thumb_opposition


def test_simulated_tracker_fallback_produces_frames() -> None:
    """No camera must not crash: the tracker still yields gesture frames."""
    tracker = HandTracker(TrackerConfig(mode="simulated", fps=30.0))
    try:
        status = tracker.start()
        assert status.running
        assert status.mode == "simulated"
        frames = tracker.frames(4, timeout=4.0)
        assert frames, "simulated tracker produced no frames"
        payload = frames[-1]
        assert payload["source"] == "simulated"
        assert payload["world_landmarks"] and len(payload["world_landmarks"]) == 21
        assert payload["landmarks"] and len(payload["landmarks"]) == 21
    finally:
        tracker.stop()
    assert not tracker.running


def test_camera_probe_returns_one_entry_per_device(monkeypatch) -> None:
    """Probe bookkeeping is exercised with a fake device.

    The real ``(0, 1, 2)`` scan used to run here; on this Mac device #2 is the
    owner's iPhone Continuity Camera, so touching real hardware from a test
    made the phone pop up a connection dialog on every run.
    """
    import cv2
    import numpy as np

    opened: list[int] = []

    class FakeCapture:
        def __init__(self, index: int) -> None:
            self.index = index

        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.full((32, 32, 3), 40, dtype=np.uint8)

        def release(self) -> None:
            return None

    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda index, backend=None: opened.append(int(index)) or FakeCapture(int(index)))
    results = probe_cameras((0, 1, 2))
    assert len(results) == 3
    for res in results:
        assert res.index in (0, 1, 2)
        assert res.usable == (res.opened and res.frame_ok and res.mean_luma >= 3.0)
        assert res.as_dict()["index"] == res.index
    assert opened == [0, 1, 2]


def test_synthetic_frame_stream_from_tracker_drives_retargeter() -> None:
    ret = HandRetargeter("shadow_hand")
    for i in range(20):
        frame = synthetic_hand_frame(i / 30.0, side="right")
        joints = ret.update(frame["landmarks"], frame["world_landmarks"])
        assert joints
        assert all(np.isfinite(list(joints.values())))


def test_poses_open_fist_pinch_distinct() -> None:
    layout = load_hand_layout("robotera_xhand_right")

    def settle(pose: str) -> dict[str, dict[str, float]]:
        ret = HandRetargeter("robotera_xhand_right", HandRetargetConfig(filter_preset="fast"), layout=layout)
        ret.calibrate(np.array([synthetic_landmarks("open", "right") for _ in range(3)]))
        for i in range(20):
            ret.update(None, world_landmarks=synthetic_landmarks(pose, "right"), dt=1.0 / 30.0)
        return ret.state()["joints"]

    s_open = settle("open")
    s_fist = settle("fist")
    s_pinch = settle("pinch")

    assert s_fist["index.mcp1"]["travel"] - s_open["index.mcp1"]["travel"] > 0.45
    assert s_fist["ring.pip"]["travel"] - s_open["ring.pip"]["travel"] > 0.45
    # pinch curls index + thumb significantly while keeping ring/pinky much less curled than fist
    assert s_pinch["index.pip"]["travel"] - s_open["index.pip"]["travel"] > 0.25
    assert s_fist["ring.mcp1"]["travel"] - s_pinch["ring.mcp1"]["travel"] > 0.35


@pytest.mark.parametrize("pose", ["open", "half", "fist", "pinch", "spread"])
def test_3d_scale_invariance_under_2x_world_landmarks(pose: str) -> None:
    """Scaling world_landmarks by 2x must change retargeted joint angles by < 0.05 rad."""
    layout = load_hand_layout("robotera_xhand_right")
    ret1 = HandRetargeter("robotera_xhand_right", HandRetargetConfig(filter_preset="fast"), layout=layout)
    ret2 = HandRetargeter("robotera_xhand_right", HandRetargetConfig(filter_preset="fast"), layout=layout)
    open_pts = synthetic_landmarks("open", "right")
    ret1.calibrate(np.array([open_pts for _ in range(3)]))
    ret2.calibrate(np.array([open_pts * 2.0 for _ in range(3)]))

    pts = synthetic_landmarks(pose, "right")
    j1 = ret1.update(None, world_landmarks=pts, dt=1.0 / 30.0)
    j2 = ret2.update(None, world_landmarks=pts * 2.0, dt=1.0 / 30.0)
    max_err = max(abs(j1[k] - j2[k]) for k in j1)
    assert max_err < 0.05, f"{pose}: 2x scale error {max_err} >= 0.05 rad"


def test_one_euro_filter_stationary_vs_step_and_presets() -> None:
    from studio.core.filters import HAND_FILTER_PRESETS, OneEuroFilter

    rng = np.random.default_rng(7)
    flt = OneEuroFilter(*HAND_FILTER_PRESETS["balanced"])
    stationary = [flt.filter(float(0.02 * rng.normal()), dt=1.0 / 30.0) for _ in range(60)]
    steady_std = float(np.std(stationary[15:]))
    assert steady_std < 0.012

    # Rapid step response must move far more in 3 frames than stationary jitter
    step_start = stationary[-1]
    step_vals = [flt.filter(1.0, dt=1.0 / 30.0) for _ in range(5)]
    assert step_vals[-1] - step_start > 0.45
    assert steady_std < 0.05 * (step_vals[-1] - step_start)

    # Preset responsiveness ordering: fast > balanced > smooth after 2 step frames
    responses = {}
    for name, (mc, beta) in HAND_FILTER_PRESETS.items():
        f = OneEuroFilter(mc, beta)
        f.filter(0.0, dt=1.0 / 30.0)
        f.filter(1.0, dt=1.0 / 30.0)
        responses[name] = f.filter(1.0, dt=1.0 / 30.0)
    assert responses["fast"] > responses["balanced"] > responses["smooth"]
