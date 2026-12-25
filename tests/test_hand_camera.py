"""Camera / MediaPipe regressions for the macOS desktop app.

The owner's real-machine screenshots showed three failures that these tests pin
down for good:

* ``MediaPipeHandDetector.draw`` crashed with ``AttributeError`` on the first
  detected hand (``self._hands.HAND_CONNECTIONS`` does not exist);
* ``HandTracker.start("camera")`` silently fell back to simulated frames while
  the UI still claimed "摄像头跟随中";
* automatic camera selection blind-scanned device numbers and opened the
  iPhone Continuity Camera, making the phone ring on every start.

No test here touches real camera hardware: ``cv2.VideoCapture`` and the
AVFoundation enumeration are always faked, so running the suite can never wake
the owner's iPhone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from studio.teleop import hand_tracker as ht
from studio.teleop.hand_tracker import (
    CameraDevice,
    HandTracker,
    MediaPipeHandDetector,
    TrackerConfig,
    ensure_skip_auth_env,
    get_camera_auth_status,
    list_cameras,
    select_camera_index,
)

AUTHORIZED = {"status": 3, "name": "authorized", "label_zh": "已授权",
              "authorized": True, "not_determined": False, "avfoundation": True}


def _devices() -> list[CameraDevice]:
    return [
        CameraDevice(index=0, name="MacBook Pro相机", model_id="MacBook Pro相机",
                     unique_id="uid-mac", device_type=ht.BUILTIN_WIDE_TYPE, kind="builtin"),
        CameraDevice(index=1, name="Studio Display摄像头",
                     model_id="UVC Camera VendorID_1452 ProductID_4372",
                     unique_id="uid-uvc", device_type=ht.BUILTIN_WIDE_TYPE, kind="external"),
        CameraDevice(index=2, name="Demo iPhone 相机", model_id="iPhone-Continuity",
                     unique_id="uid-iphone", device_type=ht.EXTERNAL_TYPE, kind="continuity"),
    ]


class FakeCapture:
    """Minimal ``cv2.VideoCapture`` stand-in."""

    def __init__(self, index: int, opened: bool = True, luma: int = 60) -> None:
        self.index = index
        self.opened = opened
        self.luma = luma

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        if not self.opened:
            return False, None
        return True, np.full((48, 64, 3), self.luma, dtype=np.uint8)

    def set(self, *_args, **_kwargs) -> bool:
        return True

    def release(self) -> None:
        return None


@pytest.fixture()
def opened_indices(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record every device number OpenCV is asked to open."""
    opened: list[int] = []

    def fake_capture(index, backend=None):
        opened.append(int(index))
        return FakeCapture(int(index))

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", fake_capture)
    return opened


# --------------------------------------------------------------------------
# 1) the AttributeError that killed the capture thread
# --------------------------------------------------------------------------
class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


class _FakeHandLandmarks:
    def __init__(self) -> None:
        # 21 points spread over the frame so the skeleton really draws
        self.landmark = [
            _FakeLandmark(0.2 + 0.03 * i, 0.2 + 0.025 * (i % 5), 0.0) for i in range(21)
        ]


class _FakeResult:
    def __init__(self) -> None:
        self.multi_hand_landmarks = [_FakeHandLandmarks()]
        self.multi_hand_world_landmarks = None


def test_detector_uses_module_level_hand_connections() -> None:
    detector = MediaPipeHandDetector()
    try:
        assert detector.connections, "必须从 solutions.hands 模块取 HAND_CONNECTIONS"
        # the old broken expression, kept as an executable regression note
        with pytest.raises(AttributeError):
            _ = detector._hands.HAND_CONNECTIONS
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        drawn = detector.draw(frame, _FakeResult())
        assert drawn.shape == frame.shape
        assert int(drawn.sum()) > 0, "draw() 应真的画出骨架"
        assert int(frame.sum()) == 0, "draw() 不应修改输入帧"
        assert detector.draw(frame, None).shape == frame.shape
    finally:
        detector.close()


# --------------------------------------------------------------------------
# 2) explicit camera mode never pretends
# --------------------------------------------------------------------------
def test_camera_mode_fails_honestly_when_device_unavailable(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    import cv2

    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda index, backend=None: opened_indices.append(int(index))
                        or FakeCapture(int(index), opened=False))
    tracker = HandTracker(TrackerConfig(mode="camera"))
    status = tracker.start("camera")
    info = status.as_dict()
    assert info["running"] is False
    assert info["mode"] == "error"
    assert info["camera_ok"] is False
    assert info["reason"], "必须给出真实中文原因"
    assert info["auth_status"] == 3
    assert opened_indices, "至少应尝试过内置摄像头"
    assert 2 not in opened_indices, "绝不允许自动打开 iPhone 连续互通相机"
    assert tracker.frames(1, timeout=0.2) == []
    tracker.stop()


def test_auto_mode_degrades_with_explicit_fallback_flag(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    import cv2

    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda index, backend=None: opened_indices.append(int(index))
                        or FakeCapture(int(index), opened=False))
    tracker = HandTracker(TrackerConfig(mode="auto"))
    try:
        status = tracker.start("auto")
        assert status.running is True
        assert status.mode == "simulated"
        assert status.fallback is True
        assert 2 not in opened_indices
        assert tracker.frames(2, timeout=4.0)
    finally:
        tracker.stop()


def test_permission_denied_never_opens_a_device(monkeypatch: pytest.MonkeyPatch,
                                                opened_indices: list[int]) -> None:
    denied = {"status": 2, "name": "denied", "label_zh": "已拒绝", "authorized": False,
              "not_determined": False, "avfoundation": True}
    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(denied))
    tracker = HandTracker(TrackerConfig(mode="camera"))
    status = tracker.start("camera")
    assert status.mode == "error"
    assert status.running is False
    assert "未授权" in status.reason
    assert opened_indices == []
    tracker.stop()


# --------------------------------------------------------------------------
# 3) automatic selection prefers the built-in camera, never Continuity
# --------------------------------------------------------------------------
def test_select_camera_prefers_builtin_and_skips_continuity(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    monkeypatch.setattr(ht, "list_cameras", _devices)
    index, reason, probe, device = select_camera_index(None)
    assert index == 0
    assert device is not None and device.is_builtin
    assert opened_indices == [0], "内置摄像头可用时不应再碰其它设备"
    assert "MacBook" in reason
    assert probe and probe[0].usable


def test_select_camera_falls_back_to_external_uvc(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    monkeypatch.setattr(ht, "list_cameras", _devices)
    import cv2

    calls: list[int] = []

    def fake_capture(index, backend=None):
        calls.append(int(index))
        return FakeCapture(int(index), opened=int(index) == 1)

    monkeypatch.setattr(cv2, "VideoCapture", fake_capture)
    index, reason, _probe, device = select_camera_index(None)
    assert index == 1
    assert device is not None and device.kind == "external"
    assert calls == [0, 1], "内置优先，失败后才是外接 UVC"
    assert 2 not in calls


def test_continuity_camera_only_when_explicitly_requested(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    monkeypatch.setattr(ht, "list_cameras", _devices)
    index, reason, probe, device = select_camera_index(2)
    assert index == 2
    assert device is not None and device.is_continuity
    assert opened_indices == [2], "显式指定时才允许打开连续互通相机"
    assert "用户选择" in reason


def test_continuity_only_environment_never_opens(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    continuity_only = [d for d in _devices() if d.is_continuity]
    monkeypatch.setattr(ht, "list_cameras", lambda: list(continuity_only))
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    index, reason, _probe, _device = select_camera_index(None)
    assert index is None
    assert "连续互通" in reason
    assert opened_indices == []
    tracker = HandTracker(TrackerConfig(mode="auto"))
    try:
        status = tracker.start("auto")
        assert status.mode == "simulated"
        assert status.fallback is True
    finally:
        tracker.stop()


def test_open_camera_guard_blocks_continuity_even_if_index_shifts(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    """Device order can change between enumeration and open; the guard must hold."""
    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    tracker = HandTracker(TrackerConfig(mode="auto"))
    tracker.config.camera_index = 2          # shifted onto the iPhone by accident
    tracker._explicit_index = False
    ok, reason = tracker._open_camera()
    assert ok is False
    assert "连续互通" in reason
    assert opened_indices == []
    tracker.stop()


def test_start_with_explicit_continuity_index_is_allowed_but_opt_in(
        monkeypatch: pytest.MonkeyPatch, opened_indices: list[int]) -> None:
    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    tracker = HandTracker(TrackerConfig(mode="camera", camera_index=2))
    try:
        status = tracker.start("camera", camera_index=2)
        assert status.mode == "camera"
        assert status.camera_index == 2
        assert opened_indices and set(opened_indices) == {2}
    finally:
        tracker.stop()


# --------------------------------------------------------------------------
# 4) frame cache hygiene + browser push mode
# --------------------------------------------------------------------------
def test_start_clears_previous_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = HandTracker(TrackerConfig(mode="simulated"))
    tracker._latest = {"source": "camera", "world_landmarks": [[1.0, 2.0, 3.0]] * 21}
    tracker._latest_annotated = np.ones((16, 16, 3), dtype=np.uint8)
    tracker.status.frames = 42
    monkeypatch.setattr(tracker, "_start_thread", lambda: None)  # no loop: pure start()
    status = tracker.start("simulated")
    assert status.mode == "simulated"
    payload, annotated = tracker.latest()
    assert payload is None, "start() 必须清空上一轮的缓存帧"
    assert annotated is None
    tracker.stop()


def test_push_frame_from_browser_is_labelled(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = HandTracker(TrackerConfig(mode="simulated"))
    try:
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        payload = tracker.push_frame(frame)
        assert payload["source"] == "browser"
        assert payload["landmarks"] is None or len(payload["landmarks"]) == 21
        latest, annotated = tracker.latest()
        assert latest is not None and latest["source"] == "browser"
        assert annotated is not None and annotated.shape == (tracker.config.height,
                                                             tracker.config.width, 3)
        with pytest.raises(ValueError):
            tracker.push_frame(np.zeros((10, 10), dtype=np.uint8))
    finally:
        tracker.stop()


# --------------------------------------------------------------------------
# 5) permission plumbing
# --------------------------------------------------------------------------
def test_ensure_skip_auth_env_only_after_status_decided(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCV_AVFOUNDATION_SKIP_AUTH", raising=False)
    monkeypatch.setattr(ht, "get_camera_auth_status",
                        lambda: {"status": 0, "not_determined": True})
    assert ensure_skip_auth_env() is False
    import os

    assert "OPENCV_AVFOUNDATION_SKIP_AUTH" not in os.environ
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    assert ensure_skip_auth_env() is True
    assert os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] == "1"


def test_camera_auth_status_shape() -> None:
    auth = get_camera_auth_status()
    for key in ("status", "name", "label_zh", "authorized", "not_determined"):
        assert key in auth
    assert isinstance(auth["status"], int)


class _FakeAVDevice:
    def __init__(self, name: str, model: str, uid: str, dtype: str) -> None:
        self._name, self._model, self._uid, self._type = name, model, uid, dtype

    def localizedName(self) -> str:
        return self._name

    def modelID(self) -> str:
        return self._model

    def uniqueID(self) -> str:
        return self._uid

    def deviceType(self) -> str:
        return self._type


class _FakeDeviceList:
    def __init__(self, devices: list[_FakeAVDevice]) -> None:
        self._devices = devices

    def count(self) -> int:
        return len(self._devices)

    def objectAtIndex_(self, index: int) -> _FakeAVDevice:
        return self._devices[index]


class _FakeDeviceClass:
    def __init__(self, devices: list[_FakeAVDevice]) -> None:
        self._devices = devices

    def devicesWithMediaType_(self, _media: str) -> _FakeDeviceList:
        return _FakeDeviceList(self._devices)


def test_list_cameras_classifies_continuity_without_opening(
        monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeDeviceClass([
        _FakeAVDevice("MacBook Pro相机", "MacBook Pro相机", "uid-mac", ht.BUILTIN_WIDE_TYPE),
        _FakeAVDevice("Studio Display摄像头", "UVC Camera VendorID_1452", "uid-uvc",
                      ht.BUILTIN_WIDE_TYPE),
        _FakeAVDevice("Demo iPhone 相机", "iPhone-Continuity", "uid-iphone", ht.EXTERNAL_TYPE),
        _FakeAVDevice("Demo iPhone 桌上视角相机", "iPhone-Continuity", "uid-desk", ht.DESKVIEW_TYPE),
    ])
    monkeypatch.setattr(ht, "_device_class", lambda: fake)
    devices = list_cameras()
    kinds = [d.kind for d in devices]
    assert kinds == ["builtin", "external", "continuity", "continuity"]
    assert [d.index for d in devices] == [0, 1, 2, 3]
    assert [d.is_continuity for d in devices] == [False, False, True, True]
    assert devices[0].is_builtin and not devices[1].is_builtin
    filtered = list_cameras(include_continuity=False)
    assert [d.index for d in filtered] == [0, 1], "过滤后索引必须保持 AVFoundation 原序"


# --------------------------------------------------------------------------
# 4) probe warm-up: a sensor needs a moment before it emits a real picture
# --------------------------------------------------------------------------
def test_probe_waits_for_slow_first_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """前几帧全黑、随后出图的设备必须被判为可用，不能首帧就判死。

    macOS 上摄像头刚上电时 OpenCV 会连续返回全黑帧（自动曝光未完成），
    旧实现 10 ms 内读完 6 帧就报「画面全黑」，把健康的 MacBook 相机误判为故障。
    """
    import cv2

    class SlowCapture:
        def __init__(self) -> None:
            self.reads = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            self.reads += 1
            luma = 0 if self.reads < 4 else 60
            return True, np.full((48, 64, 3), luma, dtype=np.uint8)

        def release(self) -> None:
            return None

    capture = SlowCapture()
    monkeypatch.setattr(ht, "list_cameras", lambda: [])
    monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend=None: capture)
    results = ht.probe_cameras((0,))
    assert results[0].opened and results[0].frame_ok and results[0].usable
    assert capture.reads == 4, "应持续预热到出图为止"


def test_probe_budget_caps_a_dead_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """全黑设备只能在 ~1 s 预算内重试，绝不把整个探测拖成几十秒。"""
    import cv2

    class DeadCapture:
        def __init__(self) -> None:
            self.reads = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            self.reads += 1
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    capture = DeadCapture()
    monkeypatch.setattr(ht, "list_cameras", lambda: [])
    monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend=None: capture)
    results = ht.probe_cameras((0,), warmup=20, warmup_interval=0.0, warmup_budget=0.0)
    assert not results[0].usable
    assert "全黑" in results[0].reason
    assert capture.reads == 1, "预算耗尽后必须立刻停止重试"


def test_probe_never_opens_continuity_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认探测集合只含内置/外接；iPhone 连续互通只在显式索引时才打开。"""
    import cv2

    opened: list[int] = []

    class Capture:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.full((48, 64, 3), 60, dtype=np.uint8)

        def release(self) -> None:
            return None

    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda index, backend=None: opened.append(int(index)) or Capture())
    results = ht.probe_cameras()
    assert [r.index for r in results] == [0, 1]
    assert opened == [0, 1] and 2 not in opened
    explicit = ht.probe_cameras((2,), allow_continuity=True)
    assert explicit[0].usable and opened[-1] == 2


def test_mirror_mode_flips_frame_and_restores_handedness(monkeypatch: pytest.MonkeyPatch) -> None:
    """When mirror=True, input image is horizontally flipped and Left<->Right handedness is restored."""
    import cv2

    seen_left_means: list[float] = []

    class FakeDetector:
        def __init__(self, **_kwargs) -> None:
            return None

        def process(self, bgr_frame: np.ndarray, *, flip_handedness: bool = False,
                    mirror: bool = False):
            if mirror:
                bgr_frame = cv2.flip(bgr_frame, 1)
                flip_handedness = True
            seen_left_means.append(float(bgr_frame[:, :80].mean()))
            handed = "Left"
            if flip_handedness:
                handed = "Right"
            return {
                "landmarks": [[0.5, 0.5, 0.0]] * 21,
                "world_landmarks": [[0.0, 0.0, 0.0]] * 21,
                "handedness": handed,
                "confidence": 0.99,
                "result": _FakeResult(),
            }

        def draw(self, bgr_frame: np.ndarray, _result):
            return bgr_frame.copy()

        def close(self) -> None:
            return None

    # Create asymmetric frame: left half dark (10), right half bright (200)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, 160:] = 200

    tracker = HandTracker(TrackerConfig(mode="simulated", width=320, height=240, mirror=True))
    tracker._detector = FakeDetector()
    p_mirrored = tracker.push_frame(frame)
    assert p_mirrored["handedness"] == "Right"
    assert seen_left_means[-1] > 150.0  # bright half moved to left after horizontal flip

    tracker.config.mirror = False
    p_raw = tracker.push_frame(frame)
    assert p_raw["handedness"] == "Left"
    assert seen_left_means[-1] < 20.0

    real_det = MediaPipeHandDetector()
    try:
        assert real_det._hands is not None
    finally:
        real_det.close()


def test_pyobjc_request_access_block_signature_registered() -> None:
    """AVCaptureDevice.requestAccessForMediaType:completionHandler: must carry callable block metadata."""
    import platform

    if platform.system() != "Darwin":
        pytest.skip("macOS only")
    symbols = ht.load_avfoundation()
    if not symbols:
        pytest.skip("AVFoundation unavailable")
    cls = symbols["AVCaptureDevice"]
    meta = cls.requestAccessForMediaType_completionHandler_.__metadata__()
    arg3 = meta["arguments"][3]
    assert "callable" in arg3 and arg3["callable"]["retval"]["type"] == b"v"


def test_switch_camera_releases_old_handle_and_clears_explicit_index(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    events: list[tuple[str, int]] = []

    class TrackingCapture(FakeCapture):
        def release(self) -> None:
            events.append(("release", self.index))
            self.opened = False

    def fake_capture(index, backend=None):
        events.append(("open", int(index)))
        return TrackingCapture(int(index))

    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    monkeypatch.setattr(cv2, "VideoCapture", fake_capture)

    tracker = HandTracker(TrackerConfig(mode="camera"))
    try:
        st1 = tracker.switch_camera("camera", camera_index=2, camera_unique_id="uid-iphone")
        assert st1.running is True and st1.camera_index == 2
        assert st1.camera_unique_id == "uid-iphone"

        # Switching back to auto (camera_index=None) must clear sticky explicit index
        st2 = tracker.switch_camera("camera", camera_index=None, camera_unique_id=None)
        assert st2.running is True and st2.camera_index == 0
        assert st2.camera_unique_id == "uid-mac"
        # Device 2 must have been released before device 0 opened
        rel_2 = events.index(("release", 2))
        open_0 = events.index(("open", 0))
        assert rel_2 < open_0
    finally:
        tracker.stop()


def test_probe_does_not_hijack_active_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    opened: list[int] = []
    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda index, backend=None: opened.append(int(index)) or FakeCapture(int(index)))

    tracker = HandTracker(TrackerConfig(mode="camera"))
    try:
        st = tracker.start("camera", camera_index=0)
        assert st.running is True
        opened_before = list(opened)
        results_single = ht.probe_cameras((0,))
        assert opened == opened_before, "探测不能重新打开正在推流的摄像头"
        assert results_single[0].usable is True
        results = ht.probe_cameras()
        assert 0 not in opened[len(opened_before):], "全量探测也绝不能抢占正在推流的摄像头 #0"
        assert results[0].usable is True
    finally:
        tracker.stop()


def test_push_frame_stops_native_tracker_and_updates_browser_status(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    tracker = HandTracker(TrackerConfig(mode="simulated"))
    try:
        tracker.start("simulated")
        assert tracker.running is True
        frame = np.full((120, 160, 3), 100, dtype=np.uint8)
        payload = tracker.push_frame(frame)
        assert payload["source"] == "browser"
        assert tracker.status.mode == "browser"
        assert tracker.status.running is True
        assert tracker.status.camera_ok is True
        assert tracker._thread is None
    finally:
        tracker.stop()


def test_api_hand_switch_endpoint(tmp_path: Path, tmp_motions: Path,
                                 project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2
    from fastapi.testclient import TestClient
    from studio.api.server import create_app
    from studio.api.state import AppState

    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend=None: FakeCapture(int(index)))

    state = AppState(motions_dir=tmp_motions, exports_dir=tmp_path / "exports",
                     policies_dir=tmp_path / "policies")
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            res = client.post("/api/hand/switch", json={
                "mode": "camera",
                "camera_index": 2,
                "camera_unique_id": "uid-iphone",
            })
            assert res.status_code == 200
            body = res.json()
            assert body["ok"] is True
            assert body["selected_index"] == 2
            assert body["selected_unique_id"] == "uid-iphone"

            res_auto = client.post("/api/hand/switch", json={
                "mode": "camera",
                "camera_index": None,
                "camera_unique_id": None,
            })
            assert res_auto.status_code == 200
            assert res_auto.json()["selected_index"] == 0
            assert res_auto.json()["selected_unique_id"] == "uid-mac"
    finally:
        state.close()


def test_stale_loop_camera_loss_does_not_clobber_new_session(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A delayed _loop / _handle_camera_loss from an older session_gen must never stop or release a newer camera."""
    import threading
    import cv2

    read_gate = threading.Event()
    loop_started = threading.Event()
    caps: dict[int, list[FakeCapture]] = {}

    class RaceCapture(FakeCapture):
        def __init__(self, index: int) -> None:
            super().__init__(index)
            self.reads = 0

        def read(self):
            self.reads += 1
            if self.index == 0 and loop_started.is_set():
                read_gate.wait(timeout=2.0)
                return False, None
            return super().read()

        def release(self) -> None:
            self.opened = False

    monkeypatch.setattr(ht, "list_cameras", _devices)
    monkeypatch.setattr(ht, "get_camera_auth_status", lambda: dict(AUTHORIZED))
    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda index, backend=None: caps.setdefault(int(index), []).append(RaceCapture(int(index))) or caps[int(index)][-1],
    )

    tracker = HandTracker(TrackerConfig(mode="camera"))
    try:
        st0 = tracker.start("camera", camera_index=0)
        assert st0.running is True
        old_gen = tracker._session_gen
        old_thread = tracker._thread
        loop_started.set()

        # Shorten join timeout during this test so switch_camera proceeds while old thread is blocked in cap0.read()
        orig_join = old_thread.join
        monkeypatch.setattr(old_thread, "join", lambda timeout=None: orig_join(timeout=0.05))

        st1 = tracker.switch_camera("camera", camera_index=1, camera_unique_id="uid-uvc")
        new_gen = tracker._session_gen
        new_cap = tracker._cap
        assert new_gen > old_gen
        assert st1.running is True and st1.mode == "camera" and st1.camera_index == 1
        assert new_cap is not None and new_cap.opened is True

        # Unblock old thread so it observes (False, None) and attempts _handle_camera_loss with old_gen
        read_gate.set()
        orig_join(timeout=1.5)

        # Also directly simulate a stale _handle_camera_loss call from old_gen
        tracker._handle_camera_loss("stale device lost", session_gen=old_gen)

        assert tracker._cap is new_cap
        assert new_cap.opened is True
        assert tracker.status.running is True
        assert tracker.status.mode == "camera"
        assert tracker.status.camera_ok is True
        assert tracker.status.camera_index == 1
        assert tracker._stop.is_set() is False
    finally:
        read_gate.set()
        tracker.stop()
