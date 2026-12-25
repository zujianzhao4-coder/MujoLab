"""Camera hand tracking with an honest, macOS-native device selection.

Three bugs made the previous version look like a broken app on the owner's Mac,
and each is fixed here at the root:

1. ``MediaPipeHandDetector.draw`` used ``self._hands.HAND_CONNECTIONS`` (a
   ``Hands`` instance has no such attribute), so the tracking thread raised
   ``AttributeError`` on the first detected hand and died silently while
   ``status.running`` stayed ``True`` and the UI kept showing the last frame.
   The connection set now comes from the module-level solution, and the loop
   catches every exception and reports ``mode="error"`` instead of lying.
2. Blind probing of ``cv2.VideoCapture(0/1/2)`` woke the owner's iPhone
   Continuity Camera on every single start. Devices are now enumerated as pure
   metadata through ``AVFoundation`` (``AVCaptureDevice``) before anything is
   opened; automatic selection only ever opens the built-in MacBook/FaceTime
   camera (or, if that one is unavailable, an external UVC display camera) and
   **never** a Continuity/DeskView device. An iPhone camera can only be opened
   when the user explicitly passes its ``camera_index``.
3. The AVFoundation TCC prompt was requested from a worker thread, which OpenCV
   answers with ``can not spin main run loop from other thread``. Permission is
   requested on the main thread (``app.desktop_app``) and the worker opens the
   device with ``OPENCV_AVFOUNDATION_SKIP_AUTH=1`` once the status is decided.

Mode semantics (``mode="camera"`` never pretends):
    ``camera``     real frames, MediaPipe landmarks, annotated preview.
    ``simulated``  synthetic 21-point gesture stream (no hardware needed).
    ``error``      a camera was explicitly requested and could not be used;
                   ``running=False``, ``camera_ok=False`` and a Chinese reason.
"""

from __future__ import annotations

import os
import platform
import subprocess
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from studio.core.config import LOG, require_solutions
from .synthetic_hand import synthetic_hand_frame

CAMERA_MODES = ("auto", "camera", "simulated")

MIN_LUMA = 3.0

#: ``AVCaptureDeviceType*`` values are plain strings; passing them directly keeps
#: the module free of a hard dependency on pyobjc's AVFoundation framework
#: wrapper (``objc.loadBundle`` only exposes classes and functions).
BUILTIN_WIDE_TYPE = "AVCaptureDeviceTypeBuiltInWideAngleCamera"
EXTERNAL_TYPE = "AVCaptureDeviceTypeExternal"
CONTINUITY_TYPE = "AVCaptureDeviceTypeContinuityCamera"
DESKVIEW_TYPE = "AVCaptureDeviceTypeDeskViewCamera"
MEDIA_TYPE_VIDEO = "vide"  # FourCC of ``AVMediaTypeVideo``

CONTINUITY_HINTS = ("iphone", "ipad", "continuity", "连续互通", "desk view", "桌上视角")
BUILTIN_HINTS = ("macbook", "facetime", "内置", "built-in", "builtin")
EXTERNAL_HINTS = ("uvc", "studio display", "usb", "display camera", "外接")

AUTH_STATUS_NAMES = {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}
AUTH_LABELS_ZH = {
    0: "尚未授权（等待系统弹窗确认）",
    1: "受系统限制（家长控制/MDM）",
    2: "已拒绝（请在系统设置中开启摄像头权限）",
    3: "已授权",
    -1: "无法读取权限状态（未安装 pyobjc 或非 macOS）",
}
CAMERA_PRIVACY_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"

_AVF_CACHE: dict[str, Any] | None = None
_AVF_TRIED = False
_AVF_CAPTURE_RT: dict[str, Any] | None = None
_AVF_CAPTURE_TRIED = False

_UNSET = object()
_CAMERA_LOCK = threading.RLock()
_ACTIVE_CAPTURE: dict[str, Any] | None = None


# --------------------------------------------------------------------------
# macOS AVFoundation metadata helpers (no capture involved)
# --------------------------------------------------------------------------
def _register_avfoundation_blocks(objc_mod: Any) -> None:
    """Register ObjC block metadata for ``AVCaptureDevice`` completion handlers.

    ``objc.loadBundle`` loads class/method stubs without Framework BridgeSupport
    block signatures, causing PyObjC to raise ``TypeError: Argument 3 is a
    block, but no signature available`` on ``requestAccessForMediaType:completionHandler:``.
    """
    try:
        objc_mod.registerMetaDataForSelector(
            b"AVCaptureDevice",
            b"requestAccessForMediaType:completionHandler:",
            {
                "arguments": {
                    2: {"type": b"@"},
                    3: {
                        "callable": {
                            "retval": {"type": b"v"},
                            "arguments": {
                                0: {"type": b"^v"},
                                1: {"type": b"Z"},
                            },
                        }
                    },
                }
            },
        )
    except Exception as exc:  # pragma: no cover - depends on PyObjC build
        LOG.info("注册 AVFoundation block 签名失败（继续）：%s: %s", type(exc).__name__, exc)


def load_avfoundation() -> dict[str, Any] | None:
    """Load the AVFoundation ObjC classes through pyobjc (metadata only)."""
    global _AVF_CACHE, _AVF_TRIED
    if platform.system() != "Darwin":
        return None
    if _AVF_TRIED:
        return _AVF_CACHE
    _AVF_TRIED = True
    try:
        import objc  # noqa: PLC0415 - optional dependency

        symbols: dict[str, Any] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            objc.loadBundle(
                "AVFoundation", symbols,
                bundle_path="/System/Library/Frameworks/AVFoundation.framework",
            )
        if "AVCaptureDevice" in symbols:
            _register_avfoundation_blocks(objc)
            _AVF_CACHE = symbols
        else:
            _AVF_CACHE = None
    except Exception as exc:  # pragma: no cover - depends on the machine
        LOG.info("无法加载 AVFoundation（将跳过设备枚举）：%s: %s", type(exc).__name__, exc)
        _AVF_CACHE = None
    return _AVF_CACHE


def _device_class() -> Any:
    symbols = load_avfoundation()
    return symbols.get("AVCaptureDevice") if symbols else None


@dataclass
class CameraDevice:
    """One camera as AVFoundation describes it -- no frame is read here."""

    index: int
    name: str
    model_id: str
    unique_id: str
    device_type: str
    kind: str = "external"      # builtin | external | continuity
    available: bool = True

    @property
    def is_builtin(self) -> bool:
        return self.kind == "builtin"

    @property
    def is_continuity(self) -> bool:
        return self.kind == "continuity"

    @property
    def label_zh(self) -> str:
        return {"builtin": "内置摄像头", "external": "外接摄像头",
                "continuity": "iPhone/iPad 连续互通相机"}.get(self.kind, "摄像头")

    @property
    def tag_zh(self) -> str:
        return {"builtin": "[内置]", "external": "[外接]",
                "continuity": "[手机 · 连续互通/USB]"}.get(self.kind, "[摄像头]")

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "model_id": self.model_id,
            "unique_id": self.unique_id,
            "device_type": self.device_type,
            "kind": self.kind,
            "label_zh": self.label_zh,
            "tag_zh": self.tag_zh,
            "is_builtin": self.is_builtin,
            "is_continuity": self.is_continuity,
            "available": self.available,
            "selectable": True,
            "auto_selectable": self.kind in ("builtin", "external"),
        }


def list_cameras(include_continuity: bool = True) -> list[CameraDevice]:
    """Enumerate cameras from AVFoundation metadata only (no ``VideoCapture``)."""
    device_cls = _device_class()
    if device_cls is None:
        return []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            devices = device_cls.devicesWithMediaType_(MEDIA_TYPE_VIDEO)
    except Exception as exc:  # pragma: no cover - ObjC bridge hiccup
        LOG.warning("枚举摄像头失败：%s: %s", type(exc).__name__, exc)
        return []
    out: list[CameraDevice] = []
    if devices is None:
        return out
    for idx in range(int(devices.count())):
        dev = devices.objectAtIndex_(idx)
        try:
            name = str(dev.localizedName() or "")
        except Exception:
            name = ""
        try:
            model = str(dev.modelID() or "")
        except Exception:
            model = ""
        try:
            uid = str(dev.uniqueID() or "")
        except Exception:
            uid = ""
        try:
            dtype = str(dev.deviceType() or "")
        except Exception:
            dtype = ""
        try:
            is_cont_prop = bool(dev.isContinuityCamera()) if hasattr(dev, "isContinuityCamera") else False
        except Exception:
            is_cont_prop = False
        try:
            connected = bool(dev.isConnected()) if hasattr(dev, "isConnected") else True
        except Exception:
            connected = True
        haystack = f"{name} {model}".lower()
        if is_cont_prop or dtype in (CONTINUITY_TYPE, DESKVIEW_TYPE) or any(h in haystack for h in CONTINUITY_HINTS):
            kind = "continuity"
        elif any(h in haystack for h in EXTERNAL_HINTS) and not (
                any(h in haystack for h in BUILTIN_HINTS) and "uvc" not in haystack):
            kind = "external"
        elif dtype == BUILTIN_WIDE_TYPE or any(h in haystack for h in BUILTIN_HINTS):
            kind = "builtin"
        else:
            kind = "external"
        if kind == "continuity" and not include_continuity:
            continue
        out.append(CameraDevice(index=idx, name=name or f"摄像头 #{idx}", model_id=model,
                                unique_id=uid, device_type=dtype, kind=kind,
                                available=connected))
    return out


def get_camera_auth_status() -> dict[str, Any]:
    """TCC camera permission status (``AVCaptureDevice.authorizationStatusForMediaType:``)."""
    device_cls = _device_class()
    if device_cls is None:
        return {"status": -1, "name": "unknown", "label_zh": AUTH_LABELS_ZH[-1],
                "authorized": False, "not_determined": False, "avfoundation": False}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            status = int(device_cls.authorizationStatusForMediaType_(MEDIA_TYPE_VIDEO))
    except Exception as exc:  # pragma: no cover
        LOG.info("读取摄像头权限状态失败：%s: %s", type(exc).__name__, exc)
        return {"status": -1, "name": "unknown", "label_zh": AUTH_LABELS_ZH[-1],
                "authorized": False, "not_determined": False,
                "avfoundation": bool(load_avfoundation()), "error": str(exc)}
    return {
        "status": status,
        "name": AUTH_STATUS_NAMES.get(status, "unknown"),
        "label_zh": AUTH_LABELS_ZH.get(status, "未知状态"),
        "authorized": status == 3,
        "not_determined": status == 0,
        "avfoundation": True,
    }


def ensure_skip_auth_env(auth: dict[str, Any] | None = None) -> bool:
    """Tell OpenCV not to ask for TCC itself once the status is already decided.

    ``OPENCV_AVFOUNDATION_SKIP_AUTH=1`` only makes sense after the main thread
    requested access (or the user decided earlier); otherwise OpenCV would have
    nothing to wait for.
    """
    auth = auth or get_camera_auth_status()
    if int(auth.get("status", 0)) != 0:
        os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
        return True
    return False


def request_camera_access(timeout: float = 8.0) -> dict[str, Any]:
    """Trigger the native TCC prompt. Must be called on the main thread.

    ``requestAccessForMediaType:completionHandler:`` needs a spun run loop of
    the main thread; called from a worker thread macOS never answers, which is
    exactly the ``can not spin main run loop from other thread`` message OpenCV
    printed in ``logs/desktop_app.log``.
    """
    auth = get_camera_auth_status()
    device_cls = _device_class()
    if device_cls is None:
        return {**auth, "requested": False, "reason": "非 macOS 或缺少 pyobjc，无法调用系统权限接口"}
    if int(auth.get("status", -1)) != 0:
        return {**auth, "requested": False, "reason": "权限状态已确定，无需再次请求"}
    if threading.current_thread() is not threading.main_thread():
        return {**auth, "requested": False,
                "reason": "必须在主线程请求摄像头权限（当前线程不是主线程）"}
    done = threading.Event()
    box: dict[str, Any] = {}

    def handler(granted: Any) -> None:  # noqa: ANN401 - ObjC callback
        box["granted"] = bool(granted)
        done.set()

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            device_cls.requestAccessForMediaType_completionHandler_(MEDIA_TYPE_VIDEO, handler)
        from Foundation import NSDate, NSRunLoop  # noqa: PLC0415 - pyobjc

        deadline = time.time() + max(0.5, float(timeout))
        run_loop = NSRunLoop.currentRunLoop()
        while not done.is_set() and time.time() < deadline:
            run_loop.runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.05))
    except Exception as exc:  # pragma: no cover - needs a display session
        return {**auth, "requested": False,
                "reason": f"系统授权请求失败：{type(exc).__name__}: {exc}"}
    auth = get_camera_auth_status()
    ensure_skip_auth_env(auth)
    return {**auth, "requested": bool(done.is_set()),
            "granted": bool(box.get("granted", auth.get("authorized"))),
            "reason": "系统弹窗已响应" if done.is_set() else "等待系统授权超时"}


def open_camera_privacy_settings() -> dict[str, Any]:
    """Open System Settings → Privacy & Security → Camera."""
    if platform.system() != "Darwin":
        return {"ok": False, "url": CAMERA_PRIVACY_URL,
                "message": "仅 macOS 支持一键打开摄像头隐私设置"}
    try:
        subprocess.run(["open", CAMERA_PRIVACY_URL], check=False, timeout=10)
        return {"ok": True, "url": CAMERA_PRIVACY_URL,
                "message": "已打开「系统设置 → 隐私与安全性 → 摄像头」，请勾选本应用的摄像头权限"}
    except Exception as exc:  # pragma: no cover - open missing
        return {"ok": False, "url": CAMERA_PRIVACY_URL,
                "message": f"打开系统设置失败：{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------
# probing (only ever touches devices that are safe to open)
# --------------------------------------------------------------------------
@dataclass
class CameraProbeResult:
    index: int
    opened: bool
    frame_ok: bool
    reason: str = ""
    mean_luma: float = 0.0

    @property
    def usable(self) -> bool:
        return self.opened and self.frame_ok and self.mean_luma >= MIN_LUMA

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index, "opened": self.opened, "frame_ok": self.frame_ok,
            "usable": self.usable, "mean_luma": round(self.mean_luma, 2),
            "reason": self.reason,
        }


def _capture_backend() -> Any:
    import cv2

    return cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY


def _cv2_is_real(cv2_mod: Any) -> bool:
    """False when tests monkeypatch ``cv2.VideoCapture``."""
    vc = getattr(cv2_mod, "VideoCapture", None)
    return isinstance(vc, type) and getattr(vc, "__module__", None) == "cv2"


def _load_avf_capture_runtime() -> dict[str, Any] | None:
    """Load PyObjC AVFoundation + CoreMedia + Quartz symbols for uniqueID capture."""
    global _AVF_CAPTURE_RT, _AVF_CAPTURE_TRIED
    if platform.system() != "Darwin":
        return None
    if _AVF_CAPTURE_TRIED:
        return _AVF_CAPTURE_RT
    _AVF_CAPTURE_TRIED = True
    avf = load_avfoundation()
    if not avf:
        _AVF_CAPTURE_RT = None
        return None
    try:
        import objc  # noqa: PLC0415
        import Quartz  # noqa: PLC0415
        from Foundation import NSObject  # noqa: PLC0415

        cm: dict[str, Any] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle_cm = objc.loadBundle(
                "CoreMedia",
                cm,
                bundle_path="/System/Library/Frameworks/CoreMedia.framework",
            )
            objc.loadBundleFunctions(
                bundle_cm,
                cm,
                [("CMSampleBufferGetImageBuffer", b"^{__CVBuffer=}@")],
            )
            objc.loadBundleFunctions(None, cm, [("dispatch_queue_create", b"@*@")])
            objc.registerMetaDataForSelector(
                b"AVCaptureVideoDataOutput",
                b"setSampleBufferDelegate:queue:",
                {"arguments": {2: {"type": b"@"}, 3: {"type": b"@"}}},
            )

        class _AVFSampleDelegate(NSObject):
            def init(self):
                self = objc.super(_AVFSampleDelegate, self).init()
                if self is None:
                    return None
                self._owner = None
                return self

            def captureOutput_didOutputSampleBuffer_fromConnection_(
                self, _output: Any, sample_buffer: Any, _connection: Any
            ) -> None:
                owner = getattr(self, "_owner", None)
                if owner is None or owner._closed:
                    return
                pb = cm["CMSampleBufferGetImageBuffer"](sample_buffer)
                if pb is None:
                    return
                Quartz.CVPixelBufferLockBaseAddress(pb, 1)
                try:
                    w = int(Quartz.CVPixelBufferGetWidth(pb))
                    h = int(Quartz.CVPixelBufferGetHeight(pb))
                    bpr = int(Quartz.CVPixelBufferGetBytesPerRow(pb))
                    addr = Quartz.CVPixelBufferGetBaseAddress(pb)
                    if addr is None or w <= 0 or h <= 0 or bpr < w * 4:
                        return
                    if isinstance(addr, int):
                        import ctypes

                        buf = (ctypes.c_uint8 * (h * bpr)).from_address(addr)
                        raw = np.frombuffer(buf, dtype=np.uint8)
                    else:
                        raw = np.frombuffer(addr.as_buffer(h * bpr), dtype=np.uint8)
                    bgr = raw[: h * bpr].reshape(h, bpr)[:, : w * 4].reshape(h, w, 4)[:, :, :3].copy()
                finally:
                    Quartz.CVPixelBufferUnlockBaseAddress(pb, 1)
                owner._on_frame(bgr)

        objc.registerMetaDataForSelector(
            b"_AVFSampleDelegate",
            b"captureOutput:didOutputSampleBuffer:fromConnection:",
            {"arguments": {2: {"type": b"@"}, 3: {"type": b"@"}, 4: {"type": b"@"}}},
        )
        _AVF_CAPTURE_RT = {
            **avf,
            "Quartz": Quartz,
            "CMSampleBufferGetImageBuffer": cm["CMSampleBufferGetImageBuffer"],
            "dispatch_queue_create": cm["dispatch_queue_create"],
            "Delegate": _AVFSampleDelegate,
        }
    except Exception as exc:  # pragma: no cover - depends on PyObjC/macOS
        LOG.info("加载原生 AVFoundation 采集失败（将回退 OpenCV）：%s: %s", type(exc).__name__, exc)
        _AVF_CAPTURE_RT = None
    return _AVF_CAPTURE_RT


class AVFoundationCapture:
    """Native macOS camera capture bound directly to ``AVCaptureDevice.uniqueID``.

    Unlike ``cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)``, which on macOS
    sorts devices by ``uniqueID`` and causes index mismatches (opening iPhone
    at index 0 instead of MacBook Pro camera), binding via ``deviceWithUniqueID:``
    always opens the exact hardware device requested.
    """

    def __init__(self, unique_id: str, width: int = 640, height: int = 480, fps: float = 30.0) -> None:
        self.unique_id = str(unique_id)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._cond = threading.Condition()
        self._latest_bgr: np.ndarray | None = None
        self._seq = 0
        self._last_read_seq = 0
        self._closed = False
        self._opened = False
        self._session: Any = None
        self._input: Any = None
        self._output: Any = None
        self._delegate: Any = None
        self._queue: Any = None
        self._open()

    def _open(self) -> None:
        rt = _load_avf_capture_runtime()
        if not rt:
            return
        try:
            dev = rt["AVCaptureDevice"].deviceWithUniqueID_(self.unique_id)
            if dev is None:
                return
            res = rt["AVCaptureDeviceInput"].deviceInputWithDevice_error_(dev, None)
            inp = res[0] if isinstance(res, tuple) else res
            if inp is None:
                return
            sess = rt["AVCaptureSession"].alloc().init()
            out = rt["AVCaptureVideoDataOutput"].alloc().init()
            Quartz = rt["Quartz"]
            out.setVideoSettings_(
                {str(Quartz.kCVPixelBufferPixelFormatTypeKey): int(Quartz.kCVPixelFormatType_32BGRA)}
            )
            out.setAlwaysDiscardsLateVideoFrames_(True)
            delegate = rt["Delegate"].alloc().init()
            delegate._owner = self
            q_name = f"mujolab.avf.{abs(hash(self.unique_id)) % 100000}".encode("ascii")
            dq = rt["dispatch_queue_create"](q_name, None)
            out.setSampleBufferDelegate_queue_(delegate, dq)
            sess.beginConfiguration()
            preset = (
                "AVCaptureSessionPreset640x480"
                if self.width <= 640 and self.height <= 480
                else "AVCaptureSessionPreset1280x720"
            )
            if sess.canSetSessionPreset_(preset):
                sess.setSessionPreset_(preset)
            if not sess.canAddInput_(inp) or not sess.canAddOutput_(out):
                sess.commitConfiguration()
                return
            sess.addInput_(inp)
            sess.addOutput_(out)
            sess.commitConfiguration()
            self._session = sess
            self._input = inp
            self._output = out
            self._delegate = delegate
            self._queue = dq
            sess.startRunning()
            self._opened = True
        except Exception as exc:  # pragma: no cover - hardware/OS error
            LOG.warning("原生 AVFoundation 打开设备 %s 失败：%s: %s", self.unique_id, type(exc).__name__, exc)
            self.release()

    def _on_frame(self, bgr: np.ndarray) -> None:
        with self._cond:
            if self._closed:
                return
            self._latest_bgr = bgr
            self._seq += 1
            self._cond.notify_all()

    def isOpened(self) -> bool:
        if self._closed or not self._opened or self._session is None:
            return False
        try:
            return bool(self._session.isRunning())
        except Exception:
            return False

    def set(self, _prop: Any, _value: Any) -> bool:
        return True

    def read(self, timeout: float = 1.2) -> tuple[bool, np.ndarray | None]:
        with self._cond:
            if self._closed or not self._opened:
                return False, None
            deadline = time.monotonic() + max(0.05, float(timeout))
            while self._seq == self._last_read_seq and not self._closed:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=rem)
            if self._closed or self._latest_bgr is None or self._seq == self._last_read_seq:
                return False, None
            self._last_read_seq = self._seq
            return True, self._latest_bgr.copy()

    def release(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._opened = False
            self._cond.notify_all()
        delegate = self._delegate
        if delegate is not None:
            delegate._owner = None
        if self._output is not None:
            try:
                self._output.setSampleBufferDelegate_queue_(None, None)
            except Exception:
                pass
        if self._session is not None:
            try:
                if self._session.isRunning():
                    self._session.stopRunning()
                deadline = time.monotonic() + 0.5
                while self._session.isRunning() and time.monotonic() < deadline:
                    time.sleep(0.02)
            except Exception:
                pass
            try:
                self._session.beginConfiguration()
                if self._input is not None:
                    self._session.removeInput_(self._input)
                if self._output is not None:
                    self._session.removeOutput_(self._output)
                self._session.commitConfiguration()
            except Exception:
                pass
        self._session = None
        self._input = None
        self._output = None
        self._delegate = None
        self._queue = None


def _register_active_capture(cap: Any, index: int | None, unique_id: str, luma: float = 0.0) -> None:
    global _ACTIVE_CAPTURE
    with _CAMERA_LOCK:
        prev = _ACTIVE_CAPTURE
        if prev is not None and prev.get("cap") is not cap:
            try:
                prev["cap"].release()
            except Exception:
                pass
            time.sleep(0.05)
        _ACTIVE_CAPTURE = {"cap": cap, "index": index, "unique_id": unique_id, "luma": float(luma)}


def _release_active_capture(cap: Any = None) -> None:
    global _ACTIVE_CAPTURE
    with _CAMERA_LOCK:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            if _ACTIVE_CAPTURE is not None and _ACTIVE_CAPTURE.get("cap") is cap:
                _ACTIVE_CAPTURE = None
        elif _ACTIVE_CAPTURE is not None:
            try:
                _ACTIVE_CAPTURE["cap"].release()
            except Exception:
                pass
            _ACTIVE_CAPTURE = None


def _open_capture_device(
    idx: int,
    device: CameraDevice | None,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
) -> Any:
    import cv2

    if (
        _cv2_is_real(cv2)
        and platform.system() == "Darwin"
        and device is not None
        and device.unique_id
        and _load_avf_capture_runtime() is not None
    ):
        cap = AVFoundationCapture(device.unique_id, width=width, height=height, fps=fps)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(idx, _capture_backend())


def _black_frame_reason(auth_status: int, device: CameraDevice | None) -> str:
    if auth_status in (0, 1, 2):
        return "设备已打开但画面全黑（未授予摄像头权限，请先在系统设置开启权限）"
    if device is not None and device.is_continuity:
        return "手机连续互通相机已打开但画面全黑（请解锁手机、确认镜头未被遮挡，或等待无线唤醒）"
    return "设备已打开但画面全黑（请检查是否合盖、镜头物理遮挡或设备占坑）"


def _probe_single_capture(
    idx: int,
    device: CameraDevice | None,
    *,
    attempts: int,
    pause: float,
    budget: float,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
    keep_open: bool = False,
) -> tuple[CameraProbeResult, Any | None]:
    auth = get_camera_auth_status()
    auth_status = int(auth.get("status", -1))
    cap = None
    try:
        cap = _open_capture_device(idx, device, width=width, height=height, fps=fps)
        if not cap.isOpened():
            return (
                CameraProbeResult(idx, False, False, "无法打开设备（可能无权限或已被占用）"),
                None,
            )
        try:
            cap.set(3, width)   # cv2.CAP_PROP_FRAME_WIDTH
            cap.set(4, height)  # cv2.CAP_PROP_FRAME_HEIGHT
            cap.set(5, fps)     # cv2.CAP_PROP_FPS
        except Exception:
            pass
        frame_ok = False
        best_luma = 0.0
        deadline = time.monotonic() + budget
        for attempt in range(attempts):
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                luma = float(frame.mean())
                best_luma = max(best_luma, luma)
                if frame.max() > 2 and luma >= MIN_LUMA:
                    frame_ok = True
                    break
            if attempt + 1 >= attempts or time.monotonic() >= deadline:
                break
            if pause:
                time.sleep(pause)
        if frame_ok:
            res = CameraProbeResult(idx, True, True, "", best_luma)
            if keep_open:
                return res, cap
            cap.release()
            return res, None
        reason = _black_frame_reason(auth_status, device) if best_luma < MIN_LUMA else "设备已打开但读不到有效画面"
        cap.release()
        return CameraProbeResult(idx, True, False, reason, best_luma), None
    except Exception as exc:  # pragma: no cover - driver specific
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return CameraProbeResult(idx, False, False, f"{type(exc).__name__}: {exc}"), None


def probe_cameras(indices: tuple[int, ...] | list[int] | None = None, warmup: int = 25,
                  warmup_interval: float = 0.05, warmup_budget: float | None = None,
                  allow_continuity: bool = False) -> list[CameraProbeResult]:
    """Open and read a few frames from candidate devices without disturbing active capture."""
    import cv2

    if indices is None:
        devices = list_cameras()
        candidates = [d for d in devices
                      if allow_continuity or d.kind in ("builtin", "external")]
        candidates_idx = [d.index for d in candidates]
        if not devices and platform.system() != "Darwin":  # pragma: no cover
            candidates_idx = [0]
    else:
        devices = list_cameras() if _cv2_is_real(cv2) else []
        candidates_idx = [int(i) for i in indices]

    results: list[CameraProbeResult] = []
    attempts = max(1, int(warmup))
    pause = max(0.0, float(warmup_interval))
    with _CAMERA_LOCK:
        active = _ACTIVE_CAPTURE
        for idx in candidates_idx:
            known = next((d for d in devices if d.index == idx), None)
            if known is not None and known.kind == "continuity" and not allow_continuity:
                results.append(CameraProbeResult(idx, False, False,
                                                 "跳过 iPhone 连续互通相机（避免手机弹窗）"))
                continue
            # Never hijack an already-streaming camera during probe!
            if active is not None and active.get("cap") is not None and active["cap"].isOpened():
                same_uid = bool(known and known.unique_id and active.get("unique_id") == known.unique_id)
                same_idx = (active.get("index") == idx)
                if same_uid or (not known and same_idx):
                    results.append(CameraProbeResult(idx, True, True, "", float(active.get("luma", 60.0))))
                    continue
            default_budget = 4.2 if (known is not None and known.is_continuity) else 2.2
            eff_budget = max(0.0, float(default_budget if warmup_budget is None else warmup_budget))
            res, _ = _probe_single_capture(
                idx, known, attempts=attempts, pause=pause, budget=eff_budget, keep_open=False,
            )
            results.append(res)
    return results


def pick_camera(indices: tuple[int, ...] | list[int] | None = None
                ) -> tuple[int | None, list[CameraProbeResult]]:
    """Probe the safe candidate set, then take the brightest usable device."""
    results = probe_cameras(indices)
    usable = [r for r in results if r.usable]
    if not usable:
        return None, results
    best = max(usable, key=lambda r: (r.mean_luma, -r.index))
    return best.index, results


def _select_and_maybe_open(
    preferred: int | None = None,
    preferred_unique_id: str | None = None,
    *,
    keep_open: bool = False,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
) -> tuple[int | None, str, list[CameraProbeResult], "CameraDevice | None", Any | None]:
    """Resolve (and optionally keep open) the camera without double-open churn."""
    devices = list_cameras()
    by_idx = {d.index: d for d in devices}
    by_uid = {d.unique_id: d for d in devices if d.unique_id}

    if preferred_unique_id or preferred is not None:
        device = by_uid.get(str(preferred_unique_id)) if preferred_unique_id else None
        if device is None and preferred is not None:
            device = by_idx.get(int(preferred))
        idx = device.index if device is not None else int(preferred if preferred is not None else 0)
        ensure_skip_auth_env()
        budget = 4.2 if (device is not None and device.is_continuity) else 2.2
        attempts = 45 if (device is not None and device.is_continuity) else 30
        with _CAMERA_LOCK:
            _release_active_capture()
            res, cap = _probe_single_capture(
                idx, device, attempts=attempts, pause=0.05, budget=budget,
                width=width, height=height, fps=fps, keep_open=keep_open,
            )
        if res.usable:
            name = device.name if device else f"#{idx}"
            return idx, f"已连接用户选择的摄像头「{name}」", [res], device, cap
        return None, f"摄像头 #{idx} 不可用：{res.reason or '设备不可用'}", [res], device, None

    if not devices:
        return None, "无法枚举摄像头设备（需要 macOS + pyobjc）；不会盲目扫描设备号以免唤醒 iPhone 相机", [], None, None
    ordered = [d for d in devices if d.kind == "builtin"] + \
              [d for d in devices if d.kind == "external"]
    if not ordered:
        return None, "未找到可自动使用的内置或外接摄像头（已跳过 iPhone 连续互通相机）", [], None, None
    probe: list[CameraProbeResult] = []
    with _CAMERA_LOCK:
        _release_active_capture()
        for device in ordered:
            res, cap = _probe_single_capture(
                device.index, device, attempts=30, pause=0.05, budget=2.2,
                width=width, height=height, fps=fps, keep_open=keep_open,
            )
            probe.append(res)
            if res.usable:
                return device.index, f"已连接{device.label_zh}「{device.name}」", probe, device, cap
    reason = probe[-1].reason if probe else "未找到可用摄像头"
    return None, f"未找到可用摄像头：{reason}", probe, None, None


def select_camera_index(preferred: int | None = None) -> tuple[int | None, str,
                                                             list[CameraProbeResult],
                                                             "CameraDevice | None"]:
    """Resolve the device to open, honouring the "never wake the iPhone" rule."""
    idx, reason, probe, device, _ = _select_and_maybe_open(preferred=preferred, keep_open=False)
    return idx, reason, probe, device


# --------------------------------------------------------------------------
# MediaPipe wrapper
# --------------------------------------------------------------------------
class MediaPipeHandDetector:
    """Thin wrapper around ``mp.solutions.hands`` (single hand, world landmarks)."""

    def __init__(
        self,
        max_num_hands: int = 1,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        hands_mod = require_solutions("hands")
        self._hands = hands_mod.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.draw_utils = require_solutions("drawing_utils")
        # ``Hands`` has no HAND_CONNECTIONS attribute; the connection set lives
        # on the solutions module (this was the AttributeError that killed the
        # capture thread on real hardware).
        self.connections = hands_mod.HAND_CONNECTIONS

    def process(self, bgr_frame: np.ndarray, *, flip_handedness: bool = False,
                mirror: bool = False) -> dict[str, Any] | None:
        import cv2

        frame = cv2.flip(bgr_frame, 1) if mirror else bgr_frame
        if mirror:
            flip_handedness = True
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        landmarks = result.multi_hand_landmarks[0]
        world = result.multi_hand_world_landmarks[0] if result.multi_hand_world_landmarks else None
        handed = "Right"
        score = 1.0
        if result.multi_handedness:
            cls = result.multi_handedness[0].classification[0]
            handed = cls.label
            score = float(cls.score)
        if flip_handedness and handed in ("Left", "Right"):
            # Mirroring the camera horizontally swaps MediaPipe's Left/Right
            # label; invert it back so raising your right hand drives the right
            # hand model while appearing on the right side of the preview.
            handed = "Right" if handed == "Left" else "Left"
        return {
            "landmarks": [[lm.x, lm.y, lm.z] for lm in landmarks.landmark],
            "world_landmarks": [[lm.x, lm.y, lm.z] for lm in world.landmark] if world else None,
            "handedness": handed,
            "confidence": score,
            "result": result,
        }

    def draw(self, bgr_frame: np.ndarray, result: Any) -> np.ndarray:
        import cv2

        if result is None:
            return bgr_frame.copy()
        out = bgr_frame.copy()
        try:
            for hand_landmarks in result.multi_hand_landmarks or []:
                cv2_connections = self.connections
                for a, b in cv2_connections:
                    pa = hand_landmarks.landmark[a]
                    pb = hand_landmarks.landmark[b]
                    h, w = out.shape[:2]
                    cv2.line(out, (int(pa.x * w), int(pa.y * h)), (int(pb.x * w), int(pb.y * h)),
                             (0, 220, 255), 2, cv2.LINE_AA)
                for lm in hand_landmarks.landmark:
                    h, w = out.shape[:2]
                    cv2.circle(out, (int(lm.x * w), int(lm.y * h)), 3, (60, 220, 120), -1,
                               cv2.LINE_AA)
        except Exception:  # pragma: no cover - drawing must never kill tracking
            try:
                self.draw_utils.draw_landmarks(out, result.multi_hand_landmarks[0],
                                               self.connections)
            except Exception:
                LOG.warning("手部骨架绘制失败（已忽略）", exc_info=True)
        return out

    def close(self) -> None:
        try:
            self._hands.close()
        except Exception:  # pragma: no cover
            pass


# --------------------------------------------------------------------------
# drawing for the simulated / browser stream (no MediaPipe involved)
# --------------------------------------------------------------------------
HAND_CONNECTIONS_IDX = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
FINGERTIPS = (4, 8, 12, 16, 20)


def draw_landmarks_2d(frame: np.ndarray, landmarks_2d: Any,
                      accent: tuple[int, int, int] = (0, 200, 255),
                      zoom: float = 1.0) -> np.ndarray:
    """Draw a 21-point hand skeleton on a square canvas (MediaPipe image landmarks)."""
    import cv2

    out = frame
    h, w = out.shape[:2]
    pts_arr = np.asarray(landmarks_2d, dtype=float)
    if pts_arr.ndim != 2 or pts_arr.shape[0] != 21:
        return out
    side = min(h, w)
    off_x, off_y = (w - side) // 2, (h - side) // 2
    pts = []
    for lm in pts_arr:
        x = 0.5 + (float(lm[0]) - 0.5) * zoom
        y = 0.5 + (float(lm[1]) - 0.5) * zoom
        pts.append((int(np.clip(x, 0, 1) * (side - 1)) + off_x,
                    int(np.clip(y, 0, 1) * (side - 1)) + off_y))
    for a, b in HAND_CONNECTIONS_IDX:
        cv2.line(out, pts[a], pts[b], accent, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        radius = 7 if i == 0 else 5 if i in FINGERTIPS else 3
        color = (60, 60, 255) if i == 0 else (0, 120, 255) if i in FINGERTIPS else (230, 230, 230)
        cv2.circle(out, (x, y), radius, color, -1, cv2.LINE_AA)
    return out


def put_text(frame: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.5,
             color: tuple[int, int, int] = (240, 240, 240), thickness: int = 1) -> None:
    import cv2

    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 10), thickness + 2,
                cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# --------------------------------------------------------------------------
# the tracker
# --------------------------------------------------------------------------
@dataclass
class TrackerConfig:
    mode: str = "auto"            # auto | camera | simulated
    camera_index: int | None = None
    camera_unique_id: str | None = None
    width: int = 640
    height: int = 480
    fps: float = 30.0
    max_num_hands: int = 1
    model_complexity: int = 1
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.6
    mirror: bool = True
    simulated_side: str = "right"
    jitter: float = 0.0


@dataclass
class TrackerStatus:
    running: bool = False
    mode: str = "idle"            # camera | browser | simulated | error | idle
    requested_mode: str = "auto"
    camera_index: int | None = None
    camera_unique_id: str = ""
    camera_ok: bool = False
    camera_name: str = ""
    reason: str = ""
    error: str = ""
    fallback: bool = False
    mirror: bool = True
    auth_status: int | None = None
    auth_status_name: str = ""
    fps: float = 0.0
    frames: int = 0
    detected: int = 0
    detection_rate: float = 0.0
    last_handedness: str | None = None
    probe: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "mode": self.mode,
            "requested_mode": self.requested_mode,
            "camera_index": self.camera_index,
            "camera_unique_id": self.camera_unique_id,
            "camera_ok": self.camera_ok,
            "camera_name": self.camera_name,
            "reason": self.reason,
            "error": self.error,
            "fallback": self.fallback,
            "mirror": self.mirror,
            "auth_status": self.auth_status,
            "auth_status_name": self.auth_status_name,
            "fps": round(self.fps, 2),
            "frames": self.frames,
            "detected": self.detected,
            "detection_rate": round(self.detection_rate, 3),
            "last_handedness": self.last_handedness,
            "probe": self.probe,
        }


class HandTracker:
    """Owns the capture thread; consumers get the latest frame + landmarks."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.status = TrackerStatus(requested_mode=self.config.mode,
                                    mirror=bool(self.config.mirror))
        self._cap: Any = None
        self._pending_cap: Any = None
        self._pending_device: CameraDevice | None = None
        self._detector: MediaPipeHandDetector | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._session_gen: int = 0
        self._latest: dict[str, Any] | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_annotated: np.ndarray | None = None
        self._t0 = 0.0
        self._last_push_t = 0.0
        # an explicit index/unique_id is the user's own choice (Continuity allowed)
        self._explicit_index = config is not None and (
            self.config.camera_index is not None or bool(self.config.camera_unique_id)
        )

    # -- lifecycle ---------------------------------------------------------
    def _clear_frames(self) -> None:
        """Drop cached frames so a previous session cannot leak into the next."""
        with self._lock:
            self._latest = None
            self._latest_frame = None
            self._latest_annotated = None

    def _drop_pending_cap(self) -> None:
        if self._pending_cap is not None:
            _release_active_capture(self._pending_cap)
            self._pending_cap = None
        self._pending_device = None

    def switch_camera(
        self,
        mode: str | None = None,
        camera_index: int | None | object = _UNSET,
        camera_unique_id: str | None | object = _UNSET,
    ) -> TrackerStatus:
        """Stop any active camera cleanly, wait for release, then start the target."""
        with self._lifecycle_lock:
            self.stop()
            return self.start(mode=mode, camera_index=camera_index, camera_unique_id=camera_unique_id)

    def start(
        self,
        mode: str | None = None,
        camera_index: int | None | object = _UNSET,
        camera_unique_id: str | None | object = _UNSET,
    ) -> TrackerStatus:
        with self._lifecycle_lock:
            if camera_index is not _UNSET:
                self.config.camera_index = int(camera_index) if camera_index is not None else None
            if camera_unique_id is not _UNSET:
                self.config.camera_unique_id = str(camera_unique_id) if camera_unique_id else None
            if camera_index is not _UNSET or camera_unique_id is not _UNSET:
                self._explicit_index = (
                    self.config.camera_index is not None or bool(self.config.camera_unique_id)
                )
            if mode:
                self.config.mode = mode
            if self._thread and self._thread.is_alive():
                return self.status
            self._clear_frames()
            self._drop_pending_cap()
            self.status = TrackerStatus(running=False, requested_mode=self.config.mode,
                                        mirror=bool(self.config.mirror))
            resolved, reason, probe, auth = self._resolve_mode(keep_open=True)
            self.status.auth_status = int(auth.get("status", -1))
            self.status.auth_status_name = str(auth.get("name", ""))
            self.status.reason = reason
            self.status.probe = [p.as_dict() for p in probe]
            if resolved in ("error", "simulated") and self.config.mode == "camera":
                self._drop_pending_cap()
                self.status.mode = "error"
                self.status.error = reason
                self.status.running = False
                self.status.camera_ok = False
                self.status.fallback = False
                return self.status
            if resolved == "simulated":
                self._drop_pending_cap()
                self.status.mode = "simulated"
                self.status.fallback = self.config.mode == "auto"
                self.status.running = True
                self._start_thread()
                return self.status

            # resolved == "camera"
            idx = self.config.camera_index
            self.status.camera_index = idx
            opened, open_reason = self._open_camera()
            if not opened:
                message = open_reason or "无法打开摄像头"
                if self.config.mode == "camera":
                    self.status.mode = "error"
                    self.status.error = message
                    self.status.running = False
                    self.status.camera_ok = False
                    self.status.reason = message
                    return self.status
                self.status.mode = "simulated"
                self.status.fallback = True
                self.status.running = True
                self.status.reason = f"{message}，已自动切换模拟手势演示模式"
                self._start_thread()
                return self.status
            self.status.camera_ok = True
            self.status.mode = "camera"
            try:
                self._detector = MediaPipeHandDetector(
                    max_num_hands=self.config.max_num_hands,
                    model_complexity=self.config.model_complexity,
                    min_detection_confidence=self.config.min_detection_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                )
            except Exception as exc:  # pragma: no cover - mediapipe failure
                LOG.warning("MediaPipe 初始化失败，切换到模拟手势：%s", exc)
                self._release_camera()
                if self.config.mode == "camera":
                    self.status.mode = "error"
                    self.status.error = f"MediaPipe 不可用：{exc}"
                    self.status.reason = self.status.error
                    self.status.running = False
                    self.status.camera_ok = False
                    return self.status
                self.status.mode = "simulated"
                self.status.fallback = True
                self.status.camera_ok = False
                self.status.reason = f"MediaPipe 不可用，已切换到模拟手势：{exc}"
            self.status.running = True
            self._start_thread()
            return self.status

    def _start_thread(self) -> None:
        with self._lock:
            self._session_gen += 1
            session_gen = self._session_gen
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(
            target=self._loop,
            args=(session_gen,),
            name="hand-tracker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> TrackerStatus:
        with self._lifecycle_lock:
            with self._lock:
                self._session_gen += 1
            self._stop.set()
            if self._thread and self._thread is not threading.current_thread():
                self._thread.join(timeout=2.5)
            with _CAMERA_LOCK:
                self._drop_pending_cap()
                self._release_camera()
                if self._detector:
                    self._detector.close()
                    self._detector = None
                self.status.running = False
                self.status.camera_ok = False
                self.status.mode = "idle"
                self._thread = None
                return self.status

    @property
    def running(self) -> bool:
        return bool(
            (self._thread and self._thread.is_alive() and self.status.running)
            or (self.status.running and self.status.mode == "browser")
        )

    # -- internals ---------------------------------------------------------
    def _resolve_mode(self, *, keep_open: bool = False) -> tuple[str, str, list[CameraProbeResult], dict[str, Any]]:
        requested = self.config.mode if self.config.mode in CAMERA_MODES else "auto"
        auth = get_camera_auth_status()
        if requested == "simulated":
            return "simulated", "手动选择模拟手势演示模式", [], auth

        explicit = self.config.camera_index is not None or bool(self.config.camera_unique_id)
        if explicit:
            idx, reason, probe, device, cap = _select_and_maybe_open(
                preferred=int(self.config.camera_index) if self.config.camera_index is not None else None,
                preferred_unique_id=self.config.camera_unique_id,
                keep_open=keep_open,
                width=self.config.width,
                height=self.config.height,
                fps=self.config.fps,
            )
            if idx is not None:
                self.config.camera_index = idx
                self.config.camera_unique_id = device.unique_id if device else self.config.camera_unique_id
                self.status.camera_name = device.name if device else ""
                self.status.camera_unique_id = device.unique_id if device else (self.config.camera_unique_id or "")
                self._pending_cap = cap
                self._pending_device = device
                return "camera", reason, probe, auth
            return "error", reason, probe, auth

        if int(auth.get("status", -1)) in (1, 2):
            message = (f"系统未授权摄像头访问（{auth.get('label_zh', '')}）。"
                       f"请在系统设置中开启摄像头权限，或使用模拟手势模式")
            return ("error" if requested == "camera" else "simulated"), message, [], auth
        if int(auth.get("status", -1)) == 0:
            message = ("尚未授予摄像头权限：请在控制台点击「授权摄像头」由主线程弹窗确认，"
                       "或前往 系统设置 → 隐私与安全性 → 摄像头 授权")
            return ("error" if requested == "camera" else "simulated"), message, [], auth

        ensure_skip_auth_env(auth)
        idx, reason, probe, device, cap = _select_and_maybe_open(
            preferred=None,
            keep_open=keep_open,
            width=self.config.width,
            height=self.config.height,
            fps=self.config.fps,
        )
        if idx is None:
            return ("error" if requested == "camera" else "simulated"), reason, probe, auth
        self.config.camera_index = idx
        self.config.camera_unique_id = device.unique_id if device else None
        self.status.camera_name = device.name if device else ""
        self.status.camera_unique_id = device.unique_id if device else ""
        self._pending_cap = cap
        self._pending_device = device
        return "camera", reason, probe, auth

    def _open_camera(self) -> tuple[bool, str]:
        with _CAMERA_LOCK:
            idx = self.config.camera_index if self.config.camera_index is not None else 0
            ensure_skip_auth_env()
            devices = list_cameras()
            known = next((d for d in devices if self.config.camera_unique_id and d.unique_id == self.config.camera_unique_id), None)
            if known is None:
                known = {d.index: d for d in devices}.get(idx)
            if known is not None and known.is_continuity and not self._explicit_index:
                self._drop_pending_cap()
                return False, "已跳过 iPhone 连续互通相机（未经用户显式选择，避免手机反复弹窗）"

            # Reuse already-opened, warmed-up capture handle when available (zero double-open!)
            if self._pending_cap is not None and self._pending_cap.isOpened():
                cap = self._pending_cap
                dev = self._pending_device or known
                self._pending_cap = None
                self._pending_device = None
                uid = dev.unique_id if dev else (self.config.camera_unique_id or "")
                self._cap = cap
                self.status.camera_index = idx
                self.status.camera_unique_id = uid
                _register_active_capture(cap, idx, uid, luma=60.0)
                return True, ""

            self._drop_pending_cap()
            _release_active_capture()
            budget = 4.2 if (known is not None and known.is_continuity) else 2.2
            attempts = 45 if (known is not None and known.is_continuity) else 30
            res, cap = _probe_single_capture(
                idx, known, attempts=attempts, pause=0.05, budget=budget,
                width=self.config.width, height=self.config.height, fps=self.config.fps,
                keep_open=True,
            )
            if not res.usable or cap is None:
                return False, f"摄像头 #{idx} {res.reason or '已打开但读不到有效画面'}"
            uid = known.unique_id if known else (self.config.camera_unique_id or "")
            self._cap = cap
            self.status.camera_index = idx
            self.status.camera_unique_id = uid
            _register_active_capture(cap, idx, uid, luma=res.mean_luma)
            return True, ""

    def _release_camera(self) -> None:
        with self._lock:
            cap = self._cap
            self._cap = None
        if cap is not None:
            _release_active_capture(cap)

    def _loop(self, session_gen: int | None = None) -> None:
        import cv2

        if session_gen is None:
            with self._lock:
                session_gen = self._session_gen

        consecutive_misses = 0
        try:
            while not self._stop.is_set():
                with self._lock:
                    if session_gen != self._session_gen:
                        break
                    mode = self.status.mode
                    cap = self._cap
                loop_start = time.perf_counter()
                payload: dict[str, Any]
                frame: np.ndarray
                if mode == "camera" and cap is not None:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        with self._lock:
                            if session_gen != self._session_gen or self._stop.is_set():
                                break
                        consecutive_misses += 1
                        if consecutive_misses < 5 and not self._stop.is_set():
                            self._stop.wait(0.05)
                            continue
                        self._handle_camera_loss(
                            "摄像头读取中断（可能权限被撤销、设备休眠或被拔出）",
                            session_gen=session_gen,
                        )
                        consecutive_misses = 0
                        continue
                    consecutive_misses = 0
                    bgr = cv2.resize(bgr, (self.config.width, self.config.height))
                    mirrored = bool(self.config.mirror)
                    self.status.mirror = mirrored
                    if mirrored:
                        bgr = cv2.flip(bgr, 1)
                    detected = None
                    if self._detector is not None:
                        try:
                            detected = self._detector.process(bgr, flip_handedness=mirrored)
                        except Exception as exc:
                            LOG.warning("MediaPipe 检测异常（继续采集）：%s", exc)
                    if detected is None:
                        payload = self._empty_payload(bgr)
                        frame = bgr.copy()
                        put_text(frame, "CAMERA - no hand", (10, 24), 0.55, (0, 200, 255))
                    else:
                        payload = {
                            "source": "camera",
                            "timestamp": time.perf_counter() - self._t0,
                            "landmarks": detected["landmarks"],
                            "world_landmarks": detected["world_landmarks"],
                            "handedness": detected["handedness"],
                            "confidence": detected["confidence"],
                            "fps": self.config.fps,
                        }
                        try:
                            frame = self._detector.draw(bgr, detected["result"])
                        except Exception as exc:  # pragma: no cover - keep the stream alive
                            LOG.warning("摄像头画面标注失败：%s", exc)
                            frame = bgr.copy()
                        put_text(frame, "CAMERA", (10, 24), 0.6, (0, 240, 200))
                        self.status.last_handedness = detected["handedness"]
                        self.status.detected += 1
                else:
                    t = time.perf_counter() - self._t0
                    payload = synthetic_hand_frame(
                        t,
                        side=self.config.simulated_side,
                        jitter=self.config.jitter,
                        noise_seed=int(t * 1000) % 9999,
                    )
                    frame = np.full((360, 360, 3), 26, dtype=np.uint8)
                    for gx in range(0, 360, 40):
                        cv2.line(frame, (gx, 0), (gx, 360), (38, 38, 38), 1)
                    for gy in range(0, 360, 40):
                        cv2.line(frame, (0, gy), (360, gy), (38, 38, 38), 1)
                    frame = draw_landmarks_2d(frame, payload["landmarks"], zoom=1.6)
                    put_text(frame, "SIMULATED", (8, 22), 0.55, (0, 200, 255))
                    self.status.last_handedness = payload["handedness"]
                    self.status.detected += 1
                with self._lock:
                    if session_gen != self._session_gen or self._stop.is_set():
                        break
                    self.status.frames += 1
                    self.status.detection_rate = self.status.detected / max(self.status.frames, 1)
                    self.status.fps = 1.0 / max(time.perf_counter() - loop_start, 1e-3)
                    self._latest = payload
                    self._latest_annotated = frame
                    self._latest_frame = frame
                dt = 1.0 / max(self.config.fps, 1.0) - (time.perf_counter() - loop_start)
                if dt > 0:
                    self._stop.wait(dt)
        except Exception as exc:  # pragma: no cover - hardware/driver failure
            LOG.exception("手部追踪线程异常退出")
            cap_to_release: Any = None
            with self._lock:
                if session_gen == self._session_gen:
                    self.status.running = False
                    self.status.mode = "error"
                    self.status.camera_ok = False
                    self.status.error = f"{type(exc).__name__}: {exc}"
                    self.status.reason = f"手部追踪线程异常退出：{type(exc).__name__}: {exc}"
                    cap_to_release = self._cap
                    self._cap = None
            if cap_to_release is not None:
                _release_active_capture(cap_to_release)

    def _handle_camera_loss(self, why: str, session_gen: int | None = None) -> None:
        cap_to_release: Any = None
        with self._lock:
            if session_gen is not None and session_gen != self._session_gen:
                return
            cap_to_release = self._cap
            self._cap = None
            if self.config.mode == "camera":
                self.status.mode = "error"
                self.status.camera_ok = False
                self.status.running = False
                self.status.error = why
                self.status.reason = f"{why}；摄像头模式已停止，请检查权限或重新连接后重启"
                self._stop.set()
            else:
                self.status.mode = "simulated"
                self.status.camera_ok = False
                self.status.fallback = True
                self.status.reason = f"{why}，已自动切换模拟手势演示模式"
        if cap_to_release is not None:
            _release_active_capture(cap_to_release)

    def _empty_payload(self, frame: np.ndarray) -> dict[str, Any]:
        return {
            "source": "camera",
            "timestamp": time.perf_counter() - self._t0,
            "landmarks": None,
            "world_landmarks": None,
            "handedness": None,
            "confidence": 0.0,
            "fps": self.config.fps,
        }

    # -- browser (getUserMedia) fallback -----------------------------------
    def push_frame(self, bgr_frame: np.ndarray) -> dict[str, Any]:
        """Fallback for `getUserMedia` frames pushed by the frontend.

        Enforces single-channel mutual exclusion: if a native backend camera
        or simulated worker thread is running, it is stopped and released first.
        """
        import cv2

        arr = np.asarray(bgr_frame)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError("推帧格式必须为 HxWx3/HxWx4 的图像")
        with self._lifecycle_lock:
            if (self._thread and self._thread.is_alive()) or self._cap is not None:
                self.stop()
            now = time.perf_counter()
            if self._t0 <= 0.0:
                self._t0 = now
            if self._last_push_t > 0.0:
                self.status.fps = 1.0 / max(now - self._last_push_t, 1e-3)
            self._last_push_t = now
            self.status.running = True
            self.status.mode = "browser"
            self.status.camera_ok = True
            self.status.error = ""
            self.status.fallback = False
            self.status.reason = "浏览器摄像头帧直传中"

            bgr = arr[:, :, :3].copy() if arr.shape[2] == 4 else arr.copy()
            bgr = cv2.resize(bgr, (self.config.width, self.config.height))
            mirrored = bool(self.config.mirror)
            self.status.mirror = mirrored
            if mirrored:
                bgr = cv2.flip(bgr, 1)
            if self._detector is None:
                try:
                    self._detector = MediaPipeHandDetector(
                        max_num_hands=self.config.max_num_hands,
                        model_complexity=self.config.model_complexity,
                        min_detection_confidence=self.config.min_detection_confidence,
                        min_tracking_confidence=self.config.min_tracking_confidence,
                    )
                except Exception as exc:  # pragma: no cover - mediapipe failure
                    LOG.warning("推帧模式 MediaPipe 初始化失败：%s", exc)
                    self._detector = None
            detected = None
            if self._detector is not None:
                try:
                    detected = self._detector.process(bgr, flip_handedness=mirrored)
                except Exception as exc:  # pragma: no cover
                    LOG.warning("推帧 MediaPipe 检测异常：%s", exc)
            if detected is None:
                payload = {"source": "browser", "timestamp": time.perf_counter() - self._t0,
                           "landmarks": None, "world_landmarks": None, "handedness": None,
                           "confidence": 0.0, "fps": self.config.fps}
                frame = bgr.copy()
                put_text(frame, "BROWSER - no hand", (10, 24), 0.55, (0, 200, 255))
            else:
                payload = {"source": "browser", "timestamp": time.perf_counter() - self._t0,
                           "landmarks": detected["landmarks"],
                           "world_landmarks": detected["world_landmarks"],
                           "handedness": detected["handedness"],
                           "confidence": detected["confidence"], "fps": self.config.fps}
                frame = self._detector.draw(bgr, detected["result"])
                put_text(frame, "BROWSER", (10, 24), 0.6, (255, 190, 60))
                self.status.last_handedness = detected["handedness"]
                self.status.detected += 1
            with self._lock:
                self._latest = payload
                self._latest_annotated = frame
                self._latest_frame = frame
            self.status.frames += 1
            self.status.detection_rate = self.status.detected / max(self.status.frames, 1)
            return payload

    # -- consumer API ------------------------------------------------------
    def latest(self) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        with self._lock:
            return (dict(self._latest) if self._latest else None), (
                self._latest_annotated.copy() if self._latest_annotated is not None else None
            )

    def frames(self, count: int = 1, timeout: float = 2.0) -> list[dict[str, Any]]:
        """Collect ``count`` fresh frames (used by tests / offline export)."""
        collected: list[dict[str, Any]] = []
        deadline = time.perf_counter() + timeout
        seen = self.status.frames if self.status.frames else -1
        while len(collected) < count and time.perf_counter() < deadline:
            if self.status.frames != seen:
                seen = self.status.frames
                payload, _ = self.latest()
                if payload:
                    collected.append(payload)
            time.sleep(0.01)
        return collected

    def cameras(self) -> dict[str, Any]:
        """Device list + permission status for ``GET /api/hand/cameras``."""
        devices = list_cameras()
        auth = get_camera_auth_status()
        return {
            "cameras": [d.as_dict() for d in devices],
            "auth": auth,
            "selected_index": self.config.camera_index,
            "requested_mode": self.config.mode,
            "status": self.status.as_dict(),
            "auto_candidates": [d.index for d in devices if d.kind in ("builtin", "external")],
            "note": "默认自动选型只会打开内置摄像头（其次外接 UVC）；iPhone 连续互通相机仅手动可选。",
        }


def default_config(mode: str = "auto") -> TrackerConfig:
    sim_side = os.environ.get("MUJOLAB_HAND_SIDE") or os.environ.get("ROBOTERA_HAND_SIDE", "right")
    return TrackerConfig(mode=mode, simulated_side=sim_side if sim_side in {"right", "left"} else "right")


__all__ = [
    "AUTH_LABELS_ZH", "AUTH_STATUS_NAMES", "AVFoundationCapture", "CAMERA_MODES", "CAMERA_PRIVACY_URL",
    "CameraDevice", "CameraProbeResult", "HandTracker", "MediaPipeHandDetector",
    "TrackerConfig", "TrackerStatus", "default_config", "draw_landmarks_2d",
    "ensure_skip_auth_env", "get_camera_auth_status", "list_cameras",
    "open_camera_privacy_settings", "pick_camera", "probe_cameras",
    "request_camera_access", "select_camera_index",
]
