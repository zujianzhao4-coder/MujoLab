"""Shared paths, helpers, MediaPipe guards, and configuration dataclasses.

All paths are derived dynamically from ``Path(__file__).resolve()`` so the
package can be moved without edits. No absolute user paths are hard-coded.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .filters import ExponentialSmoother, HAND_FILTER_PRESETS, OneEuroFilter

ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent
STUDIO_DIR: Path = ROOT_DIR / "studio"
APP_DIR: Path = ROOT_DIR / "app"
SCRIPTS_DIR: Path = ROOT_DIR / "scripts"
MODELS_DIR: Path = ROOT_DIR / "models"
GENERATED_DIR: Path = ROOT_DIR / "generated"
EXAMPLES_DIR: Path = ROOT_DIR / "examples"
MOTIONS_DIR: Path = ROOT_DIR / "motions"
EXPORTS_DIR: Path = ROOT_DIR / "exports"
POLICIES_DIR: Path = ROOT_DIR / "policies"
WEB_DIR: Path = ROOT_DIR / "web"
TESTS_DIR: Path = ROOT_DIR / "tests"
ASSETS_DIR: Path = ROOT_DIR / "assets"
def venv_bin_dir(root_dir: Path | None = None) -> Path:
    """Return the platform-appropriate ``.venv`` executable directory."""
    if root_dir is None:
        root = ROOT_DIR
    else:
        root = root_dir.resolve() if isinstance(root_dir, Path) else Path(root_dir).resolve()
    return root / ".venv" / ("Scripts" if os.name == "nt" else "bin")


def venv_python_path(root_dir: Path | None = None) -> Path:
    """Return the platform-appropriate Python executable inside ``.venv``."""
    exe = "python.exe" if os.name == "nt" else "python"
    return venv_bin_dir(root_dir) / exe


def venv_mjpython_path(root_dir: Path | None = None) -> Path:
    """Return the platform-appropriate ``mjpython`` executable inside ``.venv``."""
    exe = "mjpython.exe" if os.name == "nt" else "mjpython"
    return venv_bin_dir(root_dir) / exe


VENV_PYTHON: Path = venv_python_path(ROOT_DIR)
VENV_MJPYTHON: Path = venv_mjpython_path(ROOT_DIR)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

LOG = logging.getLogger("mujolab")


class MediaPipeUnavailable(RuntimeError):
    """Raised when MediaPipe (or its legacy ``solutions`` API) is missing."""


MP_INSTALL_HINT = (
    "MediaPipe 的 solutions API 不可用（属于可选 [vision] 扩展，核心 MuJoCo 仿真可无此依赖运行）。请确认：\n"
    "  1) 已在项目虚拟环境安装视觉扩展：pip install -e '.[vision]' 或 pip install 'mediapipe==0.10.21'\n"
    "  2) 不要使用 mediapipe>=0.10.30 或 1.x（这些版本已移除 mp.solutions.hands / mp.solutions.pose）；\n"
    "  3) mediapipe 0.10.15~0.10.21 依赖 numpy<2，安装器会自动把 numpy 降到 1.26.x（MuJoCo 4.0.1 兼容）。\n"
    f"当前解释器：{sys.executable}"
)


def load_mediapipe() -> Any:
    """Import MediaPipe and assert the legacy ``solutions`` API exists."""
    try:
        import mediapipe as mp  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the venv
        raise MediaPipeUnavailable(f"未找到 mediapipe：{exc}\n{MP_INSTALL_HINT}") from exc

    if not hasattr(mp, "solutions"):
        raise MediaPipeUnavailable(
            f"mediapipe {getattr(mp, '__version__', '?')} 缺少 solutions API。\n{MP_INSTALL_HINT}"
        )
    return mp


def require_solutions(submodule: str) -> Any:
    """Return ``mediapipe.solutions.<submodule>`` with the version guard."""
    mp = load_mediapipe()
    mod = getattr(mp.solutions, submodule, None)
    if mod is None:  # pragma: no cover - only on exotic builds
        raise MediaPipeUnavailable(
            f"mediapipe {getattr(mp, '__version__', '?')} 不包含 solutions.{submodule}。\n{MP_INSTALL_HINT}"
        )
    return mod


def clamp(value: float, lo: float, hi: float) -> float:
    v = float(value)
    if math.isnan(v):
        return float(lo) if 0.0 < lo else float(hi) if 0.0 > hi else 0.0
    return float(lo) if v < lo else float(hi) if v > hi else v


def finite_float(
    value: Any,
    name: str = "value",
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    """Strictly parse a finite float (rejecting NaN/Inf/bool/garbage) and optionally clamp."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} 必须是有限数值")
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有效数值") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数值，不能为 NaN 或 Inf")
    if lo is not None and v < lo:
        v = float(lo)
    if hi is not None and v > hi:
        v = float(hi)
    return float(v)


def safe_float(value: Any, default: float = 0.0, ndigits: int | None = None) -> float:
    """Convert to a JSON-compliant finite float, falling back to ``default`` on NaN/Inf."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(default)
    if not math.isfinite(v):
        v = float(default)
    return round(v, ndigits) if ndigits is not None else v


def lerp_norm(value: float, lo: float, hi: float) -> float:
    """Map an absolute value into a normalised position inside [lo, hi]."""
    if hi - lo < 1e-9:
        return 0.0
    return clamp((value - lo) / (hi - lo), 0.0, 1.0)


def denorm_norm(norm: float, lo: float, hi: float) -> float:
    return clamp(lo + clamp(norm, 0.0, 1.0) * (hi - lo), lo, hi)


def angle_between(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Flexion angle (rad) at vertex ``b`` of the polyline a-b-c."""
    import numpy as np

    va = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    vc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    na, nc = float(np.linalg.norm(va)), float(np.linalg.norm(vc))
    if na < 1e-9 or nc < 1e-9:
        return 0.0
    cosv = float(np.dot(va, vc) / (na * nc))
    return float(np.arccos(clamp(cosv, -1.0, 1.0)))


def smooth_curve(x: Any, window: int = 9, poly: int = 2) -> Any:
    """Savitzky-Golay smoothing along axis 0, falling back to a moving average."""
    import numpy as np

    arr = np.asarray(x, dtype=float)
    if arr.shape[0] < 3:
        return arr
    win = int(window)
    if win % 2 == 0:
        win += 1
    win = min(win, arr.shape[0] if arr.shape[0] % 2 == 1 else arr.shape[0] - 1)
    if win < 3 or win <= poly:
        return arr
    try:
        from scipy.signal import savgol_filter  # noqa: PLC0415

        return savgol_filter(arr, win, min(poly, win - 1), axis=0, mode="interp")
    except Exception:  # pragma: no cover - scipy is installed in the venv
        kernel = np.ones(win, dtype=float) / win
        padded = np.pad(arr, ((win // 2, win // 2), *[(0, 0)] * (arr.ndim - 1)), mode="edge")
        return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 0, padded)[
            : arr.shape[0]
        ]


def lowpass_curve(x: Any, alpha: float = 0.35) -> Any:
    """First order IIR low-pass. ``alpha`` = weight of the newest sample."""
    import numpy as np

    arr = np.asarray(x, dtype=float)
    if arr.shape[0] == 0:
        return arr
    out = np.empty_like(arr)
    out[0] = arr[0]
    a = clamp(alpha, 1e-3, 1.0)
    for i in range(1, arr.shape[0]):
        out[i] = out[i - 1] + a * (arr[i] - out[i - 1])
    return out


def quat_from_matrix(mat: Any) -> Any:
    """Rotation matrix (3x3) -> MuJoCo wxyz quaternion."""
    import mujoco
    import numpy as np

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=float).reshape(9))
    return q


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def mjpython_env() -> dict[str, str]:
    """Env for child processes that must not import the parent's MuJoCo GL context."""
    env = dict(os.environ)
    env.setdefault("MJPYTHON_BIN", str(VENV_MJPYTHON))
    env.setdefault("MPLCONFIGDIR", "/tmp/mujolab-matplotlib")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def flatten(seq: Iterable[Iterable[Any]]) -> list[Any]:
    return [item for row in seq for item in row]


@dataclass
class HandRetargetConfig:
    """Tuning knobs for :class:`studio.retarget.hand_retarget.HandRetargeter`."""

    max_flex_mcp1_deg: float = 95.0
    max_flex_pip_deg: float = 105.0
    spread_max_deg: float = 16.0
    spread_sign: float = -1.0
    thumb_opposition_norm: float = 0.45
    thumb_mcp1_max_deg: float = 60.0
    thumb_pip_max_deg: float = 70.0
    palm_gain: float = 0.8
    smoothing: float = 0.45
    filter_preset: str = "balanced"
    mirror: bool = True
    finger_scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    finger_scale_named: dict[str, float] = field(default_factory=dict)
    curve_calib: dict[str, dict[str, float]] = field(default_factory=dict)
    knuckle: bool = True

    def post_init_guard(self) -> "HandRetargetConfig":
        self.smoothing = clamp(self.smoothing, 0.05, 1.0)
        if self.filter_preset not in HAND_FILTER_PRESETS:
            self.filter_preset = "balanced"
        self.mirror = bool(self.mirror)
        return self


@dataclass
class VideoRetargetSettings:
    target_fps: float = 30.0
    smooth_window: int = 9
    smooth_poly: int = 3
    lowpass_alpha: float = 1.0
    min_visibility: float = 0.4
    keep_translation: bool = True
    use_ik: bool = True
    ik_backend: str = "mink"
    ik_max_iters: int = 12
    pose_backend: str = "mediapipe_heavy"
    foot_lock: bool = True


__all__ = [
    "APP_DIR",
    "ASSETS_DIR",
    "EXAMPLES_DIR",
    "EXPORTS_DIR",
    "ExponentialSmoother",
    "GENERATED_DIR",
    "HAND_FILTER_PRESETS",
    "HandRetargetConfig",
    "LOG",
    "MODELS_DIR",
    "MOTIONS_DIR",
    "MP_INSTALL_HINT",
    "MediaPipeUnavailable",
    "OneEuroFilter",
    "POLICIES_DIR",
    "ROOT_DIR",
    "SCRIPTS_DIR",
    "STUDIO_DIR",
    "TESTS_DIR",
    "VENV_MJPYTHON",
    "VENV_PYTHON",
    "VideoRetargetSettings",
    "WEB_DIR",
    "angle_between",
    "clamp",
    "denorm_norm",
    "ensure_dir",
    "finite_float",
    "flatten",
    "lerp_norm",
    "load_mediapipe",
    "lowpass_curve",
    "mjpython_env",
    "quat_from_matrix",
    "require_solutions",
    "safe_float",
    "smooth_curve",
    "venv_bin_dir",
    "venv_mjpython_path",
    "venv_python_path",
]
