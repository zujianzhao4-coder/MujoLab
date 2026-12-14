"""Temporal signal smoothing filters for retargeting and teleoperation."""

from __future__ import annotations

import math
import time

HAND_FILTER_PRESETS: dict[str, tuple[float, float]] = {
    "smooth": (0.8, 0.02),
    "balanced": (1.4, 0.06),
    "fast": (2.6, 0.15),
}


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(lo) if value < lo else float(hi) if value > hi else float(value)


class OneEuroFilter:
    """One-Euro adaptive low-pass filter (Casiez et al., CHI 2012).

    Low ``min_cutoff`` keeps stationary joints nearly jitter-free while ``beta``
    raises the cutoff proportionally to velocity so fast gestures stay crisp.
    """

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.06,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = max(float(min_cutoff), 1e-4)
        self.beta = max(float(beta), 0.0)
        self.d_cutoff = max(float(d_cutoff), 1e-4)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def set_params(
        self,
        min_cutoff: float,
        beta: float,
        d_cutoff: float | None = None,
    ) -> None:
        self.min_cutoff = max(float(min_cutoff), 1e-4)
        self.beta = max(float(beta), 0.0)
        if d_cutoff is not None:
            self.d_cutoff = max(float(d_cutoff), 1e-4)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(
        self,
        x: float,
        t: float | None = None,
        dt: float | None = None,
    ) -> float:
        val = float(x)
        if not math.isfinite(val):
            return self._x_prev if self._x_prev is not None else 0.0
        if self._x_prev is None:
            self._x_prev = val
            self._dx_prev = 0.0
            self._t_prev = time.perf_counter() if t is None else float(t)
            return val
        if dt is not None:
            dt_val = float(dt)
            if t is not None:
                self._t_prev = float(t)
        elif t is not None:
            now = float(t)
            dt_val = now - (self._t_prev if self._t_prev is not None else now)
            self._t_prev = now
            if dt_val <= 0.0:
                dt_val = 1.0 / 30.0
                self._dx_prev = 0.0
        else:
            now = time.perf_counter()
            dt_val = now - (self._t_prev if self._t_prev is not None else now)
            self._t_prev = now
        dt_val = _clamp(dt_val, 1e-4, 0.5)
        dx = (val - self._x_prev) / dt_val
        a_d = self._alpha(self.d_cutoff, dt_val)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt_val)
        x_hat = a * val + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    def __call__(
        self,
        x: float,
        t: float | None = None,
        dt: float | None = None,
    ) -> float:
        return self.filter(x, t=t, dt=dt)


class ExponentialSmoother:
    """First-order exponential moving average filter."""

    def __init__(self, alpha: float = 0.45) -> None:
        self.alpha = _clamp(alpha, 1e-3, 1.0)
        self._prev: float | None = None

    def set_alpha(self, alpha: float) -> None:
        self.alpha = _clamp(alpha, 1e-3, 1.0)

    def reset(self) -> None:
        self._prev = None

    def filter(self, x: float) -> float:
        val = float(x)
        if not math.isfinite(val):
            return self._prev if self._prev is not None else 0.0
        if self._prev is None:
            self._prev = val
            return val
        self._prev = self.alpha * val + (1.0 - self.alpha) * self._prev
        return self._prev

    def __call__(self, x: float) -> float:
        return self.filter(x)
