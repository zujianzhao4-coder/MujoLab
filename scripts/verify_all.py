#!/usr/bin/env python3
"""Batch-verify all registered MuJoCo models with MjModel + mj_step."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio.core.registry import MODELS, ModelSpec  # noqa: E402


def verify_one(spec: ModelSpec, steps: int = 100) -> tuple[bool, str]:
    if not spec.path.exists():
        return False, f"文件缺失: {spec.rel_path}"

    try:
        model = mujoco.MjModel.from_xml_path(str(spec.path))
        data = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        for _ in range(steps):
            mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            return False, "仿真状态出现 NaN/Inf"
        info = (
            f"nbody={model.nbody:<3d} njnt={model.njnt:<3d} "
            f"nq={model.nq:<3d} nu={model.nu:<3d} nmesh={model.nmesh:<3d} "
            f"t={data.time:.3f}s"
        )
        return True, info
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def verify_all(steps: int = 100) -> int:
    passed = 0
    failed = 0
    print(f"MuJoCo 版本: {mujoco.__version__} | 测试模型数: {len(MODELS)} | 步进次数: {steps}\n")
    for idx, spec in enumerate(MODELS, 1):
        ok, msg = verify_one(spec, steps=steps)
        tag = "PASS" if ok else "FAIL"
        print(f"[{idx:02d}/{len(MODELS):02d}] [{tag}] {spec.model_id:<22s} | {msg}")
        if ok:
            passed += 1
        else:
            failed += 1
    print(f"\n汇总: {passed}/{len(MODELS)} 通过, {failed} 失败")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(verify_all())
