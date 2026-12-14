"""L1 Differential IK (Mink + DLS-IK) and GVHMR/SMPL-X .npz importer tests."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.registry import MODEL_BY_ID
from studio.retarget.smplx_importer import import_npz_motion, load_gvhmr_npz
from studio.sim.motion_library import KEYFRAME_FILE, METADATA_FILE, TRAJECTORY_FILE, load_trajectory

IK_TARGET_MODELS = ("robotera_l7", "unitree_g1", "agibot_x2", "fourier_gr2")


def test_sample_npz_exists_and_has_expected_keys(project_root: Path) -> None:
    npz_path = project_root / "examples" / "sample_smplx_sidestep.npz"
    assert npz_path.is_file()
    arrays = load_gvhmr_npz(npz_path)
    for key in ("joints_3d", "root_trans", "root_orient", "body_pose", "transl", "global_orient", "fps"):
        assert key in arrays, f"缺少键: {key}"
    assert arrays["joints_3d"].ndim == 3
    assert arrays["joints_3d"].shape[1] == 24
    assert float(np.asarray(arrays["fps"]).reshape(-1)[0]) == pytest.approx(30.0)


@pytest.mark.parametrize("model_id", IK_TARGET_MODELS)
def test_ik_retarget_four_humanoids(model_id: str, project_root: Path, tmp_motions: Path) -> None:
    npz_path = project_root / "examples" / "sample_smplx_sidestep.npz"
    res = import_npz_motion(npz_path, model_id=model_id, motion_name="smplx_sidestep", motions_dir=tmp_motions)
    assert res.backend in ("mink", "dls_ik")
    assert res.frames >= 60

    mdir = tmp_motions / res.motion_id
    for fname in (TRAJECTORY_FILE, METADATA_FILE, KEYFRAME_FILE):
        assert (mdir / fname).is_file()

    traj = load_trajectory(mdir)
    qpos = np.asarray(traj["qpos"], dtype=float)
    assert np.all(np.isfinite(qpos))
    assert np.all(np.isfinite(traj["qvel"]))
    assert np.all(np.isfinite(traj["ctrl"]))

    model = mujoco.MjModel.from_xml_path(str(MODEL_BY_ID[model_id].path))
    assert qpos.shape[1] == model.nq
    for j in range(model.njnt):
        if int(model.jnt_limited[j]) == 1:
            adr = int(model.jnt_qposadr[j])
            lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
            assert np.all(qpos[:, adr] >= lo - 1e-6), f"{model_id} jnt {j} < lo"
            assert np.all(qpos[:, adr] <= hi + 1e-6), f"{model_id} jnt {j} > hi"

    if model_id == "robotera_l7":
        y_span = float(np.ptp(qpos[:, 1]))
        assert y_span >= 0.15, f"robotera_l7 y_span={y_span:.4f} < 0.15"
        knee_span = 0.0
        for j in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if "knee" in jname.lower():
                knee_span = max(knee_span, float(np.ptp(qpos[:, int(model.jnt_qposadr[j])])))
        assert knee_span >= 0.35, f"robotera_l7 knee_span={knee_span:.4f} < 0.35"


def test_dls_ik_fallback_and_import_npz_api(
    project_root: Path,
    tmp_path: Path,
    tmp_motions: Path,
) -> None:
    npz_path = project_root / "examples" / "sample_smplx_sidestep.npz"
    res_dls = import_npz_motion(
        npz_path,
        model_id="robotera_l7",
        motion_name="dls_check",
        motions_dir=tmp_motions,
        ik_backend="dls_ik",
    )
    assert res_dls.backend == "dls_ik"
    traj = load_trajectory(tmp_motions / res_dls.motion_id)
    assert np.all(np.isfinite(traj["qpos"]))

    state = AppState(
        motions_dir=tmp_motions,
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    app = create_app(state, motions_dir=tmp_motions, examples_dir=project_root / "examples")
    try:
        with TestClient(app) as client:
            with npz_path.open("rb") as fh:
                resp = client.post(
                    "/api/motions/import_npz",
                    files={"file": ("sample_smplx_sidestep.npz", fh, "application/octet-stream")},
                    data={"model_id": "robotera_l7", "motion_name": "api_sidestep"},
                )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is True
            assert body["motion"]["model_id"] == "robotera_l7"
            assert body["stats"]["backend"] in ("mink", "dls_ik")
            assert body["stats"]["frames"] >= 60
            assert (tmp_motions / body["motion"]["motion_id"] / TRAJECTORY_FILE).is_file()
    finally:
        state.close()
