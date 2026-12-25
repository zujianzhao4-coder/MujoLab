"""Open-source portability, cloud parameterization, LLM preset SSRF, and unified agent tool tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import mujoco
import pytest
from fastapi.testclient import TestClient

from studio.api.server import create_app
from studio.api.state import AppState
from studio.core import cloud_sync
from studio.core.config import GENERATED_DIR
from studio.nl import controller as nl_controller
from studio.nl.controller import (
    LLM_PROVIDER_PRESETS,
    get_llm_provider_presets,
    validate_llm_base_url,
)
from studio.nl.tools import (
    RESEARCH_TOOL_NAMES,
    SIM_TOOLS,
    SimToolExecutor,
    get_all_agent_tools,
)
from studio.teleop.grasp_scene import build_grasp_scene_model

_PERSONAL_PATH_RE = re.compile(r"(/Users/|/home/|[A-Za-z]:\\\\)")


# ---------------------------------------------------------------------------
# 1. Generated models portability & MuJoCo compilation
# ---------------------------------------------------------------------------
def test_generated_models_have_zero_personal_paths_and_compile_in_mujoco() -> None:
    files = sorted(
        p for p in GENERATED_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".xml", ".urdf")
    )
    assert len(files) >= 7, f"Expected generated XML/URDF assets in {GENERATED_DIR}, found {len(files)}"

    for model_file in files:
        text = model_file.read_text(encoding="utf-8")
        assert "/Users/" not in text, f"Found macOS personal path leak in {model_file.name}"
        assert "/home/" not in text, f"Found Linux personal path leak in {model_file.name}"
        assert not _PERSONAL_PATH_RE.search(text), f"Found absolute personal path in {model_file.name}"

        model = mujoco.MjModel.from_xml_path(str(model_file))
        assert model.nbody > 1, f"{model_file.name} loaded with unexpected nbody={model.nbody}"
        assert model.nmesh > 0, f"{model_file.name} loaded with 0 meshes"

    # Verify grasp scene builder still compiles portable relative XHand MJCFs via from_xml_string
    for hand_id in ("robotera_xhand_right", "robotera_xhand_left"):
        grasp_model, objects = build_grasp_scene_model(hand_id)
        assert grasp_model.nmesh >= 50
        assert len(objects) >= 3


# ---------------------------------------------------------------------------
# 2. Cloud sync parameterization & backward compatibility
# ---------------------------------------------------------------------------
def test_cloud_sync_config_env_and_file_overrides_preserve_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "studio_cfg"
    monkeypatch.setenv("ROBOTERA_CONFIG_DIR", str(cfg_dir))
    monkeypatch.delenv(cloud_sync.ENV_RCLONE_REMOTE, raising=False)
    monkeypatch.delenv(cloud_sync.ENV_CLOUD_BUNDLES_DIR, raising=False)
    monkeypatch.delenv(cloud_sync.ENV_CLOUD_CLIPS_DIR, raising=False)

    # Default backward-compatible behavior
    default_cfg = cloud_sync.get_cloud_config()
    assert default_cfg["source"] == "default"
    assert default_cfg["remote_name"] == cloud_sync.REMOTE_NAME
    assert default_cfg["remote_bundles_dir"] == cloud_sync.REMOTE_BUNDLES_DIR
    assert default_cfg["remote_clips_dir"] == cloud_sync.REMOTE_CLIPS_DIR

    # Optional user config file (~/.config/mujolab/cloud_config.json)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "cloud_config.json").write_text(
        json.dumps({
            "remote_name": "lab-s3",
            "bundles_dir": "robotics/bundles",
            "clips_dir": "robotics/clips",
        }),
        encoding="utf-8",
    )
    file_cfg = cloud_sync.get_cloud_config()
    assert file_cfg["source"] == "config_file"
    assert file_cfg["remote_name"] == "lab-s3"
    assert file_cfg["remote_bundles_dir"] == "lab-s3:robotics/bundles/"
    assert file_cfg["remote_clips_dir"] == "lab-s3:robotics/clips/"

    # Environment variable override takes highest precedence
    monkeypatch.setenv(cloud_sync.ENV_RCLONE_REMOTE, "oss-team")
    monkeypatch.setenv(cloud_sync.ENV_CLOUD_BUNDLES_DIR, "sim/scene_bundles")
    monkeypatch.setenv(cloud_sync.ENV_CLOUD_CLIPS_DIR, "sim/ready_clips")

    env_cfg = cloud_sync.get_cloud_config()
    assert env_cfg["source"] == "env"
    assert env_cfg["remote_name"] == "oss-team"
    assert env_cfg["remote_bundles_dir"] == "oss-team:sim/scene_bundles/"
    assert env_cfg["remote_clips_dir"] == "oss-team:sim/ready_clips/"

    # get_cloud_status uses active env-configured remote
    monkeypatch.setattr(cloud_sync, "find_rclone", lambda: "/usr/bin/rclone")
    monkeypatch.setattr(
        cloud_sync.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="oss-team:\n", stderr=""),
    )
    status = cloud_sync.get_cloud_status(exports_dir=tmp_path)
    assert status["ok"] is True
    assert status["remote_name"] == "oss-team"
    assert status["remote_ready"] is True
    assert status["gdrive_main_ready"] is True
    assert status["remote_bundles_dir"] == "oss-team:sim/scene_bundles/"
    assert status["remote_clips_dir"] == "oss-team:sim/ready_clips/"


# ---------------------------------------------------------------------------
# 3. Open-source LLM provider presets & SSRF validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "allowed_url",
    [
        "http://127.0.0.1:11434/v1",
        "http://localhost:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://127.0.0.1:1234/v1",
        "http://localhost:1234/v1",
        "http://127.0.0.1:3425/v1",
        "http://localhost:3425/v1",
        "https://openrouter.ai/api/v1",
        "https://api.deepseek.com/v1",
        "https://api.openai.com/v1",
    ],
)
def test_llm_base_url_allows_local_inference_and_https_presets(allowed_url: str) -> None:
    assert validate_llm_base_url(allowed_url) == allowed_url.rstrip("/")


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/v1",
        "https://10.0.0.1/v1",
        "http://192.168.1.20:11434/v1",
        "http://127.0.0.1:8765/v1",
        "http://localhost:8765/v1",
        "http://127.0.0.1:8800/v1",
        "https://127.0.0.1:11434/v1",
        "http://user:pass@127.0.0.1:11434/v1",
        "http://[::1]:11434/v1",
        "file:///etc/passwd",
    ],
)
def test_llm_base_url_still_blocks_ssrf_targets(blocked_url: str) -> None:
    with pytest.raises(ValueError):
        validate_llm_base_url(blocked_url)


def test_llm_provider_presets_exposed_in_config_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "nl_cfg"
    monkeypatch.setattr(nl_controller, "CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(nl_controller, "CONFIG_FILE", cfg_dir / "llm_config.json")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    expected_ids = {"deepseek", "openai", "ollama", "vllm", "openrouter", "custom"}
    assert expected_ids.issubset(set(LLM_PROVIDER_PRESETS.keys()))
    assert LLM_PROVIDER_PRESETS["ollama"]["base_url"] == "http://127.0.0.1:11434/v1"
    assert LLM_PROVIDER_PRESETS["vllm"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert get_llm_provider_presets() == LLM_PROVIDER_PRESETS

    st = AppState(motions_dir=tmp_path / "motions", exports_dir=tmp_path / "exports")
    app = create_app(st, motions_dir=tmp_path / "motions")
    try:
        with TestClient(app) as client:
            cfg = client.get("/api/nl/config")
            assert cfg.status_code == 200
            body = cfg.json()
            assert "presets" in body
            assert expected_ids.issubset(set(body["presets"].keys()))
            assert body["presets"]["ollama"]["base_url"] == "http://127.0.0.1:11434/v1"

            # Selecting local Ollama preset works without API key
            save_r = client.post("/api/nl/config", json={"provider": "ollama"})
            assert save_r.status_code == 200, save_r.text
            saved = save_r.json()
            assert saved["provider"] == "ollama"
            assert saved["base_url"] == "http://127.0.0.1:11434/v1"
            assert saved["configured"] is True
    finally:
        st.close()


# ---------------------------------------------------------------------------
# 4. Unified Copilot tools & mounted routes_agent endpoints
# ---------------------------------------------------------------------------
def test_unified_agent_tools_and_mounted_routes(tmp_path: Path) -> None:
    assert len(SIM_TOOLS) == 12
    all_tools = get_all_agent_tools()
    tool_names = {t["function"]["name"] for t in all_tools}
    assert len(all_tools) >= 29
    assert set(RESEARCH_TOOL_NAMES).issubset(tool_names)

    st = AppState(motions_dir=tmp_path / "motions", exports_dir=tmp_path / "exports")
    app = create_app(st, motions_dir=tmp_path / "motions")
    try:
        executor = SimToolExecutor(st)
        targets_res = executor.execute("list_compute_targets", {})
        assert targets_res["ok"] is True
        assert isinstance(targets_res.get("targets"), list)

        unknown_res = executor.execute("nonexistent_tool_abc", {})
        assert unknown_res["ok"] is False

        with TestClient(app) as client:
            # Backward-compatible /api/nl/tools stays 12 core simulator tools
            assert client.get("/api/nl/tools").json()["count"] == 12

            # Mounted routes_agent endpoints expose full unified research pipeline
            r_tools = client.get("/api/agent/tools")
            assert r_tools.status_code == 200
            assert r_tools.json()["count"] == len(all_tools)

            r_pipe = client.get("/api/agent/pipeline")
            assert r_pipe.status_code == 200
            assert set(r_pipe.json()["stages"].keys()) == {"env", "sim", "compute", "rl", "sim2real"}

            r_s2r = client.get("/api/sim2real/targets")
            assert r_s2r.status_code == 200
            assert set(r_s2r.json()["target_ids"]) == {
                "generic_onnx",
                "robotera_sdk",
                "unitree_sdk2",
                "ros2_control",
            }
    finally:
        st.close()
