"""Unit & API contract tests for MujoLab schema-driven settings & integrations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from studio.agent.research_tools import ResearchAgentExecutor
from studio.api.server import create_app
from studio.api.state import AppState
from studio.core.settings import (
    export_json_schema,
    get_settings_snapshot,
    patch_settings,
    replace_settings_raw,
    reset_settings,
    settings_file_path,
)


def test_settings_store_persistence_validation_and_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUJOLAB_CONFIG_DIR", str(tmp_path))

    snap0 = get_settings_snapshot()
    assert snap0["ok"] is True
    assert snap0["effective"]["workbench"]["theme"] == "light"
    assert snap0["effective"]["simulation"]["default_kp"] == 120.0
    assert snap0["modified_keys"] == []

    # Dotted key + nested patch
    snap1 = patch_settings(
        {
            "simulation.default_kp": 165.0,
            "sim2real": {"default_target_sdk": "robotera_sdk", "max_tilt_deg": 20.0},
            "keybindings.open_settings": "Mod+Shift+,",
        }
    )
    assert snap1["effective"]["simulation"]["default_kp"] == 165.0
    assert snap1["effective"]["sim2real"]["default_target_sdk"] == "robotera_sdk"
    assert snap1["effective"]["keybindings"]["open_settings"] == "Mod+Shift+,"
    assert set(snap1["modified_keys"]) == {
        "simulation.default_kp",
        "sim2real.default_target_sdk",
        "sim2real.max_tilt_deg",
        "keybindings.open_settings",
    }

    # Persisted atomically on disk
    disk = json.loads(settings_file_path().read_text(encoding="utf-8"))
    assert disk["simulation"]["default_kp"] == 165.0
    assert disk["sim2real"]["default_target_sdk"] == "robotera_sdk"

    # Reject unknown keys, out-of-range numbers, and SSRF webhook URLs
    with pytest.raises(ValueError):
        patch_settings({"simulation.nonexistent_knob": 1})
    with pytest.raises(ValueError):
        patch_settings({"simulation.default_kp": 99999})
    with pytest.raises(ValueError):
        patch_settings({"integrations.webhook_url": "http://169.254.169.254/latest/meta-data"})
    with pytest.raises(ValueError):
        patch_settings({"integrations.webhook_url": "http://example.com/hook"})

    # Loopback and external HTTPS webhooks are allowed
    snap_wh = patch_settings({"integrations.webhook_url": "https://hooks.example.com/mujolab"})
    assert snap_wh["effective"]["integrations"]["webhook_url"] == "https://hooks.example.com/mujolab"

    # Raw replacement + section reset
    snap_raw = replace_settings_raw({"workbench": {"theme": "dark"}, "simulation": {"default_kd": 12.5}})
    assert set(snap_raw["modified_keys"]) == {"workbench.theme", "simulation.default_kd"}

    snap_reset = reset_settings(section="workbench")
    assert snap_reset["effective"]["workbench"]["theme"] == "light"
    assert snap_reset["effective"]["simulation"]["default_kd"] == 12.5

    snap_all = reset_settings()
    assert snap_all["modified_keys"] == []

    schema = export_json_schema()
    assert schema["$schema"].endswith("draft/2020-12/schema")
    assert "simulation" in schema["properties"]
    assert "integrations" in schema["properties"]


def test_settings_rest_api_and_mcp_agent_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUJOLAB_CONFIG_DIR", str(tmp_path))

    st = AppState(
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
        motions_dir=tmp_path / "motions",
    )
    app = create_app(state=st)
    try:
        with TestClient(app) as client:
            # GET /api/settings + /api/settings/schema
            r_get = client.get("/api/settings")
            assert r_get.status_code == 200
            d_get = r_get.json()
            assert d_get["ok"] is True
            assert len(d_get["sections"]) == 7

            r_schema = client.get("/api/settings/schema")
            assert r_schema.status_code == 200
            assert "workbench" in r_schema.json()["properties"]

            # PATCH /api/settings + apply_to_sim
            r_patch = client.patch(
                "/api/settings",
                json={
                    "simulation.default_kp": 145,
                    "simulation.default_gravity_preset": "moon",
                    "apply_to_sim": True,
                },
            )
            assert r_patch.status_code == 200
            d_patch = r_patch.json()
            assert d_patch["effective"]["simulation"]["default_kp"] == 145.0
            assert d_patch["applied_sim"]["kp"] == 145.0
            assert d_patch["applied_sim"]["gravity_preset"] == "moon"

            # PUT /api/settings/raw (JSON string error vs valid JSON)
            r_bad_json = client.put("/api/settings/raw", json={"raw_json": "{bad json"})
            assert r_bad_json.status_code == 400

            r_raw = client.put(
                "/api/settings/raw",
                json={"raw_json": json.dumps({"sim2real": {"control_hz": 100}})},
            )
            assert r_raw.status_code == 200
            assert r_raw.json()["effective"]["sim2real"]["control_hz"] == 100

            # GET /api/settings/integrations
            r_int = client.get("/api/settings/integrations")
            assert r_int.status_code == 200
            d_int = r_int.json()
            assert d_int["ok"] is True
            assert d_int["mcp"]["tool_count"] == 42
            assert "mcp_config_json" in d_int["mcp"]
            assert d_int["endpoints"]["ws_sim_url"].endswith("/ws/sim")
            assert len(d_int["rest_catalog"]) >= 6

            # Unified Agent Tool execution (same path as MCP)
            executor = ResearchAgentExecutor(st)
            t_upd = executor.execute(
                "update_workspace_settings",
                {"patch": {"agent.max_tool_rounds": 14}},
            )
            assert t_upd["ok"] is True
            assert t_upd["effective"]["agent"]["max_tool_rounds"] == 14

            t_get = executor.execute("get_workspace_settings", {"section": "agent"})
            assert t_get["ok"] is True
            assert t_get["effective"]["max_tool_rounds"] == 14

            # POST /api/settings/reset
            r_rst = client.post("/api/settings/reset", json={})
            assert r_rst.status_code == 200
            assert r_rst.json()["modified_keys"] == []
    finally:
        st.close()
