"""Automated open-source release hygiene, zero-mesh cold-start, and packaging audit tests."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from studio.core.config import ROOT_DIR
from studio.core.registry import BUILTIN_SANDBOX_MODEL_ID, BUILTIN_SANDBOX_SPEC
from studio.sim import engine as sim_engine
from studio.sim.engine import SimStudio

_MESH_REF_RE = re.compile(r"\.(stl|obj|dae)\b", re.IGNORECASE)
_PERSONAL_PATH_RE = re.compile(r"(/Users/|/home/zzj)")
_API_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")

_SOURCE_SCAN_DIRS: tuple[str, ...] = (
    "studio",
    "rl_lab",
    "scripts",
    "app",
    "frontend/src",
)
_SOURCE_SCAN_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".css",
        ".html",
        ".sh",
        ".ps1",
        ".c",
        ".h",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".md",
    }
)
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {"__pycache__", "node_modules", ".venv", ".git", "dist", ".pytest_cache"}
)


def test_builtin_sandbox_biped_is_compact_zero_mesh_and_compiles() -> None:
    xml_path = ROOT_DIR / "models" / "builtin" / "mujolab_sandbox_biped.xml"
    assert xml_path.is_file(), f"Missing built-in sandbox XML: {xml_path}"

    size_bytes = xml_path.stat().st_size
    assert 0 < size_bytes < 20 * 1024, f"Expected sandbox XML < 20 KB, got {size_bytes} bytes"

    xml_text = xml_path.read_text(encoding="utf-8")
    mesh_hits = _MESH_REF_RE.findall(xml_text)
    assert not mesh_hits, f"Built-in sandbox XML must not reference external meshes, found: {mesh_hits}"

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    assert int(model.nmesh) == 0, f"Expected 0 external meshes, got {model.nmesh}"
    assert int(model.nu) == 21, f"Expected 21 actuated DoFs, got {model.nu}"
    assert int(model.nbody) > 1

    for _ in range(25):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos)), "Non-finite qpos after stepping sandbox biped"
    assert np.all(np.isfinite(data.qvel)), "Non-finite qvel after stepping sandbox biped"


def test_sim_studio_falls_back_to_builtin_sandbox_when_upstream_meshes_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studio.core import registry as reg_mod

    def _only_builtin_ready(spec, *_args, **_kwargs) -> bool:
        return getattr(spec, "model_id", "") == BUILTIN_SANDBOX_MODEL_ID

    monkeypatch.setattr(reg_mod, "model_asset_ready", _only_builtin_ready)
    monkeypatch.setattr(sim_engine, "model_asset_ready", _only_builtin_ready)

    studio = SimStudio(model_id="robotera_l7")
    try:
        assert studio.using_builtin_fallback is True
        assert studio.model_id == BUILTIN_SANDBOX_MODEL_ID
        assert studio.requested_model_id == "robotera_l7"
        assert studio.model is not None and studio.data is not None
        assert Path(BUILTIN_SANDBOX_SPEC.path).is_file()

        state = studio.state(light=True)
        assert state["using_builtin_fallback"] is True
        assert state["model_id"] == BUILTIN_SANDBOX_MODEL_ID

        metrics_hold = studio.step(20)
        assert metrics_hold["finite"] is True
        assert np.all(np.isfinite(studio.data.qpos))
        assert np.all(np.isfinite(studio.data.qvel))

        studio.set_mode("pd_servo")
        metrics_pd = studio.step(20)
        assert metrics_pd["finite"] is True
        assert np.all(np.isfinite(studio.data.qpos))
        assert np.all(np.isfinite(studio.data.qvel))
    finally:
        studio.close()


def test_bootstrap_script_imports_only_python_stdlib_and_runs_check() -> None:
    bootstrap_path = ROOT_DIR / "scripts" / "bootstrap.py"
    assert bootstrap_path.is_file()

    tree = ast.parse(bootstrap_path.read_text(encoding="utf-8"), filename=str(bootstrap_path))
    non_stdlib: list[str] = []
    stdlib_names = set(sys.stdlib_module_names)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in stdlib_names:
                    non_stdlib.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                non_stdlib.append(f".{node.module or ''}")
                continue
            if node.module:
                top = node.module.split(".", 1)[0]
                if top not in stdlib_names:
                    non_stdlib.append(node.module)

    assert not non_stdlib, f"scripts/bootstrap.py must only import stdlib modules, found: {non_stdlib}"

    proc = subprocess.run(
        [sys.executable, str(bootstrap_path), "--check", "--json"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"bootstrap --check failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload.get("ok") is True


def test_packaging_container_installer_and_ci_configs_are_valid() -> None:
    # 1. pyproject.toml
    pyproject_path = ROOT_DIR / "pyproject.toml"
    assert pyproject_path.is_file()
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "mujolab"
    assert pyproject["project"]["scripts"]["mujolab"] == "studio.cli:main"
    extras = pyproject["project"]["optional-dependencies"]
    for extra_name in ("vision", "desktop", "terminal", "full"):
        assert extra_name in extras, f"Missing optional-dependencies extra: {extra_name}"

    # 2. Dockerfile
    dockerfile_path = ROOT_DIR / "Dockerfile"
    assert dockerfile_path.is_file()
    dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
    assert "FROM " in dockerfile_text
    assert "EXPOSE 8765" in dockerfile_text
    assert "mujolab" in dockerfile_text

    # 3. docker-compose.yml
    compose_path = ROOT_DIR / "docker-compose.yml"
    assert compose_path.is_file()
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(compose, dict)
    assert "mujolab" in compose.get("services", {})

    # 4. .devcontainer/devcontainer.json
    devcontainer_path = ROOT_DIR / ".devcontainer" / "devcontainer.json"
    assert devcontainer_path.is_file()
    devcontainer = json.loads(devcontainer_path.read_text(encoding="utf-8"))
    assert 8765 in devcontainer.get("forwardPorts", [])

    # 5. install.sh & install.ps1
    install_sh = ROOT_DIR / "install.sh"
    install_ps1 = ROOT_DIR / "install.ps1"
    assert install_sh.is_file()
    assert install_ps1.is_file()
    sh_text = install_sh.read_text(encoding="utf-8")
    ps1_text = install_ps1.read_text(encoding="utf-8")
    assert sh_text.startswith("#!/"), "install.sh must begin with a shebang"
    assert "bootstrap.py" in sh_text
    assert "bootstrap.py" in ps1_text

    # 6. .github/workflows/ci.yml
    ci_path = ROOT_DIR / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_cfg = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(ci_cfg, dict)
    assert "lint-and-test" in ci_cfg.get("jobs", {})
    assert "cross-platform-smoke" in ci_cfg.get("jobs", {})


def test_source_trees_have_no_hardcoded_personal_paths_or_plaintext_api_keys() -> None:
    leaks: list[str] = []

    for rel_dir in _SOURCE_SCAN_DIRS:
        base = ROOT_DIR / rel_dir
        assert base.is_dir(), f"Expected source directory to exist: {base}"
        for path in sorted(base.rglob("*")):
            if any(part in _SKIP_DIR_NAMES for part in path.parts):
                continue
            if not path.is_file() or path.suffix.lower() not in _SOURCE_SCAN_EXTS:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = path.relative_to(ROOT_DIR)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if _PERSONAL_PATH_RE.search(line):
                    leaks.append(f"{rel}:{lineno}: personal path pattern")
                if _API_KEY_RE.search(line):
                    leaks.append(f"{rel}:{lineno}: plaintext API key pattern")

    assert not leaks, "Found hardcoded personal paths or plaintext API keys:\n" + "\n".join(leaks[:20])
