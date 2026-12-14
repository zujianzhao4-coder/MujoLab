"""Static JSON & Python AST validation for cloud Colab notebooks and guide."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = (
    "cloud/01_GVHMR_Video_to_SMPLX.ipynb",
    "cloud/02_Humanoid_RL_Train_to_ONNX.ipynb",
    "cloud/03_Blender_Cinematic_Render.ipynb",
)


@pytest.mark.parametrize("rel_path", NOTEBOOKS)
def test_cloud_notebook_valid_json_and_python_ast(project_root: Path, rel_path: str) -> None:
    nb_path = project_root / rel_path
    assert nb_path.is_file(), f"缺少 Notebook: {rel_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells") or []
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source") or [])
        py_lines = [
            line
            for line in src.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        ]
        mod = ast.parse("\n".join(py_lines), filename=f"{rel_path}#code_{idx}")
        for node in ast.walk(mod):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "render_script" for t in node.targets
            ):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    ast.parse(node.value.value, filename=f"{rel_path}#render_scene.py")


def test_cloud_compute_guide_exists(project_root: Path) -> None:
    guide = project_root / "cloud" / "CLOUD_COMPUTE_GUIDE.md"
    assert guide.is_file()
    text = guide.read_text(encoding="utf-8")
    assert "T4" in text and "L4" in text and "A100" in text
