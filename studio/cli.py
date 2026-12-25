"""Unified CLI entrypoint for MujoLab (``mujolab`` and ``python -m studio.cli``).

Subcommands:
    mujolab [serve] [--host 127.0.0.1] [--port 8765] [--open] [--reload] [--native]
    mujolab setup   [--install] [--profile core|full] [--mirror ...] [--fetch-models] [--dry-run]
    mujolab check   [--json]
    mujolab mcp     [--list-tools] [--studio-url URL]
    mujolab fetch   [--json] [--download] [--group ...] [--prepare] [--dry-run]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

from studio.core.config import ROOT_DIR
from studio.core.version import APP_VERSION

SUBCOMMANDS = frozenset({"serve", "setup", "check", "mcp", "fetch", "audit", "verify", "sysid", "scaffold"})


def _package_version() -> str:
    return APP_VERSION


def _load_script_module(script_name: str) -> Any:
    script_path = ROOT_DIR / "scripts" / script_name
    if not script_path.is_file():
        raise FileNotFoundError(f"Script not found: {script_path}")
    mod_name = f"_mujolab_script_{script_path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load script module: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _format_model_status() -> str:
    try:
        from studio.core.registry import MODELS, model_asset_ready

        ready = [m.model_id for m in MODELS if model_asset_ready(m, ROOT_DIR)]
        total = len(MODELS)
        if not ready:
            return f"0/{total} ready (run `mujolab fetch --download --prepare` to fetch robot assets)"
        preview = ", ".join(ready[:3])
        if len(ready) > 3:
            preview += f", +{len(ready) - 3} more"
        return f"{len(ready)}/{total} ready ({preview})"
    except Exception as exc:
        return f"unavailable ({exc})"


def _cmd_serve(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mujolab serve",
        description="Start the MujoLab 3D Robotics Studio web & API server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--native", action="store_true", help="Also open pywebview desktop window")
    parser.add_argument(
        "--open",
        "--open-browser",
        dest="open_browser",
        action="store_true",
        default=False,
        help="Open Studio URL in default browser after startup (default: False for headless safety)",
    )
    args = parser.parse_args(argv)

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{display_host}:{args.port}/"

    print(f"MujoLab 3D Studio v{_package_version()}", flush=True)
    print(f"  URL    : {url}", flush=True)
    if args.host != display_host:
        print(f"  Listen : http://{args.host}:{args.port}/", flush=True)
    print(f"  Models : {_format_model_status()}", flush=True)

    if args.open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    server_argv = ["--host", str(args.host), "--port", str(args.port)]
    if args.reload:
        server_argv.append("--reload")
    if args.native:
        server_argv.append("--native")

    from studio.api import server as api_server

    return int(api_server.main(server_argv))


def _cmd_setup(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mujolab setup",
        description="Run the interactive MujoLab environment setup wizard or CLI installer.",
    )
    parser.add_argument("--install", action="store_true", help="Run non-interactive CLI install instead of browser wizard")
    parser.add_argument("--profile", choices=("core", "full"), default=None, help="Install profile: core (~60MB) or full")
    parser.add_argument("--mirror", default=None, help="PyPI mirror preset (tsinghua|aliyun|ustc|pypi)")
    parser.add_argument("--fetch-models", action="store_true", help="Download missing robot model assets")
    parser.add_argument("--dry-run", action="store_true", help="Preview setup commands without modifying disk")
    parser.add_argument("--no-uv", action="store_true", help="Disable uv auto-detection and fall back to venv + pip")
    parser.add_argument("--port", type=int, default=8766, help="Port for browser setup wizard (default: 8766)")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically in wizard mode")
    args = parser.parse_args(argv)

    bootstrap_mod = _load_script_module("bootstrap.py")
    boot_argv: list[str] = []
    if args.install:
        boot_argv.append("--install")
        if args.profile:
            boot_argv.extend(["--profile", args.profile])
        if args.mirror:
            boot_argv.extend(["--mirror", args.mirror])
        if args.fetch_models:
            boot_argv.append("--fetch-models")
        if args.dry_run:
            boot_argv.append("--dry-run")
        if args.no_uv:
            boot_argv.append("--no-uv")
    else:
        boot_argv.extend(["--serve-setup", "--port", str(args.port)])
        if not args.no_open:
            boot_argv.append("--open-browser")

    return int(bootstrap_mod.main(boot_argv))


def _cmd_check(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mujolab check",
        description="Inspect local Python, .venv, core dependencies, and robot model readiness.",
    )
    parser.add_argument("--json", action="store_true", help="Output environment check report as JSON")
    args = parser.parse_args(argv)

    bootstrap_mod = _load_script_module("bootstrap.py")
    boot_argv = ["--check"]
    if args.json:
        boot_argv.append("--json")
    return int(bootstrap_mod.main(boot_argv))


def _cmd_mcp(argv: list[str]) -> int:
    from studio.agent import mcp_server

    return int(mcp_server.main(argv))


def _cmd_fetch(argv: list[str]) -> int:
    fetch_mod = _load_script_module("fetch_assets.py")
    return int(fetch_mod.main(argv))


def _cmd_audit(argv: list[str]) -> int:
    import json

    from studio.assets.compiler import import_custom_robot, inspect_asset_diagnostics

    parser = argparse.ArgumentParser(prog="mujolab audit", description="Audit or auto-fix any URDF/MJCF robot asset.")
    parser.add_argument("target", help="Built-in model_id, custom:<slug>, or path to .xml/.urdf/.zip")
    parser.add_argument("--autofix", action="store_true", help="Import and auto-fix via MjSpec into models/custom/")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    p = Path(args.target)
    if args.autofix and p.is_file():
        res = import_custom_robot(filename=p.name, file_bytes=p.read_bytes(), auto_fix=True)
        score = float(res["after_audit"].get("score", 0.0))
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"[BYOR Auto-Fix] {res['model_id']} -> score={score}/100 ({res['after_audit'].get('grade')})")
            for fx in res["fixes_applied"]:
                print(f"  - {fx}")
        return 0 if score >= 70.0 else 1

    rep = inspect_asset_diagnostics(args.target)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(
            f"[Audit] {rep['model_id']}: score={rep['score']}/100 ({rep['grade']}), "
            f"self_contacts={rep['rest_self_contact_count']}, unactuated={len(rep.get('unactuated_joints') or [])}"
        )
    return 0 if float(rep.get("score", 0.0)) >= 70.0 else 1


def _cmd_verify(argv: list[str]) -> int:
    import json

    from studio.policy.contract import parse_external_contract
    from studio.policy.runner import PolicyRunner
    from studio.sim.sweep import audit_sim2sim_contract

    parser = argparse.ArgumentParser(prog="mujolab verify", description="Headless Sim2Sim policy regression verifier for CI.")
    parser.add_argument("--policy", required=True, help="Policy ID (in policies/) or path to .onnx file")
    parser.add_argument("--contract", default=None, help="Optional YAML contract (Isaac Lab / mjlab / unitree / MujoLab)")
    parser.add_argument("--model", default=None, help="Override target model_id")
    parser.add_argument("--steps", type=int, default=100, help="Control steps to simulate for ONNX smoke verification")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)

    p = Path(args.policy)
    if p.is_file() and p.suffix.lower() == ".onnx":
        runner = PolicyRunner()
        meta: dict[str, Any] = {}
        if args.contract:
            parsed = parse_external_contract(Path(args.contract).read_text(encoding="utf-8"), model_id=args.model)
            meta = parsed["policy_meta"]
        elif args.model:
            meta["model_id"] = args.model
        meta_path = None
        if meta:
            import tempfile

            tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
            json.dump(meta, tf)
            tf.close()
            meta_path = Path(tf.name)
        try:
            runner.load_uploaded(p, meta_path)
            st = runner.step(max(1, int(args.steps)))
            passed = bool(st.get("finite") and not st.get("fell"))
            out = {"ok": True, "passed": passed, "steps": args.steps, "state": st}
        finally:
            if meta_path is not None:
                meta_path.unlink(missing_ok=True)
            runner.close()
    else:
        out = audit_sim2sim_contract(args.policy)
        passed = bool(out.get("passed"))

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"[Verify] policy={args.policy} passed={passed}")
    return 0 if passed else 1


def _cmd_sysid(argv: list[str]) -> int:
    import json

    from studio.sysid.log_loader import generate_demo_real_log, load_real_log_bytes
    from studio.sysid.solver import run_sysid_calibration

    parser = argparse.ArgumentParser(prog="mujolab sysid", description="Headless Real2Sim dynamics calibration.")
    parser.add_argument("--model", default="mujolab_sandbox_biped", help="Target model_id")
    parser.add_argument("--log", default=None, help="Path to real robot log (.csv/.npz/.parquet/.mcap)")
    parser.add_argument("--demo", action="store_true", help="Run against synthetic perturbed hardware demo log")
    parser.add_argument("--out", default=None, help="Optional output directory for calibrated XML")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)

    if args.log:
        lp = Path(args.log)
        log = load_real_log_bytes(filename=lp.name, file_bytes=lp.read_bytes(), model_id=args.model)
    else:
        log = generate_demo_real_log(args.model)
    res = run_sysid_calibration(log, exports_dir=Path(args.out) if args.out else None)
    if args.json:
        print(json.dumps({k: v for k, v in res.items() if k not in ("before_replay", "after_replay")}, ensure_ascii=False, indent=2))
    else:
        print(
            f"[SysID] {args.model}: RMSE {res['before_rmse_deg']:.2f}° -> {res['after_rmse_deg']:.2f}° "
            f"(-{res['rmse_reduction_pct']}%), delay={res['best_delay_ms']}ms, fitted={res['fitted_params']}"
        )
    return 0


def _cmd_scaffold(argv: list[str]) -> int:
    import json

    from studio.rl.scaffold import VALID_SCAFFOLD_TASKS, generate_mjlab_scaffold

    parser = argparse.ArgumentParser(prog="mujolab scaffold", description="Generate cross-robot mjlab (MuJoCo Warp) task package.")
    parser.add_argument("--model", required=True, help="Target model_id (built-in or custom:<slug>)")
    parser.add_argument("--task", choices=VALID_SCAFFOLD_TASKS, default="velocity_flat")
    parser.add_argument("--out", default=None, help="Optional output directory for generated scaffold")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    res = generate_mjlab_scaffold(
        model_id=args.model,
        task_type=args.task,
        exports_dir=Path(args.out) if args.out else None,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"[Scaffold] {res['task_id']} ({res['joint_count']} joints) -> {res['path']}")
    return 0


def _build_top_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mujolab",
        description="MujoLab — Cross-embodiment MuJoCo 4.x robotics studio CLI.",
        epilog=(
            "Subcommands:\n"
            "  serve    Start the MujoLab 3D Studio server (default when no subcommand is given)\n"
            "  setup    Launch browser setup wizard (--serve-setup) or run CLI install (--install)\n"
            "  check    Inspect local Python/.venv/dependency/model readiness\n"
            "  mcp      Start the MujoLab JSON-RPC 2.0 MCP server over stdio\n"
            "  fetch    Check or download upstream robot model assets\n"
            "  audit    Audit or auto-fix any URDF/MJCF robot asset via MjSpec\n"
            "  verify   Headless Sim2Sim policy contract verification for CI\n"
            "  sysid    Headless Real2Sim dynamics calibration against real logs\n"
            "  scaffold Generate cross-robot mjlab (MuJoCo Warp) RL task package\n\n"
            "Run `mujolab <subcommand> --help` for subcommand options."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"mujolab {_package_version()}",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=sorted(SUBCOMMANDS),
        help="Subcommand to execute (defaults to 'serve')",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    if not args_list:
        return _cmd_serve([])

    first = args_list[0]
    if first in ("-h", "--help", "-V", "--version"):
        _build_top_parser().parse_args(args_list)
        return 0

    if first not in SUBCOMMANDS:
        # Allow shorthand flags directly on `mujolab`, e.g. `mujolab --port 8765 --open`
        if first.startswith("-"):
            return _cmd_serve(args_list)
        _build_top_parser().error(f"invalid command: {first!r} (choose from {', '.join(sorted(SUBCOMMANDS))})")

    rest = args_list[1:]
    if first == "serve":
        return _cmd_serve(rest)
    if first == "setup":
        return _cmd_setup(rest)
    if first == "check":
        return _cmd_check(rest)
    if first == "mcp":
        return _cmd_mcp(rest)
    if first == "fetch":
        return _cmd_fetch(rest)
    if first == "audit":
        return _cmd_audit(rest)
    if first == "verify":
        return _cmd_verify(rest)
    if first == "sysid":
        return _cmd_sysid(rest)
    if first == "scaffold":
        return _cmd_scaffold(rest)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
