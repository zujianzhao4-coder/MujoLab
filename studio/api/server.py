"""Thin FastAPI application factory and static frontend assembly."""

from __future__ import annotations

import itertools
import os
import re
import secrets
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from studio.agent.terminal_pty import TERMINAL_MANAGER
from studio.core.config import EXAMPLES_DIR, MOTIONS_DIR, WEB_DIR
from studio.core.version import APP_VERSION

from . import (
    routes_arena,
    routes_assets,
    routes_cloud,
    routes_dataset,
    routes_env,
    routes_hand,
    routes_learn,
    routes_motion,
    routes_nl,
    routes_policy,
    routes_rl,
    routes_scene_vla,
    routes_settings,
    routes_sim,
    routes_sysid,
    routes_system,
    routes_terminal,
)
from .state import STATE, AppState

NO_STORE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

_ASSET_REF_RE = re.compile(r"(/static/(?:styles\.css|app\.js|(?:js|assets)/[A-Za-z0-9_.-]+\.(?:js|css)))(?:\?[^\"'\s>]*)?")
_VERSION_LOCK = threading.Lock()
_VERSION_COUNTER = itertools.count(1)


def new_asset_version() -> str:
    """Return a per-start asset cache-busting token."""
    with _VERSION_LOCK:
        return f"{int(time.time())}-{next(_VERSION_COUNTER)}"


def versioned_assets(html: str, asset_version: str) -> str:
    """Point the page's stylesheet and script at ``?v=<asset_version>``."""
    return _ASSET_REF_RE.sub(lambda m: f"{m.group(1)}?v={asset_version}", html)


def create_app(
    state: AppState | None = None,
    motions_dir: Path | None = None,
    examples_dir: Path | None = None,
) -> FastAPI:
    st = state or STATE
    motions_root = Path(motions_dir) if motions_dir else MOTIONS_DIR
    examples_root = Path(examples_dir) if examples_dir else EXAMPLES_DIR
    st.motions_dir = motions_root

    @asynccontextmanager
    async def lifespan(_app: Any):  # pragma: no cover - lifecycle hook
        yield
        try:
            TERMINAL_MANAGER.close_all()
        finally:
            st.close()

    application = FastAPI(title="MujoLab API", version=APP_VERSION, lifespan=lifespan)
    application.state.robotera = st
    application.state.motions_dir = motions_root
    application.state.examples_dir = examples_root
    application.state.terminal_token = secrets.token_urlsafe(32)
    application.state.terminal_manager = TERMINAL_MANAGER
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(routes_terminal.TerminalSecurityMiddleware)

    asset_version = new_asset_version()

    @application.middleware("http")
    async def _no_store_frontend(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            for key, value in NO_STORE_HEADERS.items():
                response.headers[key] = value
        return response

    application.include_router(routes_sim.build_router(st))
    application.include_router(routes_assets.build_router(st))
    application.include_router(routes_sysid.build_router(st))
    application.include_router(routes_scene_vla.build_router(st))
    application.include_router(routes_hand.build_router(st))
    application.include_router(routes_motion.build_router(st, motions_root, examples_root))
    application.include_router(routes_nl.build_router(st))
    application.include_router(routes_arena.build_router(st))
    application.include_router(routes_policy.build_router(st))
    application.include_router(routes_cloud.build_router(st))
    application.include_router(routes_dataset.build_router(st))
    application.include_router(routes_env.build_router(st))
    application.include_router(routes_learn.build_router(st))
    application.include_router(routes_rl.build_router(st))
    application.include_router(routes_settings.build_router(st))
    application.include_router(routes_system.build_router(st))
    application.include_router(routes_terminal.build_router(st, manager=TERMINAL_MANAGER))
    try:
        from . import routes_agent as _routes_agent
    except ModuleNotFoundError as exc:
        if exc.name not in ("studio.api.routes_agent", "routes_agent"):
            raise
        _routes_agent = None
    if _routes_agent is not None:
        application.include_router(_routes_agent.build_router(st))

    web_root = Path(WEB_DIR)
    if web_root.exists():
        application.mount("/static", StaticFiles(directory=str(web_root)), name="static")

        @application.get("/", include_in_schema=False)
        def index_page() -> Any:
            html = (web_root / "index.html").read_text(encoding="utf-8")
            return HTMLResponse(versioned_assets(html, asset_version), headers=dict(NO_STORE_HEADERS))
    else:  # pragma: no cover
        @application.get("/", include_in_schema=False)
        def index_fallback() -> Any:
            return JSONResponse({"service": "mujolab", "note": "web/ 目录缺失"})

    return application


app = create_app()


def main(argv: list[str] | None = None) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="MujoLab API server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--native", action="store_true", help="同时打开 pywebview 原生窗口")
    parser.add_argument(
        "--enable-remote-terminal",
        action="store_true",
        help="允许非回环客户端访问内置 IDE 终端（高风险：仅限可信局域网或 VPN）",
    )
    args = parser.parse_args(argv)
    if args.enable_remote_terminal:
        os.environ[routes_terminal.REMOTE_TERMINAL_ENV] = "1"
        if not routes_terminal.is_loopback_client(args.host):
            print(
                "\n"
                "========================================================================\n"
                "[SECURITY WARNING] --enable-remote-terminal is ACTIVE on non-loopback\n"
                f"  bind address {args.host}:{args.port} !\n"
                "  Interactive PTY shell access is exposed beyond localhost.\n"
                "  Use ONLY on a trusted private network / VPN / SSH tunnel.\n"
                "========================================================================\n",
                file=sys.stderr,
                flush=True,
            )
    if args.native:
        _open_native_window(args.host, args.port)
    from studio.agent.mcp_server import register_live_server, unregister_live_server

    register_live_server(args.host, args.port)
    try:
        if args.reload:
            uvicorn.run("studio.api.server:app", host=args.host, port=args.port, reload=True, log_level="info")
        else:
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        unregister_live_server()
    return 0


def _open_native_window(host: str, port: int) -> None:  # pragma: no cover - needs a display
    def serve_ui() -> None:
        time.sleep(1.2)
        try:
            import webview

            webview.create_window("MujoLab", f"http://{host}:{port}/", width=1440, height=900)
            webview.start()
        except Exception as exc:
            print(f"[native] pywebview 启动失败（可改用浏览器访问）: {exc}", file=sys.stderr)

    threading.Thread(target=serve_ui, daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
