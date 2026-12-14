"""Thin FastAPI application factory and static frontend assembly."""

from __future__ import annotations

import itertools
import re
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

from studio.core.config import EXAMPLES_DIR, MOTIONS_DIR, WEB_DIR

from . import routes_arena, routes_cloud, routes_hand, routes_motion, routes_nl, routes_policy, routes_sim
from .state import STATE, AppState

NO_STORE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

_ASSET_REF_RE = re.compile(r"(/static/(?:styles\.css|app\.js))(?:\?[^\"'\s>]*)?")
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
        st.stop_children(join_timeout=2.0)

    application = FastAPI(title="Robotera MuJoCo Console API", version="1.2.0", lifespan=lifespan)
    application.state.robotera = st
    application.state.motions_dir = motions_root
    application.state.examples_dir = examples_root
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
    application.include_router(routes_hand.build_router(st))
    application.include_router(routes_motion.build_router(st, motions_root, examples_root))
    application.include_router(routes_nl.build_router(st))
    application.include_router(routes_arena.build_router(st))
    application.include_router(routes_policy.build_router(st))
    application.include_router(routes_cloud.build_router(st))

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
            return JSONResponse({"service": "robotera-mujoco-console", "note": "web/ 目录缺失"})

    return application


app = create_app()


def main(argv: list[str] | None = None) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Robotera MuJoCo Console API server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8800)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--native", action="store_true", help="同时打开 pywebview 原生窗口")
    args = parser.parse_args(argv)
    if args.native:
        _open_native_window(args.host, args.port)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
    return 0


def _open_native_window(host: str, port: int) -> None:  # pragma: no cover - needs a display
    def serve_ui() -> None:
        time.sleep(1.2)
        try:
            import webview

            webview.create_window("Robotera MuJoCo Console", f"http://{host}:{port}/", width=1440, height=900)
            webview.start()
        except Exception as exc:
            print(f"[native] pywebview 启动失败（可改用浏览器访问）: {exc}", file=sys.stderr)

    threading.Thread(target=serve_ui, daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
