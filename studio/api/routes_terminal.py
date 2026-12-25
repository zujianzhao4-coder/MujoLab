"""FastAPI routes, WebSocket streamer, and hard CSWSH security for MujoLab PTY Terminal.

Security model (enabled by default unless ``MUJOLAB_ENABLE_REMOTE_TERMINAL=1``):
  1. Loopback client IP check (``127.0.0.1``, ``::1``, ``localhost``, ``testclient``).
  2. Loopback ``Host`` header check (prevents DNS rebinding).
  3. Loopback ``Origin`` header check (prevents Cross-Site WebSocket Hijacking &
     cross-origin token theft; ``CORSMiddleware`` wildcard ``*`` is never exposed on
     ``/api/terminal/*``).
  4. Per-process random secret token (``app.state.terminal_token``) verified via
     ``X-MujoLab-Terminal-Token`` on mutating REST endpoints and ``?token=...`` on
     ``WS /ws/terminal/{session_id}``.
"""

from __future__ import annotations

import asyncio
import codecs
import ipaddress
import json
import os
import queue
import secrets
import sys
import urllib.parse
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from studio.agent.mcp_server import discover_live_studio_url
from studio.agent.terminal_pty import (
    DEFAULT_COLS,
    DEFAULT_ROWS,
    TERMINAL_MANAGER,
    WINPTY_INSTALL_HINT,
    ComputeTargetNotFoundError,
    TerminalError,
    TerminalLimitError,
    TerminalManager,
    TerminalUnsupportedError,
)
from studio.core.config import LOG

from .state import AppState

TERMINAL_TOKEN_HEADER = "X-MujoLab-Terminal-Token"
REMOTE_TERMINAL_ENV = "MUJOLAB_ENABLE_REMOTE_TERMINAL"
WS_CLOSE_FORBIDDEN = 4403
WS_CLOSE_NOT_FOUND = 4404

_NO_STORE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


def is_remote_terminal_enabled() -> bool:
    """Return True only when the operator explicitly opted into remote terminal access."""
    return os.environ.get(REMOTE_TERMINAL_ENV, "").strip() == "1"


def _is_loopback_ip(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return bool(ip.ipv4_mapped.is_loopback)
    return False


def is_loopback_client(client_host: str | None) -> bool:
    """Return True if the TCP peer address is loopback (or FastAPI TestClient)."""
    if not client_host:
        return False
    clean = str(client_host).strip().lower()
    if clean.startswith("[") and clean.endswith("]"):
        clean = clean[1:-1]
    if clean in ("127.0.0.1", "::1", "localhost", "testclient"):
        return True
    return _is_loopback_ip(clean)


def _extract_host_without_port(raw_host: str | None) -> str | None:
    if not raw_host:
        return None
    clean = str(raw_host).strip()
    if not clean or any(ch.isspace() or ord(ch) < 32 for ch in clean):
        return None
    if any(ch in clean for ch in ("/", "\\", "@", "?", "#")):
        return None
    try:
        parsed = urllib.parse.urlsplit(f"http://{clean}")
        _ = parsed.port
    except ValueError:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path or parsed.query or parsed.fragment:
        return None
    hostname = (parsed.hostname or "").lower()
    return hostname or None


def is_loopback_host_header(
    host_header: str | None,
    *,
    allow_testserver: bool = False,
) -> bool:
    """Return True if an HTTP ``Host`` header resolves to a loopback host."""
    hostname = _extract_host_without_port(host_header)
    if not hostname:
        return False
    if hostname in ("127.0.0.1", "::1", "localhost"):
        return True
    if allow_testserver and hostname == "testserver":
        return True
    return _is_loopback_ip(hostname)


def is_loopback_origin(origin_header: str | None) -> bool:
    """Return True if an HTTP ``Origin`` header is a strict loopback http(s) origin."""
    if not origin_header:
        return False
    clean = str(origin_header).strip()
    if not clean or clean.lower() == "null" or any(ch.isspace() or ord(ch) < 32 for ch in clean):
        return False
    try:
        parsed = urllib.parse.urlsplit(clean)
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    hostname = (parsed.hostname or "").lower()
    if hostname in ("127.0.0.1", "::1", "localhost"):
        return True
    return _is_loopback_ip(hostname)


def _is_same_origin_as_host(origin_header: str, host_header: str | None) -> bool:
    if not host_header:
        return False
    try:
        parsed = urllib.parse.urlsplit(origin_header.strip())
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    return parsed.netloc.lower() == str(host_header).strip().lower()


def validate_terminal_network_access(
    *,
    client_host: str | None,
    host_header: str | None,
    origin_header: str | None,
    remote_enabled: bool | None = None,
) -> tuple[bool, str]:
    """Validate client IP, ``Host`` (DNS rebinding), and ``Origin`` (CSWSH) rules."""
    allow_remote = is_remote_terminal_enabled() if remote_enabled is None else bool(remote_enabled)

    if not allow_remote:
        if not is_loopback_client(client_host):
            return False, "终端仅允许本机回环地址访问（如需远程访问请显式启用 --enable-remote-terminal）"
        is_testclient = str(client_host or "").strip().lower() == "testclient"
        if not is_loopback_host_header(host_header, allow_testserver=is_testclient):
            return False, "拒绝非本机 Host 请求头（防止 DNS 重绑定攻击）"
        if origin_header is not None and not is_loopback_origin(origin_header):
            return False, "拒绝跨源 Origin 访问终端接口（CSWSH 防护）"
        return True, ""

    # Remote mode still requires Origin (when sent by a browser) to be loopback or exact same-origin.
    if origin_header is not None:
        if not (is_loopback_origin(origin_header) or _is_same_origin_as_host(origin_header, host_header)):
            return False, "拒绝第三方跨源 Origin 访问终端接口（CSWSH 防护）"
    return True, ""


def verify_terminal_token(expected_token: str | None, provided_token: str | None) -> bool:
    """Constant-time validation of the per-process terminal secret token."""
    if not expected_token or not provided_token:
        return False
    return secrets.compare_digest(str(expected_token), str(provided_token))


def _get_header_from_scope(scope: dict[str, Any], name: bytes) -> str | None:
    target = name.lower()
    for raw_k, raw_v in scope.get("headers") or ():
        if raw_k.lower() == target:
            try:
                return raw_v.decode("latin-1")
            except Exception:
                return None
    return None


def _is_terminal_http_path(path: str) -> bool:
    return path == "/api/terminal" or path.startswith("/api/terminal/")


def _is_terminal_ws_path(path: str) -> bool:
    return path == "/ws/terminal" or path.startswith("/ws/terminal/")


class TerminalSecurityMiddleware:
    """Pure ASGI middleware that isolates ``/api/terminal/*`` and ``/ws/terminal/*``
    from wildcard CORS and enforces loopback / Host / Origin guards before routing.

    Non-terminal paths pass straight through untouched.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        path = str(scope.get("path") or "")

        if scope_type == "http" and _is_terminal_http_path(path):
            client = scope.get("client")
            client_host = client[0] if isinstance(client, (list, tuple)) and client else None
            host_header = _get_header_from_scope(scope, b"host")
            origin_header = _get_header_from_scope(scope, b"origin")

            ok, reason = validate_terminal_network_access(
                client_host=client_host,
                host_header=host_header,
                origin_header=origin_header,
            )
            if not ok:
                resp = JSONResponse(
                    {"ok": False, "detail": reason},
                    status_code=403,
                    headers=dict(_NO_STORE_HEADERS),
                )
                await resp(scope, receive, send)
                return

            async def _sanitized_send(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start":
                    raw_headers: list[tuple[bytes, bytes]] = list(message.get("headers") or [])
                    filtered: list[tuple[bytes, bytes]] = []
                    has_vary = False
                    for k, v in raw_headers:
                        kl = k.lower()
                        # Never emit wildcard CORS on terminal endpoints.
                        if kl in (b"access-control-allow-origin", b"cache-control", b"pragma", b"expires"):
                            continue
                        if kl == b"vary":
                            has_vary = True
                            if b"origin" not in v.lower():
                                v = v + b", Origin"
                        filtered.append((k, v))
                    if origin_header is not None:
                        filtered.append((b"access-control-allow-origin", origin_header.encode("latin-1")))
                    if not has_vary:
                        filtered.append((b"vary", b"Origin"))
                    for hk, hv in _NO_STORE_HEADERS.items():
                        filtered.append((hk.lower().encode("latin-1"), hv.encode("latin-1")))
                    message = {**message, "headers": filtered}
                await send(message)

            await self.app(scope, receive, _sanitized_send)
            return

        if scope_type == "websocket" and _is_terminal_ws_path(path):
            client = scope.get("client")
            client_host = client[0] if isinstance(client, (list, tuple)) and client else None
            host_header = _get_header_from_scope(scope, b"host")
            origin_header = _get_header_from_scope(scope, b"origin")

            ok, reason = validate_terminal_network_access(
                client_host=client_host,
                host_header=host_header,
                origin_header=origin_header,
            )
            if not ok:
                await send({"type": "websocket.close", "code": WS_CLOSE_FORBIDDEN, "reason": reason})
                return

        await self.app(scope, receive, send)


def _ensure_app_terminal_token(app: Any) -> str:
    token = getattr(app.state, "terminal_token", None)
    if not token:
        token = secrets.token_urlsafe(32)
        app.state.terminal_token = token
    return str(token)


def _require_http_guard(request: Request, *, require_token: bool = False) -> str:
    client_host = request.client.host if request.client else None
    ok, reason = validate_terminal_network_access(
        client_host=client_host,
        host_header=request.headers.get("host"),
        origin_header=request.headers.get("origin"),
    )
    if not ok:
        raise HTTPException(status_code=403, detail=reason)

    expected = _ensure_app_terminal_token(request.app)
    if require_token:
        provided = request.headers.get(TERMINAL_TOKEN_HEADER)
        if not verify_terminal_token(expected, provided):
            raise HTTPException(
                status_code=403,
                detail=f"缺少或无效的终端令牌 ({TERMINAL_TOKEN_HEADER})",
            )
    return expected


def _resolve_studio_url(request: Request) -> str | None:
    base = str(request.base_url).rstrip("/")
    if base.startswith("http://127.0.0.1:") or base.startswith("http://localhost:"):
        return base
    return discover_live_studio_url()


def _resolve_state_compute_registry(st: AppState) -> Any | None:
    rl_mgr = getattr(st, "rl_manager", None)
    reg = getattr(rl_mgr, "compute_registry", None)
    if reg is not None:
        return reg
    return getattr(st, "compute_registry", None)


def build_router(
    st: AppState,
    *,
    manager: TerminalManager | None = None,
) -> APIRouter:
    router = APIRouter()
    mgr = manager or TERMINAL_MANAGER

    @router.get("/api/terminal/status")
    def terminal_status(request: Request) -> dict[str, Any]:
        token = _require_http_guard(request, require_token=False)
        supported = mgr.pty_supported()
        payload: dict[str, Any] = {
            "ok": True,
            "enabled": bool(supported),
            "remote_enabled": is_remote_terminal_enabled(),
            "token": token,
            "platform": sys.platform,
            "pty_supported": bool(supported),
            "active_sessions": mgr.active_count(),
            "max_sessions": mgr.max_sessions,
        }
        if not supported:
            payload["install_hint"] = WINPTY_INSTALL_HINT
        return payload

    @router.get("/api/terminal/presets")
    def terminal_presets(request: Request) -> dict[str, Any]:
        _require_http_guard(request, require_token=False)
        live_url = _resolve_studio_url(request)
        compute_reg = _resolve_state_compute_registry(st)
        presets = mgr.list_presets(studio_url=live_url, compute_registry=compute_reg)
        return {
            "ok": True,
            "count": len(presets),
            "presets": presets,
        }

    @router.get("/api/terminal/sessions")
    def terminal_sessions(request: Request) -> dict[str, Any]:
        _require_http_guard(request, require_token=False)
        sessions = mgr.list_sessions()
        return {
            "ok": True,
            "count": len(sessions),
            "active_sessions": mgr.active_count(),
            "max_sessions": mgr.max_sessions,
            "sessions": sessions,
        }

    @router.post("/api/terminal/sessions")
    def terminal_create_session(
        request: Request,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        _require_http_guard(request, require_token=True)
        data = payload if isinstance(payload, dict) else {}
        preset = str(data.get("preset") or "shell").strip()
        cols = data.get("cols", DEFAULT_COLS)
        rows = data.get("rows", DEFAULT_ROWS)
        title = data.get("title")
        cwd = data.get("cwd")
        command = data.get("command")
        initial_command = data.get("initial_command")
        live_url = _resolve_studio_url(request)
        compute_reg = _resolve_state_compute_registry(st)

        try:
            session = mgr.create_session(
                preset=preset,
                cols=cols,
                rows=rows,
                title=title,
                cwd=cwd,
                command=command,
                initial_command=initial_command,
                studio_url=live_url,
                compute_registry=compute_reg,
            )
        except TerminalUnsupportedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except TerminalLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ComputeTargetNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TerminalError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        info = session.as_dict()
        return {
            "ok": True,
            "session_id": session.session_id,
            "ws_path": f"/ws/terminal/{session.session_id}",
            "session": info,
        }

    @router.post("/api/terminal/sessions/{session_id}/resize")
    def terminal_resize_session(
        session_id: str,
        request: Request,
        payload: dict[str, Any] = Body(...),
    ) -> dict[str, Any]:
        _require_http_guard(request, require_token=True)
        if not isinstance(payload, dict) or "cols" not in payload or "rows" not in payload:
            raise HTTPException(status_code=400, detail="请提供 cols 和 rows")
        try:
            res = mgr.resize_session(session_id, payload["cols"], payload["rows"])
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **res}

    @router.delete("/api/terminal/sessions/{session_id}")
    def terminal_delete_session(session_id: str, request: Request) -> dict[str, Any]:
        _require_http_guard(request, require_token=True)
        closed = mgr.close_session(session_id)
        if not closed:
            raise HTTPException(status_code=404, detail=f"未找到终端会话: {session_id}")
        return {
            "ok": True,
            "deleted": session_id,
            "active_sessions": mgr.active_count(),
        }

    @router.websocket("/ws/terminal/{session_id}")
    async def ws_terminal(websocket: WebSocket, session_id: str) -> None:
        client_host = websocket.client.host if websocket.client else None
        ok, reason = validate_terminal_network_access(
            client_host=client_host,
            host_header=websocket.headers.get("host"),
            origin_header=websocket.headers.get("origin"),
        )
        if not ok:
            await websocket.close(code=WS_CLOSE_FORBIDDEN, reason=reason)
            return

        expected = _ensure_app_terminal_token(websocket.app)
        provided = websocket.query_params.get("token")
        if not verify_terminal_token(expected, provided):
            await websocket.close(code=WS_CLOSE_FORBIDDEN, reason="Invalid or missing terminal token")
            return

        session = mgr.get_session(session_id)
        if session is None:
            await websocket.close(code=WS_CLOSE_NOT_FOUND, reason=f"Terminal session not found: {session_id}")
            return

        await websocket.accept()
        scrollback, sub_q = session.subscribe_with_replay()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        send_lock = asyncio.Lock()
        disconnect_evt = asyncio.Event()

        async def _safe_send(payload: dict[str, Any]) -> bool:
            if disconnect_evt.is_set():
                return False
            try:
                text = json.dumps(payload, ensure_ascii=False)
                async with send_lock:
                    if disconnect_evt.is_set():
                        return False
                    await websocket.send_text(text)
                return True
            except (WebSocketDisconnect, RuntimeError):
                disconnect_evt.set()
                return False
            except Exception as exc:  # pragma: no cover - transport hiccup
                LOG.warning("ws/terminal 发送失败: %s: %s", type(exc).__name__, exc)
                disconnect_evt.set()
                return False

        if scrollback:
            replay_text = decoder.decode(scrollback, final=False)
            if replay_text:
                await _safe_send({"type": "output", "data": replay_text, "replay": True})

        async def _writer_loop() -> None:
            try:
                while not disconnect_evt.is_set():
                    try:
                        chunk = await asyncio.to_thread(sub_q.get, True, 0.2)
                    except queue.Empty:
                        continue
                    if disconnect_evt.is_set():
                        break
                    if chunk is None:
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            await _safe_send({"type": "output", "data": tail})
                        await _safe_send({"type": "exit", "exit_code": session.exit_code})
                        break
                    if not chunk:
                        continue

                    # Coalesce immediately buffered chunks (up to 16 KB) for smoother WS throughput.
                    parts = [chunk]
                    total = len(chunk)
                    hit_eof = False
                    while total < 16384:
                        try:
                            nxt = sub_q.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            hit_eof = True
                            break
                        if nxt:
                            parts.append(nxt)
                            total += len(nxt)

                    text = decoder.decode(b"".join(parts), final=hit_eof)
                    if text:
                        if not await _safe_send({"type": "output", "data": text}):
                            break
                    if hit_eof:
                        await _safe_send({"type": "exit", "exit_code": session.exit_code})
                        break
            except asyncio.CancelledError:
                return

        async def _reader_loop() -> None:
            try:
                while not disconnect_evt.is_set():
                    raw = await websocket.receive_text()
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    msg_type = str(msg.get("type") or "").strip().lower()
                    if msg_type == "input":
                        data = msg.get("data")
                        if isinstance(data, str) and data:
                            try:
                                session.write(data.encode("utf-8"))
                            except TerminalError:
                                await _safe_send({"type": "exit", "exit_code": session.exit_code})
                                return
                    elif msg_type == "resize":
                        try:
                            session.resize(msg.get("cols", session.cols), msg.get("rows", session.rows))
                        except ValueError:
                            pass
                    elif msg_type == "ping":
                        await _safe_send({"type": "pong"})
            except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
                return
            finally:
                disconnect_evt.set()

        writer_task = asyncio.create_task(_writer_loop())
        reader_task = asyncio.create_task(_reader_loop())
        try:
            await asyncio.wait(
                {writer_task, reader_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        finally:
            disconnect_evt.set()
            session.unsubscribe(sub_q)
            try:
                sub_q.put_nowait(b"")
            except queue.Full:
                pass
            for task in (writer_task, reader_task):
                if not task.done():
                    task.cancel()
            try:
                await asyncio.gather(writer_task, reader_task, return_exceptions=True)
            except asyncio.CancelledError:
                pass

    return router


__all__ = [
    "REMOTE_TERMINAL_ENV",
    "TERMINAL_TOKEN_HEADER",
    "TerminalSecurityMiddleware",
    "WS_CLOSE_FORBIDDEN",
    "WS_CLOSE_NOT_FOUND",
    "build_router",
    "is_loopback_client",
    "is_loopback_host_header",
    "is_loopback_origin",
    "is_remote_terminal_enabled",
    "validate_terminal_network_access",
    "verify_terminal_token",
]
