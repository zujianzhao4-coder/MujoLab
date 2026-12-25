"""Zero-extra-dependency JSON-RPC 2.0 MCP Server over stdio.

Exposes the complete MujoLab unified tool suite (``SIM_TOOLS`` +
``RESEARCH_TOOLS``) to external AI agents (Claude Code, Codex, Cursor, etc.).

CLI usage:
    python -m studio.agent.mcp_server               # Start JSON-RPC 2.0 stdio loop
    python -m studio.agent.mcp_server --list-tools  # Print exposed MCP tools JSON and exit 0
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from studio.agent.research_tools import ResearchAgentExecutor, get_mcp_tools
from studio.core.version import APP_VERSION

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {
    "name": "mujolab",
    "version": APP_VERSION,
}


def live_server_file() -> Path:
    cfg_dir = Path(
        os.environ.get("MUJOLAB_CONFIG_DIR", "")
        or os.environ.get("ROBOTERA_CONFIG_DIR", "")
        or (Path.home() / ".config" / "mujolab")
    )
    return cfg_dir / "live_server.json"


def _validate_loopback_studio_url(raw: str | None) -> str | None:
    if not raw:
        return None
    parsed = urllib.parse.urlsplit(str(raw).strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in ("127.0.0.1", "localhost"):
        return None
    return f"http://{host}:{parsed.port}" if parsed.port else f"http://{host}"


def register_live_server(host: str, port: int, *, pid: int | None = None) -> Path:
    """Publish this running Studio server's loopback URL so MCP/CLI agents drive the live viewport."""
    target = live_server_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    payload = {
        "url": f"http://{safe_host}:{int(port)}",
        "host": safe_host,
        "port": int(port),
        "pid": int(pid if pid is not None else os.getpid()),
        "started_at": time.time(),
    }
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def unregister_live_server(*, pid: int | None = None) -> None:
    target = live_server_file()
    if not target.is_file():
        return
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        owner_pid = int(data.get("pid") or 0)
        cur_pid = int(pid if pid is not None else os.getpid())
        if owner_pid and owner_pid != cur_pid:
            return
        target.unlink(missing_ok=True)
    except Exception:
        pass


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def discover_live_studio_url() -> str | None:
    """Return loopback URL of an active Studio backend, or ``None`` if headless."""
    env_url = _validate_loopback_studio_url(
        os.environ.get("MUJOLAB_STUDIO_URL") or os.environ.get("ROBOTERA_STUDIO_URL")
    )
    if env_url:
        return env_url
    target = live_server_file()
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        pid = int(data.get("pid") or 0)
        if pid and not _pid_is_alive(pid):
            return None
        return _validate_loopback_studio_url(data.get("url"))
    except Exception:
        return None


class LiveProxyExecutor:
    """Executor that proxies MCP/CLI calls to a live running Studio server, falling back in-process."""

    def __init__(self, *, studio_url: str | None = None, timeout_s: float = 360.0) -> None:
        self._explicit_url = _validate_loopback_studio_url(studio_url)
        self._timeout_s = float(timeout_s)
        self._local_state: Any = None
        self._local_executor: ResearchAgentExecutor | None = None

    def list_mcp_tools(self) -> list[dict[str, Any]]:
        return get_mcp_tools()

    def _active_url(self) -> str | None:
        return self._explicit_url or discover_live_studio_url()

    def _ensure_local(self) -> ResearchAgentExecutor:
        if self._local_executor is None:
            from studio.api.state import AppState  # noqa: PLC0415

            self._local_state = AppState()
            self._local_executor = ResearchAgentExecutor(self._local_state)
        return self._local_executor

    def execute(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self._active_url()
        if url:
            endpoint = f"{url.rstrip('/')}/api/agent/execute"
            body = json.dumps(
                {"tool": tool_name, "arguments": arguments or {}},
                ensure_ascii=False,
            ).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if isinstance(payload, dict):
                        payload.setdefault("_via_live_studio", url)
                        return payload
            except urllib.error.HTTPError as exc:
                try:
                    detail = json.loads(exc.read().decode("utf-8")).get("detail", str(exc))
                except Exception:
                    detail = str(exc)
                return {"ok": False, "tool": tool_name, "error": f"Live Studio HTTP {exc.code}: {detail}"}
            except (TimeoutError, socket.timeout):
                # Never spawn a second local AppState / re-execute mutating tools after timeout
                return {
                    "ok": False,
                    "tool": tool_name,
                    "error": f"Live Studio 请求超时（>{int(self._timeout_s)}s）：{url}",
                }
            except urllib.error.URLError as exc:
                reason = exc.reason
                if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower():
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"Live Studio 请求超时（>{int(self._timeout_s)}s）：{url}",
                    }
                if self._explicit_url:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"无法连接到指定的 Live Studio ({url}): {reason}",
                    }
                # Auto-discovered live_server.json is unreachable (stale process) -> fall back locally
            except OSError as exc:
                if self._explicit_url:
                    return {
                        "ok": False,
                        "tool": tool_name,
                        "error": f"无法连接到指定的 Live Studio ({url}): {exc}",
                    }
        return self._ensure_local().execute(tool_name, arguments or {})

    def close(self) -> None:
        if self._local_state is not None:
            try:
                self._local_state.close()
            finally:
                self._local_state = None
                self._local_executor = None


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def handle_jsonrpc_message(
    msg: Any,
    executor: ResearchAgentExecutor,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request/notification and return a response dict or ``None``."""
    if not isinstance(msg, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: payload must be a JSON object")

    req_id = msg.get("id")
    is_notification = "id" not in msg
    method = msg.get("method")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    if msg.get("jsonrpc") != "2.0" or not isinstance(method, str) or not method.strip():
        if is_notification:
            return None
        return _jsonrpc_error(req_id, -32600, "Invalid Request: missing jsonrpc='2.0' or method")

    # Notifications never produce a response
    if method == "notifications/initialized" or (method.startswith("notifications/") and is_notification):
        return None

    if method == "initialize":
        requested_ver = str(params.get("protocolVersion") or "").strip()
        protocol_ver = requested_ver if requested_ver in ("2024-11-05", "2025-03-26", "2025-06-18") else MCP_PROTOCOL_VERSION
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": protocol_ver,
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": dict(SERVER_INFO),
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": executor.list_mcp_tools()})

    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' must be a non-empty string")
        raw_args = params.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")

        try:
            # Keep stdout strictly reserved for JSON-RPC frames while tools execute
            with contextlib.redirect_stdout(sys.stderr):
                result = executor.execute(tool_name.strip(), raw_args or {})
        except Exception as exc:  # pragma: no cover - defensive guard
            result = {"ok": False, "tool": tool_name.strip(), "error": f"{type(exc).__name__}: {exc}"}

        image_block: dict[str, Any] | None = None
        clean_result: Any = result
        if isinstance(result, dict):
            raw_img = result.get("image_b64")
            if isinstance(raw_img, str) and raw_img.strip():
                img_data = raw_img.strip()
                mime_type = str(result.get("image_mime") or "").strip()
                if img_data.startswith("data:") and ";base64," in img_data:
                    header, b64_part = img_data.split(";base64,", 1)
                    if not mime_type:
                        mime_type = header[5:].strip()
                    img_data = b64_part.strip()
                if not mime_type:
                    mime_type = "image/jpeg"
                clean_result = {k: v for k, v in result.items() if k != "image_b64"}
                image_block = {
                    "type": "image",
                    "data": img_data,
                    "mimeType": mime_type,
                }

        text_payload = json.dumps(clean_result, ensure_ascii=False, allow_nan=False)
        content_items: list[dict[str, Any]] = [{"type": "text", "text": text_payload}]
        if image_block is not None:
            content_items.append(image_block)

        is_error = not bool(result.get("ok", True)) if isinstance(result, dict) else False
        return _jsonrpc_result(
            req_id,
            {
                "content": content_items,
                "structuredContent": clean_result,
                "isError": is_error,
            },
        )

    if is_notification:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def _read_exact_utf8_bytes_from_text(stream: TextIO, byte_len: int) -> str:
    """Read exactly ``byte_len`` UTF-8 bytes from a ``TextIO`` stream (handles CJK/multibyte)."""
    if byte_len <= 0:
        return ""
    chunks: list[str] = []
    consumed = 0
    while consumed < byte_len:
        ch = stream.read(1)
        if not ch:
            break
        chunks.append(ch)
        consumed += len(ch.encode("utf-8"))
    return "".join(chunks)


def _read_next_message_bytes(stream: BinaryIO) -> tuple[str | None, str]:
    """Read newline-delimited JSON or LSP Content-Length framed JSON from a binary stream."""
    while True:
        line = stream.readline()
        if not line:
            return None, "ndjson"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            try:
                content_length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                return stripped.decode("utf-8", "replace"), "ndjson"
            while True:
                hdr = stream.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = bytearray()
            while len(body) < content_length:
                chunk = stream.read(content_length - len(body))
                if not chunk:
                    break
                body.extend(chunk)
            return body.decode("utf-8", "replace"), "lsp"
        return stripped.decode("utf-8", "replace"), "ndjson"


def _read_next_message(stream: TextIO) -> tuple[str | None, str]:
    """Read either newline-delimited JSON or Content-Length framed JSON from stdin.

    Returns ``(raw_json_or_none, framing_mode)`` where ``framing_mode`` is
    ``"ndjson"`` or ``"lsp"``. ``None`` signals EOF.
    """
    raw_buf = getattr(stream, "buffer", None)
    if raw_buf is not None:
        return _read_next_message_bytes(raw_buf)
    while True:
        line = stream.readline()
        if line == "":
            return None, "ndjson"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("content-length:"):
            try:
                content_length = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                return stripped, "ndjson"
            # Consume remaining header lines until blank separator
            while True:
                hdr = stream.readline()
                if hdr == "" or hdr.strip() == "":
                    break
            body = _read_exact_utf8_bytes_from_text(stream, content_length)
            return body, "lsp"
        return stripped, "ndjson"


def _write_message(stream: TextIO, payload: dict[str, Any], framing: str = "ndjson") -> None:
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    raw_buf = getattr(stream, "buffer", None)
    if framing == "lsp":
        raw_bytes = encoded.encode("utf-8")
        frame = f"Content-Length: {len(raw_bytes)}\r\n\r\n".encode("ascii") + raw_bytes
        if raw_buf is not None:
            raw_buf.write(frame)
            raw_buf.flush()
            return
        stream.write(f"Content-Length: {len(raw_bytes)}\r\n\r\n{encoded}")
    else:
        if raw_buf is not None:
            raw_buf.write((encoded + "\n").encode("utf-8"))
            raw_buf.flush()
            return
        stream.write(encoded + "\n")
    stream.flush()


def serve_stdio(
    executor: ResearchAgentExecutor,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Run the blocking JSON-RPC 2.0 MCP server loop over stdio."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    while True:
        raw, framing = _read_next_message(in_stream)
        if raw is None:
            return 0
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            _write_message(out_stream, _jsonrpc_error(None, -32700, f"Parse error: {exc}"), framing=framing)
            continue

        response = handle_jsonrpc_message(msg, executor)
        if response is not None:
            _write_message(out_stream, response, framing=framing)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MujoLab MCP Server (JSON-RPC 2.0 over stdio)",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print JSON list of all exposed MCP tools and exit 0",
    )
    parser.add_argument(
        "--studio-url",
        default=None,
        help="Optional loopback Studio URL to proxy tool calls to (auto-discovered by default)",
    )
    args = parser.parse_args(argv)

    if args.list_tools:
        print(json.dumps(get_mcp_tools(), ensure_ascii=False, indent=2))
        return 0

    executor = LiveProxyExecutor(studio_url=args.studio_url)
    try:
        return serve_stdio(executor)  # type: ignore[arg-type]
    finally:
        executor.close()


if __name__ == "__main__":
    raise SystemExit(main())
