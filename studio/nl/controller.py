"""Natural language console: local Chinese intent engine + optional LLM track.

Track 1 (always available, no API key)
    A deterministic Chinese parser. It splits one sentence into serial steps
    (``再`` / ``然后`` / ``接着`` / ``并且`` / ``并`` / ``之后``), then finds every intent
    in each step -- model switch, preset action, joint nudge, physics parameter,
    control mode, recorded motion playback -- ordered by where it appears in the
    sentence, and applies them to :class:`studio.sim.engine.SimStudio` immediately.

Track 2 (optional)
    When the user configures an OpenAI/DeepSeek compatible endpoint, the same
    sentence is sent to ``/chat/completions`` and the returned JSON plan is
    validated and applied. Any failure (network, HTTP, bad JSON, unknown model)
    falls back to Track 1 and the response says ``mode: "local_fallback"``.

The API key lives in ``$HOME/.config/mujolab/llm_config.json``
(mode ``0600``) or in ``DEEPSEEK_API_KEY`` / ``OPENAI_API_KEY``; it is never
returned by the HTTP API and never written into the project tree.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from studio.core.config import LOG
from studio.core.registry import MODEL_BY_ID
from studio.sim.engine import (
    CONTROL_MODE_LABELS,
    CONTROL_MODES,
    GRAVITY_LABELS,
    robot_type_of,
)

CONFIG_DIR = Path(
    os.environ.get("MUJOLAB_CONFIG_DIR", "")
    or os.environ.get("ROBOTERA_CONFIG_DIR", "")
    or (Path.home() / ".config" / "mujolab")
)
CONFIG_FILE = CONFIG_DIR / "llm_config.json"

LOCAL_GATEWAY_URL = "http://127.0.0.1:3425/v1"
LOCAL_GATEWAY_SENTINEL = "local-gateway"
LOCAL_GATEWAY_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})
LOCAL_GATEWAY_PORT = 3425
#: Standard loopback ports allowed for local OpenAI-compatible inference servers
#: (3425 local gateway, 11434 Ollama, 8000 vLLM, 1234 LM Studio).
LOCAL_INFERENCE_PORTS = frozenset({LOCAL_GATEWAY_PORT, 11434, 8000, 1234})
LOCAL_NO_KEY_PROVIDERS = frozenset({"local_deepseek", "ollama", "vllm"})

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}\b"), "sk-[REDACTED]"),
    (
        re.compile(r"""((?:api[_-]?key|authorization|secret|token)\s*[:=]\s*["']?)[A-Za-z0-9._\-+/=]{8,}""", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: Any, extra_secrets: Iterable[str] = ()) -> str:
    """Strip plaintext API keys, Bearer tokens, and secret patterns from logs/errors."""
    out = str(text or "")
    for secret in extra_secrets:
        s = str(secret or "").strip()
        if s and len(s) >= 4 and s != LOCAL_GATEWAY_SENTINEL:
            out = out.replace(s, "[REDACTED]")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _is_restricted_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_llm_base_url(
    base_url: str,
    *,
    allow_empty: bool = False,
    check_dns: bool = False,
) -> str:
    """Validate an LLM endpoint URL against SSRF.

    Only permits:
      1) Valid external ``https://`` endpoints (no loopback/private/link-local/metadata IPs or internal hosts)
      2) Explicit loopback local inference whitelist on ``http://127.0.0.1`` / ``http://localhost``
         at standard inference ports: ``11434`` (Ollama), ``8000`` (vLLM), ``1234`` (LM Studio), ``3425`` (local gateway).
    """
    raw = str(base_url or "").strip().rstrip("/")
    if not raw:
        if allow_empty:
            return ""
        raise ValueError("base_url 不能为空")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("base_url 包含非法空白或控制字符")

    parsed = urllib.parse.urlsplit(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("https", "http"):
        raise ValueError(f"不支持的协议 {scheme or '(empty)'}，仅允许 HTTPS 或本机白名单网关")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url 不允许携带用户名或密码凭据")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url 不允许携带查询参数或锚点")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("base_url 缺少合法主机名")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("base_url 端口非法") from exc

    # Explicit loopback local inference whitelist (Ollama 11434, vLLM 8000, LM Studio 1234, local gateway 3425)
    if host in LOCAL_GATEWAY_ALLOWED_HOSTS and port in LOCAL_INFERENCE_PORTS and scheme == "http":
        return raw

    if scheme != "https":
        raise ValueError(
            "自定义 base_url 必须使用 HTTPS 外部域名，或本机白名单推理端口 "
            "(http://127.0.0.1:{11434,8000,1234,3425} / http://localhost:{11434,8000,1234,3425})"
        )

    if host in LOCAL_GATEWAY_ALLOWED_HOSTS or host.endswith((".localhost", ".local", ".internal", ".home.arpa")):
        raise ValueError(f"禁止指向本机或内网域名: {host}")

    # Reject obfuscated integer/hex/octal IPv4 encodings (e.g. 2130706433, 0x7f000001, 0177.0.0.1)
    if re.fullmatch(r"(?:0x[0-9a-f]+|\d+)", host):
        raise ValueError(f"禁止使用数值编码 IP 主机: {host}")
    octets = host.split(".")
    if len(octets) == 4 and all(re.fullmatch(r"(?:0x[0-9a-f]+|\d+)", part) for part in octets):
        if any((len(part) > 1 and part.startswith("0")) or part.startswith("0x") for part in octets):
            raise ValueError(f"禁止使用八进制/十六进制混淆 IP: {host}")

    is_ip_literal = False
    try:
        ip_obj = ipaddress.ip_address(host)
        is_ip_literal = True
        if _is_restricted_ip(ip_obj):
            raise ValueError(f"禁止访问内网或受限 IP 地址: {host}")
    except ValueError as exc:
        if "禁止访问内网" in str(exc):
            raise

    if not is_ip_literal and "." not in host:
        raise ValueError(f"禁止访问单标签内部主机名: {host}")

    if check_dns:
        try:
            infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror:
            infos = []
        for _fam, _st, _proto, _canon, sockaddr in infos:
            try:
                resolved_ip = ipaddress.ip_address(sockaddr[0])
            except ValueError:
                continue
            if _is_restricted_ip(resolved_ip):
                raise ValueError(f"目标域名 {host} 解析到受限内网地址，已拒绝连接")

    return raw


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every HTTP 3xx redirect target against SSRF rules."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        parsed = urllib.parse.urlsplit(newurl)
        base_candidate = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
        validate_llm_base_url(base_candidate, check_dns=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _safe_urlopen(request: urllib.request.Request, *, timeout: float = 15.0) -> Any:
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    return opener.open(request, timeout=timeout)

def _is_local_loopback_url(url: str) -> bool:
    """Return True if ``url`` targets an explicitly whitelisted loopback inference port."""
    parsed = urllib.parse.urlsplit(str(url or "").strip())
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    try:
        port = parsed.port
    except ValueError:
        return False
    return (
        (parsed.scheme or "").lower() == "http"
        and host in LOCAL_GATEWAY_ALLOWED_HOSTS
        and port in LOCAL_INFERENCE_PORTS
    )


#: Open-source & cloud OpenAI-compatible LLM provider presets exposed to clients.
LLM_PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "id": "deepseek",
        "label": "DeepSeek API",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "requires_api_key": True,
        "env_var": "DEEPSEEK_API_KEY",
        "local": False,
    },
    "openai": {
        "id": "openai",
        "label": "OpenAI API",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "requires_api_key": True,
        "env_var": "OPENAI_API_KEY",
        "local": False,
    },
    "ollama": {
        "id": "ollama",
        "label": "Ollama (Local)",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:14b",
        "requires_api_key": False,
        "env_var": "",
        "local": True,
    },
    "vllm": {
        "id": "vllm",
        "label": "vLLM (Local OpenAI Server)",
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "Qwen/Qwen2.5-14B-Instruct",
        "requires_api_key": False,
        "env_var": "",
        "local": True,
    },
    "openrouter": {
        "id": "openrouter",
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "deepseek/deepseek-chat",
        "requires_api_key": True,
        "env_var": "OPENROUTER_API_KEY",
        "local": False,
    },
    "custom": {
        "id": "custom",
        "label": "Custom OpenAI-Compatible",
        "base_url": "",
        "model": "",
        "requires_api_key": False,
        "env_var": "",
        "local": False,
    },
}


def get_llm_provider_presets() -> dict[str, dict[str, Any]]:
    """Return a clean copy of open-source and cloud LLM provider presets."""
    return {key: dict(val) for key, val in LLM_PROVIDER_PRESETS.items()}


PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    "deepseek_reasoner": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-reasoner"},
    "local_deepseek": {"base_url": LOCAL_GATEWAY_URL, "model": "auto/deepseek-v4.1-flash"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:14b"},
    "vllm": {"base_url": "http://127.0.0.1:8000/v1", "model": "Qwen/Qwen2.5-14B-Instruct"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "model": "deepseek/deepseek-chat"},
    "custom": {"base_url": "", "model": ""},
}
ENV_KEYS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "deepseek_reasoner": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def _default_provider_endpoint(provider: str) -> tuple[str, str]:
    preset = PROVIDER_PRESETS.get(provider) or {"base_url": "", "model": ""}
    base_url = preset["base_url"]
    model = preset["model"]
    if provider == "deepseek":
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "").strip().rstrip("/") or base_url
        model = os.environ.get("DEEPSEEK_MODEL", "").strip() or model
    elif provider == "deepseek_reasoner":
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "").strip().rstrip("/") or base_url
    elif provider == "openai":
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/") or base_url
    elif provider == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "").strip().rstrip("/") or base_url
        model = os.environ.get("OLLAMA_MODEL", "").strip() or model
    elif provider == "vllm":
        base_url = os.environ.get("VLLM_BASE_URL", "").strip().rstrip("/") or base_url
        model = os.environ.get("VLLM_MODEL", "").strip() or model
    elif provider == "openrouter":
        base_url = os.environ.get("OPENROUTER_BASE_URL", "").strip().rstrip("/") or base_url
        model = os.environ.get("OPENROUTER_MODEL", "").strip() or model
    return base_url, model


def probe_local_gateway(
    url: str = "http://127.0.0.1:3425/v1/models",
    timeout: float = 0.6,
) -> dict[str, Any]:
    """Fast, non-blocking probe of the local OpenAI-compatible DeepSeek gateway."""
    t0 = time.perf_counter()
    clean_url = str(url or "http://127.0.0.1:3425/v1/models").strip()
    base_url = clean_url[:-len("/models")].rstrip("/") if clean_url.endswith("/models") else clean_url.rstrip("/")
    try:
        validated_base = validate_llm_base_url(base_url, check_dns=True)
        target_url = f"{validated_base}/models" if clean_url.endswith("/models") else validated_base
        req = urllib.request.Request(
            target_url,
            method="GET",
            headers={"Accept": "application/json", "Authorization": f"Bearer {LOCAL_GATEWAY_SENTINEL}"},
        )
        with _safe_urlopen(req, timeout=max(0.1, float(timeout))) as resp:
            raw = resp.read().decode("utf-8", "replace")
        body = json.loads(raw)
        items = body.get("data") if isinstance(body, dict) else []
        models = [
            str(m.get("id"))
            for m in (items if isinstance(items, list) else [])
            if isinstance(m, dict) and m.get("id")
        ]
        recommended = "auto/deepseek-v4.1-flash"
        if "auto/deepseek-v4.1-flash" in models:
            recommended = "auto/deepseek-v4.1-flash"
        else:
            ds = next((m for m in models if "deepseek" in m.lower()), None)
            if ds:
                recommended = ds
            elif models:
                recommended = models[0]
        return {
            "available": True,
            "base_url": validated_base,
            "models": models,
            "recommended_model": recommended,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": "",
        }
    except Exception as exc:
        return {
            "available": False,
            "base_url": base_url,
            "models": [],
            "recommended_model": PROVIDER_PRESETS["local_deepseek"]["model"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
        }

#: model keywords -> model_id; ASCII aliases are matched on word boundaries.
MODEL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "robotera_l7": ("robotera_l7", "l7", "星动l7", "星动 l7"),
    "robotera_star1": ("robotera_star1", "star1", "star 1", "星动star1", "星动 star1"),
    "robotera_xbot_l": ("robotera_xbot_l", "xbot-l", "xbot_l", "xbot", "星动xbot"),
    "robotera_xhand_right": ("robotera_xhand_right", "xhand右手", "xhand 右手", "xhand_right", "右手灵巧手"),
    "robotera_xhand_left": ("robotera_xhand_left", "xhand左手", "xhand 左手", "xhand_left", "左手灵巧手"),
    "unitree_g1": ("unitree_g1", "g1", "宇树g1", "宇树 g1"),
    "unitree_h1": ("unitree_h1", "h1", "宇树h1", "宇树 h1"),
    "booster_t1": ("booster_t1", "booster", "加速进化", "t1"),
    "fourier_n1": ("fourier_n1", "fourier", "傅利叶", "n1"),
    "fourier_gr2": ("fourier_gr2", "gr2", "gr-2"),
    "agibot_x2": ("agibot_x2", "agibot", "灵犀", "智元", "x2"),
    "agility_cassie": ("agility_cassie", "cassie"),
    "shadow_hand": ("shadow_hand", "shadow", "影子手"),
    "allegro_hand": ("allegro_hand", "allegro"),
    "leap_hand": ("leap_hand", "leap"),
    "aloha": ("aloha",),
    "franka_panda": ("franka_panda", "franka", "panda", "弗兰卡"),
    "unitree_go2": ("unitree_go2", "go2", "go 2", "宇树go2"),
    "spot": ("spot", "波士顿"),
    "anymal_c": ("anymal_c", "anymal", "anymal c"),
    "crazyflie_2": ("crazyflie_2", "crazyflie", "无人机", "四旋翼"),
}

#: Chinese phrase -> preset action id (longer, more specific phrases first).
ACTION_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reset", ("恢复默认站立", "恢复默认", "恢复站立", "复位", "重置", "回到默认")),
    ("stand", ("立正站稳", "立正", "站稳", "站好", "站立", "站姿", "站直")),
    ("wave", ("招手", "打招呼", "挥挥手", "挥手")),
    ("hands_up", ("双手举高", "举起双手", "举双手", "双手举起", "举手")),
    ("march", ("原地踏步", "踏步", "走两步", "抬腿")),
    ("squat", ("深蹲", "蹲下", "下蹲")),
    ("twist", ("扭腰", "扭一扭", "热身")),
    ("open_hand", ("张开五指", "五指张开", "张开手掌", "把手张开", "手张开", "手指张开")),
    ("fist", ("握拳", "攥拳", "捏拳")),
    ("peace", ("比耶", "剪刀手", "比个耶")),
    ("ok_sign", ("ok手势", "ok 手势", "比ok", "比个ok", "ok")),
    ("wave_fingers", ("波浪弹指", "弹指", "手指波浪")),
    ("crouch", ("趴下", "蹲伏", "卧倒")),
    ("sway", ("左右摇摆", "摇摆", "晃一晃")),
    ("trot", ("小跑", "跑两步", "慢跑")),
    ("arm_wave", ("挥臂", "手臂演示")),
    ("hover", ("悬停", "起飞")),
)
HAND_ACTIONS = {"open_hand", "fist", "peace", "ok_sign", "wave_fingers"}

#: Open-ended Chinese phrases a fixed preset cannot express. They are executed
#: as :meth:`studio.sim.engine.SimStudio.play_keyframes` sequences, so the local
#: engine (no API key) and the LLM track behave the same way.
COMPOSITE_ACTIONS: tuple[tuple[str, tuple[str, ...], str, tuple[dict[str, Any], ...]], ...] = (
    ("bow", ("鞠个躬", "鞠躬", "弯腰行礼", "弯腰", "行个礼"), "鞠躬", (
        {"duration": 0.7, "joints": {"waist_pitch": 0.55, "left_shoulder_roll": 0.4,
                                     "right_shoulder_roll": 0.4, "left_elbow_pitch": 0.35,
                                     "right_elbow_pitch": 0.35}},
        {"duration": 0.6, "joints": {"waist_pitch": 0.9, "left_shoulder_roll": 0.55,
                                     "right_shoulder_roll": 0.55, "left_elbow_pitch": 0.5,
                                     "right_elbow_pitch": 0.5, "head_pitch": 0.3}},
        {"duration": 0.9, "joints": {"waist_pitch": 0.0}},
    )),
    ("salute", ("敬个礼", "敬礼", "行个军礼"), "敬礼", (
        {"duration": 0.5, "joints": {"right_shoulder_roll": 1.05, "right_shoulder_pitch": 0.35,
                                     "right_elbow_pitch": 1.75, "right_wrist_pitch": 0.25}},
        {"duration": 0.7, "joints": {"right_shoulder_roll": 1.15, "right_shoulder_pitch": 0.4,
                                     "right_elbow_pitch": 1.85, "right_wrist_pitch": 0.35}},
        {"duration": 0.5, "joints": {"right_shoulder_roll": 0.0, "right_shoulder_pitch": 0.0,
                                     "right_elbow_pitch": 0.0, "right_wrist_pitch": 0.0}},
    )),
    ("left_arm_wave", ("举起左手", "举左手", "抬左手", "左手举起"), "举起左手挥手", (
        {"duration": 0.6, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 0.75,
                                     "left_shoulder_pitch": 0.2}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 1.15,
                                      "left_wrist_roll": 0.5}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.05, "left_elbow_pitch": 0.45,
                                      "left_wrist_roll": -0.5}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 1.15,
                                      "left_wrist_roll": 0.5}},
        {"duration": 0.35, "joints": {"left_shoulder_roll": 2.05, "left_elbow_pitch": 0.45,
                                      "left_wrist_roll": -0.5}},
        {"duration": 0.5, "joints": {"left_shoulder_roll": 2.15, "left_elbow_pitch": 0.8}},
    )),
    ("flamingo", ("金鸡独立", "单脚站立", "单腿站立", "单脚站"), "单脚金鸡独立", (
        {"duration": 0.8, "joints": {"left_hip_pitch": 0.9, "left_knee": 1.25,
                                     "left_ankle_pitch": -0.4, "right_hip_roll": -0.05,
                                     "left_shoulder_roll": 1.2, "right_shoulder_roll": 1.2}},
        {"duration": 1.2, "joints": {"left_hip_pitch": 0.95, "left_knee": 1.3,
                                     "left_ankle_pitch": -0.45, "left_shoulder_roll": 1.35,
                                     "right_shoulder_roll": 1.35}},
    )),
)

#: which robot type owns a preset, for a helpful "switch model first" reply
PRESET_ROBOT_TYPE = {
    **{a: "hand" for a in HAND_ACTIONS},
    "crouch": "quadruped", "sway": "quadruped", "trot": "quadruped",
    "arm_wave": "arm_drone", "hover": "arm_drone",
}
SAMPLE_MODEL_BY_TYPE = {"humanoid": "robotera_l7", "hand": "robotera_xhand_right",
                        "quadruped": "unitree_go2", "arm_drone": "franka_panda"}

SPLIT_RE = re.compile(r"然后|接着|并且|之后|再|并|，|,|；|;|\n")
FILLER_RE = re.compile(r"^(?:请|麻烦|帮我|帮忙|给我|让|把|给|我想|我想要|想要|先|一下|那个|然后|就)+")

GRAVITY_WORDS = {
    "moon": ("月球重力", "月球", "月面重力", "moon"),
    "mars": ("火星重力", "火星", "mars"),
    "jupiter": ("木星重力", "木星", "jupiter"),
    "earth": ("地球重力", "地球", "正常重力", "标准重力", "earth"),
    "zero_g": ("失重", "零重力", "无重力", "微重力", "zero_g", "太空"),
}
SPEED_SLOW_WORDS = ("放慢", "慢一点", "慢速", "减速", "缓缓", "慢慢")
SPEED_FAST_WORDS = ("加速", "快一点", "快速", "快点")
MODE_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pd_servo", ("pd伺服", "pd 伺服", "pd控制", "pd模式", "切换到pd", "伺服模式")),
    ("free_physics", ("自由重力", "自由落体", "自由物理", "纯物理", "自由落体模式")),
    ("standing_hold", ("站立保持", "保持站立", "站住别倒", "锁住站立", "站立模式")),
    ("paused", ("暂停", "停一下", "先停", "冻结")),
    ("__resume__", ("继续", "恢复播放", "接着动")),
)
LLM_SYSTEM_PROMPT = (
    "你是一个双足/四足机器人 MuJoCo 仿真台的指令编译器。"
    "只输出 JSON，不要输出任何解释或 Markdown。JSON 结构必须是："
    '{{"reply": "中文回复", "model_id": "模型ID或null", "control_mode": "控制模式或null", '
    '"params": {{"gravity_preset": "earth|moon|mars|zero_g|custom 或 null", "speed": 数字或null, '
    '"kp": 数字或null, "kd": 数字或null}}, '
    '"steps": [{{"action": "预设动作ID", "duration": 秒数, "joints": {{"关节名": 弧度值}}}}], '
    '"keyframes": [{{"duration": 秒数, "joints": {{"关节名": 弧度值}}}}], '
    '"label": "动作中文名", "loop": false}}。'
    "可用模型：{models}。可用控制模式：{modes}。每个机型可用的预设动作：{presets}。"
    "当前机型：{current}。当前机型可动关节（真实名称(中文名,最小..最大 弧度)）：{joints}。"
    "强制规则："
    "1) 命中固定预设（站立/挥手/双手举高/踏步/深蹲/扭腰/复位/张手/握拳/比耶/OK 等）时用 steps[].action，"
    "不要为这些动作编造 keyframes；"
    "2) 开放式自由指令（例如「鞠个躬」「举起左手挥三下」「单脚金鸡独立」「敬个礼」「先弯腰再直起来」）"
    "必须输出 keyframes：按时间顺序给出 2~8 个关键帧，每帧 "
    '{{"duration": 秒, "joints": {{"关节名": 弧度}}}}，关节名可以使用上面的真实名称，'
    "也可以使用语义别名（side_role，如 left_shoulder_roll / right_elbow_pitch / waist_pitch / "
    "left_knee / left_hip_pitch / head_yaw），服务端会自动解析并按 jnt_range 裁剪；"
    "动作幅度必须足够大（主要发力关节 >= 0.5 弧度），首尾帧回到 0 或接近 0，"
    "loop 表示是否循环播放，label 是这个自由动作的中文名；"
    "3) 一条指令可以同时包含 model_id / params / steps / keyframes，按此顺序执行；"
    "4) 若指令与机器人无关，把 steps 与 keyframes 都设为空数组并在 reply 里说明。"
)


@dataclass
class NLResult:
    reply: str
    actions: list[dict[str, Any]] = field(default_factory=list)
    params_changed: dict[str, Any] = field(default_factory=dict)
    mode: str = "local"
    steps: list[dict[str, Any]] = field(default_factory=list)
    model_id: str = ""
    warning: str = ""
    understood: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "actions": self.actions,
            "params_changed": self.params_changed,
            "mode": self.mode,
            "steps": self.steps,
            "model_id": self.model_id,
            "warning": self.warning,
            "understood": self.understood,
        }


def _alias_pattern(alias: str) -> re.Pattern[str]:
    """ASCII aliases must not match inside longer identifiers (``g1`` != ``g1234``)."""
    escaped = re.escape(alias)
    if alias.isascii() and any(ch.isalnum() for ch in alias):
        return re.compile(rf"(?<![0-9a-z_]){escaped}(?![0-9a-z_])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


_MODEL_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (model_id, alias, _alias_pattern(alias))
    for model_id, aliases in MODEL_KEYWORDS.items()
    for alias in aliases
]
_MODEL_PATTERNS.sort(key=lambda item: -len(item[1]))


def split_steps(text: str) -> list[str]:
    parts = [seg.strip() for seg in SPLIT_RE.split(str(text or ""))]
    return [seg for seg in parts if seg]


def _strip_filler(segment: str) -> str:
    return FILLER_RE.sub("", segment).strip()


def detect_model(text: str) -> tuple[str, int] | None:
    lowered = text.lower()
    best: tuple[str, int] | None = None
    for model_id, _alias, pattern in _MODEL_PATTERNS:
        match = pattern.search(lowered)
        if match:
            if best is None or match.start() < best[1]:
                best = (model_id, match.start())
    return best


class NLController:
    """Executes Chinese commands against a :class:`SimStudio`."""

    def __init__(self, studio: Any = None, motions_dir: Path | None = None,
                 studio_getter: Callable[[], Any] | None = None) -> None:
        self._studio = studio
        self._studio_getter = studio_getter
        self.motions_dir = motions_dir

    #: The studio is resolved *live* when a getter is supplied: capturing an
    #: instance once is what let the API run two studios (one bound here, one
    #: rendered), so the NL engine kept animating an invisible double.
    @property
    def studio(self) -> Any:
        if self._studio_getter is not None:
            resolved = self._studio_getter()
            if resolved is not None:
                self._studio = resolved
        return self._studio

    @studio.setter
    def studio(self, value: Any) -> None:
        self._studio = value
        self._studio_getter = None

    # ------------------------------------------------------------------
    # configuration (never exposes the key)
    # ------------------------------------------------------------------
    def load_config(self) -> dict[str, Any]:
        default_url, default_model = _default_provider_endpoint("deepseek")
        cfg: dict[str, Any] = {
            "provider": "deepseek",
            "base_url": default_url,
            "model": default_model,
            "api_key": "",
            "use_llm": True,
            "source": "none",
        }
        try:
            if CONFIG_FILE.exists():
                raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update({k: raw[k] for k in ("provider", "base_url", "model", "api_key", "use_llm")
                                if k in raw and raw[k] is not None})
                    cfg["source"] = "runtime"
        except Exception as exc:  # pragma: no cover - corrupt file
            LOG.warning("读取大模型配置失败：%s", exc)
        provider = str(cfg.get("provider", "deepseek"))
        env_name = ENV_KEYS.get(provider, "")
        if not cfg.get("api_key") and env_name and os.environ.get(env_name):
            cfg["api_key"] = os.environ[env_name]
            cfg["source"] = "env"
        if provider in LOCAL_NO_KEY_PROVIDERS and cfg.get("source") == "none":
            cfg["source"] = "local_gateway" if provider == "local_deepseek" else "local_inference"
        p_url, p_model = _default_provider_endpoint(provider)
        if not cfg.get("base_url"):
            cfg["base_url"] = p_url
        if not cfg.get("model"):
            cfg["model"] = p_model
        return cfg

    @staticmethod
    def _mask(key: str) -> str:
        key = str(key or "")
        if not key:
            return ""
        if len(key) <= 8:
            return "****"
        return f"{key[:4]}…{key[-4:]}"

    def public_config(self) -> dict[str, Any]:
        cfg = self.load_config()
        provider = str(cfg.get("provider", "deepseek"))
        api_key = str(cfg.get("api_key") or "")
        base_url = str(cfg.get("base_url") or "")
        configured = bool(api_key) or (provider in LOCAL_NO_KEY_PROVIDERS) or _is_local_loopback_url(base_url)
        env_vars: list[str] = []
        for ev in ENV_KEYS.values():
            if ev not in env_vars:
                env_vars.append(ev)
        return {
            "configured": configured,
            "masked_key": self._mask(api_key),
            "provider": provider,
            "base_url": base_url,
            "model": cfg.get("model", ""),
            "use_llm": bool(cfg.get("use_llm", True)),
            "source": cfg.get("source", "none"),
            "config_path": str(CONFIG_FILE),
            "providers": [{"id": key, **value} for key, value in PROVIDER_PRESETS.items()],
            "presets": get_llm_provider_presets(),
            "env_vars": env_vars,
        }

    def get_config(self) -> dict[str, Any]:
        """Alias for :meth:`public_config`."""
        return self.public_config()

    def save_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        cfg = self.load_config()
        prev_provider = str(cfg.get("provider") or "deepseek")
        provider = str(payload.get("provider") or prev_provider or "deepseek")
        if provider not in PROVIDER_PRESETS:
            raise ValueError(f"未知服务商: {provider}")
        cfg["provider"] = provider
        p_url, p_model = _default_provider_endpoint(provider)
        if payload.get("base_url"):
            cfg["base_url"] = str(payload["base_url"]).strip().rstrip("/")
        elif provider != prev_provider:
            cfg["base_url"] = p_url
        if payload.get("model"):
            cfg["model"] = str(payload["model"]).strip()
        elif provider != prev_provider:
            cfg["model"] = p_model
        if payload.get("api_key") is not None:
            key = str(payload["api_key"]).strip()
            cfg["api_key"] = key
        if payload.get("use_llm") is not None:
            cfg["use_llm"] = bool(payload["use_llm"])
        if payload.get("clear_key"):
            cfg["api_key"] = ""
        if not cfg.get("base_url"):
            cfg["base_url"] = p_url
        if not cfg.get("model"):
            cfg["model"] = p_model
        cfg["base_url"] = validate_llm_base_url(
            str(cfg.get("base_url") or ""),
            allow_empty=(provider == "custom" and not cfg.get("base_url")),
            check_dns=False,
        )
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(CONFIG_DIR, stat.S_IRWXU)
        except OSError:  # pragma: no cover - platform dependent
            pass
        fd = os.open(str(CONFIG_FILE), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({k: cfg[k] for k in ("provider", "base_url", "model", "api_key", "use_llm")},
                      fh, ensure_ascii=False, indent=2)
        try:
            os.chmod(CONFIG_FILE, 0o600)
        except OSError:  # pragma: no cover
            pass
        return self.public_config()

    def test_connection(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Lightweight LLM connectivity check without ever returning api_key."""
        cfg = self.load_config()
        overrides = payload or {}
        provider = str(overrides.get("provider") or cfg.get("provider") or "deepseek")
        if provider not in PROVIDER_PRESETS:
            raise ValueError(f"未知服务商: {provider}")
        p_url, p_model = _default_provider_endpoint(provider)
        base_url = str(overrides.get("base_url") or (p_url if provider != cfg.get("provider") else cfg.get("base_url")) or p_url).strip().rstrip("/")
        model = str(overrides.get("model") or (p_model if provider != cfg.get("provider") else cfg.get("model")) or p_model).strip()
        api_key = str(overrides["api_key"]).strip() if overrides.get("api_key") else str(cfg.get("api_key") or "")
        is_local = (provider in LOCAL_NO_KEY_PROVIDERS) or _is_local_loopback_url(base_url)

        t0 = time.perf_counter()
        if not base_url:
            return {
                "ok": False,
                "connected": False,
                "provider": provider,
                "base_url": base_url,
                "model": model,
                "latency_ms": 0.0,
                "message": "未配置 Base URL",
            }
        # Strict SSRF validation before any outbound socket (raises ValueError -> HTTP 400)
        base_url = validate_llm_base_url(base_url, check_dns=not is_local)
        if not is_local and not api_key:
            return {
                "ok": False,
                "connected": False,
                "provider": provider,
                "base_url": base_url,
                "model": model,
                "latency_ms": 0.0,
                "message": "尚未配置 API Key（或可一键连接本机 DeepSeek 网关）",
            }

        auth_token = api_key if api_key else LOCAL_GATEWAY_SENTINEL
        if is_local:
            probe = probe_local_gateway(f"{base_url}/models", timeout=1.5)
            return {
                "ok": bool(probe["available"]),
                "connected": bool(probe["available"]),
                "provider": provider,
                "base_url": base_url,
                "model": model or probe["recommended_model"],
                "models": probe["models"],
                "latency_ms": probe["latency_ms"],
                "message": f"本机网关在线（检测到 {len(probe['models'])} 个模型）"
                if probe["available"]
                else redact_secrets(f"本机网关未响应: {probe['error']}", extra_secrets=(api_key,)),
            }

        # Cloud / custom OpenAI-compatible verification via lightweight /models
        try:
            req = urllib.request.Request(
                f"{base_url}/models",
                method="GET",
                headers={"Accept": "application/json", "Authorization": f"Bearer {auth_token}"},
            )
            with _safe_urlopen(req, timeout=8) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
            models = [str(m.get("id")) for m in (body.get("data") or []) if isinstance(m, dict) and m.get("id")]
            return {
                "ok": True,
                "connected": True,
                "provider": provider,
                "base_url": base_url,
                "model": model,
                "models": models[:20],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "message": f"连接成功（{provider} · {model}）",
            }
        except urllib.error.HTTPError as exc:
            detail = redact_secrets(exc.read().decode("utf-8", "replace")[:200], extra_secrets=(api_key,))
            return {
                "ok": False,
                "connected": False,
                "provider": provider,
                "base_url": base_url,
                "model": model,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "message": f"HTTP {exc.code}: {detail}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "connected": False,
                "provider": provider,
                "base_url": base_url,
                "model": model,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "message": redact_secrets(f"连接失败：{type(exc).__name__}: {exc}", extra_secrets=(api_key,)),
            }

    # ------------------------------------------------------------------
    # public entry point
    # ------------------------------------------------------------------
    def handle(self, text: str, use_llm: bool | None = None) -> dict[str, Any]:
        text = str(text or "").strip()
        if not text:
            return NLResult(reply="请先说一条指令，例如：切到宇树 G1 并做深蹲",
                            understood=False, mode="local").as_dict()
        cfg = self.load_config()
        want_llm = bool(cfg.get("use_llm", True)) if use_llm is None else bool(use_llm)
        has_auth = (
            bool(cfg.get("api_key"))
            or (str(cfg.get("provider")) in LOCAL_NO_KEY_PROVIDERS)
            or _is_local_loopback_url(str(cfg.get("base_url") or ""))
        )
        if want_llm and has_auth:
            try:
                result = self._llm_command(text, cfg)
                if result is not None:
                    return result.as_dict()
            except Exception as exc:
                safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", extra_secrets=(cfg.get("api_key", ""),))
                LOG.warning("大模型解析失败，降级到本地引擎：%s", safe_err)
                fallback = self._local_command(text)
                fallback.mode = "local_fallback"
                fallback.warning = f"大模型增强不可用（{safe_err}），已用本地中文引擎执行"
                return fallback.as_dict()
        return self._local_command(text).as_dict()

    # ------------------------------------------------------------------
    # Track 1: local Chinese engine
    # ------------------------------------------------------------------
    def _local_command(self, text: str) -> NLResult:
        studio = self.studio
        actions: list[dict[str, Any]] = []
        fragments: list[str] = []
        params_changed: dict[str, Any] = {}
        steps: list[dict[str, Any]] = []
        for segment in split_steps(text):
            segment = _strip_filler(segment)
            if not segment:
                continue
            intents = self._segment_intents(segment)
            if not intents:
                continue
            for intent in intents:
                fragment, action, changed = self._execute(intent, segment)
                if fragment:
                    fragments.append(fragment)
                if action:
                    actions.append(action)
                if changed:
                    params_changed.update(changed)
        if not fragments:
            return NLResult(
                reply="这条指令我还没听懂。可以试试：切到宇树 G1 / 向我挥右手 / 月球重力 / 深蹲 / 播放闪身步。",
                actions=[],
                params_changed={},
                mode="local",
                model_id=studio.model_id,
                understood=False,
            )
        reply = "；".join(fragments) + "。"
        return NLResult(reply=reply, actions=actions, params_changed=params_changed,
                        mode="local", steps=steps, model_id=studio.model_id)

    def _segment_intents(self, segment: str) -> list[dict[str, Any]]:
        """Find every intent in one step, ordered by position in the sentence."""
        lowered = segment.lower()
        intents: list[dict[str, Any]] = []
        model_hit = detect_model(segment)
        if model_hit is not None:
            model_id, pos = model_hit
            intents.append({"kind": "model", "model_id": model_id, "pos": pos})
        motion_hit = self._detect_motion(segment)
        if motion_hit is not None:
            intents.append({"kind": "motion", **motion_hit})
        for action_id, phrases in ACTION_PHRASES:
            for phrase in phrases:
                pos = lowered.find(phrase.lower())
                if pos >= 0:
                    intents.append({"kind": "action", "action_id": action_id, "pos": pos,
                                    "phrase": phrase})
                    break
        # open-ended poses a fixed preset cannot express -> keyframe sequence
        composites: list[dict[str, Any]] = []
        for composite_id, phrases, label, frames in COMPOSITE_ACTIONS:
            for phrase in phrases:
                pos = lowered.find(phrase.lower())
                if pos >= 0:
                    composites.append({"kind": "composite", "composite_id": composite_id,
                                       "label": label, "frames": list(frames), "pos": pos,
                                       "phrase": phrase})
                    break
        intents.extend(composites)
        # "向我挥右手" / "挥左手" -- a wave aimed at one side. Skipped when the
        # step already matched a free-form arm pose ("举起左手挥三下"), which
        # would otherwise be overwritten by the generic wave preset.
        wave_side = re.search(r"挥(一下)?(?:向)?(左|右)手|(左|右)手挥", segment)
        if wave_side and not composites and not any(
                i["kind"] == "action" and i["action_id"] == "wave" for i in intents):
            side = "left" if "左" in wave_side.group(0) else "right"
            intents.append({"kind": "action", "action_id": "wave", "pos": wave_side.start(),
                            "side": side, "phrase": wave_side.group(0)})
        intents.extend(self._detect_joint_adjust(segment))
        intents.extend(self._detect_params(segment))
        # "恢复默认站立" means reset, not reset + stand: a reset phrase swallows
        # the weaker action phrases of the same step.
        resets = [i for i in intents if i["kind"] == "action" and i.get("action_id") == "reset"
                  and str(i.get("phrase", "")).startswith(("恢复", "复位", "重置", "回到"))]
        if resets:
            intents = [i for i in intents
                       if i["kind"] != "action" or i.get("action_id") == "reset"]
        # de-duplicate identical intents that matched two phrases
        seen: set[tuple[Any, ...]] = set()
        unique: list[dict[str, Any]] = []
        for intent in sorted(intents, key=lambda i: i.get("pos", 0)):
            key = (intent["kind"], intent.get("action_id"), intent.get("role"),
                   intent.get("param"), intent.get("motion_id"), intent.get("composite_id"))
            if key in seen:
                continue
            seen.add(key)
            unique.append(intent)
        return unique

    def _detect_motion(self, segment: str) -> dict[str, Any] | None:
        for motion in self.studio.available_motions():
            name = str(motion.get("name") or "").strip()
            candidates = [name, name.replace("演示", ""), str(motion.get("motion_id", "")).split("_")[0]]
            for cand in candidates:
                if cand and len(cand) >= 2 and cand in segment:
                    speed = self._detect_speed_value(segment)
                    return {"motion_id": motion["motion_id"], "pos": segment.find(cand),
                            "name": name, "speed": speed}
        return None

    def _detect_speed_value(self, segment: str) -> float | None:
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:倍速|倍|倍速度)", segment)
        if match:
            return float(match.group(1))
        if any(word in segment for word in ("两倍", "二倍")):
            return 2.0
        if any(word in segment for word in SPEED_SLOW_WORDS):
            return 0.5
        if any(word in segment for word in SPEED_FAST_WORDS):
            return 1.5
        return None

    def _detect_joint_adjust(self, segment: str) -> list[dict[str, Any]]:
        intents: list[dict[str, Any]] = []
        side = "left" if "左" in segment else "right" if "右" in segment else None
        small = 0.15 if any(word in segment for word in ("一点", "稍微", "一点点")) else 0.3
        if re.search(r"(?:手臂|双手|双臂|胳膊|手)(?:抬高|举高|抬起来|向上)", segment):
            intents.append({"kind": "joints", "role": "shoulder_roll", "amount": small,
                            "side": side, "pos": segment.find("抬")})
        elif re.search(r"(?:手臂|双手|双臂|胳膊)(?:张开|打开|分开)", segment):
            intents.append({"kind": "joints", "role": "shoulder_roll", "amount": small * 1.6,
                            "side": None, "pos": segment.find("张")})
        elif re.search(r"头(?:向|往)?左", segment):
            intents.append({"kind": "joints", "role": "head_yaw", "amount": 0.35,
                            "side": None, "pos": segment.find("头")})
        elif re.search(r"头(?:向|往)?右", segment):
            intents.append({"kind": "joints", "role": "head_yaw", "amount": -0.35,
                            "side": None, "pos": segment.find("头")})
        elif re.search(r"(?:左腿|右腿|腿)(?:抬高|抬起来|抬起|向上)", segment):
            intents.append({"kind": "joints", "role": "hip_pitch", "amount": 0.35,
                            "side": side, "pos": segment.find("腿")})
        return intents

    def _detect_params(self, segment: str) -> list[dict[str, Any]]:
        intents: list[dict[str, Any]] = []
        lowered = segment.lower()
        for preset, words in GRAVITY_WORDS.items():
            for word in words:
                pos = lowered.find(word.lower())
                if pos >= 0:
                    intents.append({"kind": "params", "param": "gravity", "value": preset, "pos": pos})
                    break
        speed = self._detect_speed_value(segment)
        if speed is not None and re.search(r"倍速|放慢|加速|慢一点|快一点|速度", segment):
            intents.append({"kind": "params", "param": "speed", "value": speed,
                            "pos": segment.find("速") if "速" in segment else 0})
        stiff = re.search(r"刚度\s*(?:设为|调到|调成|设置成|=)?\s*(\d+(?:\.\d+)?)", segment)
        if stiff:
            intents.append({"kind": "params", "param": "kp", "value": float(stiff.group(1)),
                            "pos": stiff.start()})
        elif "刚度" in segment:
            up = any(word in segment for word in ("调高", "提高", "增大", "高一点"))
            intents.append({"kind": "params", "param": "kp", "value": "up" if up else "down",
                            "pos": segment.find("刚度")})
        damp = re.search(r"阻尼\s*(?:设为|调到|调成|设置成|=)?\s*(\d+(?:\.\d+)?)", segment)
        if damp:
            intents.append({"kind": "params", "param": "kd", "value": float(damp.group(1)),
                            "pos": damp.start()})
        elif "阻尼" in segment:
            up = any(word in segment for word in ("调高", "提高", "增大", "高一点"))
            intents.append({"kind": "params", "param": "kd", "value": "up" if up else "down",
                            "pos": segment.find("阻尼")})
        for mode, words in MODE_WORDS:
            for word in words:
                pos = lowered.find(word.lower())
                if pos >= 0:
                    intents.append({"kind": "mode", "mode": mode, "pos": pos})
                    break
        return intents

    def _execute(self, intent: dict[str, Any], segment: str) -> tuple[str, dict[str, Any] | None,
                                                                  dict[str, Any]]:
        studio = self.studio
        kind = intent["kind"]
        if kind == "model":
            model_id = intent["model_id"]
            if model_id == studio.model_id:
                return f"当前已是「{MODEL_BY_ID[model_id].name}」", None, {}
            studio.load_model(model_id)
            return f"已切换到「{MODEL_BY_ID[model_id].name}」（{CONTROL_MODE_LABELS[studio.control_mode]}）", \
                {"type": "load_model", "model_id": model_id}, {}
        if kind == "action":
            return self._run_action(intent, segment)
        if kind == "composite":
            return self._run_composite(intent)
        if kind == "joints":
            applied = studio.nudge_roles(intent["role"], float(intent["amount"]),
                                         side=intent.get("side"))
            names = applied.get("applied", {})
            if not names:
                return f"当前机型「{MODEL_BY_ID[studio.model_id].name}」没有对应的可调关节", \
                    None, {}
            first = next(iter(names))
            return f"已微调 {len(names)} 个关节（{first}）", \
                {"type": "joints", **intent, "applied": names}, {}
        if kind == "params":
            return self._run_params(intent)
        if kind == "mode":
            mode = intent["mode"]
            if mode == "__resume__":
                mode = "standing_hold"
            studio.set_mode(mode)
            return f"控制模式切换为「{CONTROL_MODE_LABELS[mode]}」", \
                {"type": "mode", "control_mode": mode}, {}
        if kind == "motion":
            speed = intent.get("speed")
            payload = studio.play_motion(intent["motion_id"],
                                         speed=speed if speed else studio.speed, loop=True)
            act = payload["active_action"]
            speed_text = f"{payload['active_action']['speed']:g} 倍速" if speed else "当前速度"
            return (f"正在以{speed_text}播放动作「{payload['motion']['name']}」"
                    f"（{payload['motion']['frames']} 帧 / {payload['motion']['duration']:.1f}s）"), \
                {"type": "motion", **payload["motion"]}, {}
        return "", None, {}

    def _run_action(self, intent: dict[str, Any], segment: str) -> tuple[str, dict[str, Any] | None,
                                                                        dict[str, Any]]:
        studio = self.studio
        action_id = str(intent["action_id"])
        # a hand gesture on a humanoid: open the matching dexterous hand first
        if action_id in HAND_ACTIONS and robot_type_of(studio.model_id) != "hand":
            target = "robotera_xhand_left" if intent.get("side") == "left" or "左手" in segment \
                else "robotera_xhand_right"
            studio.load_model(target)
        presets = {p["id"] for p in studio.get_presets()}
        if action_id not in presets:
            hint = PRESET_ROBOT_TYPE.get(action_id)
            if hint:
                sample = SAMPLE_MODEL_BY_TYPE.get(hint, "")
                name = MODEL_BY_ID[sample].name if sample in MODEL_BY_ID else hint
                return (f"当前机型「{MODEL_BY_ID[studio.model_id].name}」没有这个动作，"
                        f"请先切换到{name}（例如：切到 {sample}）"), None, {}
            return "", None, {}
        speed = 1.0
        if any(word in segment for word in ("慢慢", "缓慢", "慢一点")):
            speed = 0.6
        payload = studio.play_action(action_id, loop=True, speed=speed)
        act = payload["active_action"]
        text = "已恢复默认站立姿态" if action_id == "reset" else f"执行「{act['label']}」"
        return text, {"type": "action", "action_id": action_id,
                      "label": act["label"], "speed": speed}, {}

    def _run_composite(self, intent: dict[str, Any]) -> tuple[str, dict[str, Any] | None,
                                                              dict[str, Any]]:
        """Play one open-ended pose as a keyframe sequence."""
        studio = self.studio
        label = str(intent.get("label") or "自定义动作")
        if robot_type_of(studio.model_id) != "humanoid":
            return (f"当前机型「{MODEL_BY_ID[studio.model_id].name}」不是人形机器人，"
                    f"无法执行「{label}」，请先切换到人形机型（例如 L7）"), None, {}
        payload = studio.play_keyframes(intent["frames"], label=label, loop=False)
        return (f"执行自由动作「{label}」（{payload['keyframes']} 段关键帧 / "
                f"{payload['duration']:.1f}s）"), \
            {"type": "keyframes", "action_id": str(intent.get("composite_id") or "keyframes"),
             "label": label, "keyframes": payload["keyframes"],
             "duration": payload["duration"]}, {}

    def _run_params(self, intent: dict[str, Any]) -> tuple[str, dict[str, Any] | None,
                                                           dict[str, Any]]:
        studio = self.studio
        param = intent["param"]
        value = intent["value"]
        if param == "gravity":
            params = studio.set_params(gravity_preset=str(value))
            return f"重力切换为「{GRAVITY_LABELS.get(str(value), value)}」({params['gravity_z']} m/s²)", \
                {"type": "params", "params": params}, {"gravity_preset": value}
        if param == "speed":
            params = studio.set_params(speed=float(value))
            return f"速度设为 {params['speed']:g} 倍", {"type": "params", "params": params}, \
                {"speed": params["speed"]}
        if param == "kp":
            kp = float(value) if isinstance(value, (int, float)) else \
                (studio.kp * 1.25 if value == "up" else studio.kp * 0.8)
            params = studio.set_params(kp=kp)
            return f"刚度 Kp 调整为 {params['kp']:g}", {"type": "params", "params": params}, \
                {"kp": params["kp"]}
        if param == "kd":
            kd = float(value) if isinstance(value, (int, float)) else \
                (studio.kd * 1.25 if value == "up" else studio.kd * 0.8)
            params = studio.set_params(kd=kd)
            return f"阻尼 Kd 调整为 {params['kd']:g}", {"type": "params", "params": params}, \
                {"kd": params["kd"]}
        return "", None, {}

    # ------------------------------------------------------------------
    # Track 2: optional LLM plan
    # ------------------------------------------------------------------
    def _llm_command(self, text: str, cfg: dict[str, Any]) -> NLResult | None:
        raw_base = str(cfg.get("base_url") or "")
        is_local = (str(cfg.get("provider")) in LOCAL_NO_KEY_PROVIDERS) or _is_local_loopback_url(raw_base)
        base_url = validate_llm_base_url(
            raw_base,
            check_dns=not is_local,
        )
        url = base_url + "/chat/completions"
        api_key = str(cfg.get("api_key") or "")
        if not api_key and is_local:
            api_key = LOCAL_GATEWAY_SENTINEL
        plan = self._call_llm(url, api_key, str(cfg.get("model") or ""), text)
        return self._apply_llm_plan(plan, text)

    def _joint_catalog(self, limit: int = 40) -> str:
        """Compact ``name(中文名,min..max)`` list for the system prompt."""
        studio = self.studio
        try:
            atoms = studio.joint_list()
        except Exception:  # pragma: no cover - studio without joints
            return "（无）"
        entries: list[str] = []
        for atom in atoms:
            if atom.get("finger") or atom.get("group") == "hand":
                continue
            entries.append(f"{atom['name']}({atom['label_zh']},{atom['min']}..{atom['max']})")
            if len(entries) >= limit:
                break
        return "，".join(entries) if entries else "（无）"

    def _call_llm(self, url: str, api_key: str, model: str, text: str) -> dict[str, Any]:
        studio = self.studio
        presets = ", ".join(f"{p['id']}({p['label']})" for p in studio.get_presets())
        system = LLM_SYSTEM_PROMPT.format(
            models=", ".join(MODEL_BY_ID.keys()),
            modes=", ".join(CONTROL_MODES),
            presets=presets,
            current=f"{studio.model_id}（{robot_type_of(studio.model_id)}）",
            joints=self._joint_catalog(),
        )
        payload = {
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        try:
            with _safe_urlopen(request, timeout=15) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = redact_secrets(exc.read().decode("utf-8", "replace")[:300], extra_secrets=(api_key,))
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except Exception as exc:  # pragma: no cover - provider shape
            raise RuntimeError(redact_secrets(f"响应缺少 choices: {str(body)[:200]}", extra_secrets=(api_key,))) from exc
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```[a-zA-Z]*\n?|```$", "", content).strip()
        return json.loads(content)

    def _apply_llm_plan(self, plan: dict[str, Any], text: str) -> NLResult:
        if not isinstance(plan, dict):
            raise ValueError("大模型返回的不是 JSON 对象")
        studio = self.studio
        actions: list[dict[str, Any]] = []
        params_changed: dict[str, Any] = {}
        steps_applied: list[dict[str, Any]] = []
        model_id = plan.get("model_id")
        if isinstance(model_id, str) and model_id in MODEL_BY_ID and model_id != studio.model_id:
            studio.load_model(model_id)
            actions.append({"type": "load_model", "model_id": model_id})
        mode = plan.get("control_mode")
        if isinstance(mode, str) and mode in CONTROL_MODES:
            studio.set_mode(mode)
            actions.append({"type": "mode", "control_mode": mode})
        params = plan.get("params") or {}
        if isinstance(params, dict):
            allowed = {k: params[k] for k in ("gravity_preset", "gravity_z", "speed", "kp", "kd")
                       if params.get(k) is not None}
            if allowed:
                changed = studio.set_params(**{k: float(v) if k != "gravity_preset" else str(v)
                                               for k, v in allowed.items()})
                params_changed.update({k: changed[k] for k in allowed if k in changed})
                actions.append({"type": "params", "params": changed})
        steps = plan.get("steps") or []
        if not isinstance(steps, list):
            raise ValueError("steps 必须是数组")
        # A free-form plan may carry the keyframe sequence at the top level.
        top_applied = self._apply_keyframes(plan.get("keyframes"), plan.get("label"),
                                            plan.get("loop", False))
        if top_applied is not None:
            actions.append(top_applied)
            steps_applied.append(top_applied)
        for step in steps[:8]:
            if not isinstance(step, dict):
                continue
            applied: dict[str, Any] = {"type": "step"}
            action_id = step.get("action")
            if isinstance(action_id, str) and action_id in {p["id"] for p in studio.get_presets()}:
                duration = step.get("duration")
                payload = studio.play_action(
                    action_id, loop=True,
                    duration=float(duration) if isinstance(duration, (int, float)) and duration > 0 else None,
                )
                applied.update({"action_id": action_id, "label": payload["active_action"]["label"]})
            joints = step.get("joints")
            if isinstance(joints, dict):
                clipped = studio.set_joints({str(k): float(v) for k, v in joints.items()
                                             if isinstance(v, (int, float))}, keep_action=True)
                applied["joints"] = clipped.get("applied", {})
            step_applied = self._apply_keyframes(step.get("keyframes"),
                                                 step.get("label") or plan.get("label"),
                                                 step.get("loop", plan.get("loop", False)))
            if step_applied is not None:
                applied.update(step_applied)
            if len(applied) > 1:
                actions.append(applied)
                steps_applied.append(applied)
        reply = plan.get("reply")
        if not isinstance(reply, str) or not reply.strip():
            reply = "已按大模型解析结果执行：" + "；".join(
                a.get("label") or a.get("type", "") for a in actions) if actions else "没有可执行的步骤"
        return NLResult(reply=reply.strip(), actions=actions, params_changed=params_changed,
                        mode="llm", steps=steps_applied, model_id=studio.model_id)

    def _apply_keyframes(self, keyframes: Any, label: Any, loop: Any) -> dict[str, Any] | None:
        """Play one ``keyframes`` block, or return ``None`` when there is none."""
        if isinstance(keyframes, dict):
            keyframes = keyframes.get("keyframes") or keyframes.get("frames")
        if not isinstance(keyframes, list) or not keyframes:
            return None
        payload = self.studio.play_keyframes(
            keyframes, label=str(label or "自定义动作"), loop=bool(loop))
        return {
            "type": "keyframes",
            "label": payload["active_action"]["label"],
            "keyframes": payload["keyframes"],
            "duration": payload["duration"],
            "joints": payload["joint_labels"],
        }

    # ------------------------------------------------------------------
    # suggestions for the console UI
    # ------------------------------------------------------------------
    def suggestions(self, limit: int = 10) -> list[str]:
        studio = self.studio
        robot_type = robot_type_of(studio.model_id)
        common = [
            "切换到月球重力并做深蹲",
            "放慢到 0.5 倍速",
            "切换到 PD 伺服",
            "恢复默认站立",
            "切到宇树 G1",
            "把刚度设为 200",
            "自由重力",
        ]
        by_type = {
            "humanoid": ["让 L7 站稳向我挥右手", "先挥手再深蹲", "原地踏步", "扭腰热身"],
            "hand": ["张开五指", "把右手张开再慢慢握拳", "比耶", "OK 手势"],
            "quadruped": ["小跑两步", "趴下", "左右摇摆"],
            "arm_drone": ["挥臂演示", "悬停演示", "归位"],
        }
        motions = [f"播放{m['name'].replace('演示', '')}" for m in studio.available_motions()[:2]]
        pool = by_type.get(robot_type, []) + common + motions
        seen: list[str] = []
        for item in pool:
            if item not in seen:
                seen.append(item)
        return seen[: max(1, int(limit))]

    # ------------------------------------------------------------------
    # V3 / V3.5: Streaming + Multi-Turn Simulator & Research Tool Calling
    # ------------------------------------------------------------------
    @staticmethod
    def _rich_card_type_for(tool_name: str) -> str | None:
        from studio.agent.cli_bridge import RICH_CARD_TOOL_MAP  # noqa: PLC0415

        # Comparison tools emit explicit comparison_card events; skip duplicate rich_card here
        if tool_name in ("run_ab_comparison", "diagnose_motion_feasibility"):
            return None
        return RICH_CARD_TOOL_MAP.get(tool_name)

    @staticmethod
    def _compact_tool_result_for_llm(result: dict[str, Any]) -> str:
        """Keep all numeric metrics & takeaways for the LLM while omitting bulky curves/base64."""
        def _strip(obj: Any) -> Any:
            if isinstance(obj, dict):
                out: dict[str, Any] = {}
                for k, v in obj.items():
                    if k in ("curves", "curves_a", "curves_b", "image_b64"):
                        continue
                    if k == "comparison_card" and isinstance(v, dict):
                        out[k] = {ck: cv for ck, cv in v.items() if ck not in ("curves_a", "curves_b")}
                    else:
                        out[k] = _strip(v)
                return out
            if isinstance(obj, list):
                return [_strip(x) for x in obj[:24]]
            return obj

        return json.dumps(_strip(result), ensure_ascii=False)

    @staticmethod
    def _format_workspace_context(workspace_context: dict[str, Any] | None) -> str:
        from studio.agent.cli_bridge import format_workspace_context  # noqa: PLC0415

        return format_workspace_context(workspace_context)

    @staticmethod
    def _extract_run_ids_from_text(
        text: str,
        workspace_context: dict[str, Any] | None = None,
    ) -> list[str]:
        """Extract plausible RL run / policy identifiers mentioned in user text."""
        found: list[str] = []
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9-]+)+\b", text):
            low_tok = tok.lower()
            if low_tok in MODEL_BY_ID:
                continue
            if tok not in found:
                found.append(tok)
        if not found and isinstance(workspace_context, dict):
            for k in ("run_id", "selected_run_id", "policy_id", "selected_policy_id", "latest_run_id"):
                val = workspace_context.get(k)
                if isinstance(val, str) and val.strip() and "/" not in val and "\\" not in val and ".." not in val:
                    found.append(val.strip())
                    break
        return found

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 24) -> Iterator[str]:
        if not text:
            return
        for idx in range(0, len(text), chunk_size):
            yield text[idx : idx + chunk_size]

    def _build_copilot_system_prompt(
        self,
        executor: Any,
        module_id: str | None = None,
        experiment_result: dict[str, Any] | None = None,
        tools_count: int | None = None,
        workspace_context: dict[str, Any] | None = None,
    ) -> str:
        from studio.sim.curriculum import MODULE_BY_ID

        tel = executor.get_sim_telemetry()
        studio = executor.studio
        with studio.lock:
            presets = [p["id"] for p in studio.get_presets()]
            motions = [f"{m['motion_id']}({m['name']})" for m in studio.available_motions()[:6]]

        n_tools = int(tools_count) if tools_count is not None else 12
        research_note = (
            "同时支持完整的仿真、训练与部署工具：本地环境检测、GPU 算力探测、RL 训练规划/启动/对比、多视角截图与关节诊断、DR 鲁棒性扫描、MJCF 模型与 Sim2Sim 契约检查、轨迹质量检查、LeRobot v2.1/v3.0 数据集导出、策略压力测试、Sim2Real 部署检查与部署包导出。"
            if n_tools > 12
            else ""
        )
        parts = [
            "你是 MujoLab 内置的「AI 仿真助手」。",
            f"你可以直接调用 {n_tools} 个真实 MuJoCo 仿真与工程工具来读取遥测、调参、切环境、推机器人、扔物理软球、跑 A/B 对照实验、导出数据集或诊断动作物理可行性。{research_note}",
            "原则：",
            "1) 只要用户提到验证、对比、调参、推击、扔球、切环境、诊断、鲁棒性扫描、模型/契约检查、轨迹质量检查、LeRobot 数据集导出、环境/算力检查、RL 规划或 Sim2Real 部署检查，优先直接调用对应工具，用真实测得的数字回答，不编造指标。",
            "2) 回答用简洁专业的中文机器人工程语言，先给核心结论与实测数据，再给 1~2 条可执行的物理洞见或下一步建议。",
            f"当前仿真状态：model_id={tel.get('model_id')}, control_mode={tel.get('control_mode')}, "
            f"base_z={tel.get('base_z')}m, tilt={tel.get('tilt_deg')}°, fell={tel.get('fell')}, "
            f"kp={tel.get('params', {}).get('kp')}, kd={tel.get('params', {}).get('kd')}, "
            f"env={json.dumps(tel.get('environment', {}), ensure_ascii=False)}。",
            f"可用预设动作：{', '.join(presets)}。可用录制动作：{', '.join(motions) or '无'}。",
        ]
        ws_ctx = self._format_workspace_context(workspace_context)
        if ws_ctx:
            parts.append(f"用户当前跨标签页工作区上下文：\n{ws_ctx}")
        if module_id and module_id in MODULE_BY_ID:
            mod = MODULE_BY_ID[module_id]
            exp_ids = [f"{e['id']}({e['title']})" for e in (mod.get("experiments") or [])]
            parts.append(
                f"当前所在互动学习关卡：{mod['index']} {mod['title']} ({module_id})。\n"
                f"核心方程：{mod['equation']}（{mod['equation_note']}）\n"
                f"30秒直觉：{mod.get('concept_30s', '')}\n"
                f"本关内置 A/B 实验：{', '.join(exp_ids)}。"
            )
        if isinstance(experiment_result, dict) and experiment_result:
            compact_exp = self._compact_tool_result_for_llm(experiment_result)
            parts.append(f"用户刚刚完成了一组 A/B 实验，结果如下（请结合这些真实数字分析）：{compact_exp[:2000]}")
        return "\n".join(parts)

    def _stream_llm_round(
        self,
        url: str,
        auth_token: str,
        model: str,
        convo: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Iterator[tuple[str, Any]]:
        """Stream one OpenAI-compatible /chat/completions round outside studio.lock.

        Yields tuples ``("delta", text)`` as tokens arrive, and finally
        ``("round_end", {"content": full_text, "tool_calls": list_of_calls})``.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": convo,
            "tools": tools,
            "tool_choice": "auto",
            "stream": True,
        }
        if "reasoner" not in model.lower():
            payload["temperature"] = 0.3

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {auth_token}",
            },
        )
        content_parts: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}

        try:
            with _safe_urlopen(request, timeout=45) as response:
                ctype = str(response.headers.get("Content-Type") or "").lower()
                if "text/event-stream" not in ctype and "application/json" in ctype:
                    # Non-streaming JSON proxy fallback
                    body = json.loads(response.read().decode("utf-8", "replace"))
                    msg = (body.get("choices") or [{}])[0].get("message") or {}
                    text = str(msg.get("content") or "")
                    if text:
                        content_parts.append(text)
                        for ch in self._chunk_text(text):
                            yield ("delta", ch)
                    raw_tcs = msg.get("tool_calls") or []
                    for idx, tc in enumerate(raw_tcs):
                        fn = tc.get("function") or {}
                        tc_acc[idx] = {
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "type": "function",
                            "function": {
                                "name": str(fn.get("name") or ""),
                                "arguments": str(fn.get("arguments") or "{}"),
                            },
                        }
                else:
                    for raw_line in response:
                        line = raw_line.decode("utf-8", "replace").strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            content_parts.append(piece)
                            yield ("delta", piece)
                        tc_deltas = delta.get("tool_calls") or []
                        for tcd in tc_deltas:
                            if not isinstance(tcd, dict):
                                continue
                            idx = int(tcd.get("index", 0))
                            entry = tc_acc.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tcd.get("id"):
                                entry["id"] = str(tcd["id"])
                            fn = tcd.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += str(fn["arguments"])
        except urllib.error.HTTPError as exc:
            detail = redact_secrets(exc.read().decode("utf-8", "replace")[:300], extra_secrets=(auth_token,))
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

        tool_calls = [tc_acc[i] for i in sorted(tc_acc.keys()) if tc_acc[i]["function"]["name"]]
        for i, tc in enumerate(tool_calls):
            if not tc["id"]:
                tc["id"] = f"call_{int(time.time() * 1000)}_{i}"
        yield ("round_end", {"content": "".join(content_parts), "tool_calls": tool_calls})

    def _stream_offline_copilot(
        self,
        user_text: str,
        executor: Any,
        module_id: str | None = None,
        experiment_result: dict[str, Any] | None = None,
        mode: str = "offline",
        warning: str = "",
        workspace_context: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Smart offline/fallback robotics co-pilot that invokes real simulator & research tools."""
        from studio.sim.curriculum import MODULE_BY_ID

        text = str(user_text or "").strip()
        lower = text.lower()
        executed_calls: list[dict[str, Any]] = []
        comparison_cards: list[dict[str, Any]] = []
        rich_cards: list[dict[str, Any]] = []
        reply_lines: list[str] = []

        def _invoke(tool_name: str, args: dict[str, Any]):
            call_id = f"local_call_{len(executed_calls) + 1}"
            yield {"type": "tool_call", "id": call_id, "name": tool_name, "arguments": args, "round": 1}
            res = executor.execute(tool_name, args)
            executed_calls.append({"id": call_id, "name": tool_name, "arguments": args, "ok": bool(res.get("ok")), "result": res})
            summary_res = {k: v for k, v in res.items() if k not in ("comparison_card", "image_b64")}
            yield {"type": "tool_result", "id": call_id, "name": tool_name, "ok": bool(res.get("ok")), "result": summary_res, "round": 1}
            if isinstance(res.get("comparison_card"), dict):
                comparison_cards.append(res["comparison_card"])
                yield {"type": "comparison_card", "card": res["comparison_card"]}
            card_type = self._rich_card_type_for(tool_name)
            if card_type and bool(res.get("ok")) and isinstance(res, dict):
                rc_payload = {
                    "card_type": card_type,
                    "tool": tool_name,
                    "data": summary_res,
                }
                rich_cards.append(rc_payload)
                yield {"type": "rich_card", **rc_payload}
            return res

        mentioned_runs = self._extract_run_ids_from_text(text, workspace_context)
        ws_model = (
            str(workspace_context.get("model_id") or workspace_context.get("current_model") or "").strip()
            if isinstance(workspace_context, dict)
            else ""
        )

        def _resolve_offline_motion_id(*, allow_first_fallback: bool = True) -> str | None:
            avail: list[dict[str, Any]] = []
            try:
                avail = list(executor.studio.available_motions())
            except Exception:
                avail = []
            for m in avail:
                mid = str(m.get("motion_id") or "").strip()
                mname = str(m.get("name") or "").strip()
                for cand in (mid, mname, mname.replace("演示", ""), mid.split("_")[0] if mid else ""):
                    if cand and len(cand) >= 2 and cand in text:
                        return mid
            if mentioned_runs:
                return mentioned_runs[0]
            if isinstance(workspace_context, dict):
                for k in ("motion_id", "selected_motion_id"):
                    val = str(workspace_context.get(k) or "").strip()
                    if val and "/" not in val and "\\" not in val and ".." not in val:
                        return val
            if allow_first_fallback and avail and avail[0].get("motion_id"):
                return str(avail[0]["motion_id"])
            return None

        # 1. Interpret an already-provided experiment result if user asks to analyze it without asking for a new run
        if isinstance(experiment_result, dict) and experiment_result.get("metrics_a") and experiment_result.get("metrics_b") and not any(
            kw in lower
            for kw in (
                "再跑", "重跑", "对比", "推", "扔", "球", "切换", "诊断", "高亮",
                "本地环境", "gpu", "算力", "sim2real", "部署检查", "模型检查",
                "质量检查", "轨迹质量", "lerobot", "数据集", "门禁", "体检", "规划",
                "rl实验", "rl 实验", "鲁棒性", "扫描", "mjcf", "契约",
            )
        ):
            ma = experiment_result["metrics_a"]
            mb = experiment_result["metrics_b"]
            la = (experiment_result.get("variant_a") or {}).get("label", "方案 A")
            lb = (experiment_result.get("variant_b") or {}).get("label", "方案 B")
            reply_lines.append(
                f"基于刚才实测的 A/B 对照结果（**{la}** vs **{lb}**）：\n"
                f"- {la}：最大倾角 `{ma.get('max_tilt_deg', 0)}°`，峰值力矩 `{ma.get('peak_torque_nm', 0)} N·m`，站稳={ma.get('survived', True)}\n"
                f"- {lb}：最大倾角 `{mb.get('max_tilt_deg', 0)}°`，峰值力矩 `{mb.get('peak_torque_nm', 0)} N·m`，站稳={mb.get('survived', True)}\n"
                f"- **工程结论**：{experiment_result.get('winner_note', '')} {experiment_result.get('engineering_takeaway', '')}"
            )

        # 1b0. Probe specific compute target
        elif ("探测" in lower) and any(kw in lower for kw in ("算力", "colab", "local", "ssh", "节点", "gpu")):
            tid = "colab" if "colab" in lower else ("local" if "local" in lower or "本机" in text else (mentioned_runs[0] if mentioned_runs else "local"))
            res = yield from _invoke("probe_compute_target", {"target_id": tid})
            if res.get("ok"):
                reply_lines.append(
                    f"已完成算力目标 **{tid}** 连通性探测：可达=**{'是' if res.get('reachable') else '否'}**。"
                )
            else:
                reply_lines.append(f"算力目标 {tid} 探测失败：{res.get('error', '未知错误')}。")

        # 1b. Research pipeline: local environment & GPU / compute targets
        elif any(kw in lower for kw in ("检查本地环境", "本地环境", "检查环境", "环境检查", "环境诊断", "gpu", "算力", "计算节点")):
            env_res = yield from _invoke("inspect_local_environment", {})
            comp_res = yield from _invoke("list_compute_targets", {})
            readiness = env_res.get("readiness") or ("ready" if env_res.get("ok") else "unknown")
            comps = env_res.get("components") if isinstance(env_res.get("components"), list) else []
            ready_n = sum(1 for c in comps if isinstance(c, dict) and c.get("status") in ("ok", "ready", "installed"))
            missing = [
                str(c.get("name") or c.get("id"))
                for c in comps
                if isinstance(c, dict) and c.get("status") not in ("ok", "ready", "installed")
            ]
            targets = comp_res.get("targets") if isinstance(comp_res.get("targets"), list) else []
            target_lines = []
            for t in targets[:6]:
                if isinstance(t, dict):
                    st_lbl = "可用" if (t.get("available") or t.get("status") == "ready" or t.get("enabled")) else "未就绪"
                    target_lines.append(
                        f"  - `{t.get('id')}`（{t.get('name') or t.get('kind')}）：**{st_lbl}**"
                    )
            reply_lines.append(
                f"已完成本机环境与算力目标实测检测：\n"
                f"- **本地环境状态**：`{readiness}`（就绪项 `{ready_n}/{len(comps)}`"
                + (f"，待补齐：{', '.join(missing[:5])}" if missing else "，核心依赖均就绪")
                + "）\n"
                f"- **已发现算力目标（{len(targets)} 个）**：\n"
                + ("\n".join(target_lines) if target_lines else "  - 仅检测到本机运行环境")
            )

        # 1c. Research pipeline: MJCF Asset Audit (accepts natural terms + legacy aliases)
        elif ("mjcf" in lower) or any(
            kw in lower for kw in ("模型检查", "结构检查", "模型审计", "资产审计", "xml检查", "模型体检", "xml体检")
        ):
            m_hit = detect_model(text)
            target_model = (m_hit[0] if m_hit else "") or ws_model or str(getattr(executor.studio, "model_id", "") or "robotera_l7")
            res = yield from _invoke("audit_mjcf_asset", {"model_id_or_path": target_model})
            if res.get("ok"):
                score = res.get("score")
                grade = res.get("grade") or res.get("verdict") or res.get("status") or "完成"
                summary = res.get("summary") or ""
                self_contacts = res.get("rest_self_contact_count")
                mjx_warns = res.get("mjx_warnings") if isinstance(res.get("mjx_warnings"), list) else []
                issues = res.get("issues") or res.get("warnings") or []
                detail_bits: list[str] = []
                if self_contacts is not None:
                    detail_bits.append(f"静息自碰撞 `{self_contacts}` 处")
                if mjx_warns:
                    detail_bits.append(f"MJX 告警 `{len(mjx_warns)}` 条")
                if isinstance(issues, list) and issues:
                    detail_bits.append(f"关注项 `{len(issues)}` 条")
                reply_lines.append(
                    f"已完成模型 **{target_model}** 的 MJCF 模型结构检查：\n"
                    f"- **检查评级**：**{grade}**" + (f"（评分 `{score}/100`）" if score is not None else "") + "\n"
                    + (f"- **摘要**：{summary}\n" if summary else "")
                    + (f"- **核心检查**：{'｜'.join(detail_bits)}" if detail_bits else "- **状态**：核心静力学与执行器检查已完成，详见检查卡片。")
                )
            else:
                reply_lines.append(f"MJCF 模型检查未能完成（{target_model}）：{res.get('error', '未知错误')}。")

        # 1d. Research pipeline: Sim2Sim Contract Audit
        elif any(kw in lower for kw in ("契约审计", "契约检查", "sim2sim契约", "sim2sim 契约", "contract")):
            run_id = mentioned_runs[0] if mentioned_runs else "l7_walk_v1"
            res = yield from _invoke("audit_sim2sim_contract", {"run_id": run_id})
            if res.get("ok"):
                passed = res.get("passed") if "passed" in res else res.get("aligned", True)
                score = res.get("score")
                grade = res.get("grade") or res.get("verdict") or ("通过" if passed else "存在差异")
                recs = res.get("recommendations") if isinstance(res.get("recommendations"), list) else []
                reply_lines.append(
                    f"已完成策略 **{run_id}** 的 Sim2Sim 契约一致性检查：\n"
                    f"- **结论**：**{grade}**" + (f"（`{score}/100`）" if score is not None else "") + f"｜一致：**{'是' if passed else '否'}**\n"
                    f"- **摘要**：{res.get('summary') or ('；'.join(str(r) for r in recs[:2]) if recs else '详见结构化检查卡片。')}"
                )
            else:
                reply_lines.append(f"Sim2Sim 契约检查未能完成（{run_id}）：{res.get('error', '未知错误')}。")

        # 1d2. Dataset pipeline: Trajectory Quality Check
        elif any(kw in lower for kw in ("轨迹质量", "质量检查", "轨迹评估", "trajectory_quality", "trajectory quality")):
            target_motion = _resolve_offline_motion_id(allow_first_fallback=True)
            if not target_motion:
                reply_lines.append("当前动作库暂无可检查的轨迹，请先导入视频或指定 `motion_id`。")
            else:
                res = yield from _invoke("check_trajectory_quality", {"motion_id": target_motion})
                if res.get("ok"):
                    score = res.get("score")
                    grade = res.get("grade") or ("通过" if res.get("passed") else "未通过")
                    passed = bool(res.get("passed", False))
                    issues = res.get("issues") if isinstance(res.get("issues"), list) else []
                    issue_txt = "；".join(str(x) for x in issues[:3]) if issues else "未发现明显质量异常。"
                    reply_lines.append(
                        f"已完成动作 **{res.get('motion_id') or target_motion}** 的轨迹质量检查：\n"
                        f"- **质量评分**：**{score}/100**｜等级 **{grade}**｜是否通过：**{'是' if passed else '否'}**\n"
                        f"- **检查说明**：{issue_txt}"
                    )
                else:
                    reply_lines.append(f"轨迹质量检查未能完成（{target_motion}）：{res.get('error', '未知错误')}。")

        # 1d3. Dataset pipeline: LeRobot v2.1 / v3.0 Export
        elif any(kw in lower for kw in ("导出 lerobot", "导出lerobot", "lerobot", "导出数据集", "数据集导出", "导出轨迹数据集")):
            fmt_ver = "v3.0" if any(tok in lower for tok in ("v3.0", "v3", "3.0")) else "v2.1"
            exp_args: dict[str, Any] = {"format_version": fmt_ver}
            explicit_motion = _resolve_offline_motion_id(allow_first_fallback=False)
            if explicit_motion:
                exp_args["motion_id"] = explicit_motion
            else:
                for act_id, phrases in ACTION_PHRASES:
                    if any(p.lower() in lower for p in phrases):
                        exp_args["action_id"] = act_id
                        break
            fps_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hz|fps)", lower)
            if fps_m:
                exp_args["fps"] = float(fps_m.group(1))
            dur_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|秒)", lower)
            if dur_m:
                exp_args["duration_sec"] = float(dur_m.group(1))
            res = yield from _invoke("export_lerobot_dataset", exp_args)
            if res.get("ok"):
                fname = res.get("filename") or res.get("path") or "lerobot_dataset.zip"
                dl_url = res.get("download_url") or ""
                out_ver = res.get("format_version") or fmt_ver
                frames = res.get("num_frames") if res.get("num_frames") is not None else res.get("frames")
                ep_cnt = res.get("num_episodes") if res.get("num_episodes") is not None else res.get("episodes", 1)
                reply_lines.append(
                    f"已导出 LeRobot **{out_ver}** 格式数据集：\n"
                    f"- **导出文件**：`{fname}`" + (f"（下载：`{dl_url}`）" if dl_url else "") + "\n"
                    + (f"- **数据规模**：`{ep_cnt}` 条轨迹，共 `{frames}` 帧。" if frames is not None else "- **状态**：已保存至 `exports/` 目录。")
                )
            else:
                reply_lines.append(f"LeRobot 数据集导出未能完成：{res.get('error', '未知错误')}。")

        # 1e0. Policy Stress Suite (must precede generic sim2real keyword so Quick-Fix CTAs work!)
        elif any(kw in lower for kw in ("压力测试", "鲁棒性测试", "stress_test", "stress_suite", "5项压测", "五项压测")):
            run_id = mentioned_runs[0] if mentioned_runs else "l7_walk_v1"
            res = yield from _invoke("run_policy_stress_suite", {"policy_id": run_id})
            if res.get("ok"):
                reply_lines.append(
                    f"已完成策略 **{run_id}** 的 5 项物理压力测试："
                    f"通过 `{res.get('passed_count', 0)}/{res.get('total_count', 5)}` 项，"
                    f"压测评分 `{res.get('readiness_score', '-')}/100`（{res.get('verdict', '')}）。"
                )
                if any(kw in lower for kw in ("sim2real", "部署检查", "重新执行", "重新检查")):
                    chk = yield from _invoke("check_sim2real_readiness", {"run_id": run_id})
                    if chk.get("ok"):
                        reply_lines.append(
                            f"已同步更新 **{run_id}** 的 Sim2Real 部署检查：得分 **{chk.get('score')}/100**｜等级 **{chk.get('grade')}**｜可部署：**{'是' if chk.get('ready') else '否'}**。"
                        )
            else:
                reply_lines.append(f"策略压力测试未能完成（{run_id}）：{res.get('error', '未知错误')}。")

        # 1e1. Sim2Real Bundle Export (must precede generic sim2real readiness check)
        elif ("导出" in lower or "export" in lower) and any(kw in lower for kw in ("sim2real", "部署包", "真机部署")):
            run_id = mentioned_runs[0] if mentioned_runs else "l7_walk_v1"
            sdk = (
                "robotera_sdk"
                if "robotera" in lower
                else ("unitree_sdk2" if "unitree" in lower else ("ros2_control" if "ros2" in lower else "generic_onnx"))
            )
            res = yield from _invoke("export_sim2real_bundle", {"run_id": run_id, "target_sdk": sdk})
            if res.get("ok"):
                reply_lines.append(
                    f"已为 **{run_id}** 导出 Sim2Real 真机部署包（目标 SDK：`{sdk}`）：\n"
                    f"- 文件：`{res.get('filename') or res.get('path')}`（下载：`{res.get('download_url') or ''}`）"
                )
            else:
                reply_lines.append(f"Sim2Real 部署包导出失败（{run_id}）：{res.get('error', '未知错误')}。")

        # 1e2. Sim2Sim Policy Evaluation
        elif ("sim2sim" in lower and any(kw in lower for kw in ("评测", "评估", "运行", "eval"))) or "闭环评测" in lower:
            run_id = mentioned_runs[0] if mentioned_runs else "l7_walk_v1"
            res = yield from _invoke("run_sim2sim_evaluation", {"run_id": run_id})
            if res.get("ok"):
                reply_lines.append(
                    f"已完成 **{run_id}** 的本地 CPU 真物理 Sim2Sim 评测："
                    f"存活 `{res.get('survived_sec', '-')}s`，最大倾角 `{res.get('max_tilt_deg', '-')}°`。"
                )
                if any(kw in lower for kw in ("sim2real", "部署检查", "重新执行")):
                    chk = yield from _invoke("check_sim2real_readiness", {"run_id": run_id})
                    if chk.get("ok"):
                        reply_lines.append(
                            f"已同步刷新 Sim2Real 检查：**{chk.get('score')}/100**（等级 **{chk.get('grade')}**）。"
                        )
            else:
                reply_lines.append(f"Sim2Sim 评测未能完成（{run_id}）：{res.get('error', '未知错误')}。")

        # 1e3. Install RL Policy / Training Status / Start Training
        elif any(kw in lower for kw in ("安装策略", "install_rl_policy")):
            run_id = mentioned_runs[0] if mentioned_runs else "l7_walk_v1"
            res = yield from _invoke("install_rl_policy", {"run_id": run_id})
            if res.get("ok"):
                reply_lines.append(f"已将训练产物 **{run_id}** 安装至策略库 `{res.get('policy_id') or run_id}`。")
            else:
                reply_lines.append(f"安装策略失败（{run_id}）：{res.get('error', '未知错误')}。")

        elif any(kw in lower for kw in ("训练状态", "训练进度", "训练列表", "get_rl_training_status")):
            st_args = {"run_id": mentioned_runs[0]} if mentioned_runs else {}
            res = yield from _invoke("get_rl_training_status", st_args)
            if res.get("ok"):
                aj = res.get("active_job") or {}
                reply_lines.append(
                    f"当前 RL 训练状态：`{aj.get('status', 'idle')}`，已有历史运行 `{res.get('runs_count', 0)}` 个。"
                )
            else:
                reply_lines.append(f"查询 RL 训练状态失败：{res.get('error', '未知错误')}。")

        elif any(kw in lower for kw in ("启动训练", "开始训练", "start_rl_training")):
            task_id = "shanshenbu" if "闪身步" in text or "shanshenbu" in lower else ("stand" if "站立" in text or "stand" in lower else "walk")
            dry = any(kw in lower for kw in ("预检", "dry_run", "dry run", "校验"))
            start_args: dict[str, Any] = {"task": task_id, "dry_run": dry}
            if "local" in lower or "本机" in text:
                start_args["compute_target"] = "local"
            res = yield from _invoke("start_rl_training", start_args)
            if res.get("ok"):
                reply_lines.append(res.get("message") or f"已启动 `{task_id}` RL 训练任务。")
            else:
                reply_lines.append(f"启动 RL 训练失败：{res.get('error', '未知错误')}。")

        # 1e. Research pipeline: Sim2Real 7-Check Deployment Readiness (accepts natural terms + legacy aliases)
        elif any(
            kw in lower
            for kw in ("sim2real", "部署检查", "真机部署检查", "就绪检查", "部署评估", "门禁", "就绪体检", "真机体检", "体检")
        ):
            run_id = mentioned_runs[0] if mentioned_runs else "l7_walk_v1"
            res = yield from _invoke("check_sim2real_readiness", {"run_id": run_id})
            if res.get("ok"):
                gates = res.get("gates") if isinstance(res.get("gates"), list) else []
                passed = sum(1 for g in gates if isinstance(g, dict) and g.get("status") == "pass")
                warned = sum(1 for g in gates if isinstance(g, dict) and g.get("status") == "warn")
                failed = sum(1 for g in gates if isinstance(g, dict) and g.get("status") == "fail")
                recs = res.get("recommendations") if isinstance(res.get("recommendations"), list) else []
                reply_lines.append(
                    f"已完成 **{res.get('run_id') or run_id}** 的 7 项 Sim2Real 部署检查：\n"
                    f"- **综合得分**：**{res.get('score')}/100**｜等级 **{res.get('grade')}**｜可部署：**{'是' if res.get('ready') else '否'}**\n"
                    f"- **检查项统计**：通过 `{passed}` / 警告 `{warned}` / 未通过 `{failed}`（共 `{len(gates)}` 项）\n"
                    + (f"- **建议**：{'；'.join(str(r) for r in recs[:2])}" if recs else "- **状态**：全部关键检查项均已通过，可导出 Sim2Real 真机部署包。")
                )
            else:
                reply_lines.append(f"Sim2Real 部署检查未能完成（{run_id}）：{res.get('error', '未知错误')}。")

        # 1f. Research pipeline: Eureka RL Experiment Planning
        elif any(kw in lower for kw in ("规划", "rl实验", "rl 实验", "eureka", "训练方案", "奖励设计")):
            plan_args: dict[str, Any] = {"instruction": text}
            if mentioned_runs:
                plan_args["run_id"] = mentioned_runs[0]
            res = yield from _invoke("propose_rl_experiment", plan_args)
            if res.get("ok"):
                cfg = res.get("train_config") if isinstance(res.get("train_config"), dict) else {}
                overrides = cfg.get("reward_overrides") or res.get("reward_overrides") or {}
                reply_lines.append(
                    f"已调用 Eureka 规划器生成 RL 实验方案：\n"
                    f"- **任务与预算**：`task={cfg.get('task', res.get('task', 'walk'))}`｜GPU `{cfg.get('gpu', 'L4')}`｜"
                    f"`iterations={cfg.get('iterations', '-')}`｜`num_envs={cfg.get('num_envs', '-')}`｜输出 ID `{cfg.get('policy_id', '-')}`\n"
                    f"- **奖励权重覆盖**：`{json.dumps(overrides, ensure_ascii=False) if overrides else '沿用默认基准权重'}`\n"
                    f"- **设计说明**：{res.get('explanation_zh') or res.get('summary') or '已根据目标与历史指标完成规划。'}"
                )
            else:
                reply_lines.append(f"RL 实验规划未能完成：{res.get('error', '未知错误')}。")

        # 1g. Research pipeline: Domain Randomization Robustness Sweep
        elif any(kw in lower for kw in ("鲁棒性", "参数扫描", "域随机化", "dr扫描", "dr 扫描", "polar_push", "全向抗推", "扫描")):
            sweep_mode = "polar_push" if any(kw in lower for kw in ("极坐标", "全向", "polar")) else "grid"
            m_hit = detect_model(text)
            target_model = (m_hit[0] if m_hit else "") or ws_model or str(getattr(executor.studio, "model_id", "") or "robotera_l7")
            res = yield from _invoke("run_dr_robustness_sweep", {"model_id": target_model, "mode": sweep_mode})
            if res.get("ok"):
                pass_rate = res.get("pass_rate")
                surv_pct = (
                    f"{round(float(pass_rate) * 100.0, 1)}%"
                    if isinstance(pass_rate, (int, float))
                    else (
                        f"{res.get('survival_rate_pct')}%"
                        if res.get("survival_rate_pct") is not None
                        else res.get("survival_rate")
                    )
                )
                summary = res.get("failure_boundary_summary") or res.get("summary") or ""
                cells_txt = (
                    f"（通过 `{res.get('survived_count')}/{res.get('total_cells')}` 单元）"
                    if res.get("total_cells") is not None and res.get("survived_count") is not None
                    else ""
                )
                reply_lines.append(
                    f"已完成 **{target_model}** 的域随机化鲁棒性扫描（模式：`{sweep_mode}`）：\n"
                    + (f"- **整体通过率**：`{surv_pct}`{cells_txt}\n" if surv_pct is not None else "")
                    + (f"- **边界结论**：{summary}" if summary else "- **结果**：已生成结构化鲁棒性扫描卡片。")
                )
            else:
                reply_lines.append(f"域随机化鲁棒性扫描未能完成：{res.get('error', '未知错误')}。")

        # 1h. Research pipeline: Multi-run RL Comparison
        elif any(kw in lower for kw in ("对比", "比较", "消融", "ablation")) and len(mentioned_runs) >= 2:
            res = yield from _invoke("compare_rl_runs", {"run_ids": mentioned_runs[:4]})
            if res.get("ok"):
                best_id = res.get("best_run_id") or res.get("recommended_run_id") or mentioned_runs[0]
                diff_cnt = len(res.get("changed_weights") or res.get("reward_config_diff") or [])
                reply_lines.append(
                    f"已完成 RL 运行横向对比（`{' vs '.join(mentioned_runs[:4])}`）：\n"
                    f"- **综合推荐**：`{best_id}`｜奖励配置差异项：`{diff_cnt}` 项\n"
                    f"- **摘要**：{res.get('summary') or '详见对比矩阵卡片。'}"
                )
            else:
                reply_lines.append(f"RL 运行对比未能完成：{res.get('error', '未知错误')}。")

        # 1i. Research pipeline: Multi-view filmstrip capture
        elif any(kw in lower for kw in ("多视角", "胶片", "filmstrip")):
            res = yield from _invoke("capture_sim_filmstrip", {"include_base64": False})
            if res.get("ok"):
                reply_lines.append(
                    f"已拍摄当前仿真多视角胶片：\n"
                    f"- **视图**：`{res.get('views')}`｜帧数 `{res.get('num_frames')}`｜路径 `{res.get('url') or res.get('path')}`"
                )
            else:
                reply_lines.append(f"多视角胶片拍摄未能完成：{res.get('error', '未知错误')}。")

        # 1j. Research pipeline: Joint diagnostics
        elif any(kw in lower for kw in ("关节诊断", "力矩诊断", "关节限位")):
            res = yield from _invoke("get_joint_diagnostics", {"top_k": 10})
            if res.get("ok"):
                joints = res.get("joints") or res.get("top_joints") or []
                peak_j = res.get("peak_torque_joint")
                peak_nm = res.get("peak_torque_nm")
                if isinstance(peak_j, dict):
                    peak_name = str(peak_j.get("name") or peak_j.get("joint") or "")
                    if peak_nm is None:
                        peak_nm = peak_j.get("torque_nm")
                else:
                    peak_name = str(peak_j or "")
                extra = f"，峰值力矩关节 `{peak_name}` (`{peak_nm} N·m`)" if peak_name else ""
                reply_lines.append(
                    f"已完成当前机器人逐关节诊断（返回 Top `{len(joints) if isinstance(joints, list) else 0}` 关节{extra}，"
                    f"触限 `{res.get('at_limit_count', 0)}` 个，饱和 `{res.get('saturated_count', 0)}` 个）。"
                )
            else:
                reply_lines.append(f"关节诊断未能完成：{res.get('error', '未知错误')}。")

        # 2. Motion feasibility diagnosis / showdown
        elif any(kw in lower for kw in ("可行性", "诊断", "showdown", "为什么动作", "闪身步能站稳")):
            motion_id = "闪身步" if "闪身步" in text else None
            ctrl = "pd_only" if ("pd only" in lower or "无平衡" in text or "裸pd" in lower) else "pd_wbc"
            res = yield from _invoke("diagnose_motion_feasibility", {"motion_id": motion_id, "controller": ctrl})
            if res.get("ok"):
                m = res.get("metrics") or {}
                reply_lines.append(
                    f"已完成动作 **{res.get('motion_name') or res.get('motion_id')}** 的真物理可行性诊断（控制器：`{ctrl}`）：\n"
                    f"- **可行性评分**：**{res.get('feasibility_score')}/100**（{res.get('verdict')}）\n"
                    f"- **关键实测**：最大躯干倾角 `{m.get('max_tilt_deg')}°`｜关节追踪 RMSE `{m.get('joint_rmse_deg')}°`｜质心漂移 `{m.get('com_drift_cm')} cm`｜力矩饱和 `{m.get('torque_saturation_pct')}%`\n"
                    f"- **根因分析**：{' '.join(res.get('root_causes') or [])}\n"
                    f"- **修复建议**：{' '.join(res.get('recommended_fixes') or [])}"
                )
            else:
                reply_lines.append(f"动作物理可行性诊断未能完成：{res.get('error', '未知错误')}。")

        # 3. A/B Comparison intents (PD/Squat, Gravity Earth/Moon, Friction Ice/Asphalt, IK, Push, Retarget)
        elif any(kw in lower for kw in ("对比", "对照", "a/b", "ab实验", "为什么会倒", "欠阻尼", "临界阻尼", "过伸", "奇异")):
            if any(kw in text for kw in ("冰面", "柏油", "摩擦", "打滑")):
                res = yield from _invoke("run_ab_comparison", {"module_id": "lab_dexterous_hand", "experiment_id": "friction_asphalt_vs_ice"})
                if res.get("ok"):
                    ma, mb = res["metrics_a"], res["metrics_b"]
                    reply_lines.append(
                        f"已运行真实 MuJoCo **柏油高摩擦 (μ=0.9) vs 冰面低摩擦 (μ=0.05)** 侧推对照实验：\n"
                        f"- 柏油地面：足底水平滑移 `{ma.get('slip_disp_m')} m`，最大倾角 `{ma.get('max_tilt_deg')}°`，站稳={ma.get('survived')}\n"
                        f"- 冰面地面：足底水平滑移 `{mb.get('slip_disp_m')} m`，最大倾角 `{mb.get('max_tilt_deg')}°`，站稳={mb.get('survived')}\n"
                        f"- **物理机理**：库仑摩擦锥要求 `‖f_tangent‖ ≤ μ·f_normal`。{res.get('engineering_takeaway')}"
                    )
            elif any(kw in text for kw in ("地球", "月球", "火星", "木星", "重力")):
                if "火星" in text or "木星" in text:
                    planet = "jupiter" if "木星" in text else "mars"
                    p_label = "木星重力 (-24.79 m/s²)" if planet == "jupiter" else "火星重力 (-3.72 m/s²)"
                    res = yield from _invoke("run_ab_comparison", {
                        "module_id": "lab_physics_mjcf",
                        "label_a": "地球重力 (-9.81 m/s²)",
                        "config_a": {"control_mode": "free_physics", "gravity_preset": "earth"},
                        "label_b": p_label,
                        "config_b": {"control_mode": "free_physics", "gravity_preset": planet},
                    })
                else:
                    res = yield from _invoke("run_ab_comparison", {"module_id": "lab_physics_mjcf", "experiment_id": "gravity_earth_vs_moon"})
                if res.get("ok"):
                    ma, mb = res["metrics_a"], res["metrics_b"]
                    reply_lines.append(
                        f"已运行真实 MuJoCo **{res.get('title')}** 自由物理对照实验：\n"
                        f"- 方案 A：重心下坠 `{ma.get('base_z_drop_m')} m`，最大倾角 `{ma.get('max_tilt_deg')}°`，峰值地面反力 `{ma.get('peak_grf_n')} N`\n"
                        f"- 方案 B：重心下坠 `{mb.get('base_z_drop_m')} m`，最大倾角 `{mb.get('max_tilt_deg')}°`，峰值地面反力 `{mb.get('peak_grf_n')} N`\n"
                        f"- **工程洞见**：{res.get('engineering_takeaway')}"
                    )
            elif any(kw in lower for kw in ("ik", "逆解", "过伸", "奇异", "触达")):
                res = yield from _invoke("run_ab_comparison", {"module_id": "lab_wholebody_ik", "experiment_id": "ik_reach_vs_singular"})
                if res.get("ok"):
                    ma, mb = res["metrics_a"], res["metrics_b"]
                    reply_lines.append(
                        f"已运行 **Mink QP-IK 稳态触达 (0.08m) vs 过伸奇异边缘 (0.32m)** 对照实验：\n"
                        f"- 稳态触达：末端 IK 误差 `{ma.get('final_ik_error_cm')} cm`，质心偏移 `{ma.get('com_shift_cm')} cm`，触顶关节 `{ma.get('joint_limit_hits')}` 个\n"
                        f"- 奇异边缘：末端 IK 误差 `{mb.get('final_ik_error_cm')} cm`，质心偏移 `{mb.get('com_shift_cm')} cm`，触顶关节 `{mb.get('joint_limit_hits')}` 个\n"
                        f"- **工程洞见**：{res.get('engineering_takeaway')}"
                    )
            elif any(kw in lower for kw in ("wbc", "重定向", "pd only", "动作追踪")):
                res = yield from _invoke("run_ab_comparison", {"module_id": "lab_video_retarget", "experiment_id": "retarget_pd_only_vs_wbc"})
                if res.get("ok"):
                    ma, mb = res["metrics_a"], res["metrics_b"]
                    reply_lines.append(
                        f"已运行 **PD Only 无平衡 vs PD+WBC 真物理追踪** 对照实验：\n"
                        f"- PD Only：可行性评分 `{ma.get('feasibility_score')}/100`，最大倾角 `{ma.get('max_tilt_deg')}°`，站稳={ma.get('survived')}\n"
                        f"- PD+WBC：可行性评分 `{mb.get('feasibility_score')}/100`，最大倾角 `{mb.get('max_tilt_deg')}°`，站稳={mb.get('survived')}\n"
                        f"- **工程洞见**：{res.get('engineering_takeaway')}"
                    )
            elif any(kw in text for kw in ("强推", "重推", "轻推", "130", "45n", "抗推", "冲击")):
                res = yield from _invoke("run_ab_comparison", {"module_id": "lab_rl_sim2sim", "experiment_id": "push_gentle_vs_heavy"})
                if res.get("ok"):
                    ma, mb = res["metrics_a"], res["metrics_b"]
                    reply_lines.append(
                        f"已运行 **温和推力 (45N) vs 强冲击扰动 (130N)** 抗扰极限对照实验：\n"
                        f"- 45N 温和推力：最大倾角 `{ma.get('max_tilt_deg')}°`，峰值 GRF `{ma.get('peak_grf_n')} N`，恢复耗时 `{ma.get('recovery_time_s')} s`，站稳={ma.get('survived')}\n"
                        f"- 130N 强冲击：最大倾角 `{mb.get('max_tilt_deg')}°`，峰值 GRF `{mb.get('peak_grf_n')} N`，恢复耗时 `{mb.get('recovery_time_s')} s`，站稳={mb.get('survived')}\n"
                        f"- **工程洞见**：{res.get('engineering_takeaway')}"
                    )
            else:
                # Default PD / Squat / Kp Kd stability comparison
                exp_id = "pd_low_kp_sag_vs_nominal" if any(w in text for w in ("下垂", "太软", "低刚度")) else "pd_underdamped_vs_critical"
                yield from _invoke("set_overlays", {"com": True, "contact_forces": True})
                res = yield from _invoke("run_ab_comparison", {"module_id": "lab_pd_control", "experiment_id": exp_id})
                if res.get("ok"):
                    ma, mb = res["metrics_a"], res["metrics_b"]
                    reply_lines.append(
                        f"已在隔离物理实例运行 **{res.get('title')}** 并为你打开质心与接触力叠加层：\n"
                        f"- 方案 A：最大倾角 `{ma.get('max_tilt_deg')}°`，震荡标准差 `{ma.get('oscillation_std_deg')}°`，峰值力矩 `{ma.get('peak_torque_nm')} N·m`，站稳={ma.get('survived')}\n"
                        f"- 方案 B：最大倾角 `{mb.get('max_tilt_deg')}°`，震荡标准差 `{mb.get('oscillation_std_deg')}°`，峰值力矩 `{mb.get('peak_torque_nm')} N·m`，站稳={mb.get('survived')}\n"
                        f"- **调参结论**：{res.get('winner_note')} {res.get('engineering_takeaway')}"
                    )

        # 4. Throw physics ball
        elif any(kw in text for kw in ("扔个球", "扔球", "丢球", "砸它", "软球", "发射球", "发射软球")):
            m_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg|公斤|千克)", lower)
            v_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:m/s|米每秒|mps)", lower)
            mass_kg = float(m_match.group(1)) if m_match else 3.5
            speed_mps = float(v_match.group(1)) if v_match else 6.5
            res = yield from _invoke("throw_physics_ball", {"mass_kg": mass_kg, "speed_mps": speed_mps, "azimuth_deg": 45.0, "elevation_deg": 10.0})
            if res.get("ok"):
                tel = res.get("telemetry") or {}
                reply_lines.append(
                    f"已向机器人发射 **{mass_kg:g} kg / {speed_mps:g} m/s** 物理软球（等效撞击力约 `{res.get('equivalent_force_n', '实球碰撞')} N`）：\n"
                    f"- 撞击后最大躯干倾角 `{res.get('peak_tilt_deg', tel.get('tilt_deg'))}°`，当前质心高度 `{tel.get('base_z')} m`，"
                    f"左/右足 GRF `{tel.get('left_grf_n')} N / {tel.get('right_grf_n')} N`，"
                    f"结果：**{'成功抗住未摔倒' if not tel.get('fell') else '超出平衡边界已倾倒'}**。"
                )

        # 5. Apply push perturbation
        elif any(kw in text for kw in ("推一把", "推它", "推一下", "推机器人", "抗推", "施加推力", "侧推", "轻推", "重推")):
            f_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:n|牛)", lower)
            force_n = float(f_match.group(1)) if f_match else (110.0 if "重推" in text else 45.0 if "轻推" in text else 70.0)
            direction = 180.0 if "后" in text else (0.0 if "前" in text else (270.0 if "右" in text else 90.0))
            yield from _invoke("set_overlays", {"com": True, "contact_forces": True})
            res = yield from _invoke("apply_push_perturbation", {"force_n": force_n, "direction_deg": direction, "duration_s": 0.14})
            if res.get("ok"):
                tel = res.get("telemetry") or {}
                reply_lines.append(
                    f"已切入真物理闭环并施加 **{force_n:g} N** 外力推击（方向 `{direction:g}°`，持续 `0.14 s`）：\n"
                    f"- 峰值躯干倾角 `{res.get('peak_tilt_deg')}°`，最低质心高度 `{res.get('min_base_z')} m`，峰值力矩 `{tel.get('peak_torque_nm')} N·m`\n"
                    f"- 当前状态：**{'稳住回正中' if not tel.get('fell') else '已倾倒，建议适当提高 Kp/Kd 或减小推力'}**。"
                )

        # 6. Highlight / focus joint or overlays
        elif any(kw in text for kw in ("高亮", "聚焦", "特写", "质心", "接触力", "碰撞体", "关节轴", "侧视图", "俯视图", "正视图", "叠加层")):
            ov_args: dict[str, bool] = {}
            if "接触力" in text:
                ov_args["contact_forces"] = True
                ov_args["contact_points"] = True
            if "质心" in text or "com" in lower:
                ov_args["com"] = True
            if "碰撞体" in text or "碰撞" in text:
                ov_args["collision_hulls"] = True
            if "关节轴" in text or "坐标轴" in text:
                ov_args["joint_axes"] = True
            if ov_args:
                yield from _invoke("set_overlays", ov_args)

            cam_args: dict[str, Any] = {}
            if "俯视" in text:
                cam_args["preset"] = "top"
            elif "侧视" in text:
                cam_args["preset"] = "side"
            elif "正视" in text or "正面" in text:
                cam_args["preset"] = "front"
            elif "重置视角" in text:
                cam_args["preset"] = "reset"
            for zh_part in ("左膝", "右膝", "膝盖", "左手腕", "右手腕", "手腕", "左肘", "右肘", "左踝", "右踝", "脚底", "脚踝", "躯干", "骨盆", "头"):
                if zh_part in text:
                    cam_args["body_name"] = zh_part
                    break
            if cam_args:
                yield from _invoke("focus_camera_on_joint", cam_args)
            tel = yield from _invoke("get_sim_telemetry", {})
            reply_lines.append(
                f"已为你调整 3D 视口可视化与聚焦。\n"
                f"- 当前实时遥测：质心 `CoM={tel.get('com_xyz')}`，左/右足接触力 `{tel.get('left_grf_n')} N / {tel.get('right_grf_n')} N`，"
                f"接触点数 `{tel.get('contacts_count')}`，倾角 `{tel.get('tilt_deg')}°`。"
            )

        # 7. Physics environment change (ice / wet_tile / rubber / asphalt / jupiter / slope / wind)
        elif any(kw in text for kw in ("冰面", "柏油", "湿瓷砖", "橡胶地", "木星", "斜坡", "坡度", "侧风", "刮风")):
            env_args: dict[str, Any] = {}
            if "冰面" in text:
                env_args["surface_preset"] = "ice"
            elif "湿瓷砖" in text or "湿滑" in text:
                env_args["surface_preset"] = "wet_tile"
            elif "橡胶" in text:
                env_args["surface_preset"] = "rubber"
            elif "柏油" in text:
                env_args["surface_preset"] = "asphalt"
            if "木星" in text:
                env_args["gravity_preset"] = "jupiter"
            elif "月球" in text:
                env_args["gravity_preset"] = "moon"
            elif "火星" in text:
                env_args["gravity_preset"] = "mars"
            elif "地球" in text:
                env_args["gravity_preset"] = "earth"
            s_match = re.search(r"(?:斜坡|坡度)\s*(-?\d+(?:\.\d+)?)", text)
            if s_match:
                env_args["slope_deg"] = float(s_match.group(1))
            w_match = re.search(r"(?:风|侧风)\s*(-?\d+(?:\.\d+)?)", text)
            if w_match:
                env_args["wind_n"] = float(w_match.group(1))
            res = yield from _invoke("set_physics_environment", env_args)
            if res.get("ok"):
                env = res.get("environment") or {}
                reply_lines.append(
                    f"已更新物理环境：重力 `{env.get('gravity_preset')} ({env.get('gravity_z')} m/s²)`，"
                    f"地面材质 `{env.get('surface_preset')} (μ={env.get('friction_mu')})`，"
                    f"坡度 `{env.get('slope_deg')}°`，侧风 `{env.get('wind_n')} N`。"
                )

        # 8. Telemetry / status inquiry
        elif any(kw in lower for kw in ("遥测", "当前状态", "受力", "力矩多大", "摔倒了吗", "站稳了吗", "平衡吗", "telemetry")):
            tel = yield from _invoke("get_sim_telemetry", {})
            reply_lines.append(
                f"当前 **{tel.get('model_id')}**（`{tel.get('control_mode')}`）实时物理遥测：\n"
                f"- 姿态稳定：`base_z={tel.get('base_z')} m`，躯干倾角 `{tel.get('tilt_deg')}°`，状态 `{'已摔倒' if tel.get('fell') else '正常直立'}`\n"
                f"- 接触受力：总接触点 `{tel.get('contacts_count')}`（自碰撞 `{tel.get('self_collision_count')}`），左/右足 GRF `{tel.get('left_grf_n')} N / {tel.get('right_grf_n')} N`\n"
                f"- 执行器与参数：峰值力矩 `{tel.get('peak_torque_nm')} N·m`，`Kp={tel.get('params', {}).get('kp')}`，`Kd={tel.get('params', {}).get('kd')}`。"
            )

        # 9. Try existing Track 1 Chinese command parser, or module concept tutoring
        else:
            local_res = self._local_command(text)
            if local_res.understood:
                tel = yield from _invoke("get_sim_telemetry", {})
                reply_lines.append(
                    f"{local_res.reply}\n"
                    f"当前实时状态：`model={tel.get('model_id')}`，`mode={tel.get('control_mode')}`，"
                    f"`base_z={tel.get('base_z')} m`，倾角 `{tel.get('tilt_deg')}°`。"
                )
            elif module_id and module_id in MODULE_BY_ID:
                mod = MODULE_BY_ID[module_id]
                tel = yield from _invoke("get_sim_telemetry", {})
                concepts = "；".join(mod.get("key_concepts") or [])
                reply_lines.append(
                    f"【{mod['index']} · {mod['title']}】\n"
                    f"{mod.get('concept_30s') or mod['summary']}\n"
                    f"- **控制/物理核心公式**：`{mod['equation']}`（{mod['equation_note']}）\n"
                    f"- **关键要点**：{concepts}\n"
                    f"- 你可以直接让我执行：**跑本关 A/B 对照实验**、**推机器人 60N 测试**、或**打开质心与接触力叠加层**。"
                )
            else:
                tel = yield from _invoke("get_sim_telemetry", {})
                reply_lines.append(
                    f"我是离线模式下的 AI 仿真助手（当前 `{tel.get('model_id')}` · `{tel.get('control_mode')}`）。\n"
                    "你可以直接让我执行 MuJoCo 仿真与工程分析工具：\n"
                    "- **工程检查与数据集**：「检查本地环境与 GPU 算力」「对 l7_walk_v1 做 Sim2Real 部署检查」「规划 L7 抗推走步 RL 实验」「对 L7 做 DR 鲁棒性扫描」「MJCF 模型检查」「检查闪身步轨迹质量」「导出 LeRobot v2.1 数据集」\n"
                    "- **对照实验**：「调 Kp Kd 对比」「地球和月球重力对比」「冰面和柏油地摩擦对比」\n"
                    "- **物理扰动**：「推一把测试稳不稳」「扔个球砸它」\n"
                    "- **动作诊断与控制**：「诊断闪身步物理可行性」「切到宇树 G1 并做深蹲」「打开质心和接触力」"
                )

        if warning:
            reply_lines.insert(0, f"（已自动切换至离线仿真助手模式：{warning}）")

        studio = executor.studio
        yield {
            "type": "state_sync",
            "state": studio.state(light=True),
            "telemetry": executor.get_sim_telemetry(),
        }

        full_reply = "\n".join(reply_lines).strip()
        for piece in self._chunk_text(full_reply, chunk_size=28):
            yield {"type": "delta", "content": piece}

        yield {
            "type": "done",
            "mode": mode,
            "reply": full_reply,
            "tool_calls": executed_calls,
            "comparison_cards": comparison_cards,
            "rich_cards": rich_cards,
        }

    def stream_chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        state: Any = None,
        module_id: str | None = None,
        use_llm: bool = True,
        max_rounds: int = 10,
        experiment_result: dict[str, Any] | None = None,
        workspace_context: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream a multi-turn tool-calling co-pilot session (SSE event dicts).

        All LLM network I/O executes strictly OUTSIDE ``studio.lock``; individual
        simulator tool executions acquire ``studio.lock`` briefly inside
        :class:`studio.nl.tools.SimToolExecutor`.
        """
        from studio.nl.tools import SimToolExecutor, get_all_agent_tools

        executor = SimToolExecutor(state if state is not None else self.studio)
        all_tools = get_all_agent_tools()
        norm_msgs: list[dict[str, Any]] = []
        for m in messages or []:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant", "system") and m.get("content") is not None:
                norm_msgs.append({"role": str(m["role"]), "content": str(m["content"])})
        last_user = next((m["content"] for m in reversed(norm_msgs) if m["role"] == "user"), "")

        cfg = self.load_config()
        provider = str(cfg.get("provider") or "deepseek")
        base_url = str(cfg.get("base_url") or "").rstrip("/")
        model = str(cfg.get("model") or "")
        api_key = str(cfg.get("api_key") or "")
        is_local = (provider in LOCAL_NO_KEY_PROVIDERS) or _is_local_loopback_url(base_url)
        llm_ready = bool(use_llm) and bool(cfg.get("use_llm", True)) and bool(base_url) and (bool(api_key) or is_local)

        if not llm_ready:
            yield {
                "type": "meta",
                "mode": "offline",
                "provider": provider,
                "model": model,
                "module_id": module_id,
                "tools_count": len(all_tools),
            }
            yield from self._stream_offline_copilot(
                last_user,
                executor,
                module_id=module_id,
                experiment_result=experiment_result,
                mode="offline",
                workspace_context=workspace_context,
            )
            return

        auth_token = api_key if api_key else LOCAL_GATEWAY_SENTINEL
        try:
            base_url = validate_llm_base_url(base_url, check_dns=not is_local)
        except ValueError as exc:
            safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", extra_secrets=(api_key,))
            yield {
                "type": "meta",
                "mode": "llm_fallback",
                "provider": provider,
                "model": model,
                "module_id": module_id,
                "tools_count": len(all_tools),
            }
            yield from self._stream_offline_copilot(
                last_user,
                executor,
                module_id=module_id,
                experiment_result=experiment_result,
                mode="llm_fallback",
                warning=safe_err,
                workspace_context=workspace_context,
            )
            return
        url = base_url + "/chat/completions"
        system_prompt = self._build_copilot_system_prompt(
            executor,
            module_id=module_id,
            experiment_result=experiment_result,
            tools_count=len(all_tools),
            workspace_context=workspace_context,
        )
        convo: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}, *norm_msgs]

        yield {
            "type": "meta",
            "mode": "llm",
            "provider": provider,
            "model": model,
            "module_id": module_id,
            "tools_count": len(all_tools),
        }

        executed_calls: list[dict[str, Any]] = []
        comparison_cards: list[dict[str, Any]] = []
        rich_cards: list[dict[str, Any]] = []
        reply_chunks: list[str] = []
        safe_max_rounds = max(1, min(int(max_rounds), 16))

        for round_idx in range(1, safe_max_rounds + 1):
            round_content = ""
            round_tcs: list[dict[str, Any]] = []
            try:
                for kind, payload in self._stream_llm_round(url, auth_token, model, convo, all_tools):
                    if kind == "delta":
                        reply_chunks.append(payload)
                        yield {"type": "delta", "content": payload}
                    elif kind == "round_end":
                        round_content = str(payload.get("content") or "")
                        round_tcs = list(payload.get("tool_calls") or [])
            except Exception as exc:
                safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", extra_secrets=(api_key,))
                LOG.warning("流式工具调用失败（round %d），降级到本地离线助手：%s", round_idx, safe_err)
                if round_idx == 1 and not reply_chunks and not executed_calls:
                    yield from self._stream_offline_copilot(
                        last_user,
                        executor,
                        module_id=module_id,
                        experiment_result=experiment_result,
                        mode="llm_fallback",
                        warning=safe_err,
                        workspace_context=workspace_context,
                    )
                    return
                yield {"type": "error", "message": f"大模型请求中断：{safe_err}", "recoverable": True}
                break

            if not round_tcs:
                break

            convo.append({
                "role": "assistant",
                "content": round_content or "",
                "tool_calls": round_tcs,
            })
            for tc in round_tcs:
                tc_id = str(tc.get("id") or f"call_{round_idx}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = str(fn.get("arguments") or "{}")
                parse_error: str | None = None
                try:
                    parsed_raw = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(parsed_raw, dict):
                        parse_error = f"工具参数必须为 JSON 对象，收到 {type(parsed_raw).__name__}"
                        parsed_args: dict[str, Any] = {}
                    else:
                        parsed_args = parsed_raw
                except json.JSONDecodeError as exc:
                    parse_error = f"工具参数 JSON 解析失败: {exc}"
                    parsed_args = {}

                yield {
                    "type": "tool_call",
                    "id": tc_id,
                    "name": fn_name,
                    "arguments": parsed_args,
                    "round": round_idx,
                }
                if parse_error is not None:
                    result = {"ok": False, "tool": fn_name, "error": parse_error}
                else:
                    result = executor.execute(fn_name, parsed_args)
                executed_calls.append({
                    "id": tc_id,
                    "name": fn_name,
                    "arguments": parsed_args,
                    "ok": bool(result.get("ok")),
                    "result": result,
                })
                summary_res = {k: v for k, v in result.items() if k not in ("comparison_card", "image_b64")}
                yield {
                    "type": "tool_result",
                    "id": tc_id,
                    "name": fn_name,
                    "ok": bool(result.get("ok")),
                    "result": summary_res,
                    "round": round_idx,
                }
                if isinstance(result.get("comparison_card"), dict):
                    comparison_cards.append(result["comparison_card"])
                    yield {"type": "comparison_card", "card": result["comparison_card"]}
                card_type = self._rich_card_type_for(fn_name)
                if card_type and bool(result.get("ok")) and isinstance(result, dict):
                    rc_payload = {
                        "card_type": card_type,
                        "tool": fn_name,
                        "data": summary_res,
                    }
                    rich_cards.append(rc_payload)
                    yield {"type": "rich_card", **rc_payload}

                convo.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": self._compact_tool_result_for_llm(result),
                })

            yield {
                "type": "state_sync",
                "state": executor.studio.state(light=True),
                "telemetry": executor.get_sim_telemetry(),
            }

        studio = executor.studio
        yield {
            "type": "state_sync",
            "state": studio.state(light=True),
            "telemetry": executor.get_sim_telemetry(),
        }
        full_reply = "".join(reply_chunks).strip()
        if not full_reply and executed_calls:
            full_reply = f"已完成 {len(executed_calls)} 项仿真器操作并同步状态。"
            yield {"type": "delta", "content": full_reply}
        yield {
            "type": "done",
            "mode": "llm",
            "reply": full_reply,
            "tool_calls": executed_calls,
            "comparison_cards": comparison_cards,
            "rich_cards": rich_cards,
        }

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        state: Any = None,
        module_id: str | None = None,
        use_llm: bool = True,
        max_rounds: int = 10,
        experiment_result: dict[str, Any] | None = None,
        workspace_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Non-streaming wrapper around :meth:`stream_chat_with_tools`."""
        mode = "offline"
        reply_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        comparison_cards: list[dict[str, Any]] = []
        rich_cards: list[dict[str, Any]] = []
        last_state: dict[str, Any] | None = None
        last_telemetry: dict[str, Any] | None = None
        final_reply: str | None = None

        for ev in self.stream_chat_with_tools(
            messages=messages,
            state=state,
            module_id=module_id,
            use_llm=use_llm,
            max_rounds=max_rounds,
            experiment_result=experiment_result,
            workspace_context=workspace_context,
        ):
            etype = ev.get("type")
            if etype == "meta" and ev.get("mode"):
                mode = str(ev["mode"])
            elif etype == "delta" and ev.get("content"):
                reply_parts.append(str(ev["content"]))
            elif etype == "comparison_card" and isinstance(ev.get("card"), dict):
                comparison_cards.append(ev["card"])
            elif etype == "rich_card":
                rich_cards.append({k: v for k, v in ev.items() if k != "type"})
            elif etype == "state_sync":
                last_state = ev.get("state")
                last_telemetry = ev.get("telemetry")
            elif etype == "done":
                mode = str(ev.get("mode") or mode)
                final_reply = str(ev.get("reply") or "")
                tool_calls = list(ev.get("tool_calls") or [])
                if ev.get("comparison_cards"):
                    comparison_cards = list(ev["comparison_cards"])
                if ev.get("rich_cards"):
                    rich_cards = list(ev["rich_cards"])

        return {
            "ok": True,
            "mode": mode,
            "reply": final_reply if final_reply is not None else "".join(reply_parts).strip(),
            "tool_calls": tool_calls,
            "comparison_cards": comparison_cards,
            "rich_cards": rich_cards,
            "telemetry": last_telemetry,
            "state": last_state or self.studio.state(light=True),
        }
    # ------------------------------------------------------------------


def mask_key(key: str) -> str:
    return NLController._mask(key)


__all__ = [
    "CONFIG_DIR",
    "CONFIG_FILE",
    "LLM_PROVIDER_PRESETS",
    "LOCAL_GATEWAY_SENTINEL",
    "LOCAL_GATEWAY_URL",
    "LOCAL_INFERENCE_PORTS",
    "MODEL_KEYWORDS",
    "NLController",
    "NLResult",
    "PROVIDER_PRESETS",
    "get_llm_provider_presets",
    "mask_key",
    "probe_local_gateway",
    "redact_secrets",
    "split_steps",
    "validate_llm_base_url",
]
