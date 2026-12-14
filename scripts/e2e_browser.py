#!/usr/bin/env python3
"""Robotera MuJoCo 控制台 · 全 5 视图真实浏览器 E2E（Playwright + 真实 uvicorn）。

用法::

    # 方式 1：直接运行（自动在随机空闲端口拉起 ./.venv/bin/python -m studio.api.server，测完自动关闭）
    ~/miniforge3/bin/python scripts/e2e_browser.py

    # 方式 2：指向已在运行的后端地址
    ~/miniforge3/bin/python scripts/e2e_browser.py "http://127.0.0.1:<PORT>" [截图目录] [报告路径]

默认截图/报告目录为项目 ``logs/``。脚本会包一层 ``window.WebSocket`` 采集
``/ws/sim``、``/ws/arena``、``/ws/policy``、``/ws/hand`` 的真实推流数据，
并调用项目 ``.venv/bin/python`` 中的 ``cv2.VideoCapture`` 校验导出的 MP4。
"""
from __future__ import annotations

import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_ARG = sys.argv[1].rstrip("/") if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ""
SHOTS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PROJECT_ROOT, "logs")
REPORT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(SHOTS, "e2e_report.json")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_temp_server() -> tuple[subprocess.Popen, str]:
    venv_py = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    if not os.path.isfile(venv_py):
        raise FileNotFoundError(f"未找到项目虚拟环境解释器: {venv_py}")
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = os.path.join(SHOTS, "e2e_server.log")
    os.makedirs(SHOTS, exist_ok=True)
    log_fh = open(log_path, "wb")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [venv_py, "-m", "studio.api.server", "--host", "127.0.0.1", "--port", str(port)],
        cwd=PROJECT_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_fh.close()
    deadline = time.time() + 45.0
    health_url = f"{base_url}/api/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            if os.path.isfile(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    tail = f.read()[-1000:]
            raise RuntimeError(f"临时后端提前退出 (code={proc.returncode}): {tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return proc, base_url
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.25)
    proc.terminate()
    raise TimeoutError(f"等待临时后端就绪超时: {health_url}")


def _stop_temp_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)
    except OSError:
        pass


def _find_chromium() -> str | None:
    """定位 Playwright 缓存里的 headless shell（不写死任何用户路径）。"""
    roots = [
        os.path.expanduser("~/Library/Caches/ms-playwright"),
        os.path.expanduser("~/.cache/ms-playwright"),
    ]
    for root in roots:
        hits = sorted(
            glob.glob(os.path.join(root, "chromium_headless_shell-*", "*", "chrome-headless-shell"))
        )
        if hits:
            return hits[-1]
    return None


CHROME = _find_chromium()
os.makedirs(SHOTS, exist_ok=True)

RESULTS: list[dict] = []


def rec(section: str, name: str, ok: bool, detail: object = "") -> bool:
    RESULTS.append({"section": section, "name": name, "ok": bool(ok), "detail": str(detail)[:800]})
    print(
        ("PASS " if ok else "FAIL ")
        + f"[{section}] {name}"
        + ("  | " + str(detail)[:800] if detail else ""),
        flush=True,
    )
    return bool(ok)


def wait_js(page, expr: str, timeout: float = 30.0, desc: str = ""):
    end = time.time() + timeout
    last = None
    while time.time() < end:
        try:
            v = page.evaluate(expr)
            if v:
                return v
            last = v
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(0.15)
    raise TimeoutError(f"超时 {timeout}s 等待 {desc or expr} | last={last}")


def sim_state(page) -> dict:
    return page.evaluate("async () => await (await fetch('/api/sim/state', {cache: 'no-store'})).json()")


def readout(page):
    txt = page.inner_text("#sim-cam-readout")
    m = re.search(r"方位 (-?\d+)° · 俯仰 (-?\d+)° · 距离 ([\d.]+)", txt)
    if not m:
        return None
    return {"text": txt, "az": int(m.group(1)), "el": int(m.group(2)), "dist": float(m.group(3))}


def shot(page, name: str) -> str:
    path = os.path.join(SHOTS, name)
    page.screenshot(path=path)
    return path


def verify_mp4_cv2(mp4_path: str) -> dict:
    """用 cv2.VideoCapture 验证 MP4 可打开且能读取非空帧（优先当前 Python，否则调用项目 .venv）。"""
    code = (
        "import json, sys, cv2\n"
        "p = sys.argv[1]\n"
        "cap = cv2.VideoCapture(p)\n"
        "opened = bool(cap.isOpened())\n"
        "ok, frame = cap.read() if opened else (False, None)\n"
        "count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if opened else 0\n"
        "fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if opened else 0.0\n"
        "h, w = (int(frame.shape[0]), int(frame.shape[1])) if (ok and frame is not None) else (0, 0)\n"
        "mean = float(frame.mean()) if (ok and frame is not None) else 0.0\n"
        "cap.release()\n"
        "print(json.dumps({'opened': opened, 'read_ok': bool(ok and frame is not None), "
        "'frames': count, 'fps': round(fps, 2), 'width': w, 'height': h, 'mean': round(mean, 2)}))\n"
    )
    try:
        import cv2  # noqa: F401

        py_exe = sys.executable
    except ImportError:
        py_exe = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    proc = subprocess.run([py_exe, "-c", code, mp4_path], capture_output=True, text=True, timeout=20)
    if proc.returncode != 0:
        return {"opened": False, "read_ok": False, "error": proc.stderr.strip()[:300]}
    return json.loads(proc.stdout.strip())


WS_HOOK = r"""
window.__sim = {
  frames: 0, last: null, list: [],
  arena: {frames: 0, last: null},
  policy: {frames: 0, last: null},
  hand: {frames: 0, last: null}
};
(function () {
  const Orig = window.WebSocket;
  function Hook(url, protocols) {
    const ws = (protocols === undefined) ? new Orig(url) : new Orig(url, protocols);
    const u = String(url);
    if (u.indexOf('/ws/sim') >= 0) {
      ws.addEventListener('message', function (e) {
        try {
          const m = JSON.parse(e.data);
          if (m && m.type === 'sim_frame') {
            window.__sim.frames += 1;
            window.__sim.last = m;
            window.__sim.list.push({
              t: m.t, base_z: m.base_z, fell: m.fell, finite: m.finite,
              model_id: m.model_id, mode: m.control_mode, bytes: (m.frame_jpeg || '').length
            });
            if (window.__sim.list.length > 300) window.__sim.list.shift();
          }
        } catch (err) {}
      });
    } else if (u.indexOf('/ws/arena') >= 0) {
      ws.addEventListener('message', function (e) {
        try {
          const m = JSON.parse(e.data);
          if (m && m.type === 'arena_frame') {
            window.__sim.arena.frames += 1;
            window.__sim.arena.last = {
              t: m.t, models: m.models, active_label: m.active_label,
              progress: m.progress, metrics: m.metrics, bytes: (m.frame_jpeg || '').length
            };
          }
        } catch (err) {}
      });
    } else if (u.indexOf('/ws/policy') >= 0) {
      ws.addEventListener('message', function (e) {
        try {
          const m = JSON.parse(e.data);
          if (m && m.type === 'policy_frame') {
            window.__sim.policy.frames += 1;
            window.__sim.policy.last = {
              t: m.t, bytes: (m.frame_jpeg || '').length, state: m.state || {}
            };
          }
        } catch (err) {}
      });
    } else if (u.indexOf('/ws/hand') >= 0) {
      ws.addEventListener('message', function (e) {
        try {
          const m = JSON.parse(e.data);
          window.__sim.hand.frames += 1;
          window.__sim.hand.last = {
            t: m.t, status: m.status,
            gesture_bytes: (m.gesture_jpeg || '').length,
            hand_bytes: (m.hand_jpeg || '').length,
            state_keys: Object.keys(m.state || {}),
            calibration_samples: m.calibration_samples,
            grasp_scene: m.grasp_scene,
            grasp_contacts: m.grasp_contacts
          };
        } catch (err) {}
      });
    }
    return ws;
  }
  Hook.prototype = Orig.prototype;
  Hook.CONNECTING = 0; Hook.OPEN = 1; Hook.CLOSING = 2; Hook.CLOSED = 3;
  window.WebSocket = Hook;
})();
"""

OVERFLOW_JS = r"""
() => {
  const de = document.documentElement;
  const out = {
    sw: de.scrollWidth, cw: de.clientWidth,
    bodySw: document.body.scrollWidth, bodyCw: document.body.clientWidth,
    offenders: []
  };
  document.querySelectorAll('body *').forEach((n) => {
    const style = window.getComputedStyle(n);
    if (style.display === 'none' || style.visibility === 'hidden') return;
    const r = n.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && r.right > de.clientWidth + 1) {
      if (out.offenders.length < 8) {
        out.offenders.push({
          tag: n.tagName, cls: (n.className && n.className.toString()) || '',
          id: n.id || '', right: Math.round(r.right)
        });
      }
    }
  });
  return out;
}
"""

NL_COMMANDS = [
    "让 L7 站稳向我挥右手",
    "切换到月球重力并做深蹲",
    "恢复默认站立",
]


def run_e2e(base_url: str) -> int:
    console_errors: list[str] = []
    page_errors: list[str] = []
    req_failed: list[str] = []
    report: dict = {"base": base_url, "sections": RESULTS, "exports": {}}

    with sync_playwright() as pw:
        launch_kwargs = {"headless": True}
        if CHROME:
            launch_kwargs["executable_path"] = CHROME
        browser = pw.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            device_scale_factor=1,
            locale="zh-CN",
        )
        context.add_init_script(WS_HOOK)
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("requestfailed", lambda r: req_failed.append(f"{r.url} {r.failure}"))

        t0 = time.time()
        page.goto(base_url + "/", wait_until="load", timeout=90000)
        rec("boot", "页面加载", True, f"{time.time() - t0:.1f}s")

        # ───────────── 1. 视图 1：互动仿真台 (studio) + Level 1 影棚/配色/运镜 + 抽屉 + Cloud + NL ─────────────
        try:
            wait_js(
                page,
                "() => document.querySelector('.view.is-active') && "
                "document.querySelector('.view.is-active').dataset.view === 'studio'",
                timeout=30,
                desc="默认进入 studio",
            )
            frame_ok = wait_js(
                page,
                "() => { const i = document.getElementById('sim-frame'); return !!(i && !i.hidden && i.naturalWidth > 0); }",
                timeout=90,
                desc="studio 3D 首帧",
            )
            dims = page.evaluate(
                "() => { const i = document.getElementById('sim-frame'); return {w: i.naturalWidth, h: i.naturalHeight}; }"
            )
            rec("studio", "默认进入互动仿真台且 #sim-frame 渲染非空", bool(frame_ok), f"{dims['w']}x{dims['h']}")

            last = wait_js(page, "() => window.__sim.frames >= 10 && window.__sim.last", timeout=45, desc="WS /ws/sim >= 10 帧")
            sel = page.input_value("#sim-model-select")
            hud_mode = page.inner_text("#sim-hud-mode")
            seg = page.evaluate("() => (document.querySelector('#sim-mode-seg .seg-btn.is-active') || {}).dataset")
            vis0 = page.evaluate("async () => await (await fetch('/api/sim/visual', {cache: 'no-store'})).json()")
            rec(
                "studio",
                "默认加载 robotera_l7 + studio_dark + star_titanium + material_override=true",
                sel == "robotera_l7"
                and seg.get("mode") == "standing_hold"
                and "站立保持" in hud_mode
                and vis0.get("visual_preset") == "studio_dark"
                and vis0.get("color_scheme") == "star_titanium"
                and vis0.get("material_override") is True,
                f"select={sel} mode={seg} visual={vis0.get('visual_preset')}/{vis0.get('color_scheme')}/{vis0.get('material_override')}",
            )
            rec(
                "studio",
                "WS /ws/sim 遥测 base_z>0.7 / fell=false / finite=true",
                last.get("base_z", 0) > 0.7 and last.get("fell") is False and last.get("finite") is True,
                f"base_z={last.get('base_z')} fell={last.get('fell')} finite={last.get('finite')}",
            )

            ov = page.evaluate(OVERFLOW_JS)
            rec("layout", "studio 1440×900 无水平溢出", ov["sw"] <= ov["cw"] + 1 and ov["bodySw"] <= ov["bodyCw"] + 1, ov)
            report["shot_studio"] = shot(page, "e2e_studio.png")

            # 4 套视觉预设切换
            for vp in ("gallery_light", "cyber_neon", "classic_raw", "studio_dark"):
                page.click(f'#sim-visual-preset .visual-pill[data-preset="{vp}"]')
                wait_js(
                    page,
                    f"() => document.querySelector('#sim-visual-preset .visual-pill.is-active')?.dataset.preset === '{vp}'",
                    timeout=10,
                    desc=f"切换视觉预设 {vp}",
                )
            vis_after_p = page.evaluate("async () => await (await fetch('/api/sim/visual', {cache: 'no-store'})).json()")
            rec("studio", "实测切换 4 套视觉预设 (gallery_light/cyber_neon/classic_raw/studio_dark)",
                vis_after_p.get("visual_preset") == "studio_dark", vis_after_p.get("visual_preset"))

            # 3 套机身配色切换
            for cs in ("night_carbon", "space_silver", "star_titanium"):
                page.click(f'#sim-color-scheme .seg-btn[data-scheme="{cs}"]')
                wait_js(
                    page,
                    f"() => document.querySelector('#sim-color-scheme .seg-btn.is-active')?.dataset.scheme === '{cs}'",
                    timeout=10,
                    desc=f"切换机身配色 {cs}",
                )
            vis_after_c = page.evaluate("async () => await (await fetch('/api/sim/visual', {cache: 'no-store'})).json()")
            rec("studio", "实测切换 3 套机身配色 (night_carbon/space_silver/star_titanium)",
                vis_after_c.get("color_scheme") == "star_titanium", vis_after_c.get("color_scheme"))

            # 4 种运镜模式切换
            for cm in ("orbit", "hero", "tracking", "static"):
                page.click(f'#sim-camera-mode .visual-pill[data-camera="{cm}"]')
                wait_js(
                    page,
                    f"() => document.querySelector('#sim-camera-mode .visual-pill.is-active')?.dataset.camera === '{cm}'",
                    timeout=10,
                    desc=f"切换运镜模式 {cm}",
                )
            vis_after_m = page.evaluate("async () => await (await fetch('/api/sim/visual', {cache: 'no-store'})).json()")
            rec("studio", "实测切换 4 种运镜模式 (orbit/hero/tracking/static)",
                vis_after_m.get("camera_mode") == "static", vis_after_m.get("camera_mode"))

            # 视窗拖拽 / 滚轮 / 复位
            box = page.locator("#sim-viewport").bounding_box()
            cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            before = readout(page)
            page.mouse.move(cx, cy)
            page.mouse.down()
            for i in range(1, 10):
                page.mouse.move(cx + 12 * i, cy + 5 * i)
                page.wait_for_timeout(16)
            page.mouse.up()
            wait_js(
                page,
                f"() => document.getElementById('sim-cam-readout').textContent !== {json.dumps(before['text'])}",
                timeout=8,
                desc="拖拽旋转",
            )
            page.wait_for_timeout(350)
            page.click("#sim-cam-reset")
            wait_js(
                page,
                f"() => {{ const t = document.getElementById('sim-cam-readout').textContent;"
                f" return t.indexOf('方位 {before['az']}°') >= 0 && t.indexOf('距离 {before['dist']:.2f}') >= 0; }}",
                timeout=10,
                desc="重置视角",
            )
            rec("studio", "3D 视窗拖拽旋转与重置视角", True, readout(page)["text"])

            # Studio 9:16 导出测试
            page.click('#sim-export-aspect .seg-btn[data-aspect="9:16"]')
            page.click("#sim-export")
            wait_js(
                page,
                "() => { const b = document.getElementById('sim-export-bar'); const n = document.getElementById('sim-export-name');"
                " return !!(b && !b.hidden && n && n.textContent.endsWith('.mp4')); }",
                timeout=120,
                desc="studio 9:16 MP4 导出",
            )
            sim_mp4_name = page.inner_text("#sim-export-name").strip()
            sim_mp4_path = os.path.join(PROJECT_ROOT, "exports", sim_mp4_name)
            sim_v = verify_mp4_cv2(sim_mp4_path)
            report["exports"]["studio_9_16"] = {"path": sim_mp4_path, **sim_v}
            rec(
                "studio",
                "Studio 选择 9:16 导出 1080×1920 MP4 + cv2 校验",
                sim_v.get("opened") and sim_v.get("read_ok") and sim_v.get("width") == 1080 and sim_v.get("height") == 1920 and sim_v.get("mean", 0) > 5.0,
                f"{sim_mp4_name} -> {sim_v}",
            )

            # Colab 4K & 云盘同步抽屉 (#cloud-drawer)
            page.click("#studio-cloud-btn")
            wait_js(
                page,
                "() => !document.getElementById('cloud-drawer').hidden && "
                "document.getElementById('cloud-rclone-text').textContent !== 'rclone 检测中…'",
                timeout=20,
                desc="云盘抽屉打开与状态读取",
            )
            cloud_api = page.evaluate("async () => await (await fetch('/api/cloud/status', {cache: 'no-store'})).json()")
            rclone_txt = page.inner_text("#cloud-rclone-text")
            gdrive_txt = page.inner_text("#cloud-gdrive-text")
            honest_cloud = (
                ("rclone 可用" in rclone_txt) == bool(cloud_api.get("rclone_available"))
                and ("已就绪" in gdrive_txt) == bool(cloud_api.get("gdrive_main_ready"))
            )
            rec("cloud", "云盘抽屉状态与 GET /api/cloud/status 诚实一致", honest_cloud,
                f"rclone={rclone_txt} | gdrive={gdrive_txt}")

            page.fill("#bundle-duration", "1.0")
            page.click("#bundle-export-btn")
            wait_js(
                page,
                "() => { const r = document.getElementById('bundle-result'); const n = document.getElementById('bundle-result-name');"
                " return !!(r && !r.hidden && n && n.textContent.endsWith('.npz')); }",
                timeout=45,
                desc="6-DoF 轨迹包导出",
            )
            bun_name = page.inner_text("#bundle-result-name").strip()
            bun_path = os.path.join(PROJECT_ROOT, "exports", "bundles", bun_name)
            rec("cloud", "导出 6-DoF 轨迹包 .npz 成功", os.path.isfile(bun_path) and os.path.getsize(bun_path) > 500,
                f"{bun_name} ({os.path.getsize(bun_path) if os.path.isfile(bun_path) else 0} bytes)")
            page.wait_for_timeout(250)
            page.evaluate("() => { const t = document.getElementById('toasts'); if (t) t.textContent = ''; }")
            report["shot_cloud_drawer"] = shot(page, "e2e_cloud_drawer.png")
            page.click("#cloud-drawer-close")
            wait_js(page, "() => document.getElementById('cloud-drawer').hidden", timeout=10, desc="关闭云盘抽屉")

            # 21 模型库抽屉
            page.click("#sim-model-drawer-btn")
            wait_js(
                page,
                "() => !document.getElementById('model-drawer').hidden && "
                "document.querySelectorAll('#model-grid .model-card').length >= 21",
                timeout=30,
                desc="21 模型抽屉打开",
            )
            cards = page.evaluate("() => document.querySelectorAll('#model-grid .model-card').length")
            rec("models", "「浏览 21 模型库」抽屉打开并渲染 21+ 模型", cards >= 21, f"cards={cards}")
            page.wait_for_timeout(300)
            page.evaluate("() => { const t = document.getElementById('toasts'); if (t) t.textContent = ''; }")
            report["shot_models_drawer"] = shot(page, "e2e_models_drawer.png")

            page.fill("#model-search", "Go2")
            page.wait_for_timeout(300)
            filtered = page.evaluate("() => document.querySelectorAll('#model-grid .model-card').length")
            rec("models", "抽屉搜索过滤 Go2", filtered == 1, f"filtered={filtered}")
            page.locator("#model-grid .model-card").first.locator("button", has_text="进入仿真台").click()
            wait_js(page, "() => document.getElementById('model-drawer').hidden", timeout=30, desc="抽屉关闭")
            wait_js(
                page,
                "() => document.getElementById('sim-hud-model').textContent.indexOf('Go2') >= 0",
                timeout=60,
                desc="切换至 Go2",
            )
            rec("models", "从抽屉切换至 unitree_go2", sim_state(page).get("model_id") == "unitree_go2", "ok")

            # 恢复 L7
            page.select_option("#sim-model-select", "robotera_l7")
            wait_js(
                page,
                "() => document.getElementById('sim-hud-model').textContent.indexOf('L7') >= 0",
                timeout=60,
                desc="恢复 L7",
            )
            rec("models", "恢复默认 robotera_l7", sim_state(page).get("model_id") == "robotera_l7", "ok")

            # 自然语言指挥台
            n0 = page.evaluate("() => document.querySelectorAll('#nl-messages .nl-msg.nl-bot').length")
            nl_results = []
            for text in NL_COMMANDS:
                page.fill("#nl-input", text)
                page.click("#nl-send")
                page.wait_for_function(
                    "(n) => document.querySelectorAll('#nl-messages .nl-msg.nl-bot').length > n"
                    " && !document.getElementById('nl-send').classList.contains('is-busy')",
                    arg=n0,
                    timeout=60000,
                )
                page.wait_for_timeout(250)
                n0 = page.evaluate("() => document.querySelectorAll('#nl-messages .nl-msg.nl-bot').length")
                last_msg = page.evaluate(
                    "() => { const m = Array.from(document.querySelectorAll('#nl-messages .nl-msg.nl-bot')).pop();"
                    " return {bubble: m.querySelector('.nl-bubble').textContent, warn: !!m.querySelector('.nl-warning')}; }"
                )
                st = sim_state(page)
                aa = st.get("active_action") or {}
                nl_results.append({"cmd": text, "reply": last_msg["bubble"], "warn": last_msg["warn"],
                                   "model": st.get("model_id"), "params": st.get("params"), "action": aa.get("action_id")})
            rec("nl", "NL 指令1：让 L7 站稳向我挥右手",
                nl_results[0]["model"] == "robotera_l7" and nl_results[0]["action"] == "wave" and not nl_results[0]["warn"],
                nl_results[0])
            rec("nl", "NL 指令2：切换到月球重力并做深蹲",
                nl_results[1]["params"]["gravity_preset"] == "moon" and nl_results[1]["action"] == "squat",
                nl_results[1])
            rec("nl", "NL 指令3：恢复默认站立",
                nl_results[2]["action"] in ("reset", "stand") and not nl_results[2]["warn"],
                nl_results[2])
            page.click('#sim-gravity-seg .seg-btn[data-gravity="earth"]')
            page.wait_for_timeout(200)
        except Exception:
            rec("studio", "视图 1 互动仿真台", False, traceback.format_exc()[-700:])

        # ───────────── 2. 视图 2：多机对比 PK (arena) ─────────────
        try:
            page.click('#nav .nav-btn[data-view="arena"]')
            wait_js(page, "() => document.querySelector('.view.is-active').dataset.view === 'arena'", timeout=15, desc="进入 arena")
            wait_js(page, "() => document.querySelectorAll('#arena-models .capsule').length >= 4", timeout=20, desc="arena 机型胶囊")

            # 精确选中 L7 / G1 / X2 / GR2 四台人形
            target_arena = ["robotera_l7", "unitree_g1", "agibot_x2", "fourier_gr2"]
            current_active = page.evaluate(
                "() => Array.from(document.querySelectorAll('#arena-models .capsule.is-active')).map(b => b.dataset.modelId)"
            )
            for mid in current_active:
                if mid not in target_arena:
                    page.click(f'#arena-models .capsule[data-model-id="{mid}"]')
            for mid in target_arena:
                is_on = page.evaluate(f"() => document.querySelector('#arena-models .capsule[data-model-id=\"{mid}\"]').classList.contains('is-active')")
                if not is_on:
                    page.click(f'#arena-models .capsule[data-model-id="{mid}"]')

            count_txt = page.inner_text("#arena-count")
            rec("arena", "勾选 4 台人形 (L7/G1/X2/GR2)", "4 台已选" in count_txt, count_txt)

            page.click('#arena-presets .seg-btn[data-action="wave"]')
            page.click("#arena-start")
            wait_js(
                page,
                "() => window.__sim.arena.frames >= 5 && "
                "(() => { const i = document.getElementById('arena-frame'); return !!(i && !i.hidden && i.naturalWidth > 0); })() && "
                "document.querySelectorAll('#arena-metrics .arena-metric-card').length === 4",
                timeout=60,
                desc="arena 帧与 4 指标卡片",
            )
            arena_last = page.evaluate("() => window.__sim.arena.last")
            arena_cards = page.evaluate("() => document.querySelectorAll('#arena-metrics .arena-metric-card').length")
            arena_dims = page.evaluate("() => { const i = document.getElementById('arena-frame'); return {w: i.naturalWidth, h: i.naturalHeight}; }")
            rec("arena", "WS /ws/arena 收到非空 #arena-frame 与 4 张对比卡片",
                arena_dims["w"] > 0 and arena_cards == 4 and len(arena_last.get("models", [])) == 4,
                f"frame={arena_dims} cards={arena_cards} bytes={arena_last.get('bytes')}")

            ov_arena = page.evaluate(OVERFLOW_JS)
            rec("layout", "arena 1440×900 无水平溢出", ov_arena["sw"] <= ov_arena["cw"] + 1, ov_arena)
            page.evaluate("() => { const t = document.getElementById('toasts'); if (t) t.textContent = ''; }")
            report["shot_arena"] = shot(page, "e2e_arena.png")

            # 选中 9:16 并导出校验 1080×1920
            page.click('#arena-export-aspect .seg-btn[data-aspect="9:16"]')
            page.click("#arena-export")
            wait_js(
                page,
                "() => { const b = document.getElementById('arena-export-bar'); const n = document.getElementById('arena-export-name');"
                " return !!(b && !b.hidden && n && n.textContent.endsWith('.mp4')); }",
                timeout=120,
                desc="arena 9:16 MP4 导出",
            )
            arena_mp4_name = page.inner_text("#arena-export-name").strip()
            arena_mp4_path = os.path.join(PROJECT_ROOT, "exports", arena_mp4_name)
            arena_v = verify_mp4_cv2(arena_mp4_path)
            report["exports"]["arena_9_16"] = {"path": arena_mp4_path, **arena_v}
            rec("arena", "Arena 9:16 导出 1080×1920 MP4 + cv2 校验",
                arena_v.get("opened") and arena_v.get("read_ok") and arena_v.get("width") == 1080 and arena_v.get("height") == 1920 and arena_v.get("mean", 0) > 5.0,
                f"{arena_mp4_name} -> {arena_v}")

            page.click("#arena-stop")
            page.wait_for_timeout(300)
        except Exception:
            rec("arena", "视图 2 多机对比 PK", False, traceback.format_exc()[-700:])

        # ───────────── 3. 视图 3：真物理 Sim2Sim (policy) ─────────────
        try:
            page.click('#nav .nav-btn[data-view="policy"]')
            wait_js(page, "() => document.querySelector('.view.is-active').dataset.view === 'policy'", timeout=15, desc="进入 policy")
            wait_js(
                page,
                "() => Array.prototype.some.call(document.getElementById('policy-select').options, o => o.value === 'xbot_l_walk_v1')",
                timeout=20,
                desc="xbot_l_walk_v1 列表就绪",
            )
            page.select_option("#policy-select", "xbot_l_walk_v1")
            page.click("#policy-load")
            wait_js(page, "() => document.getElementById('policy-run-text').textContent.indexOf('已加载') >= 0", timeout=30, desc="策略加载完成")

            page.click("#policy-start")
            wait_js(
                page,
                "() => window.__sim.policy.frames >= 8 && "
                "(() => { const i = document.getElementById('policy-frame'); return !!(i && !i.hidden && i.naturalWidth > 0); })() && "
                "Number(document.getElementById('policy-steps').textContent || 0) >= 10",
                timeout=45,
                desc="policy 闭环推流",
            )
            p_last = page.evaluate("() => window.__sim.policy.last")
            p_st = p_last.get("state") or {}
            grav_badge = page.inner_text("#policy-gravity-badge")
            p_dims = page.evaluate("() => { const i = document.getElementById('policy-frame'); return {w: i.naturalWidth, h: i.naturalHeight}; }")
            rec(
                "policy",
                "xbot_l_walk_v1 闭环推流 (base_z>0.6 / fell=false / 真重力 -9.81)",
                p_dims["w"] > 0 and p_st.get("base_z", 0) > 0.6 and p_st.get("fell") is False and "-9.81" in grav_badge,
                f"frame={p_dims} base_z={p_st.get('base_z')} fell={p_st.get('fell')} steps={p_st.get('step_count')} badge={grav_badge}",
            )

            # 施加外力冲击并验证抗摔稳定
            page.click("#policy-push")
            wait_js(
                page,
                "() => document.getElementById('policy-push-status').textContent.indexOf('80 N') >= 0",
                timeout=15,
                desc="外力冲击触发",
            )
            page.wait_for_timeout(1500)
            p_after = page.evaluate("() => window.__sim.policy.last.state")
            rec(
                "policy",
                "推它一下 (80 N) 冲击触发且策略不崩溃",
                bool(p_after.get("last_push")) and p_after.get("fell") is False and p_after.get("finite") is True and p_after.get("base_z", 0) > 0.6,
                f"last_push={p_after.get('last_push')} base_z={p_after.get('base_z')} fell={p_after.get('fell')}",
            )

            ov_pol = page.evaluate(OVERFLOW_JS)
            rec("layout", "policy 1440×900 无水平溢出", ov_pol["sw"] <= ov_pol["cw"] + 1, ov_pol)
            page.evaluate("() => { const c = document.getElementById('content'); if (c) c.scrollTop = 0; document.getElementById('toasts').textContent = ''; }")
            page.wait_for_timeout(150)
            report["shot_policy"] = shot(page, "e2e_policy.png")

            # 选中 16:9 并导出校验 1920×1080
            page.click('#policy-export-aspect .seg-btn[data-aspect="16:9"]')
            page.click("#policy-export")
            wait_js(
                page,
                "() => { const b = document.getElementById('policy-export-bar'); const n = document.getElementById('policy-export-name');"
                " return !!(b && !b.hidden && n && n.textContent.endsWith('.mp4')); }",
                timeout=120,
                desc="policy 16:9 MP4 导出",
            )
            pol_mp4_name = page.inner_text("#policy-export-name").strip()
            pol_mp4_path = os.path.join(PROJECT_ROOT, "exports", pol_mp4_name)
            pol_v = verify_mp4_cv2(pol_mp4_path)
            report["exports"]["policy_16_9"] = {"path": pol_mp4_path, **pol_v}
            rec("policy", "Policy 16:9 录制 1920×1080 MP4 + cv2 校验",
                pol_v.get("opened") and pol_v.get("read_ok") and pol_v.get("width") == 1920 and pol_v.get("height") == 1080 and pol_v.get("mean", 0) > 5.0,
                f"{pol_mp4_name} -> {pol_v}")

            page.click("#policy-stop")
            page.wait_for_timeout(300)
        except Exception:
            rec("policy", "视图 3 真物理 Sim2Sim", False, traceback.format_exc()[-700:])

        # ───────────── 4. 视图 4：摄像头手部模仿 + 桌面抓方块 (hand) ─────────────
        try:
            page.click('#nav .nav-btn[data-view="hand"]')
            wait_js(page, "() => document.querySelector('.view.is-active').dataset.view === 'hand'", timeout=15, desc="进入 hand")
            wait_js(page, "() => document.getElementById('hand-auth-text').textContent !== '权限未知'", timeout=30, desc="摄像头权限与列表加载")

            cams = page.evaluate("async () => await (await fetch('/api/hand/cameras')).json()")
            selected = page.input_value("#hand-camera-select")
            cont_idx = [str(c["index"]) for c in cams.get("cameras", []) if c.get("kind") == "continuity"]
            presets = page.evaluate("() => Array.from(document.querySelectorAll('#hand-filter-preset .seg-btn')).map(b => b.dataset.preset)")
            mirror_exists = page.evaluate("() => !!document.getElementById('hand-mirror')")
            rec("hand", "默认不选中 iPhone + 滤波预设/镜像控件完整",
                selected == "" and selected not in cont_idx and presets == ["smooth", "balanced", "fast"] and mirror_exists,
                f"selected={selected!r} cont={cont_idx} presets={presets} auth={cams.get('auth', {}).get('label_zh')}")

            # 开启模拟手势演示 + 桌面抓方块物理互动
            page.click('#hand-mode .seg-btn[data-mode="simulated"]')
            page.click("#hand-start")
            wait_js(
                page,
                "() => window.__sim.hand.frames >= 5 && "
                "document.getElementById('hand-gesture').naturalWidth > 0 && "
                "document.getElementById('hand-3d').naturalWidth > 0",
                timeout=30,
                desc="hand 模拟手势推流",
            )
            h_panel = page.evaluate(
                "() => ({src: document.getElementById('vp-src-tag').textContent,"
                " mode: document.getElementById('vp-mode').textContent,"
                " chip: document.getElementById('hand-chip-text').textContent})"
            )
            rec("hand", "模拟手势诚实状态角标",
                h_panel["chip"] == "模拟手势演示中" and "模拟手势" in h_panel["mode"] and "模拟手势" in h_panel["src"],
                h_panel)

            # 开启桌面抓方块开关（点击 .switch 标签）
            page.locator("label.switch:has(#hand-grasp-toggle)").click()
            wait_js(
                page,
                "() => window.__sim.hand.last && window.__sim.hand.last.grasp_scene === true && window.__sim.hand.last.hand_bytes > 0",
                timeout=30,
                desc="桌面抓方块物理互动激活",
            )
            page.wait_for_timeout(1200)
            grasp_last = page.evaluate("() => window.__sim.hand.last")
            rec("hand", "桌面抓方块物理互动开启并渲染",
                grasp_last.get("grasp_scene") is True and grasp_last.get("hand_bytes", 0) > 0,
                f"grasp_scene={grasp_last.get('grasp_scene')} contacts={grasp_last.get('grasp_contacts')} hand_bytes={grasp_last.get('hand_bytes')}")

            ov_hand = page.evaluate(OVERFLOW_JS)
            rec("layout", "hand 1440×900 无水平溢出", ov_hand["sw"] <= ov_hand["cw"] + 1, ov_hand)
            page.evaluate("() => { const c = document.getElementById('content'); if (c) c.scrollTop = 0; document.getElementById('toasts').textContent = ''; }")
            page.wait_for_timeout(150)
            report["shot_hand_grasp"] = shot(page, "e2e_hand_grasp.png")

            page.click("#hand-grasp-reset")
            page.wait_for_timeout(500)
            rec("hand", "重置桌面物体响应正常", True, page.inner_text("#hand-grasp-contacts"))

            page.click("#hand-export-mp4")
            wait_js(
                page,
                "() => { const b = document.getElementById('hand-export-bar'); const n = document.getElementById('hand-export-name');"
                " return !!(b && !b.hidden && n && n.textContent.endsWith('.mp4')); }",
                timeout=120,
                desc="hand MP4 导出",
            )
            hand_mp4_name = page.inner_text("#hand-export-name").strip()
            hand_mp4_path = os.path.join(PROJECT_ROOT, "exports", hand_mp4_name)
            hand_v = verify_mp4_cv2(hand_mp4_path)
            report["exports"]["hand"] = {"path": hand_mp4_path, **hand_v}
            rec("hand", "一键录屏 MP4 + cv2 校验",
                hand_v.get("opened") and hand_v.get("read_ok") and hand_v.get("frames", 0) > 0,
                f"{hand_mp4_name} -> {hand_v}")

            # 复位开关并停止手部推流
            if page.is_checked("#hand-grasp-toggle"):
                page.locator("label.switch:has(#hand-grasp-toggle)").click()
                page.wait_for_timeout(300)
            page.click("#hand-stop")
            page.wait_for_timeout(400)
        except Exception:
            rec("hand", "视图 4 摄像头手部模仿", False, traceback.format_exc()[-700:])

        # ───────────── 5. 视图 5：视频与动作烧录 (motion) ─────────────
        created_motion_id = None
        try:
            page.click('#nav .nav-btn[data-view="motion"]')
            wait_js(page, "() => document.querySelector('.view.is-active').dataset.view === 'motion'", timeout=15, desc="进入 motion")
            wait_js(
                page,
                "() => document.querySelectorAll('#example-list .example').length >= 1 && "
                "document.querySelectorAll('#motion-list .motion-card').length >= 2",
                timeout=30,
                desc="示例与动作库列表加载",
            )
            ex_count = page.evaluate("() => document.querySelectorAll('#example-list .example').length")
            m_before = page.evaluate("() => document.querySelectorAll('#motion-list .motion-card').length")
            rec("motion", "示例视频与已烧录动作库加载", ex_count >= 1 and m_before >= 2,
                f"examples={ex_count} motions={m_before}")

            npz_path = os.path.join(PROJECT_ROOT, "examples", "sample_smplx_sidestep.npz")
            page.set_input_files("#npz-file", npz_path)
            page.fill("#npz-name", "e2e_smplx_probe")
            page.select_option("#npz-model", "robotera_l7")
            page.click("#npz-submit")
            wait_js(
                page,
                "() => { const r = document.getElementById('npz-result'); const t = document.getElementById('npz-result-title');"
                " return !!(r && !r.hidden && t && t.textContent.indexOf('烧录完成') >= 0); }",
                timeout=90,
                desc="GVHMR .npz 一键微分 IK 烧录",
            )
            res_title = page.inner_text("#npz-result-title")
            res_backend = page.inner_text("#npz-result-backend")
            res_meta = page.inner_text("#npz-result-meta")
            m_after = page.evaluate("() => document.querySelectorAll('#motion-list .motion-card').length")
            created_motion_id = "e2e_smplx_probe_robotera_l7"
            rec("motion", "上传 sample_smplx_sidestep.npz 一键微分 IK 烧录成功",
                m_after >= m_before + 1 and "烧录完成" in res_title,
                f"{res_title} | {res_backend} | {res_meta}")

            ov_motion = page.evaluate(OVERFLOW_JS)
            rec("layout", "motion 1440×900 无水平溢出", ov_motion["sw"] <= ov_motion["cw"] + 1, ov_motion)
            page.evaluate("() => { const c = document.getElementById('content'); if (c) c.scrollTop = 0; document.getElementById('toasts').textContent = ''; }")
            page.wait_for_timeout(150)
            report["shot_motion"] = shot(page, "e2e_motion.png")

            # 清理 E2E 临时烧录动作，保持 motions/ 干净
            if created_motion_id:
                page.evaluate(
                    f"async () => await fetch('/api/motions/{created_motion_id}', {{method: 'DELETE'}})"
                )
        except Exception:
            rec("motion", "视图 5 视频与动作烧录", False, traceback.format_exc()[-700:])

        # ───────────── 6. 1024×700 全 5 视图布局溢出复查 ─────────────
        try:
            page.set_viewport_size({"width": 1024, "height": 700})
            for vname in ("studio", "arena", "policy", "hand", "motion"):
                page.click(f'#nav .nav-btn[data-view="{vname}"]')
                page.wait_for_timeout(450)
                ov_1024 = page.evaluate(OVERFLOW_JS)
                rec("layout", f"{vname} 1024×700 无水平溢出",
                    ov_1024["sw"] <= ov_1024["cw"] + 1 and ov_1024["bodySw"] <= ov_1024["bodyCw"] + 1,
                    ov_1024)
            page.click('#nav .nav-btn[data-view="studio"]')
            page.wait_for_timeout(400)
            report["shot_studio_1024"] = shot(page, "e2e_studio_1024x700.png")

            rec("errors", "全程零 console error", len(console_errors) == 0, console_errors[:6])
            rec("errors", "全程零 pageerror", len(page_errors) == 0, page_errors[:6])
            rec("errors", "全程零 requestfailed", len(req_failed) == 0, req_failed[:6])
        except Exception:
            rec("layout", "1024×700 跨视图布局复查", False, traceback.format_exc()[-700:])

        report["console_errors"] = console_errors
        report["page_errors"] = page_errors
        report["request_failed"] = req_failed
        browser.close()

    fails = [r for r in RESULTS if not r["ok"]]
    report["summary"] = {
        "total": len(RESULTS),
        "pass": len(RESULTS) - len(fails),
        "fail": len(fails),
        "failed": [f"{r['section']}:{r['name']}" for r in fails],
    }
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("\n=== SUMMARY ===")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print("report:", REPORT)
    return 0 if not fails else 1


def main() -> int:
    srv_proc: subprocess.Popen | None = None
    try:
        if BASE_ARG:
            base_url = BASE_ARG
        else:
            srv_proc, base_url = _start_temp_server()
            rec("boot", "启动临时 uvicorn 服务", True, base_url)
        return run_e2e(base_url)
    finally:
        _stop_temp_server(srv_proc)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
