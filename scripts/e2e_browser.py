#!/usr/bin/env python3
"""MujoLab V3 · 全 5 视图 + MujoLab Agent 真实浏览器 E2E（Playwright + 真实 uvicorn）。

用法::

    # 方式 1：自动在随机空闲端口拉起 ./.venv/bin/python -m studio.api.server，测完自动关闭（需已安装 playwright）
    python3 scripts/e2e_browser.py

    # 方式 2：指向已在运行的后端地址
    python3 scripts/e2e_browser.py "http://127.0.0.1:<PORT>" [截图目录] [报告路径]
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_ARG = sys.argv[1].rstrip("/") if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ""
SHOTS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PROJECT_ROOT, "logs", "e2e_v3")
REPORT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(SHOTS, "e2e_report.json")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_temp_server() -> tuple[subprocess.Popen, str, str]:
    venv_py = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    if not os.path.isfile(venv_py):
        raise FileNotFoundError(f"未找到项目虚拟环境解释器: {venv_py}")
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    os.makedirs(SHOTS, exist_ok=True)
    log_path = os.path.join(SHOTS, "e2e_server.log")
    cfg_dir = tempfile.mkdtemp(prefix="mujolab_e2e_cfg_")

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["MUJOLAB_CONFIG_DIR"] = cfg_dir
    env.pop("MUJOLAB_STUDIO_URL", None)
    env.pop("ROBOTERA_STUDIO_URL", None)

    with open(log_path, "wb") as log_fh:
        proc = subprocess.Popen(
            [venv_py, "-m", "studio.api.server", "--host", "127.0.0.1", "--port", str(port)],
            cwd=PROJECT_ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    deadline = time.time() + 45.0
    health_url = f"{base_url}/api/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            if os.path.isfile(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    tail = f.read()[-1200:]
            shutil.rmtree(cfg_dir, ignore_errors=True)
            raise RuntimeError(f"临时后端提前退出 (code={proc.returncode}): {tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return proc, base_url, cfg_dir
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.25)

    _stop_temp_server(proc, cfg_dir)
    raise TimeoutError(f"等待临时后端就绪超时: {health_url}")


def _stop_temp_server(proc: subprocess.Popen | None, cfg_dir: str | None = None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=6.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)
        except OSError:
            pass
    if cfg_dir:
        shutil.rmtree(cfg_dir, ignore_errors=True)


def _find_chromium() -> str | None:
    """定位 Playwright 缓存里的 headless shell（不写死任何用户路径）。"""
    roots = [
        os.path.expanduser("~/Library/Caches/ms-playwright"),
        os.path.expanduser("~/.cache/ms-playwright"),
    ]
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "chromium_headless_shell-*", "*", "chrome-headless-shell")))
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


def api_json(page, path: str, method: str = "GET", body: dict | None = None) -> dict:
    if method == "GET":
        return page.evaluate(
            "(p) => fetch(p, {cache: 'no-store'}).then(r => r.json())",
            path,
        )
    return page.evaluate(
        "([p, m, b]) => fetch(p, {method: m, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)}).then(r => r.json())",
        [path, method, body or {}],
    )


def shot(page, name: str) -> str:
    path = os.path.join(SHOTS, name)
    page.screenshot(path=path)
    return path


WS_HOOK = r"""
window.__sim = {
  frames: 0,
  webglFrames: 0,
  mujocoFrames: 0,
  last: null,
  policy: { frames: 0, last: null }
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
          if (m && (m.type === 'sim_frame_3d' || m.type === 'sim_frame')) {
            window.__sim.frames += 1;
            if (m.type === 'sim_frame_3d') window.__sim.webglFrames += 1;
            if (m.type === 'sim_frame') window.__sim.mujocoFrames += 1;
            window.__sim.last = m;
          }
        } catch (err) {}
      });
    } else if (u.indexOf('/ws/policy') >= 0) {
      ws.addEventListener('message', function (e) {
        try {
          const m = JSON.parse(e.data);
          if (m && m.type === 'policy_frame') {
            window.__sim.policy.frames += 1;
            window.__sim.policy.last = m;
          }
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


def run_e2e(base_url: str) -> int:
    console_errors: list[str] = []
    page_errors: list[str] = []
    req_failed: list[str] = []
    report: dict = {"base": base_url, "sections": RESULTS}

    with sync_playwright() as pw:
        launch_kwargs: dict = {"headless": True}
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
        page.goto(base_url + "/", wait_until="domcontentloaded", timeout=60000)
        wait_js(page, "() => document.querySelector('[data-tab=\"studio\"]') !== null", timeout=30, desc="V3 顶部导航渲染")
        rec("boot", "V3 React 页面加载完成", True, f"{time.time() - t0:.2f}s")

        # 1. Studio 视口 + WS /ws/sim 实时帧 + 默认 gallery_light
        try:
            last = wait_js(
                page,
                "() => window.__sim.frames >= 5 && window.__sim.last",
                timeout=35,
                desc="WS /ws/sim >= 5 帧",
            )
            stage_box = wait_js(
                page,
                """() => {
                    const c = document.querySelector('[data-testid="threejs-stage"] canvas');
                    if (c) { const r = c.getBoundingClientRect(); if (r.width > 100 && r.height > 100) return {mode: 'webgl', w: Math.round(r.width), h: Math.round(r.height)}; }
                    const img = document.querySelector('img[alt="MuJoCo Offscreen Render"]');
                    if (img && img.naturalWidth > 0) { const r = img.getBoundingClientRect(); return {mode: 'mujoco', w: Math.round(r.width), h: Math.round(r.height)}; }
                    return null;
                }""",
                timeout=30,
                desc="3D 视口渲染非空",
            )
            vis0 = api_json(page, "/api/sim/visual")
            rec(
                "studio",
                "3D 视口渲染 + WS 实时帧 + 默认 gallery_light",
                bool(stage_box and vis0.get("visual_preset") == "gallery_light"),
                f"stage={stage_box} frames={last.get('type')} visual={vis0.get('visual_preset')}",
            )
            shot(page, "01_studio.png")

            # 模型下拉切换测试（unitree_g1 -> robotera_l7）
            sel = page.locator('select[aria-label="选择机器人模型"]').first
            sel.select_option("unitree_g1")
            wait_js(
                page,
                "() => window.__sim.last && window.__sim.last.model_id === 'unitree_g1'",
                timeout=20,
                desc="WS 帧切到 unitree_g1",
            )
            st_g1 = api_json(page, "/api/sim/state")
            rec("studio", "UI 切换模型至 unitree_g1 并同步 WS", st_g1.get("model_id") == "unitree_g1", st_g1.get("model_id"))
            sel.select_option("robotera_l7")
            wait_js(
                page,
                "() => window.__sim.last && window.__sim.last.model_id === 'robotera_l7'",
                timeout=20,
                desc="WS 帧切回 robotera_l7",
            )
        except Exception as exc:
            rec("studio", "互动仿真台检查异常", False, f"{type(exc).__name__}: {exc}")

        # 2. 全工作流切换（主线 4 阶段 + 更多菜单收纳的微课/沙盒）+ 无横向溢出
        for tab_id, shot_name, in_more in [
            ("motion", "02_motion.png", False),
            ("rl_lab", "03_rl_lab.png", False),
            ("verify", "04_verify_sim2real.png", False),
            ("learn", "05_labs_learn.png", True),
            ("playground", "06_labs_playground.png", True),
            ("studio", "07_studio_return.png", False),
        ]:
            try:
                if in_more:
                    page.locator("#btn-more-menu").click()
                    page.wait_for_timeout(150)
                page.locator(f'button[data-tab="{tab_id}"]').first.click()
                page.wait_for_timeout(600)
                ov = page.evaluate(
                    "() => ({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
                )
                ok = ov["sw"] <= ov["cw"] + 2
                rec("tabs", f"切换工作流视图 {tab_id} 且无横向溢出", ok, f"scrollWidth={ov['sw']} clientWidth={ov['cw']}")
                shot(page, shot_name)
            except Exception as exc:
                rec("tabs", f"视图 {tab_id} 切换失败", False, f"{type(exc).__name__}: {exc}")

        # 3. 更多菜单 -> 主题切换（Light -> Dark -> Light）+ 环境检测抽屉打开 & Escape 关闭
        try:
            theme0 = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
            page.locator("#btn-more-menu").click()
            page.wait_for_timeout(150)
            page.locator("#theme-toggle").click()
            page.wait_for_timeout(200)
            theme1 = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
            page.locator("#theme-toggle").click()
            page.wait_for_timeout(200)
            page.locator("#chip-env").click()
            wait_js(page, "() => document.querySelector('#env-drawer') !== null", timeout=10, desc="环境检测抽屉挂载")
            page.wait_for_timeout(150)
            page.keyboard.press("Escape")
            wait_js(page, "() => document.querySelector('#env-drawer') === null", timeout=10, desc="环境检测抽屉关闭")
            rec("drawers", "IDE 主题切换与环境检测抽屉交互", theme0 == "light" and theme1 == "dark", f"{theme0}->{theme1}")
        except Exception as exc:
            rec("drawers", "IDE 主题与抽屉交互失败", False, f"{type(exc).__name__}: {exc}")

        # 3b. 工作台设置（表单 + settings.json + API/MCP 外部接口中心）
        try:
            page.locator("#btn-settings").click()
            wait_js(page, "() => document.querySelector('#settings-workbench') !== null", timeout=15, desc="Settings 工作台加载")
            page.wait_for_timeout(450)
            shot(page, "09_settings_form.png")

            # 切到「接口与外部集成」核验 MCP JSON 与 33 工具注册表
            page.locator("#settings-workbench nav button", has_text="接口与外部集成").click()
            wait_js(
                page,
                "() => (document.querySelector('#settings-workbench')?.innerText || '').includes('MCP Server')",
                timeout=15,
                desc="API / MCP 接口面板渲染",
            )
            page.wait_for_timeout(450)
            shot(page, "10_settings_integrations.png")

            # 切到 settings.json 源码编辑视图核验有效 JSON
            page.locator("#settings-workbench").get_by_role("button", name="settings.json", exact=True).click()
            raw_val = wait_js(
                page,
                "() => document.querySelector('textarea[aria-label=\"settings.json 源码编辑器\"]')?.value || ''",
                timeout=10,
                desc="settings.json 源码编辑器",
            )
            parsed_raw = json.loads(raw_val)
            assert parsed_raw.get("workbench", {}).get("theme") == "light"
            assert "keybindings" in parsed_raw

            # 切回 3D Stage 继续后续 Agent 联动测试
            page.locator('[data-tab="studio"]').first.click()
            page.wait_for_timeout(300)
            rec(
                "settings",
                "工作台设置表单、settings.json 源码与 API/MCP 接口中心",
                True,
                f"sections={len(parsed_raw.keys()) - 1}",
            )
        except Exception as exc:
            rec("settings", "工作台设置与接口中心验证失败", False, f"{type(exc).__name__}: {exc}")

        # 4. 右侧常驻无遮罩 Agent 工作区真实驱动 MuJoCo
        try:
            is_hidden = page.evaluate(
                "() => document.querySelector('#global-agent-drawer')?.getAttribute('aria-hidden') === 'true'"
            )
            if is_hidden:
                page.locator("#btn-global-agent").click()
            wait_js(
                page,
                "() => document.querySelector('#global-agent-drawer')?.getAttribute('aria-hidden') === 'false'",
                timeout=10,
                desc="右侧 Agent 工作区展开",
            )
            drawer = page.locator("#global-agent-drawer")
            # 如本机检测到 Claude CLI，则切至 Claude（自动注入当前临时端口 --mcp-config）
            agent_sel = drawer.locator('select[aria-label="选择本机 Agent"]')
            if agent_sel.count() > 0:
                opts = agent_sel.locator("option").evaluate_all("els => els.map(e => e.value)")
                if "claude" in opts:
                    agent_sel.select_option("claude")
                    page.wait_for_timeout(300)
            ta = drawer.locator("textarea").first
            ta.fill("把重力切换到月球重力并回报当前机器人状态")
            ta.press("Enter")
            wait_js(
                page,
                "async () => { const s = await (await fetch('/api/sim/state', {cache: 'no-store'})).json(); return (s.environment?.gravity_preset === 'moon' || s.params?.gravity_preset === 'moon'); }",
                timeout=45,
                desc="Agent 将仿真器切换为月球重力",
            )
            st_moon = api_json(page, "/api/sim/state")
            shot(page, "08_agent_moon.png")
            rec(
                "agent",
                "右侧常驻 Agent 工作区真实控制 MuJoCo 切换月球重力",
                st_moon.get("environment", {}).get("gravity_preset") == "moon",
                f"gravity_z={st_moon.get('environment', {}).get('gravity_z')}",
            )
        except Exception as exc:
            rec("agent", "Agent 工作区联动失败", False, f"{type(exc).__name__}: {exc}")

        # 5. 检查 pageerror / 严重 console error
        rec("runtime", "页面零未捕获异常 (pageerror)", len(page_errors) == 0, "; ".join(page_errors[:5]))
        # 过滤 headless 软件渲染可能的 WebGL 降级警告
        fatal_console = [
            e for e in console_errors if "webgl" not in e.lower() and "three.webglrenderer" not in e.lower()
        ]
        rec("runtime", "控制台零非 WebGL 降级错误", len(fatal_console) == 0, "; ".join(fatal_console[:5]))

        browser.close()

    report["console_errors"] = console_errors
    report["page_errors"] = page_errors
    report["request_failed"] = req_failed
    passed = sum(1 for r in RESULTS if r["ok"])
    total = len(RESULTS)
    report["summary"] = {"passed": passed, "total": total, "ok": passed == total}
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nE2E 总结: {passed}/{total} 通过 | 报告: {REPORT}", flush=True)
    return 0 if passed == total else 1


def main() -> int:
    proc: subprocess.Popen | None = None
    cfg_dir: str | None = None
    try:
        if BASE_ARG:
            base_url = BASE_ARG
        else:
            proc, base_url, cfg_dir = _start_temp_server()
        return run_e2e(base_url)
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        _stop_temp_server(proc, cfg_dir)


if __name__ == "__main__":
    raise SystemExit(main())
