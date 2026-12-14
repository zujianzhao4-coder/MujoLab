/* 真物理 Sim2Sim（路线 B）：ONNX 闭环策略、速度指令、外力抗摔冲击与双通道遥测曲线 */

const V = new URL(import.meta.url).search;
const {
  $, el, api, postJSON, toast, app, setChip, setSegActive, setRangeFill, bindRange,
  throttle, bindExportBar, requestExport, bindAspectSeg,
} = await import('./core.js' + V);
const { modelNameById } = await import('./models.js' + V);

const CMD_PRESETS = {
  fwd: { vx: 0.6, vy: 0.0, yaw_rate: 0.0 },
  back: { vx: -0.4, vy: 0.0, yaw_rate: 0.0 },
  left: { vx: 0.25, vy: 0.0, yaw_rate: 0.8 },
  right: { vx: 0.25, vy: 0.0, yaw_rate: -0.8 },
  stop: { vx: 0.0, vy: 0.0, yaw_rate: 0.0 },
};

const ANGLE_LABEL = {
  0: '正面',
  90: '侧面',
  180: '背面',
};

const policy = {
  list: [],
  state: null,
  cmd: { vx: 0.0, vy: 0.0, yaw_rate: 0.0 },
  pushForce: 80,
  pushAngle: 0,
  stagedMetaFile: null,
  ws: null,
  wsRetry: 0,
  wsTimer: null,
};

const els = {
  select: $('policy-select'),
  load: $('policy-load'),
  uploadZone: $('policy-upload-zone'),
  onnxFile: $('policy-onnx-file'),
  metaFile: $('policy-meta-file'),
  uploadFile: $('policy-upload-file'),
  start: $('policy-start'),
  pause: $('policy-pause'),
  reset: $('policy-reset'),
  stop: $('policy-stop'),
  steps: $('policy-steps'),
  simTime: $('policy-sim-time'),
  baseZ: $('policy-base-z'),
  frame: $('policy-frame'),
  framePh: $('policy-frame-ph'),
  framePhText: $('policy-frame-ph-text'),
  hudPolicy: $('policy-hud-policy'),
  hudModel: $('policy-hud-model'),
  hudContacts: $('policy-hud-contacts'),
  hudRpy: $('policy-hud-rpy'),
  stageMeta: $('policy-stage-meta'),
  cmdMeta: $('policy-cmd-meta'),
  pad: $('policy-pad'),
  vx: $('policy-vx'),
  vxVal: $('policy-vx-val'),
  vy: $('policy-vy'),
  vyVal: $('policy-vy-val'),
  yaw: $('policy-yaw'),
  yawVal: $('policy-yaw-val'),
  pushMeta: $('policy-push-meta'),
  pushForce: $('policy-push-force'),
  pushForceVal: $('policy-push-force-val'),
  pushAngle: $('policy-push-angle'),
  push: $('policy-push'),
  pushStatus: $('policy-push-status'),
  chart: $('policy-chart'),
  exportBtn: $('policy-export'),
  exportAspect: $('policy-export-aspect'),
  getExportAspect: () => '16:9',
};

function renderPolicyList() {
  if (!els.select) return;
  const prev = els.select.value;
  els.select.textContent = '';

  if (!policy.list.length) {
    const o = el('option', null, 'policies/ 目录下暂无策略（可直接上传 .onnx）');
    o.value = '';
    els.select.appendChild(o);
    if (els.load) els.load.disabled = true;
    return;
  }

  policy.list.forEach((p) => {
    const spec = (p.obs_dim && p.action_dim)
      ? ' · ' + p.obs_dim + '→' + p.action_dim + (p.control_hz ? ' @ ' + p.control_hz + 'Hz' : '')
      : '';
    const o = el('option', null, (p.name || p.policy_id) + ' · ' + modelNameById(p.model_id) + spec);
    o.value = p.policy_id;
    els.select.appendChild(o);
  });

  if (prev && Array.prototype.some.call(els.select.options, (o) => o.value === prev)) {
    els.select.value = prev;
  } else if (policy.state && policy.state.policy_id
    && Array.prototype.some.call(els.select.options, (o) => o.value === policy.state.policy_id)) {
    els.select.value = policy.state.policy_id;
  }
  if (els.load) els.load.disabled = false;
}

export async function loadPolicyList() {
  try {
    const res = await api('/api/policy/list');
    policy.list = Array.isArray(res.policies) ? res.policies : [];
    renderPolicyList();
  } catch (err) {
    policy.list = [];
    renderPolicyList();
  }
}

function applyCommandReadout(cmd) {
  const vx = Number((cmd && cmd.vx) || 0);
  const vy = Number((cmd && cmd.vy) || 0);
  const yaw = Number((cmd && cmd.yaw_rate) || 0);
  policy.cmd = { vx, vy, yaw_rate: yaw };

  if (els.vx && els.vx.dataset.dragging !== '1') {
    els.vx.value = String(vx);
    setRangeFill(els.vx);
  }
  if (els.vxVal) els.vxVal.textContent = vx.toFixed(2) + ' m/s';

  if (els.vy && els.vy.dataset.dragging !== '1') {
    els.vy.value = String(vy);
    setRangeFill(els.vy);
  }
  if (els.vyVal) els.vyVal.textContent = vy.toFixed(2) + ' m/s';

  if (els.yaw && els.yaw.dataset.dragging !== '1') {
    els.yaw.value = String(yaw);
    setRangeFill(els.yaw);
  }
  if (els.yawVal) els.yawVal.textContent = yaw.toFixed(2) + ' rad/s';

  if (els.cmdMeta) {
    els.cmdMeta.textContent = 'vx ' + vx.toFixed(2) + ' · vy ' + vy.toFixed(2) + ' · yaw ' + yaw.toFixed(2);
  }
}

function applyPushInfo(lastPush) {
  if (!lastPush) {
    if (els.pushMeta) els.pushMeta.textContent = '最近一次冲击：—';
    if (els.pushStatus) els.pushStatus.textContent = '尚未施加冲击';
    return;
  }
  const f = Number(lastPush.force_n);
  const deg = Number(lastPush.angle_deg !== undefined ? lastPush.angle_deg : lastPush.direction_deg);
  const t = Number(lastPush.t);
  const fStr = Number.isFinite(f) ? f.toFixed(0) + ' N' : '—';
  const dirStr = ANGLE_LABEL[deg] || (Number.isFinite(deg) ? deg.toFixed(0) + '°' : '—');
  const tStr = Number.isFinite(t) ? ' @ t=' + t.toFixed(2) + 's' : '';
  if (els.pushMeta) els.pushMeta.textContent = '最近：' + fStr + ' · ' + dirStr;
  if (els.pushStatus) els.pushStatus.textContent = '已施加外力脉冲 ' + fStr + '（' + dirStr + '）' + tStr;
}

function applyPolicyState(state) {
  if (!state || typeof state !== 'object') return;
  policy.state = state;

  const loaded = !!state.policy_id;
  const running = !!state.running;
  const paused = !!state.paused;

  let runDot = 'dot-idle';
  let runText = '未加载策略';
  if (running && !paused) { runDot = 'dot-live'; runText = '闭环运行中'; }
  else if (running && paused) { runDot = 'dot-warn'; runText = '已暂停'; }
  else if (loaded) { runDot = 'dot-ok'; runText = '已加载 · 待启动'; }
  setChip('policy-run-chip', 'policy-run-text', runDot, runText);

  if (els.start) {
    els.start.disabled = !loaded || (running && !paused);
    els.start.textContent = (running && paused) ? '继续运行' : '启动策略';
  }
  if (els.pause) els.pause.disabled = !loaded || !running || paused;
  if (els.reset) els.reset.disabled = !loaded;
  if (els.stop) els.stop.disabled = !loaded || !running;
  if (els.push) els.push.disabled = !loaded || !running || paused;
  if (els.exportBtn) els.exportBtn.disabled = !loaded;

  if (els.steps) els.steps.textContent = String(state.step_count || 0);
  if (els.simTime) {
    const st = Number(state.sim_time);
    els.simTime.textContent = (Number.isFinite(st) ? st.toFixed(2) : '0.00') + ' s';
  }

  const z = Number(state.base_z);
  if (els.baseZ) els.baseZ.textContent = Number.isFinite(z) ? z.toFixed(2) + ' m' : '— m';

  let poseDot = 'dot-idle';
  let poseText = loaded ? '待机' : '—';
  if (state.finite === false) { poseDot = 'dot-err'; poseText = '数值发散'; }
  else if (state.fell) { poseDot = 'dot-warn'; poseText = '已摔倒'; }
  else if (running) { poseDot = 'dot-ok'; poseText = '真重力平衡中'; }
  setChip('policy-pose-chip', 'policy-pose-text', poseDot, poseText);

  if (els.hudPolicy) {
    const hit = policy.list.find((p) => p.policy_id === state.policy_id);
    els.hudPolicy.textContent = loaded ? ('策略 ' + ((hit && hit.name) || state.policy_id)) : '策略 —';
  }
  if (els.hudModel) {
    els.hudModel.textContent = state.model_id ? modelNameById(state.model_id) : '机型 —';
  }

  const fc = Array.isArray(state.foot_contacts) ? state.foot_contacts : [false, false];
  if (els.hudContacts) {
    els.hudContacts.textContent = '足底接触 L ' + (fc[0] ? '●' : '○') + ' · R ' + (fc[1] ? '●' : '○');
  }

  const rpy = Array.isArray(state.base_rpy) ? state.base_rpy : [];
  if (els.hudRpy) {
    els.hudRpy.textContent = rpy.length >= 3
      ? 'R ' + Number(rpy[0]).toFixed(2) + ' · P ' + Number(rpy[1]).toFixed(2) + ' · Y ' + Number(rpy[2]).toFixed(2)
      : 'RPY —';
  }

  if (els.stageMeta) {
    els.stageMeta.textContent = loaded
      ? (state.policy_id + ' · ' + (running ? (paused ? '暂停' : '闭环步进') : '已就绪'))
      : '—';
  }

  if (state.cmd_vel) applyCommandReadout(state.cmd_vel);
  applyPushInfo(state.last_push || null);
  drawPolicyChart(state.history || null);
}

/* ───────────────────────── 原生双通道遥测曲线 ───────────────────────── */

function drawPolicyChart(history) {
  const canvas = els.chart;
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const cssW = canvas.clientWidth || 640;
  const cssH = canvas.clientHeight || 220;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  ctx.save();
  ctx.scale(dpr, dpr);

  const W = cssW;
  const H = cssH;
  ctx.fillStyle = '#09090b';
  ctx.fillRect(0, 0, W, H);

  const padL = 38;
  const padR = 38;
  const padT = 14;
  const padB = 12;
  const splitY = Math.round(H * 0.7);
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, splitY - padT - 10);

  // 背景网格
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const y = padT + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
  }

  // 分隔线
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
  ctx.beginPath();
  ctx.moveTo(padL, splitY);
  ctx.lineTo(W - padR, splitY);
  ctx.stroke();

  const tArr = history && Array.isArray(history.t) ? history.t : [];
  const zArr = history && Array.isArray(history.base_z) ? history.base_z : [];
  const pArr = history && Array.isArray(history.pitch) ? history.pitch : [];
  const rArr = history && Array.isArray(history.roll) ? history.roll : [];
  const lcArr = history && Array.isArray(history.left_contact) ? history.left_contact : [];
  const rcArr = history && Array.isArray(history.right_contact) ? history.right_contact : [];

  const n = Math.min(tArr.length, zArr.length);
  if (n < 2) {
    ctx.fillStyle = '#6F7C8E';
    ctx.font = '12px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('启动策略闭环后，此处绘制质心高度 / 倾角 / 足底接触曲线', W / 2, padT + plotH / 2);
    ctx.restore();
    return;
  }

  let zMin = 0.2;
  let zMax = 1.15;
  for (let i = 0; i < n; i += 1) {
    const zv = Number(zArr[i]);
    if (Number.isFinite(zv)) {
      if (zv - 0.08 < zMin) zMin = zv - 0.08;
      if (zv + 0.08 > zMax) zMax = zv + 0.08;
    }
  }
  const zSpan = Math.max(0.2, zMax - zMin);

  let angAbs = 0.6;
  for (let i = 0; i < n; i += 1) {
    const pv = Math.abs(Number(pArr[i]) || 0);
    const rv = Math.abs(Number(rArr[i]) || 0);
    if (pv * 1.15 > angAbs) angAbs = pv * 1.15;
    if (rv * 1.15 > angAbs) angAbs = rv * 1.15;
  }
  angAbs = Math.min(Math.PI, Math.max(0.4, angAbs));

  const xOf = (idx) => padL + (idx / (n - 1)) * plotW;
  const yOfZ = (v) => padT + plotH - ((v - zMin) / zSpan) * plotH;
  const yOfAng = (v) => padT + plotH * 0.5 - (v / angAbs) * (plotH * 0.46);

  // 左轴（base_z）和右轴（rad）刻度
  ctx.fillStyle = '#14b8a6';
  ctx.font = '10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(zMax.toFixed(2), padL - 5, padT + 8);
  ctx.fillText(zMin.toFixed(2), padL - 5, padT + plotH);

  ctx.fillStyle = '#a1a1aa';
  ctx.textAlign = 'left';
  ctx.fillText('+' + angAbs.toFixed(1), W - padR + 5, padT + 8);
  ctx.fillText('-' + angAbs.toFixed(1), W - padR + 5, padT + plotH);

  // base_z 渐变面积 + 曲线
  ctx.beginPath();
  for (let i = 0; i < n; i += 1) {
    const x = xOf(i);
    const y = yOfZ(Number(zArr[i]) || 0);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = '#14b8a6';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.lineTo(xOf(n - 1), padT + plotH);
  ctx.lineTo(xOf(0), padT + plotH);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  grad.addColorStop(0, 'rgba(20, 184, 166, 0.22)');
  grad.addColorStop(1, 'rgba(20, 184, 166, 0.0)');
  ctx.fillStyle = grad;
  ctx.fill();

  // pitch 曲线
  if (pArr.length >= n) {
    ctx.beginPath();
    for (let i = 0; i < n; i += 1) {
      const x = xOf(i);
      const y = yOfAng(Number(pArr[i]) || 0);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // roll 曲线
  if (rArr.length >= n) {
    ctx.beginPath();
    for (let i = 0; i < n; i += 1) {
      const x = xOf(i);
      const y = yOfAng(Number(rArr[i]) || 0);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#93c5fd';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // 下通道：左右足底接触脉冲带
  const laneTop = splitY + 8;
  const laneAvail = Math.max(24, H - padB - laneTop);
  const laneH = Math.max(8, Math.floor((laneAvail - 6) / 2));
  const stepW = Math.max(1.5, plotW / Math.max(1, n - 1));

  ctx.fillStyle = '#71717a';
  ctx.font = '10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'right';
  ctx.fillText('L', padL - 6, laneTop + laneH - 1);
  ctx.fillText('R', padL - 6, laneTop + laneH + 6 + laneH - 1);

  ctx.fillStyle = 'rgba(255, 255, 255, 0.04)';
  ctx.fillRect(padL, laneTop, plotW, laneH);
  ctx.fillRect(padL, laneTop + laneH + 6, plotW, laneH);

  for (let i = 0; i < n; i += 1) {
    const x = xOf(i) - stepW * 0.5;
    if (Number(lcArr[i]) > 0.5) {
      ctx.fillStyle = '#22c55e';
      ctx.fillRect(Math.max(padL, x), laneTop, stepW, laneH);
    }
    if (Number(rcArr[i]) > 0.5) {
      ctx.fillStyle = '#c4b5fd';
      ctx.fillRect(Math.max(padL, x), laneTop + laneH + 6, stepW, laneH);
    }
  }

  ctx.restore();
}

/* ───────────────────────── 操作与上传 ───────────────────────── */

async function loadSelectedPolicy() {
  const pid = els.select ? els.select.value : '';
  if (!pid) {
    toast('warn', '没有可加载的预置策略', '可拖入自定义 .onnx 策略文件');
    return;
  }
  els.load.disabled = true;
  els.load.classList.add('is-busy');
  try {
    const state = await postJSON('/api/policy/load', { policy_id: pid });
    applyPolicyState(state);
    connectPolicyWs();
    toast('ok', '已加载策略：' + pid, '真重力 -9.81 m/s² 闭环环境已就绪');
  } catch (err) {
    toast('err', '加载策略失败', err.message);
  } finally {
    els.load.disabled = false;
    els.load.classList.remove('is-busy');
  }
}

async function uploadPolicyFiles(onnxFile, metaFile) {
  if (!onnxFile) return;
  const fd = new FormData();
  fd.append('onnx_file', onnxFile, onnxFile.name);
  if (metaFile) fd.append('meta_file', metaFile, metaFile.name);

  if (els.uploadFile) {
    els.uploadFile.textContent = '正在上传 ' + onnxFile.name + '…';
  }
  try {
    const state = await api('/api/policy/upload', { method: 'POST', body: fd });
    if (els.uploadZone) els.uploadZone.classList.add('has-file');
    if (els.uploadFile) {
      els.uploadFile.textContent = onnxFile.name + (metaFile ? ' + ' + metaFile.name : '');
    }
    policy.stagedMetaFile = null;
    if (els.onnxFile) els.onnxFile.value = '';
    if (els.metaFile) els.metaFile.value = '';
    await loadPolicyList();
    applyPolicyState(state);
    connectPolicyWs();
    toast('ok', '自定义 ONNX 策略已加载', state.policy_id || onnxFile.name);
  } catch (err) {
    if (els.uploadFile) els.uploadFile.textContent = '.onnx（必选）+ meta.json（可选）';
    toast('err', '上传策略失败', err.message);
  }
}

async function policyAction(endpoint, label) {
  try {
    const state = await postJSON(endpoint, {});
    applyPolicyState(state);
    if (state && state.running) connectPolicyWs();
    else if (endpoint === '/api/policy/stop') disconnectPolicyWs();
    if (label) toast('info', label);
  } catch (err) {
    toast('err', '策略控制失败', err.message);
  }
}

const pushCommand = throttle(async () => {
  try {
    const res = await postJSON('/api/policy/command', policy.cmd);
    if (res && res.cmd_vel) applyCommandReadout(res.cmd_vel);
  } catch (err) {
    toast('err', '速度指令下发失败', err.message);
  }
}, 80);

function setCommandAndPush(cmd) {
  applyCommandReadout(cmd);
  pushCommand();
}

async function triggerPush() {
  if (!els.push) return;
  els.push.disabled = true;
  try {
    const state = await postJSON('/api/policy/push', {
      force_n: policy.pushForce,
      direction_deg: policy.pushAngle,
      duration_s: 0.15,
    });
    applyPolicyState(state);
    toast('info', '已施加外力冲击', policy.pushForce + ' N · ' + (ANGLE_LABEL[policy.pushAngle] || policy.pushAngle + '°'));
  } catch (err) {
    toast('err', '施加冲击失败', err.message);
  } finally {
    if (policy.state && policy.state.running && !policy.state.paused) {
      els.push.disabled = false;
    }
  }
}

/* ───────────────────────── /ws/policy 实时流 ───────────────────────── */

function connectPolicyWs() {
  if (policy.ws && (policy.ws.readyState === 0 || policy.ws.readyState === 1)) return;
  if (app.activeView !== 'policy') return;
  if (!policy.state || !policy.state.policy_id) return;

  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  let ws;
  try {
    ws = new WebSocket(proto + '://' + location.host + '/ws/policy');
  } catch (err) {
    return;
  }
  policy.ws = ws;

  ws.onmessage = (evt) => {
    let msg;
    try { msg = JSON.parse(evt.data); } catch (e) { return; }
    if (!msg || msg.type !== 'policy_frame') return;
    onPolicyFrame(msg);
  };
  ws.onclose = () => {
    policy.ws = null;
    if (app.activeView === 'policy' && policy.state && policy.state.running && policy.wsRetry < 5) {
      policy.wsRetry += 1;
      policy.wsTimer = setTimeout(connectPolicyWs, 1200);
    }
  };
  ws.onerror = () => {};
  ws.onopen = () => { policy.wsRetry = 0; };
}

function disconnectPolicyWs() {
  if (policy.wsTimer) { clearTimeout(policy.wsTimer); policy.wsTimer = null; }
  if (policy.ws) {
    const ws = policy.ws;
    policy.ws = null;
    ws.onclose = null;
    try { ws.close(); } catch (e) { /* noop */ }
  }
  policy.wsRetry = 0;
}

function onPolicyFrame(msg) {
  if (msg.frame_jpeg && els.frame) {
    els.frame.src = 'data:image/jpeg;base64,' + msg.frame_jpeg;
    els.frame.hidden = false;
    if (els.framePh) els.framePh.hidden = true;
  }
  if (msg.state) applyPolicyState(msg.state);
}

async function loadPolicyState() {
  try {
    const state = await api('/api/policy/state');
    applyPolicyState(state);
    if (state && state.policy_id && app.activeView === 'policy') connectPolicyWs();
    return state;
  } catch (err) {
    drawPolicyChart(null);
    return null;
  }
}

export function onPolicyEnter() {
  loadPolicyList();
  loadPolicyState();
}

export function onPolicyLeave() {
  disconnectPolicyWs();
}

export function initPolicy() {
  if (els.load) els.load.addEventListener('click', loadSelectedPolicy);

  if (els.uploadZone && els.onnxFile) {
    els.uploadZone.addEventListener('click', () => els.onnxFile.click());
    els.uploadZone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.onnxFile.click(); }
    });
    ['dragenter', 'dragover'].forEach((ev) => {
      els.uploadZone.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.uploadZone.classList.add('is-drag');
      });
    });
    ['dragleave', 'drop'].forEach((ev) => {
      els.uploadZone.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.uploadZone.classList.remove('is-drag');
      });
    });
    els.uploadZone.addEventListener('drop', (e) => {
      const files = Array.from((e.dataTransfer && e.dataTransfer.files) || []);
      if (!files.length) return;
      const onnx = files.find((f) => /\.onnx$/i.test(f.name));
      const meta = files.find((f) => /\.json$/i.test(f.name));
      if (meta) policy.stagedMetaFile = meta;
      if (onnx) {
        uploadPolicyFiles(onnx, meta || policy.stagedMetaFile);
      } else if (meta) {
        if (els.uploadFile) els.uploadFile.textContent = '已暂存 ' + meta.name + '，请再拖入 .onnx';
        toast('info', '已暂存元数据文件', meta.name);
      } else {
        toast('warn', '不支持的文件类型', '请拖入 .onnx 策略文件与可选 .json 配置');
      }
    });
  }

  if (els.onnxFile) {
    els.onnxFile.addEventListener('change', () => {
      const onnx = els.onnxFile.files && els.onnxFile.files[0];
      const meta = (els.metaFile && els.metaFile.files && els.metaFile.files[0]) || policy.stagedMetaFile;
      if (onnx) uploadPolicyFiles(onnx, meta);
    });
  }
  if (els.metaFile) {
    els.metaFile.addEventListener('change', () => {
      const meta = els.metaFile.files && els.metaFile.files[0];
      if (meta) {
        policy.stagedMetaFile = meta;
        if (els.uploadFile) els.uploadFile.textContent = '已暂存 ' + meta.name + '，请选择 .onnx';
      }
    });
  }

  if (els.start) els.start.addEventListener('click', () => policyAction('/api/policy/start', '策略闭环已启动'));
  if (els.pause) els.pause.addEventListener('click', () => policyAction('/api/policy/pause', '策略已暂停'));
  if (els.reset) els.reset.addEventListener('click', () => policyAction('/api/policy/reset', '已重置初始站姿'));
  if (els.stop) els.stop.addEventListener('click', () => policyAction('/api/policy/stop', '策略已停止'));

  if (els.pad) {
    els.pad.querySelectorAll('.cmd-btn').forEach((b) => {
      b.addEventListener('click', () => {
        const preset = CMD_PRESETS[b.dataset.cmd];
        if (preset) setCommandAndPush(preset);
      });
    });
  }

  bindRange(els.vx, (v) => {
    policy.cmd.vx = v;
    if (els.vxVal) els.vxVal.textContent = v.toFixed(2) + ' m/s';
    if (els.cmdMeta) {
      els.cmdMeta.textContent = 'vx ' + v.toFixed(2) + ' · vy ' + policy.cmd.vy.toFixed(2) + ' · yaw ' + policy.cmd.yaw_rate.toFixed(2);
    }
    pushCommand();
  });
  bindRange(els.vy, (v) => {
    policy.cmd.vy = v;
    if (els.vyVal) els.vyVal.textContent = v.toFixed(2) + ' m/s';
    if (els.cmdMeta) {
      els.cmdMeta.textContent = 'vx ' + policy.cmd.vx.toFixed(2) + ' · vy ' + v.toFixed(2) + ' · yaw ' + policy.cmd.yaw_rate.toFixed(2);
    }
    pushCommand();
  });
  bindRange(els.yaw, (v) => {
    policy.cmd.yaw_rate = v;
    if (els.yawVal) els.yawVal.textContent = v.toFixed(2) + ' rad/s';
    if (els.cmdMeta) {
      els.cmdMeta.textContent = 'vx ' + policy.cmd.vx.toFixed(2) + ' · vy ' + policy.cmd.vy.toFixed(2) + ' · yaw ' + v.toFixed(2);
    }
    pushCommand();
  });

  bindRange(els.pushForce, (v) => {
    policy.pushForce = v;
    if (els.pushForceVal) els.pushForceVal.textContent = Math.round(v) + ' N';
  });

  if (els.pushAngle) {
    els.pushAngle.querySelectorAll('.seg-btn').forEach((b) => {
      b.addEventListener('click', () => {
        policy.pushAngle = Number(b.dataset.angle) || 0;
        setSegActive(els.pushAngle, 'angle', String(b.dataset.angle));
      });
    });
  }

  if (els.push) els.push.addEventListener('click', triggerPush);
  els.getExportAspect = bindAspectSeg(els.exportAspect, '16:9');
  if (els.exportBtn) {
    els.exportBtn.addEventListener('click', () => {
      const studioVisual = app.getStudioVisual ? app.getStudioVisual() : null;
      requestExport(
        '/api/policy/export_mp4',
        {
          duration_sec: 5.0,
          fps: 24,
          aspect_ratio: els.getExportAspect(),
          camera_mode: 'tracking',
          visual_preset: studioVisual ? studioVisual.visual_preset : null,
          color_scheme: studioVisual ? studioVisual.color_scheme : null,
          material_override: studioVisual ? studioVisual.material_override : null,
          reveal_finder: false,
        },
        'policy',
        'Sim2Sim 演示视频'
      );
    });
  }

  bindExportBar('policy');
  applyCommandReadout(policy.cmd);
  drawPolicyChart(null);
}
