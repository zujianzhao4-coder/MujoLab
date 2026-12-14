/* 摄像头手部模仿：诚实状态、权限引导、滤波手感、20 轴关节遥测与路线 A 桌面抓方块互动 */

const V = new URL(import.meta.url).search;
const {
  $, el, api, postJSON, toast, app, setChip, setSegActive, setRangeFill,
  debounce, clamp01, bindExportBar, requestExport, bindAspectSeg,
} = await import('./core.js' + V);

const HAND_MODEL_LABELS = {
  robotera_xhand_right: 'XHAND1 Pro-U 右手',
  robotera_xhand_left: 'XHAND1 Pro-U 左手',
  shadow_hand: 'Shadow Dexterous Hand',
};

const AXIS_ORDER = [
  'thumb.mcp0', 'thumb.mcp1', 'thumb.pip',
  'index.mcp0', 'index.mcp1', 'index.pip', 'index.dip',
  'mid.mcp0', 'mid.mcp1', 'mid.pip', 'mid.dip',
  'ring.mcp0', 'ring.mcp1', 'ring.pip', 'ring.dip',
  'pinky.mcp0', 'pinky.mcp1', 'pinky.pip', 'pinky.dip',
  'palm',
];

const FINGER_LABEL = { thumb: '拇指', index: '食指', mid: '中指', ring: '无名指', pinky: '小指', palm: '掌' };
const SEG_LABEL = { mcp0: '侧摆', mcp1: '屈曲', pip: '近节', dip: '远节' };
const FILTER_PRESET_LABELS = { smooth: '顺滑', balanced: '平衡', fast: '疾速' };

function axisLabel(axis) {
  const parts = String(axis).split('.');
  if (parts.length === 1) return FINGER_LABEL[parts[0]] || axis;
  const finger = FINGER_LABEL[parts[0]] || parts[0];
  const seg = SEG_LABEL[parts[1]] || parts[1];
  return finger + ' ' + seg;
}

const hand = {
  running: false,
  mode: 'idle',
  cameraOk: false,
  requestedMode: 'camera',
  modelId: 'robotera_xhand_right',
  smoothing: 0.45,
  filterPreset: 'balanced',
  mirror: true,
  graspScene: false,
  graspContacts: 0,
  auth: null,
  cameras: [],
  ws: null,
  wsRetry: 0,
  wsTimer: null,
  frames: 0,
  fpsStamp: 0,
  fps: 0,
  bannerDismissed: false,
  failure: null,
  teleAxes: '',
  teleRows: {},
  browserStream: null,
  browserTimer: null,
};

const els = {
  model: $('hand-model'),
  cameraSelect: $('hand-camera-select'),
  cameraRefresh: $('hand-camera-refresh'),
  smoothing: $('hand-smoothing'),
  smoothingVal: $('hand-smoothing-val'),
  filterPreset: $('hand-filter-preset'),
  mirror: $('hand-mirror'),
  mode: $('hand-mode'),
  start: $('hand-start'),
  stop: $('hand-stop'),
  calibrate: $('hand-calibrate'),
  calibReset: $('hand-calib-reset'),
  launch3d: $('hand-launch3d'),
  graspToggle: $('hand-grasp-toggle'),
  graspContacts: $('hand-grasp-contacts'),
  graspReset: $('hand-grasp-reset'),
  exportMp4: $('hand-export-mp4'),
  exportAspect: $('hand-export-aspect'),
  getExportAspect: () => '16:9',
  gesture: $('hand-gesture'),
  gesturePh: $('hand-gesture-ph'),
  hand3d: $('hand-3d'),
  hand3dPh: $('hand-3d-ph'),
};

function fillHandModels(list, current) {
  const host = els.model;
  if (!host) return;
  host.textContent = '';
  (list || []).forEach((id) => {
    const o = el('option', null, HAND_MODEL_LABELS[id] || id);
    o.value = id;
    host.appendChild(o);
  });
  if (current && (list || []).indexOf(current) !== -1) host.value = current;
}

/* 严格诚实的状态：只根据后端 status.mode / running / camera_ok 渲染 */
function handTruth(status) {
  const running = !!(status && status.running);
  const mode = String((status && status.mode) || 'idle');
  const cameraOk = !!(status && status.camera_ok);

  if (running && mode === 'camera' && cameraOk) {
    return { key: 'camera', chip: '摄像头跟随中', dot: 'dot-ok', vpMode: '模式 摄像头', cls: 'is-ok', src: '摄像头 · 真实画面' };
  }
  if (running && mode === 'browser') {
    return { key: 'browser', chip: '浏览器摄像头跟随中', dot: 'dot-ok', vpMode: '模式 浏览器摄像头', cls: 'is-ok', src: '浏览器摄像头 · 真实画面' };
  }
  if (running && mode === 'simulated') {
    return { key: 'simulated', chip: '模拟手势演示中', dot: 'dot-warn', vpMode: '模式 模拟手势', cls: 'is-warn', src: '模拟手势 · 合成骨架' };
  }
  if (running && mode === 'camera' && !cameraOk) {
    return { key: 'degraded', chip: '摄像头未就绪', dot: 'dot-warn', vpMode: '模式 摄像头（未就绪）', cls: 'is-warn', src: '摄像头 · 画面未就绪' };
  }
  if (mode === 'error') {
    return { key: 'error', chip: '摄像头打开失败', dot: 'dot-err', vpMode: '模式 —', cls: 'is-err', src: '摄像头打开失败' };
  }
  return { key: 'idle', chip: '未启动', dot: 'dot-idle', vpMode: '模式 —', cls: '', src: '未启动' };
}

function renderHandTruth() {
  const truth = handTruth({
    running: hand.running,
    mode: hand.mode,
    camera_ok: hand.cameraOk,
  });
  setChip('hand-chip', 'hand-chip-text', truth.dot, truth.chip);
  const modeChip = $('vp-mode');
  if (modeChip) {
    modeChip.textContent = truth.vpMode;
    modeChip.className = 'vp-chip' + (truth.cls ? ' ' + truth.cls : '');
  }
  const srcTag = $('vp-src-tag');
  if (srcTag) srcTag.textContent = truth.src;
  return truth;
}

function renderAuthChip() {
  const auth = hand.auth;
  if (!auth) {
    setChip('hand-auth-chip', 'hand-auth-text', 'dot-idle', '权限未知');
    return;
  }
  const status = Number(auth.status);
  let dot = 'dot-idle';
  if (status === 3) dot = 'dot-ok';
  else if (status === 0) dot = 'dot-warn';
  else if (status === 1 || status === 2) dot = 'dot-err';
  setChip('hand-auth-chip', 'hand-auth-text', dot, '摄像头权限：' + (auth.label_zh || auth.name || '未知'));
}

function updateGraspUI(enabled, contacts) {
  if (typeof enabled === 'boolean') {
    hand.graspScene = enabled;
    if (els.graspToggle) els.graspToggle.checked = enabled;
  }
  const count = Number(contacts);
  if (Number.isFinite(count)) hand.graspContacts = Math.max(0, Math.round(count));

  const chip = els.graspContacts;
  if (!chip) return;
  const dot = chip.querySelector('.dot');
  const label = chip.querySelector('span');
  if (dot) {
    dot.className = 'dot ' + (
      hand.graspContacts > 0 ? 'dot-ok' : (hand.graspScene ? 'dot-live' : 'dot-idle')
    );
  }
  if (label) label.textContent = '物理接触 ' + hand.graspContacts;
}

function showBanner(reason, title, force) {
  if (hand.bannerDismissed && !force) return;
  const why = reason || '摄像头可能被占用、未授权，或系统未开放相机权限。';
  const head = title || '摄像头未能开启';
  hand.failure = { reason: why, title: head };
  $('hand-banner-title').textContent = head;
  $('hand-banner-reason').textContent = why;
  $('hand-banner').hidden = false;
}

function hideBanner() {
  hand.failure = null;
  $('hand-banner').hidden = true;
}

function applyHandStatus(status) {
  if (!status || typeof status !== 'object') return;
  hand.running = !!status.running;
  hand.mode = status.mode || 'idle';
  hand.cameraOk = !!status.camera_ok;
  if (status.requested_mode) hand.requestedMode = status.requested_mode;

  if (status.model_id) {
    hand.modelId = status.model_id;
    if (els.model && els.model.value !== status.model_id) els.model.value = status.model_id;
    const tag = $('vp-model-tag');
    if (tag) tag.textContent = HAND_MODEL_LABELS[status.model_id] || status.model_id;
  }
  if (status.config && typeof status.config.smoothing === 'number') {
    hand.smoothing = status.config.smoothing;
    els.smoothing.value = String(status.config.smoothing);
    els.smoothingVal.textContent = status.config.smoothing.toFixed(2);
    setRangeFill(els.smoothing);
  }
  if (status.config && typeof status.config.filter_preset === 'string') {
    hand.filterPreset = status.config.filter_preset;
    setSegActive(els.filterPreset, 'preset', hand.filterPreset);
  }
  if (status.config && typeof status.config.mirror === 'boolean') {
    hand.mirror = status.config.mirror;
    if (els.mirror) els.mirror.checked = hand.mirror;
  }
  if (Array.isArray(status.hand_models)) fillHandModels(status.hand_models, status.model_id);

  if (typeof status.grasp_scene === 'boolean' || status.grasp_contacts !== undefined) {
    updateGraspUI(
      typeof status.grasp_scene === 'boolean' ? status.grasp_scene : hand.graspScene,
      status.grasp_contacts !== undefined ? status.grasp_contacts : hand.graspContacts
    );
  }

  const truth = renderHandTruth();

  if (truth.key === 'error') {
    showBanner(status.reason || status.error || '', '摄像头未能开启');
  } else if (truth.key === 'simulated'
    && hand.requestedMode !== 'simulated' && hand.requestedMode !== 'auto') {
    showBanner(status.reason || '', '摄像头不可用，当前为模拟手势演示');
  } else if (truth.key === 'degraded') {
    showBanner(status.reason || status.error || '', '摄像头画面未就绪');
  } else if (truth.key === 'camera' || truth.key === 'browser'
    || (truth.key === 'simulated' && (hand.requestedMode === 'simulated' || hand.requestedMode === 'auto'))) {
    hideBanner();
  } else if (!hand.running) {
    if (hand.failure) {
      showBanner(hand.failure.reason, hand.failure.title, true);
    } else {
      hideBanner();
    }
  }

  const cal = status.calibration || {};
  const calChip = $('vp-calib');
  if (calChip) {
    calChip.textContent = cal.captured ? '标定 已采集' : '标定 未采集';
    calChip.className = 'vp-chip' + (cal.captured ? ' is-ok' : '');
  }

  els.start.disabled = hand.running;
  els.stop.disabled = !hand.running;
}

async function refreshHandStatus() {
  try {
    const status = await api('/api/hand/status');
    applyHandStatus(status);
    if (hand.running && app.activeView === 'hand') connectWs();
  } catch (err) {
    toast('err', '读取手部状态失败', err.message);
  }
}

async function loadHandCameras() {
  const host = els.cameraSelect;
  if (!host) return;
  const prev = host.value;
  try {
    const data = await api('/api/hand/cameras');
    hand.cameras = Array.isArray(data.cameras) ? data.cameras : [];
    hand.auth = data.auth || null;

    host.textContent = '';
    const auto = el('option', null, '自动选择内置摄像头（不唤醒 iPhone）');
    auto.value = '';
    host.appendChild(auto);
    hand.cameras.forEach((c) => {
      const tag = c.tag_zh || (c.kind === 'builtin' ? '[内置]'
        : c.kind === 'continuity' ? '[手机 · 连续互通/USB]'
          : '[外接]');
      const o = el('option', null, (c.name || ('摄像头 #' + c.index)) + ' ' + tag);
      o.value = String(c.index);
      o.dataset.uid = c.unique_id || '';
      host.appendChild(o);
    });
    if (prev && Array.prototype.some.call(host.options, (o) => o.value === prev)) {
      host.value = prev;
    } else if (hand.running && data.selected_unique_id) {
      const matched = Array.prototype.find.call(host.options, (o) => o.dataset.uid === data.selected_unique_id);
      host.value = matched ? matched.value : '';
    } else {
      host.value = '';
    }
    renderAuthChip();
  } catch (err) {
    host.textContent = '';
    const auto = el('option', null, '自动选择内置摄像头（不唤醒 iPhone）');
    auto.value = '';
    host.appendChild(auto);
    hand.auth = null;
    renderAuthChip();
    toast('err', '摄像头设备列表读取失败', err.message);
  }
}

function stopBrowserCamera() {
  if (hand.browserTimer) {
    clearInterval(hand.browserTimer);
    hand.browserTimer = null;
  }
  if (hand.browserStream) {
    try {
      hand.browserStream.getTracks().forEach((t) => t.stop());
    } catch (e) { /* noop */ }
    hand.browserStream = null;
  }
}

function selectedCameraPayload() {
  const camRaw = els.cameraSelect ? els.cameraSelect.value : '';
  if (camRaw === '') return { camera_index: null, camera_unique_id: null };
  const opt = els.cameraSelect.selectedOptions && els.cameraSelect.selectedOptions[0];
  return {
    camera_index: Number(camRaw),
    camera_unique_id: (opt && opt.dataset && opt.dataset.uid) ? opt.dataset.uid : null,
  };
}

async function startOrSwitchHand(mode, endpoint) {
  const useMode = mode || hand.requestedMode;
  stopBrowserCamera();
  hand.bannerDismissed = false;
  hand.failure = null;
  els.start.disabled = true;
  els.start.classList.add('is-busy');
  els.start.textContent = endpoint === '/api/hand/switch' ? '切换中…' : '启动中…';

  const camSel = selectedCameraPayload();
  const body = {
    mode: useMode,
    model_id: els.model.value || undefined,
    smoothing: Number(els.smoothing.value),
    filter_preset: hand.filterPreset,
    mirror: els.mirror ? !!els.mirror.checked : hand.mirror,
    camera_index: camSel.camera_index,
    camera_unique_id: camSel.camera_unique_id,
  };

  try {
    const res = await postJSON(endpoint || '/api/hand/start', body);
    const status = res.status || {};
    applyHandStatus(status);
    const truth = handTruth(status);

    if (truth.key === 'camera') {
      hideBanner();
      toast('ok', endpoint === '/api/hand/switch' ? '已切换摄像头' : '已开启摄像头跟随',
        status.camera_name ? '设备：' + status.camera_name : (status.reason || ''));
      connectWs();
    } else if (truth.key === 'browser') {
      hideBanner();
      toast('ok', '浏览器摄像头跟随中');
      connectWs();
    } else if (truth.key === 'simulated' && useMode === 'simulated') {
      hideBanner();
      toast('ok', '模拟手势演示模式已开启', status.reason || '');
      connectWs();
    } else {
      const reason = res.detail || status.error || status.reason || '摄像头不可用';
      showBanner(reason, useMode === 'simulated' ? '模拟手势演示未能启动' : '摄像头未能开启', true);
      toast('err', useMode === 'simulated' ? '模拟手势启动失败' : '摄像头开启失败', reason);
      if (status.running) connectWs();
    }
  } catch (err) {
    els.start.disabled = false;
    showBanner(err.message, '摄像头未能开启', true);
    toast('err', '开启跟随失败', err.message);
    try {
      await refreshHandStatus();
    } catch (e) { /* 横幅已保留真实原因 */ }
  } finally {
    els.start.classList.remove('is-busy');
    els.start.textContent = '开启跟随';
  }
}

async function startHand(mode) {
  return startOrSwitchHand(mode, '/api/hand/start');
}

async function switchHandCamera() {
  if (hand.requestedMode === 'simulated') {
    setSegActive(els.mode, 'mode', 'camera');
    hand.requestedMode = 'camera';
  }
  return startOrSwitchHand('camera', '/api/hand/switch');
}

async function stopHand() {
  stopBrowserCamera();
  els.stop.disabled = true;
  try {
    const res = await postJSON('/api/hand/stop', {});
    hand.failure = null;
    applyHandStatus(res.status);
    disconnectWs();
    clearFrames();
    toast('info', '已停止跟随');
  } catch (err) {
    els.stop.disabled = false;
    toast('err', '停止失败', err.message);
  }
}

function clearFrames() {
  els.gesture.hidden = true;
  els.gesture.removeAttribute('src');
  els.gesturePh.hidden = false;
  els.hand3d.hidden = true;
  els.hand3d.removeAttribute('src');
  els.hand3dPh.hidden = false;
  $('vp-fps').textContent = '-- FPS';
  $('telemetry-meta').textContent = '—';
  hand.running = false;
  hand.mode = 'idle';
  hand.cameraOk = false;
  renderHandTruth();
}

async function calibrateHand() {
  els.calibrate.disabled = true;
  try {
    const res = await postJSON('/api/hand/calibrate', {});
    if (res.ok) {
      toast('ok', '开手标定完成', '使用 ' + (res.frames_used || 0) + ' 帧基准');
    } else {
      toast('warn', res.message || '尚未采集到开手帧');
    }
    await refreshHandStatus();
  } catch (err) {
    toast('err', '标定失败', err.message);
  } finally {
    els.calibrate.disabled = false;
  }
}

async function resetCalibration() {
  try {
    const res = await postJSON('/api/hand/calibrate', { reset: true });
    toast('info', '标定已重置');
    if (res.calibration) {
      const calChip = $('vp-calib');
      calChip.textContent = '标定 未采集';
      calChip.className = 'vp-chip';
    }
  } catch (err) {
    toast('err', '重置标定失败', err.message);
  }
}

async function launchHand3D() {
  els.launch3d.disabled = true;
  try {
    const res = await postJSON('/api/hand/launch_3d', {
      model_id: els.model.value,
      mode: hand.requestedMode === 'simulated' ? 'simulated' : 'auto',
      smoothing: Number(els.smoothing.value),
    });
    toast('ok', '已弹出 3D 交互窗', 'PID ' + res.pid + ' · ' + (HAND_MODEL_LABELS[res.model_id] || res.model_id));
    app.refreshHealth();
  } catch (err) {
    toast('err', '3D 交互窗启动失败', err.message);
  } finally {
    els.launch3d.disabled = false;
  }
}

/* ───────────────────────── 路线 A：桌面抓方块物理互动 ───────────────────────── */

async function toggleGraspScene() {
  const enabled = !!(els.graspToggle && els.graspToggle.checked);
  if (els.graspToggle) els.graspToggle.disabled = true;
  try {
    const res = await postJSON('/api/hand/grasp_scene', {
      enabled,
      model_id: (els.model && els.model.value) || hand.modelId,
    });
    updateGraspUI(!!res.grasp_scene, res.grasp_scene ? hand.graspContacts : 0);
    toast('ok',
      res.grasp_scene ? '已开启桌面抓方块物理互动' : '已关闭桌面抓方块场景',
      res.grasp_scene && Array.isArray(res.objects) ? ('桌面物体 ' + res.objects.length + ' 个') : '');
  } catch (err) {
    updateGraspUI(!enabled, hand.graspContacts);
    toast('err', '切换桌面抓方块失败', err.message);
  } finally {
    if (els.graspToggle) els.graspToggle.disabled = false;
  }
}

async function resetGraspObjects() {
  if (!els.graspReset) return;
  els.graspReset.disabled = true;
  try {
    const res = await postJSON('/api/hand/grasp_reset', {});
    updateGraspUI(
      typeof res.grasp_scene === 'boolean' ? res.grasp_scene : hand.graspScene,
      0
    );
    toast('ok', '桌面物体已重置',
      Array.isArray(res.objects) ? ('已复位 ' + res.objects.length + ' 个物体') : '');
  } catch (err) {
    toast('err', '重置桌面物体失败', err.message);
  } finally {
    els.graspReset.disabled = false;
  }
}

async function exportHandMp4() {
  const studioVisual = app.getStudioVisual ? app.getStudioVisual() : null;
  await requestExport(
    '/api/hand/export_mp4',
    {
      duration_sec: 5.0,
      fps: 24,
      aspect_ratio: els.getExportAspect(),
      camera_mode: null,
      visual_preset: studioVisual ? studioVisual.visual_preset : null,
      color_scheme: studioVisual ? studioVisual.color_scheme : null,
      material_override: studioVisual ? studioVisual.material_override : null,
      reveal_finder: false,
    },
    'hand',
    '手部模仿录屏',
    els.exportMp4
  );
}

/* ───────────────────────── /ws/hand 实时流 ───────────────────────── */

function connectWs() {
  if (hand.ws && (hand.ws.readyState === 0 || hand.ws.readyState === 1)) return;
  if (app.activeView !== 'hand') return;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  let ws;
  try {
    ws = new WebSocket(proto + '://' + location.host + '/ws/hand');
  } catch (err) {
    return;
  }
  hand.ws = ws;
  hand.frames = 0;
  hand.fpsStamp = performance.now();

  ws.onmessage = (evt) => {
    let msg;
    try { msg = JSON.parse(evt.data); } catch (e) { return; }
    if (!msg || msg.type !== 'hand_frame') return;
    onHandFrame(msg);
  };
  ws.onclose = () => {
    hand.ws = null;
    if (hand.running && app.activeView === 'hand' && hand.wsRetry < 5) {
      hand.wsRetry += 1;
      hand.wsTimer = setTimeout(connectWs, 1200);
    }
  };
  ws.onerror = () => {};
  ws.onopen = () => { hand.wsRetry = 0; };
}

function disconnectWs() {
  if (hand.wsTimer) { clearTimeout(hand.wsTimer); hand.wsTimer = null; }
  if (hand.ws) {
    const ws = hand.ws;
    hand.ws = null;
    ws.onclose = null;
    try { ws.close(); } catch (e) { /* noop */ }
  }
  hand.wsRetry = 0;
}

function onHandFrame(msg) {
  hand.frames += 1;
  const now = performance.now();
  if (now - hand.fpsStamp >= 1000) {
    hand.fps = (hand.frames * 1000) / (now - hand.fpsStamp);
    hand.frames = 0;
    hand.fpsStamp = now;
    $('vp-fps').textContent = hand.fps.toFixed(0) + ' FPS';
  }

  if (msg.gesture_jpeg) {
    els.gesture.src = 'data:image/jpeg;base64,' + msg.gesture_jpeg;
    els.gesture.hidden = false;
    els.gesturePh.hidden = true;
  }
  if (msg.hand_jpeg) {
    els.hand3d.src = 'data:image/jpeg;base64,' + msg.hand_jpeg;
    els.hand3d.hidden = false;
    els.hand3dPh.hidden = true;
  }

  if (typeof msg.grasp_scene === 'boolean' || msg.grasp_contacts !== undefined) {
    updateGraspUI(
      typeof msg.grasp_scene === 'boolean' ? msg.grasp_scene : hand.graspScene,
      msg.grasp_contacts !== undefined ? msg.grasp_contacts : hand.graspContacts
    );
  }

  if (msg.status) {
    const before = [hand.running, hand.mode, hand.cameraOk].join('|');
    hand.running = !!msg.status.running;
    hand.mode = msg.status.mode || 'idle';
    hand.cameraOk = !!msg.status.camera_ok;
    const after = [hand.running, hand.mode, hand.cameraOk].join('|');
    if (before !== after) {
      applyHandStatus(Object.assign({}, msg.status, {
        model_id: hand.modelId,
        calibration: (msg.state && msg.state.calibration) || undefined,
        grasp_scene: typeof msg.grasp_scene === 'boolean' ? msg.grasp_scene : hand.graspScene,
        grasp_contacts: msg.grasp_contacts !== undefined ? msg.grasp_contacts : hand.graspContacts,
      }));
    } else {
      renderHandTruth();
    }
  }

  const state = msg.state;
  if (state && state.joints) renderTelemetry(state, msg.calibration_samples);
}

function renderTelemetry(state, samples) {
  const joints = state.joints || {};
  const axes = AXIS_ORDER.filter((a) => joints[a]).concat(
    Object.keys(joints).filter((a) => AXIS_ORDER.indexOf(a) === -1)
  );
  const key = axes.join(',');
  const host = $('telemetry');

  if (key !== hand.teleAxes) {
    hand.teleAxes = key;
    hand.teleRows = {};
    host.textContent = '';
    axes.forEach((axis) => {
      const row = el('div', 'tele');
      row.appendChild(el('span', 'tele-k', axisLabel(axis)));
      const bar = el('div', 'tele-bar');
      const fill = el('div', 'tele-fill');
      bar.appendChild(fill);
      row.appendChild(bar);
      const val = el('span', 'tele-v', '0%');
      row.appendChild(val);
      host.appendChild(row);
      hand.teleRows[axis] = { fill, val };
    });
  }

  axes.forEach((axis) => {
    const row = hand.teleRows[axis];
    if (!row) return;
    const t = clamp01(joints[axis].travel);
    row.fill.style.width = (t * 100).toFixed(1) + '%';
    row.val.textContent = Math.round(t * 100) + '%';
  });

  $('telemetry-empty').hidden = axes.length > 0;
  const meta = (state.side ? (state.side === 'left' ? '左手' : '右手') : '') +
    ' · alpha ' + (typeof state.smoothing === 'number' ? state.smoothing.toFixed(2) : '—') +
    ' · ' + axes.length + ' 轴' +
    (typeof samples === 'number' ? ' · 标定缓冲 ' + samples + ' 帧' : '');
  $('telemetry-meta').textContent = meta;
}

export function onHandEnter() {
  refreshHandStatus();
  loadHandCameras();
}

export function onHandLeave() {
  stopBrowserCamera();
  disconnectWs();
}

export function initHand() {
  const pushSmoothing = debounce(async (value) => {
    try {
      const res = await postJSON('/api/hand/config', { smoothing: value });
      if (res.config && typeof res.config.smoothing === 'number') {
        hand.smoothing = res.config.smoothing;
        els.smoothingVal.textContent = res.config.smoothing.toFixed(2);
      }
    } catch (err) {
      toast('err', '平滑参数下发失败', err.message);
    }
  }, 260);

  els.smoothing.addEventListener('input', () => {
    const v = Number(els.smoothing.value);
    hand.smoothing = v;
    els.smoothingVal.textContent = v.toFixed(2);
    setRangeFill(els.smoothing);
    pushSmoothing(v);
  });

  if (els.filterPreset) {
    els.filterPreset.querySelectorAll('.seg-btn').forEach((b) => {
      b.addEventListener('click', async () => {
        const preset = b.dataset.preset;
        hand.filterPreset = preset;
        setSegActive(els.filterPreset, 'preset', preset);
        try {
          const res = await postJSON('/api/hand/config', { filter_preset: preset });
          if (res.config && typeof res.config.smoothing === 'number') {
            hand.smoothing = res.config.smoothing;
            els.smoothing.value = String(res.config.smoothing);
            els.smoothingVal.textContent = res.config.smoothing.toFixed(2);
            setRangeFill(els.smoothing);
          }
          toast('info', '滤波手感已切换', FILTER_PRESET_LABELS[preset] || preset);
        } catch (err) {
          toast('err', '滤波手感切换失败', err.message);
        }
      });
    });
  }

  if (els.mirror) {
    els.mirror.addEventListener('change', async () => {
      const mirror = !!els.mirror.checked;
      hand.mirror = mirror;
      try {
        await postJSON('/api/hand/config', { mirror });
        toast('info', mirror ? '已开启镜像预览' : '已关闭镜像预览');
      } catch (err) {
        toast('err', '镜像设置失败', err.message);
      }
    });
  }

  els.model.addEventListener('change', async () => {
    const id = els.model.value;
    hand.modelId = id;
    const tag = $('vp-model-tag');
    if (tag) tag.textContent = HAND_MODEL_LABELS[id] || id;
    try {
      await postJSON('/api/hand/config', { model_id: id });
      if (hand.graspScene) {
        await postJSON('/api/hand/grasp_scene', { enabled: true, model_id: id });
      }
      toast('info', '目标灵巧手已切换', HAND_MODEL_LABELS[id] || id);
    } catch (err) {
      toast('err', '切换灵巧手失败', err.message);
    }
  });

  els.cameraRefresh.addEventListener('click', () => {
    loadHandCameras();
    toast('info', '摄像头设备列表已刷新');
  });

  els.cameraSelect.addEventListener('change', async () => {
    const raw = els.cameraSelect.value;
    const cam = hand.cameras.find((c) => String(c.index) === raw);
    if (hand.running && hand.requestedMode !== 'simulated') {
      await switchHandCamera();
      return;
    }
    if (cam && cam.kind === 'continuity') {
      toast('info', '已选择手机摄像头', '点击「开启跟随」将直接连接手机画面；切换前会自动释放旧设备');
    }
  });

  if (els.mode) {
    els.mode.querySelectorAll('.seg-btn').forEach((b) => {
      b.addEventListener('click', async () => {
        const mode = b.dataset.mode;
        setSegActive(els.mode, 'mode', mode);
        hand.requestedMode = mode;
        if (mode === 'simulated') hand.bannerDismissed = true;
        if (hand.running) {
          await startHand(mode);
        } else {
          toast('info', mode === 'simulated' ? '已选择模拟手势演示模式' : '已选择摄像头模式',
            '点击「开启跟随」生效');
        }
      });
    });
  }

  els.start.addEventListener('click', () => startHand(hand.requestedMode));
  els.stop.addEventListener('click', stopHand);
  els.calibrate.addEventListener('click', calibrateHand);
  els.calibReset.addEventListener('click', resetCalibration);
  els.launch3d.addEventListener('click', launchHand3D);

  if (els.graspToggle) els.graspToggle.addEventListener('change', toggleGraspScene);
  if (els.graspReset) els.graspReset.addEventListener('click', resetGraspObjects);
  els.getExportAspect = bindAspectSeg(els.exportAspect, '16:9');
  if (els.exportMp4) els.exportMp4.addEventListener('click', exportHandMp4);
  bindExportBar('hand');

  $('hand-banner-sim').addEventListener('click', async () => {
    setSegActive(els.mode, 'mode', 'simulated');
    hand.requestedMode = 'simulated';
    hand.bannerDismissed = true;
    hideBanner();
    await startHand('simulated');
  });

  $('hand-banner-privacy').addEventListener('click', async () => {
    try {
      const res = await postJSON('/api/system/open_camera_privacy', {});
      toast(res.ok ? 'ok' : 'warn', res.message || '已请求打开系统设置');
    } catch (err) {
      toast('err', '打开系统设置失败', err.message);
    }
  });

  $('hand-banner-auth').addEventListener('click', async () => {
    const btn = $('hand-banner-auth');
    btn.disabled = true;
    try {
      if (!hand.auth) await loadHandCameras();
      const status = hand.auth ? Number(hand.auth.status) : -1;
      if (status === 0) {
        const res = await postJSON('/api/system/request_camera', {});
        const granted = !!(res.granted || res.authorized);
        toast(granted ? 'ok' : 'warn', granted ? '摄像头授权已通过' : '摄像头授权未通过', res.reason || '');
        await loadHandCameras();
      } else if (status === 2 || status === 1) {
        toast('warn', '摄像头权限已被拒绝', '请在系统设置 → 隐私与安全性 → 摄像头 中勾选本应用');
      } else if (status === 3) {
        toast('info', '摄像头权限已授权', '正在重新尝试开启摄像头');
      }
      await startHand('camera');
    } catch (err) {
      toast('err', '重试授权失败', err.message);
    } finally {
      btn.disabled = false;
    }
  });

  $('hand-banner-close').addEventListener('click', () => {
    hand.bannerDismissed = true;
    hideBanner();
  });

  setRangeFill(els.smoothing);
  setSegActive(els.mode, 'mode', 'camera');
  setSegActive(els.filterPreset, 'preset', 'balanced');
  renderHandTruth();
  renderAuthChip();
  updateGraspUI(false, 0);
}
