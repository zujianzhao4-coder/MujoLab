/* 多机对比 PK（路线 A）：2-4 台人形机器人同屏同步、量化指标对比与 MP4 导出 */

const V = new URL(import.meta.url).search;
const {
  $, el, api, postJSON, toast, app, setChip, setSegActive, clamp01, fmtPct,
  bindExportBar, requestExport, bindAspectSeg,
} = await import('./core.js' + V);
const { models, modelNameById } = await import('./models.js' + V);

const ACTION_LABEL_ZH = {
  wave: '挥手',
  squat: '深蹲',
  march: '踏步',
  twist: '扭腰',
  stand: '立正',
};

const arena = {
  running: false,
  available: [],
  selectedIds: ['robotera_l7', 'unitree_g1'],
  actionId: 'stand',
  motionId: null,
  speed: 1.0,
  motions: [],
  metrics: [],
  ws: null,
  wsRetry: 0,
  wsTimer: null,
  frames: 0,
  fpsStamp: 0,
  fps: 0,
};

const els = {
  models: $('arena-models'),
  count: $('arena-count'),
  presets: $('arena-presets'),
  motionSelect: $('arena-motion-select'),
  speed: $('arena-speed'),
  start: $('arena-start'),
  stop: $('arena-stop'),
  exportBtn: $('arena-export'),
  exportAspect: $('arena-export-aspect'),
  getExportAspect: () => '16:9',
  frame: $('arena-frame'),
  viewport: $('arena-viewport'),
  framePh: $('arena-frame-ph'),
  framePhText: $('arena-frame-ph-text'),
  hudModels: $('arena-hud-models'),
  hudAction: $('arena-hud-action'),
  hudProgressText: $('arena-hud-progress-text'),
  hudProgress: $('arena-hud-progress'),
  stageMeta: $('arena-stage-meta'),
  fps: $('arena-fps'),
  metricsMeta: $('arena-metrics-meta'),
  metrics: $('arena-metrics'),
  metricsEmpty: $('arena-metrics-empty'),
};

function shortModelName(id) {
  const hit = arena.available.find((m) => m.id === id);
  const raw = (hit && hit.name) || modelNameById(id) || id;
  return String(raw).replace(/\s*\([^)]*\)\s*/g, '').trim() || id;
}

function fallbackHumanoids() {
  const fromCatalog = (models.all || []).filter(
    (m) => (m.category === 'robotera' || m.category === 'humanoid') && m.exists !== false
  );
  if (fromCatalog.length) {
    return fromCatalog.map((m) => ({ id: m.id, name: m.name || m.id, dof: m.dof }));
  }
  return [
    { id: 'robotera_l7', name: '星动纪元 L7 (29-DoF 人形)', dof: 29 },
    { id: 'unitree_g1', name: '宇树 Unitree G1', dof: 29 },
  ];
}

function ensureDefaultSelection() {
  const availIds = new Set(arena.available.map((m) => m.id));
  if (!availIds.size) return;
  const kept = arena.selectedIds.filter((id) => availIds.has(id));
  if (kept.length >= 2) {
    arena.selectedIds = kept.slice(0, 4);
    return;
  }
  const next = kept.slice();
  for (let i = 0; i < arena.available.length && next.length < 2; i += 1) {
    const id = arena.available[i].id;
    if (next.indexOf(id) === -1) next.push(id);
  }
  arena.selectedIds = next;
}

function renderCapsules() {
  if (!els.models) return;
  const list = arena.available.length ? arena.available : fallbackHumanoids();
  els.models.textContent = '';

  list.forEach((m) => {
    const active = arena.selectedIds.indexOf(m.id) !== -1;
    const btn = el('button', 'capsule' + (active ? ' is-active' : ''));
    btn.type = 'button';
    btn.dataset.modelId = m.id;
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    btn.appendChild(el('span', 'capsule-name', shortModelName(m.id)));
    if (m.dof !== undefined && m.dof !== null) {
      btn.appendChild(el('span', 'capsule-dof mono', String(m.dof) + ' DoF'));
    }
    btn.addEventListener('click', () => toggleModel(m.id));
    els.models.appendChild(btn);
  });

  const n = arena.selectedIds.length;
  if (els.count) {
    els.count.textContent = n + ' 台已选';
    els.count.classList.toggle('is-warn', n < 2 || n > 4);
  }
  if (els.start) {
    els.start.disabled = n < 2 || n > 4;
  }
  if (!arena.running && els.hudModels) {
    els.hudModels.textContent = n
      ? arena.selectedIds.map(shortModelName).join(' vs ')
      : '未选择机型';
  }
}

function toggleModel(id) {
  const idx = arena.selectedIds.indexOf(id);
  if (idx !== -1) {
    arena.selectedIds.splice(idx, 1);
  } else {
    if (arena.selectedIds.length >= 4) {
      toast('warn', '最多选择 4 台机型', '同屏 PK 支持 2–4 台人形机器人');
      return;
    }
    arena.selectedIds.push(id);
  }
  renderCapsules();
}

function renderMotionOptions() {
  const host = els.motionSelect;
  if (!host) return;
  const prev = arena.motionId || host.value || '';
  host.textContent = '';

  const none = el('option', null, '不使用动作库（按左侧预设动作）');
  none.value = '';
  host.appendChild(none);

  arena.motions.forEach((m) => {
    const o = el('option', null, (m.name || m.motion_id) + ' · ' + (m.model_id || '未知机型'));
    o.value = m.motion_id;
    host.appendChild(o);
  });

  if (prev && Array.prototype.some.call(host.options, (o) => o.value === prev)) {
    host.value = prev;
  } else {
    host.value = '';
  }
}

function renderRunState() {
  setChip(
    'arena-run-chip',
    'arena-run-text',
    arena.running ? 'dot-live' : 'dot-idle',
    arena.running ? 'PK 运行中' : '未开始'
  );
  if (els.stop) els.stop.disabled = !arena.running;
  if (els.start) {
    const validCount = arena.selectedIds.length >= 2 && arena.selectedIds.length <= 4;
    els.start.disabled = !validCount;
    els.start.textContent = arena.running ? '应用机型重开 PK' : '开始同步 PK';
  }
  if (!arena.running && els.fps) {
    els.fps.textContent = '-- FPS';
  }
}

function renderMetrics(list, label) {
  if (!els.metrics || !els.metricsEmpty) return;
  const items = Array.isArray(list) ? list : [];
  arena.metrics = items;
  els.metricsEmpty.hidden = items.length > 0;
  els.metrics.hidden = items.length === 0;

  if (els.metricsMeta) {
    els.metricsMeta.textContent = items.length
      ? (label ? label + ' · ' : '') + items.length + ' 台实时数据'
      : '等待 PK 数据';
  }

  els.metrics.textContent = '';
  if (!items.length) return;

  let bestErr = Infinity;
  items.forEach((m) => {
    const err = Number(m.tracking_error_rad);
    if (Number.isFinite(err) && err < bestErr) bestErr = err;
  });

  items.forEach((m) => {
    const card = el('article', 'arena-metric-card');
    const errVal = Number(m.tracking_error_rad);
    const isBest = items.length > 1 && Number.isFinite(errVal) && errVal === bestErr;
    if (isBest) card.classList.add('is-lead');

    const head = el('div', 'arena-metric-head');
    const titleBox = el('div', 'arena-metric-title');
    titleBox.appendChild(el('strong', null, m.name || modelNameById(m.model_id) || m.model_id));
    titleBox.appendChild(el('span', 'mono arena-metric-id', m.model_id || '—'));
    head.appendChild(titleBox);
    if (m.dof !== undefined && m.dof !== null) {
      head.appendChild(el('span', 'badge badge-humanoid mono', String(m.dof) + ' DoF'));
    }
    card.appendChild(head);

    const grid = el('div', 'arena-kpi-grid');

    const hitRate = Number(m.limit_hit_rate);
    const hitCls = Number.isFinite(hitRate)
      ? (hitRate > 0.2 ? 'is-err' : hitRate > 0.05 ? 'is-warn' : 'is-ok')
      : '';
    grid.appendChild(buildKpiBar('限位触顶率', fmtPct(hitRate, 1), clamp01(hitRate), hitCls));

    const util = Number(m.dof_utilization);
    grid.appendChild(buildKpiBar('自由度利用率', fmtPct(util, 1), clamp01(util), 'is-accent'));

    const errText = Number.isFinite(errVal) ? errVal.toFixed(3) + ' rad' : '—';
    grid.appendChild(buildKpiText('跟踪误差', errText, isBest ? 'is-ok' : ''));

    const zVal = Number(m.base_z);
    const zText = Number.isFinite(zVal) ? zVal.toFixed(2) + ' m' : '—';
    grid.appendChild(buildKpiText('躯干高度 base_z', zText, ''));

    card.appendChild(grid);
    els.metrics.appendChild(card);
  });
}

function buildKpiBar(label, valueText, ratio, toneCls) {
  const box = el('div', 'arena-kpi');
  const top = el('div', 'arena-kpi-top');
  top.appendChild(el('span', 'arena-kpi-k', label));
  top.appendChild(el('span', 'arena-kpi-v mono ' + (toneCls || ''), valueText));
  box.appendChild(top);
  const track = el('div', 'arena-kpi-bar');
  const fill = el('div', 'arena-kpi-fill ' + (toneCls || ''));
  fill.style.width = (clamp01(ratio) * 100).toFixed(1) + '%';
  track.appendChild(fill);
  box.appendChild(track);
  return box;
}

function buildKpiText(label, valueText, toneCls) {
  const box = el('div', 'arena-kpi');
  const top = el('div', 'arena-kpi-top');
  top.appendChild(el('span', 'arena-kpi-k', label));
  top.appendChild(el('span', 'arena-kpi-v mono ' + (toneCls || ''), valueText));
  box.appendChild(top);
  return box;
}

function applyArenaState(state) {
  if (!state || typeof state !== 'object') return;
  arena.running = !!state.running;

  if (Array.isArray(state.available_humanoids) && state.available_humanoids.length) {
    arena.available = state.available_humanoids;
  } else if (!arena.available.length) {
    arena.available = fallbackHumanoids();
  }

  if (Array.isArray(state.models) && state.models.length) {
    arena.selectedIds = state.models.slice(0, 4);
  } else {
    ensureDefaultSelection();
  }

  if (state.active_motion_id) {
    arena.motionId = state.active_motion_id;
    arena.actionId = null;
    setSegActive(els.presets, 'action', '');
    if (els.motionSelect) els.motionSelect.value = arena.motionId;
  } else if (state.active_action_id) {
    arena.motionId = null;
    arena.actionId = state.active_action_id;
    setSegActive(els.presets, 'action', arena.actionId);
    if (els.motionSelect) els.motionSelect.value = '';
  }

  if (typeof state.speed === 'number' && Number.isFinite(state.speed)) {
    arena.speed = state.speed;
    setSegActive(els.speed, 'speed', String(state.speed));
  }

  const label = state.active_label
    || (arena.motionId ? arena.motionId : (ACTION_LABEL_ZH[arena.actionId] || arena.actionId || '—'));
  if (els.hudAction) els.hudAction.textContent = '动作 ' + label;

  const pct = Math.round(clamp01(state.progress) * 100);
  if (els.hudProgressText) els.hudProgressText.textContent = '进度 ' + pct + '%';
  if (els.hudProgress) els.hudProgress.style.width = pct + '%';
  if (els.hudModels) {
    els.hudModels.textContent = arena.selectedIds.length
      ? arena.selectedIds.map(shortModelName).join(' vs ')
      : '未选择机型';
  }

  renderCapsules();
  renderRunState();
  renderMetrics(state.metrics || [], label);
}

async function loadArenaState() {
  try {
    const state = await api('/api/arena/state');
    applyArenaState(state);
    if (arena.running && app.activeView === 'arena') connectArenaWs();
    return state;
  } catch (err) {
    if (!arena.available.length) {
      arena.available = fallbackHumanoids();
      ensureDefaultSelection();
      renderCapsules();
    }
    return null;
  }
}

export async function syncArenaMotions(list) {
  if (Array.isArray(list)) {
    arena.motions = list;
    renderMotionOptions();
    return;
  }
  try {
    const data = await api('/api/motions');
    arena.motions = Array.isArray(data.motions) ? data.motions : [];
    renderMotionOptions();
  } catch (err) {
    /* 动作库读取失败时保留旧选项 */
  }
}

export function syncArenaModels() {
  if (!arena.available.length) {
    arena.available = fallbackHumanoids();
    ensureDefaultSelection();
  }
  renderCapsules();
}

async function startArena() {
  if (arena.selectedIds.length < 2 || arena.selectedIds.length > 4) {
    toast('warn', '请选择 2–4 台人形机型', '当前已选 ' + arena.selectedIds.length + ' 台');
    return;
  }
  els.start.disabled = true;
  els.start.classList.add('is-busy');
  try {
    const payload = {
      model_ids: arena.selectedIds.slice(0, 4),
      motion_id: arena.motionId || null,
      action_id: arena.motionId ? null : (arena.actionId || 'stand'),
      speed: arena.speed,
      loop: true,
    };
    const state = await postJSON('/api/arena/start', payload);
    applyArenaState(state);
    connectArenaWs();
    toast('ok', '多机对比 PK 已开始', arena.selectedIds.map(shortModelName).join(' · '));
  } catch (err) {
    toast('err', '启动多机 PK 失败', err.message);
  } finally {
    els.start.classList.remove('is-busy');
    renderRunState();
  }
}

async function stopArena() {
  els.stop.disabled = true;
  try {
    await postJSON('/api/arena/stop', {});
    arena.running = false;
    disconnectArenaWs();
    if (els.viewport) els.viewport.classList.remove('has-frame');
    renderRunState();
    if (els.stageMeta) els.stageMeta.textContent = '已停止';
    toast('info', '多机 PK 已停止');
  } catch (err) {
    els.stop.disabled = false;
    toast('err', '停止 PK 失败', err.message);
  }
}

async function pushArenaAction() {
  if (!arena.running) return;
  try {
    const state = await postJSON('/api/arena/action', {
      motion_id: arena.motionId || null,
      action_id: arena.motionId ? null : (arena.actionId || 'stand'),
      speed: arena.speed,
      loop: true,
    });
    applyArenaState(state);
  } catch (err) {
    toast('err', '切换 PK 动作失败', err.message);
  }
}

/* ───────────────────────── /ws/arena 实时流 ───────────────────────── */

function connectArenaWs() {
  if (arena.ws && (arena.ws.readyState === 0 || arena.ws.readyState === 1)) return;
  if (app.activeView !== 'arena' || !arena.running) return;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  let ws;
  try {
    ws = new WebSocket(proto + '://' + location.host + '/ws/arena');
  } catch (err) {
    return;
  }
  arena.ws = ws;
  arena.frames = 0;
  arena.fpsStamp = performance.now();

  ws.onmessage = (evt) => {
    let msg;
    try { msg = JSON.parse(evt.data); } catch (e) { return; }
    if (!msg || msg.type !== 'arena_frame') return;
    onArenaFrame(msg);
  };
  ws.onclose = () => {
    arena.ws = null;
    if (arena.running && app.activeView === 'arena' && arena.wsRetry < 5) {
      arena.wsRetry += 1;
      arena.wsTimer = setTimeout(connectArenaWs, 1200);
    }
  };
  ws.onerror = () => {};
  ws.onopen = () => { arena.wsRetry = 0; };
}

function disconnectArenaWs() {
  if (arena.wsTimer) { clearTimeout(arena.wsTimer); arena.wsTimer = null; }
  if (arena.ws) {
    const ws = arena.ws;
    arena.ws = null;
    ws.onclose = null;
    try { ws.close(); } catch (e) { /* noop */ }
  }
  arena.wsRetry = 0;
}

function onArenaFrame(msg) {
  arena.frames += 1;
  const now = performance.now();
  if (now - arena.fpsStamp >= 1000) {
    arena.fps = (arena.frames * 1000) / (now - arena.fpsStamp);
    arena.frames = 0;
    arena.fpsStamp = now;
    if (els.fps) els.fps.textContent = arena.fps.toFixed(0) + ' FPS';
  }

  if (msg.frame_jpeg && els.frame) {
    els.frame.src = 'data:image/jpeg;base64,' + msg.frame_jpeg;
    els.frame.hidden = false;
    if (els.viewport) els.viewport.classList.add('has-frame');
    if (els.framePh) els.framePh.hidden = true;
  }

  const list = Array.isArray(msg.models) ? msg.models : arena.selectedIds;
  if (els.hudModels && list.length) {
    els.hudModels.textContent = list.map(shortModelName).join(' vs ');
  }
  const label = msg.active_label || ACTION_LABEL_ZH[arena.actionId] || '—';
  if (els.hudAction) els.hudAction.textContent = '动作 ' + label;

  const pct = Math.round(clamp01(msg.progress) * 100);
  if (els.hudProgressText) els.hudProgressText.textContent = '进度 ' + pct + '%';
  if (els.hudProgress) els.hudProgress.style.width = pct + '%';
  if (els.stageMeta) els.stageMeta.textContent = list.length + ' 机同屏运行 · ' + arena.speed.toFixed(1) + 'x';

  if (Array.isArray(msg.metrics)) renderMetrics(msg.metrics, label);
}

/* ───────────────────────── 外部跳转 & 生命周期 ───────────────────────── */

export async function arenaSelectMotion(motionId) {
  if (!motionId) return;
  await syncArenaMotions();
  if (!arena.available.length) {
    await loadArenaState();
  }
  ensureDefaultSelection();
  arena.motionId = motionId;
  arena.actionId = null;
  setSegActive(els.presets, 'action', '');
  if (els.motionSelect) els.motionSelect.value = motionId;

  app.setView('arena');

  if (arena.running) {
    await pushArenaAction();
  } else if (arena.selectedIds.length >= 2) {
    await startArena();
  }
}

export function onArenaEnter() {
  loadArenaState();
  syncArenaMotions();
}

export function onArenaLeave() {
  disconnectArenaWs();
}

export function initArena() {
  app.arenaSelectMotion = arenaSelectMotion;

  if (els.presets) {
    els.presets.querySelectorAll('.seg-btn').forEach((b) => {
      b.addEventListener('click', () => {
        arena.actionId = b.dataset.action;
        arena.motionId = null;
        setSegActive(els.presets, 'action', arena.actionId);
        if (els.motionSelect) els.motionSelect.value = '';
        pushArenaAction();
      });
    });
  }

  if (els.motionSelect) {
    els.motionSelect.addEventListener('change', () => {
      const val = els.motionSelect.value;
      if (val) {
        arena.motionId = val;
        arena.actionId = null;
        setSegActive(els.presets, 'action', '');
      } else {
        arena.motionId = null;
        if (!arena.actionId) arena.actionId = 'stand';
        setSegActive(els.presets, 'action', arena.actionId);
      }
      pushArenaAction();
    });
  }

  if (els.speed) {
    els.speed.querySelectorAll('.seg-btn').forEach((b) => {
      b.addEventListener('click', () => {
        arena.speed = Number(b.dataset.speed) || 1.0;
        setSegActive(els.speed, 'speed', String(b.dataset.speed));
        pushArenaAction();
      });
    });
  }

  if (els.start) els.start.addEventListener('click', startArena);
  if (els.stop) els.stop.addEventListener('click', stopArena);
  els.getExportAspect = bindAspectSeg(els.exportAspect, '16:9');
  if (els.exportBtn) {
    els.exportBtn.addEventListener('click', () => {
      const studioVisual = app.getStudioVisual ? app.getStudioVisual() : null;
      requestExport(
        '/api/arena/export_mp4',
        {
          duration_sec: 4.0,
          fps: 24,
          aspect_ratio: els.getExportAspect(),
          camera_mode: studioVisual ? studioVisual.camera_mode : null,
          visual_preset: studioVisual ? studioVisual.visual_preset : null,
          color_scheme: studioVisual ? studioVisual.color_scheme : null,
          material_override: studioVisual ? studioVisual.material_override : null,
          reveal_finder: false,
        },
        'arena',
        '多机对比视频'
      );
    });
  }

  bindExportBar('arena');
  arena.available = fallbackHumanoids();
  ensureDefaultSelection();
  renderCapsules();
  renderMotionOptions();
  renderRunState();
}
