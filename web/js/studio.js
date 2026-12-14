/* 互动仿真台：3D 视窗、控制模式、一键预设动作、动作库回放、中文参数与关节滑块 */

const V = new URL(import.meta.url).search;
const {
  $, el, api, postJSON, toast, app, setChip, setSegActive, setRangeFill, bindRange,
  throttle, clamp01, radToDeg, bindExportBar, requestExport, bindAspectSeg, initCollapsible,
} = await import('./core.js' + V);
const { modelNameById, renderSimModelOptions } = await import('./models.js' + V);

const SIM_MODE_LABEL = {
  standing_hold: '站立保持',
  pd_servo: 'PD 物理伺服',
  free_physics: '自由重力',
  paused: '暂停',
};

const VISUAL_PRESET_LABEL = {
  studio_dark: '暗黑科技展台',
  gallery_light: '暖白美术馆展厅',
  cyber_neon: '赛博科技光效',
  classic_raw: '原始工程视图',
};

const COLOR_SCHEME_LABEL = {
  star_titanium: '星动极简白钛',
  night_carbon: '暗夜碳纤黑',
  space_silver: '太空银灰',
};

const CAMERA_MODE_LABEL = {
  static: '静止手动',
  orbit: '缓慢环绕 (Orbit)',
  hero: '英雄低机位仰拍',
  tracking: '自动跟踪',
};

export const sim = {
  state: null,
  ws: null,
  wsRetry: 0,
  wsTimer: null,
  frames: 0,
  fpsStamp: 0,
  fps: 0,
  connected: false,
  groupKey: '',
  groupsKey: '',
  presetsKey: '',
  motionsKey: '',
  jointRows: {},
  jointPending: {},
  drag: null,
  camPending: { az: 0, el: 0, zoom: 1, reset: false },
  camTimer: null,
  warned: false,
  activeKey: '',
  visualKey: '',
  visual: {
    visual_preset: 'studio_dark',
    material_override: true,
    color_scheme: 'star_titanium',
    camera_mode: 'static',
  },
  getExportAspect: () => '16:9',
};

const simEls = {
  model: $('sim-model-select'),
  modeSeg: $('sim-mode-seg'),
  viewport: $('sim-viewport'),
  frame: $('sim-frame'),
  framePh: $('sim-frame-ph'),
  framePhText: $('sim-frame-ph-text'),
  hudModel: $('sim-hud-model'),
  hudMode: $('sim-hud-mode'),
  hudAction: $('sim-hud-action'),
  hudProgress: $('sim-hud-progress'),
  camReadout: $('sim-cam-readout'),
  presets: $('sim-presets'),
  presetMeta: $('sim-preset-meta'),
  presetEmpty: $('sim-preset-empty'),
  motionSelect: $('sim-motion-select'),
  motionPlay: $('sim-motion-play'),
  motionMeta: $('sim-motion-meta'),
  motionHint: $('sim-motion-hint'),
  paramTabs: $('sim-param-tabs'),
  panePhysics: $('sim-pane-physics'),
  paneJoints: $('sim-pane-joints'),
  gravitySeg: $('sim-gravity-seg'),
  gravityZ: $('sim-gravity-z'),
  gravityZVal: $('sim-gravity-z-val'),
  speed: $('sim-speed'),
  speedVal: $('sim-speed-val'),
  kp: $('sim-kp'),
  kpVal: $('sim-kp-val'),
  kd: $('sim-kd'),
  kdVal: $('sim-kd-val'),
  groupTabs: $('sim-group-tabs'),
  groupReset: $('sim-group-reset'),
  jointList: $('sim-joint-list'),
  jointEmpty: $('sim-joint-empty'),
  visualBadge: $('sim-visual-badge'),
  visualSummary: $('sim-visual-summary'),
  visualPresetHost: $('sim-visual-preset'),
  materialOverride: $('sim-material-override'),
  colorSchemeHost: $('sim-color-scheme'),
  cameraModeHost: $('sim-camera-mode'),
  exportAspect: $('sim-export-aspect'),
  exportBtn: $('sim-export'),
  cloudBtn: $('studio-cloud-btn'),
  cloudOpenBtn: $('sim-cloud-open'),
};

/* ───────────────────────── 状态同步 ───────────────────────── */

export function applySimState(state) {
  if (!state || typeof state !== 'object') return;
  sim.state = state;

  renderSimModelOptions(simEls.model, state.model_id,
    (state.model_name || state.model_id) || '');
  if (state.model_id
      && Array.prototype.some.call(simEls.model.options, (o) => o.value === state.model_id)) {
    simEls.model.value = state.model_id;
  }
  setSegActive(simEls.modeSeg, 'mode', state.control_mode);

  if (state.model_name || state.model_id) {
    simEls.hudModel.textContent = state.model_name || state.model_id;
  }
  simEls.hudMode.textContent = '模式 ' + (SIM_MODE_LABEL[state.control_mode] || state.control_mode || '—');

  if (Array.isArray(state.presets)) renderSimPresets(state.presets);
  if (Array.isArray(state.motions)) renderSimMotions(state.motions);
  if (Array.isArray(state.joint_groups)) renderSimJointGroups(state.joint_groups);
  if (state.params) applySimParams(state.params);

  const metrics = state.metrics || null;
  applySimTelemetry({
    base_z: metrics ? metrics.base_z : undefined,
    fell: metrics ? metrics.fell : false,
    finite: metrics ? metrics.finite : true,
    control_mode: state.control_mode,
  });
  applySimAction(state.active_action || null);
  applySimCamera(state.camera || null);
  if (state.visual) applySimVisual(state.visual);
  highlightPreset(state.active_action || null);
  if (state.joint_values) syncJointRows(state.joint_values);
}

function applySimVisual(visual) {
  if (!visual || typeof visual !== 'object') return;
  const vp = visual.visual_preset || sim.visual.visual_preset || 'studio_dark';
  const mo = typeof visual.material_override === 'boolean'
    ? visual.material_override : !!sim.visual.material_override;
  const cs = visual.color_scheme || sim.visual.color_scheme || 'star_titanium';
  const cm = visual.camera_mode || sim.visual.camera_mode || 'static';

  sim.visual = {
    visual_preset: vp,
    material_override: mo,
    color_scheme: cs,
    camera_mode: cm,
    visual_preset_label: visual.visual_preset_label || VISUAL_PRESET_LABEL[vp] || vp,
    color_scheme_label: visual.color_scheme_label || COLOR_SCHEME_LABEL[cs] || cs,
    camera_mode_label: visual.camera_mode_label || CAMERA_MODE_LABEL[cm] || cm,
  };

  const key = [vp, mo ? '1' : '0', cs, cm].join('|');
  if (key === sim.visualKey) return;
  sim.visualKey = key;

  if (simEls.visualPresetHost) {
    simEls.visualPresetHost.querySelectorAll('.visual-pill').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.preset === vp);
    });
  }
  if (simEls.materialOverride) {
    simEls.materialOverride.checked = mo;
  }
  if (simEls.colorSchemeHost) {
    setSegActive(simEls.colorSchemeHost, 'scheme', cs);
  }
  if (simEls.cameraModeHost) {
    simEls.cameraModeHost.querySelectorAll('.visual-pill').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.camera === cm);
    });
  }

  const vpLabel = sim.visual.visual_preset_label;
  const csLabel = sim.visual.color_scheme_label;
  const cmLabel = sim.visual.camera_mode_label;
  if (simEls.visualBadge) simEls.visualBadge.textContent = vpLabel + ' · ' + cmLabel;
  if (simEls.visualSummary) {
    simEls.visualSummary.textContent = vpLabel + ' · ' + (mo ? csLabel : '原始材质') + ' · ' + cmLabel;
  }
}

async function loadSimVisual() {
  try {
    const res = await api('/api/sim/visual');
    applySimVisual(res);
  } catch (err) {
    /* 保持默认值 */
  }
}

async function updateSimVisual(patch, label) {
  try {
    const res = await postJSON('/api/sim/visual', patch);
    applySimVisual(res);
    if (sim.state) sim.state.visual = res;
    if (label) toast('info', label);
  } catch (err) {
    toast('err', '影棚设置更新失败', err.message);
    await loadSimVisual();
  }
}

function applySimParams(params) {
  if (!params) return;
  const preset = String(params.gravity_preset || '');
  setSegActive(simEls.gravitySeg, 'gravity', preset);

  if (typeof params.gravity_z === 'number' && simEls.gravityZ.dataset.dragging !== '1') {
    simEls.gravityZ.value = String(Math.max(-20, Math.min(0, params.gravity_z)));
    setRangeFill(simEls.gravityZ);
  }
  if (typeof params.gravity_z === 'number') {
    simEls.gravityZVal.textContent = params.gravity_z.toFixed(2) + ' m/s²';
  }
  if (typeof params.speed === 'number' && simEls.speed.dataset.dragging !== '1') {
    simEls.speed.value = String(params.speed);
    setRangeFill(simEls.speed);
  }
  if (typeof params.speed === 'number') simEls.speedVal.textContent = params.speed.toFixed(2) + 'x';
  if (typeof params.kp === 'number' && simEls.kp.dataset.dragging !== '1') {
    simEls.kp.value = String(params.kp);
    setRangeFill(simEls.kp);
  }
  if (typeof params.kp === 'number') simEls.kpVal.textContent = String(Math.round(params.kp));
  if (typeof params.kd === 'number' && simEls.kd.dataset.dragging !== '1') {
    simEls.kd.value = String(params.kd);
    setRangeFill(simEls.kd);
  }
  if (typeof params.kd === 'number') simEls.kdVal.textContent = String(params.kd);
}

function applySimTelemetry(m) {
  if (!m) return;
  const z = Number(m.base_z);
  const zText = Number.isFinite(z) ? z.toFixed(2) + ' m' : '— m';

  let text = '稳态直立';
  let dot = 'dot-ok';
  if (m.finite === false) { text = '数值异常'; dot = 'dot-err'; }
  else if (m.control_mode === 'paused') { text = '已暂停'; dot = 'dot-idle'; }
  else if (m.fell) { text = '已倒地'; dot = 'dot-warn'; }
  setChip('sim-chip-pose', 'sim-pose-text', dot, text);
  setChip('sim-chip-z', 'sim-base-z', Number.isFinite(z) ? 'dot-ok' : 'dot-idle', zText);
}

function applySimAction(action) {
  if (action && typeof action === 'object') {
    const prefix = action.kind === 'motion' ? '动作库 · ' : '动作 · ';
    simEls.hudAction.textContent = prefix + (action.label || action.action_id || '—');
    const pct = Math.round(clamp01(action.progress) * 100);
    simEls.hudProgress.style.width = pct + '%';
  } else {
    simEls.hudAction.textContent = '空闲';
    simEls.hudProgress.style.width = '0%';
  }
}

function applySimCamera(cam) {
  if (!cam) return;
  const az = Number(cam.azimuth);
  const elv = Number(cam.elevation);
  const dist = Number(cam.distance_scale);
  if (!Number.isFinite(az)) return;
  simEls.camReadout.textContent =
    '方位 ' + az.toFixed(0) + '° · 俯仰 ' + (Number.isFinite(elv) ? elv.toFixed(0) : '—') +
    '° · 距离 ' + (Number.isFinite(dist) ? dist.toFixed(2) : '—');
}

/* ───────────────────────── 预设动作 ───────────────────────── */

function renderSimPresets(presets) {
  const key = presets.map((p) => p.id + ':' + p.label).join('|');
  const active = sim.state && sim.state.active_action;
  if (key !== sim.presetsKey) {
    sim.presetsKey = key;
    sim.activeKey = '';   // 按钮重建后必须重新套用高亮
    simEls.presets.textContent = '';
    presets.forEach((p) => {
      const b = el('button', 'preset-btn');
      b.type = 'button';
      b.dataset.actionId = p.id;
      b.appendChild(el('span', null, p.label || p.id));
      const meta = Number(p.duration) > 0
        ? Number(p.duration).toFixed(1) + 's' + (p.loop ? ' · 循环' : '')
        : '静态姿态';
      b.appendChild(el('small', null, meta));
      b.addEventListener('click', () => playPreset(p.id));
      simEls.presets.appendChild(b);
    });
  }
  simEls.presetEmpty.hidden = presets.length > 0;
  simEls.presets.hidden = presets.length === 0;
  const typeLabel = (sim.state && sim.state.robot_type_label) || '';
  simEls.presetMeta.textContent = (typeLabel ? typeLabel + ' · ' : '') + presets.length + ' 个预设';
  highlightPreset(active || null);
}

function highlightPreset(action) {
  const key = action ? String(action.kind) + ':' + String(action.action_id) : '';
  if (key === sim.activeKey) return;
  sim.activeKey = key;
  simEls.presets.querySelectorAll('.preset-btn').forEach((b) => {
    b.classList.toggle('is-active', !!action && action.kind === 'preset' && b.dataset.actionId === action.action_id);
  });
  if (action && action.kind === 'motion') {
    const opt = Array.prototype.find.call(simEls.motionSelect.options, (o) => o.value === action.action_id);
    if (opt) simEls.motionSelect.value = action.action_id;
  }
}

async function playPreset(actionId) {
  try {
    const res = await postJSON('/api/sim/action', { action_id: actionId });
    if (sim.state) {
      sim.state.active_action = res.active_action || null;
      if (Array.isArray(res.presets)) sim.state.presets = res.presets;
    }
    applySimAction(res.active_action || null);
    if (Array.isArray(res.presets)) renderSimPresets(res.presets);
    else highlightPreset(res.active_action || null);
  } catch (err) {
    toast('err', '动作启动失败', err.message);
  }
}

/* ───────────────────────── 动作库快捷回放 ───────────────────────── */

function renderSimMotions(motions) {
  const key = motions.map((m) => m.motion_id).join('|');
  const host = simEls.motionSelect;
  if (key !== sim.motionsKey) {
    sim.motionsKey = key;
    sim.activeKey = '';   // 下拉重建后允许重新套用动作高亮
    const prev = host.value;
    host.textContent = '';
    if (!motions.length) {
      const o = el('option', null, '动作库为空');
      o.value = '';
      host.appendChild(o);
    } else {
      motions.forEach((m) => {
        const o = el('option', null, (m.name || m.motion_id) + ' · ' + (m.model_id || '未知机型'));
        o.value = m.motion_id;
        host.appendChild(o);
      });
      if (prev && Array.prototype.some.call(host.options, (x) => x.value === prev)) host.value = prev;
    }
  }
  host.disabled = motions.length === 0;
  simEls.motionPlay.disabled = motions.length === 0;
  simEls.motionMeta.textContent = motions.length + ' 个动作';
  updateMotionHint();
}

function updateMotionHint() {
  const id = simEls.motionSelect.value;
  const motions = (sim.state && sim.state.motions) || [];
  const hit = motions.find((m) => m.motion_id === id);
  if (!hit) {
    simEls.motionHint.textContent = '先在「视频与动作烧录」里烧录一个动作，再回到这里一键回放。';
    return;
  }
  simEls.motionHint.textContent = hit.matches_current
    ? '在当前 3D 视窗里循环播放「' + (hit.name || hit.motion_id) + '」。'
    : '播放时会自动切换到「' + modelNameById(hit.model_id) + '」并在 3D 视窗循环播放。';
}

export async function playMotionInStudio(motionId) {
  if (!motionId) {
    toast('warn', '动作库为空', '先在「视频与动作烧录」里烧录一个动作');
    return;
  }
  try {
    const res = await postJSON('/api/sim/action', { motion_id: motionId, loop: true });
    await loadSimState();
    if (res.motion && res.motion.name) {
      toast('ok', '已在仿真台播放：' + res.motion.name, '循环播放 · ' + (res.motion.frames || 0) + ' 帧');
    }
  } catch (err) {
    toast('err', '动作库回放失败', err.message);
  }
}

/* ───────────────────────── 中文分组关节滑块 ───────────────────────── */

function currentGroup() {
  const groups = (sim.state && sim.state.joint_groups) || [];
  return groups.find((g) => g.key === sim.groupKey) || null;
}

function renderSimJointGroups(groups) {
  const list = (groups || []).filter((g) => g && Array.isArray(g.joints) && g.joints.length);
  const key = ((sim.state && sim.state.model_id) || '') + '|' +
    list.map((g) => g.key + ':' + g.joints.map((j) => j.name).join(',')).join(';');

  if (key !== sim.groupsKey) {
    sim.groupsKey = key;
    if (!list.some((g) => g.key === sim.groupKey)) sim.groupKey = list.length ? list[0].key : '';
    simEls.groupTabs.textContent = '';
    list.forEach((g) => {
      const b = el('button', 'tab' + (g.key === sim.groupKey ? ' is-active' : ''));
      b.type = 'button';
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', g.key === sim.groupKey ? 'true' : 'false');
      b.dataset.group = g.key;
      b.appendChild(el('span', null, g.label || g.key));
      b.appendChild(el('span', 'tab-count', g.joints.length));
      b.addEventListener('click', () => {
        sim.groupKey = g.key;
        simEls.groupTabs.querySelectorAll('.tab').forEach((x) => {
          const on = x.dataset.group === g.key;
          x.classList.toggle('is-active', on);
          x.setAttribute('aria-selected', on ? 'true' : 'false');
        });
        renderJointList();
      });
      simEls.groupTabs.appendChild(b);
    });
    renderJointList();
  }

  simEls.jointEmpty.hidden = list.length > 0;
  simEls.jointList.hidden = list.length === 0;
  simEls.groupReset.disabled = list.length === 0;
}

function renderJointList() {
  const group = currentGroup();
  const host = simEls.jointList;
  host.textContent = '';
  sim.jointRows = {};
  if (!group) return;

  group.joints.forEach((j) => {
    const row = el('div', 'joint-row');
    const top = el('div', 'joint-top');
    top.appendChild(el('span', 'joint-name', j.label_zh || j.name));
    const val = el('span', 'joint-val mono');
    const deg = el('span', null, '—');
    const rad = el('span', null, '');
    val.appendChild(deg);
    val.appendChild(rad);
    top.appendChild(val);
    row.appendChild(top);

    const input = document.createElement('input');
    input.type = 'range';
    const lo = Number(j.min);
    const hi = Number(j.max);
    input.min = String(lo);
    input.max = String(hi);
    const span = Math.abs(hi - lo);
    input.step = String(span > 0 ? Math.max(span / 400, 0.0005) : 0.001);
    input.value = String(j.value);
    input.setAttribute('aria-label', j.label_zh || j.name);
    setRangeFill(input);

    const range = el('div', 'joint-range mono',
      '范围 ' + lo.toFixed(2) + ' ~ ' + hi.toFixed(2) + ' rad');

    const rowRef = { input, deg, rad, atom: j, dragging: false };
    sim.jointRows[j.name] = rowRef;
    paintJointRow(rowRef, Number(j.value));

    input.addEventListener('pointerdown', () => { rowRef.dragging = true; });
    input.addEventListener('input', () => {
      rowRef.dragging = true;
      const v = Number(input.value);
      paintJointRow(rowRef, v);
      sim.jointPending[j.name] = v;
      pushJoints();
    });
    const release = () => { rowRef.dragging = false; };
    input.addEventListener('change', release);
    input.addEventListener('pointerup', release);
    input.addEventListener('blur', release);

    row.appendChild(input);
    row.appendChild(range);
    host.appendChild(row);
  });
}

function paintJointRow(rowRef, value) {
  const n = Number(value);
  if (!Number.isFinite(n)) {
    rowRef.deg.textContent = '—';
    rowRef.rad.textContent = '';
    return;
  }
  const d = radToDeg(n);
  rowRef.deg.textContent = (Number.isFinite(d) ? d.toFixed(1) : '—') + '°';
  rowRef.rad.textContent = n.toFixed(3) + ' rad';
}

function syncJointRows(values) {
  if (!values) return;
  Object.keys(sim.jointRows).forEach((name) => {
    const row = sim.jointRows[name];
    if (!row || row.dragging) return;
    const v = Number(values[name]);
    if (!Number.isFinite(v)) return;
    row.input.value = String(v);
    setRangeFill(row.input);
    paintJointRow(row, v);
  });
}

const pushJoints = throttle(async () => {
  const payload = sim.jointPending;
  sim.jointPending = {};
  if (!Object.keys(payload).length) return;
  try {
    const res = await postJSON('/api/sim/joints', { joints: payload });
    if (res.applied) {
      Object.keys(res.applied).forEach((name) => {
        const row = sim.jointRows[name];
        if (row && !row.dragging) {
          row.input.value = String(res.applied[name]);
          setRangeFill(row.input);
          paintJointRow(row, res.applied[name]);
        }
      });
    }
    if (sim.state && res.joint_values) sim.state.joint_values = res.joint_values;
  } catch (err) {
    toast('err', '关节下发失败', err.message);
  }
}, 70);

async function resetJointGroup() {
  const group = currentGroup();
  if (!group) return;
  const values = {};
  group.joints.forEach((j) => { values[j.name] = Number(j.default) || 0; });
  try {
    const res = await postJSON('/api/sim/joints', { joints: values });
    if (res.applied) {
      Object.keys(res.applied).forEach((name) => {
        const row = sim.jointRows[name];
        if (!row) return;
        row.input.value = String(res.applied[name]);
        setRangeFill(row.input);
        paintJointRow(row, res.applied[name]);
      });
    }
    toast('ok', '已复位「' + (group.label || group.key) + '」', group.joints.length + ' 个关节回到默认角度');
  } catch (err) {
    toast('err', '复位失败', err.message);
  }
}

/* ───────────────────────── 物理参数 ───────────────────────── */

const pushSimParams = throttle(async (patch) => {
  try {
    const res = await postJSON('/api/sim/params', patch);
    if (res.params) {
      if (sim.state) sim.state.params = res.params;
      applySimParams(res.params);
    }
  } catch (err) {
    toast('err', '参数下发失败', err.message);
  }
}, 90);

async function setGravityPreset(preset) {
  setSegActive(simEls.gravitySeg, 'gravity', preset);
  try {
    const res = await postJSON('/api/sim/params', { gravity_preset: preset });
    if (res.params) {
      if (sim.state) sim.state.params = res.params;
      applySimParams(res.params);
    }
  } catch (err) {
    toast('err', '重力切换失败', err.message);
  }
}

/* ───────────────────────── 相机交互 ───────────────────────── */

function flushCamera() {
  sim.camTimer = null;
  const p = sim.camPending;
  const payload = {};
  if (p.reset) {
    payload.reset = true;
  } else {
    if (p.az) payload.delta_azimuth = Number(p.az.toFixed(2));
    if (p.el) payload.delta_elevation = Number(p.el.toFixed(2));
    if (p.zoom !== 1) payload.delta_zoom = Number(p.zoom.toFixed(4));
  }
  sim.camPending = { az: 0, el: 0, zoom: 1, reset: false };
  if (!Object.keys(payload).length) return;

  if (sim.ws && sim.ws.readyState === 1) {
    try {
      sim.ws.send(JSON.stringify(Object.assign({ type: 'camera' }, payload)));
      return;
    } catch (e) { /* 落到 REST 兜底 */ }
  }
  postJSON('/api/sim/camera', payload).then((res) => {
    if (res.camera) applySimCamera(res.camera);
  }).catch(() => { /* 拖拽丢帧可接受 */ });
}

function queueCamera(patch) {
  if (patch.reset) {
    sim.camPending = { az: 0, el: 0, zoom: 1, reset: true };
  } else {
    if (patch.az) sim.camPending.az += patch.az;
    if (patch.el) sim.camPending.el += patch.el;
    if (patch.zoom) sim.camPending.zoom *= patch.zoom;
  }
  if (!sim.camTimer) sim.camTimer = setTimeout(flushCamera, 45);
}

async function resetSimCamera() {
  try {
    const res = await postJSON('/api/sim/camera', { reset: true });
    if (res.camera) applySimCamera(res.camera);
  } catch (err) {
    toast('err', '视角重置失败', err.message);
  }
}

function bindViewport() {
  const vp = simEls.viewport;
  if (!vp) return;

  vp.addEventListener('pointerdown', (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    sim.drag = { x: e.clientX, y: e.clientY, id: e.pointerId };
    try { vp.setPointerCapture(e.pointerId); } catch (err) { /* noop */ }
    vp.classList.add('is-dragging');
  });

  vp.addEventListener('pointermove', (e) => {
    if (!sim.drag) return;
    const dx = e.clientX - sim.drag.x;
    const dy = e.clientY - sim.drag.y;
    sim.drag.x = e.clientX;
    sim.drag.y = e.clientY;
    if (!dx && !dy) return;
    queueCamera({ az: dx * 0.4, el: dy * 0.3 });
  });

  const endDrag = () => {
    if (!sim.drag) return;
    try { vp.releasePointerCapture(sim.drag.id); } catch (err) { /* noop */ }
    sim.drag = null;
    vp.classList.remove('is-dragging');
  };
  vp.addEventListener('pointerup', endDrag);
  vp.addEventListener('pointercancel', endDrag);
  vp.addEventListener('pointerleave', endDrag);

  vp.addEventListener('wheel', (e) => {
    e.preventDefault();
    const dy = Number(e.deltaY) || 0;
    if (!dy) return;
    queueCamera({ zoom: dy > 0 ? 1.08 : 0.92 });
  }, { passive: false });

  vp.addEventListener('dblclick', (e) => {
    e.preventDefault();
    resetSimCamera();
  });
}

/* ───────────────────────── /ws/sim 实时流 ───────────────────────── */

export function connectSimWs() {
  if (sim.ws && (sim.ws.readyState === 0 || sim.ws.readyState === 1)) return;
  if (app.activeView !== 'studio') return;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  let ws;
  try {
    ws = new WebSocket(proto + '://' + location.host + '/ws/sim');
  } catch (err) {
    return;
  }
  sim.ws = ws;
  sim.frames = 0;
  sim.fpsStamp = performance.now();

  ws.onmessage = (evt) => {
    let msg;
    try { msg = JSON.parse(evt.data); } catch (e) { return; }
    if (!msg || msg.type !== 'sim_frame') return;
    onSimFrame(msg);
  };
  ws.onclose = () => {
    sim.ws = null;
    sim.connected = false;
    if (app.activeView === 'studio' && sim.wsRetry < 5) {
      sim.wsRetry += 1;
      sim.wsTimer = setTimeout(connectSimWs, 1200);
    }
  };
  ws.onerror = () => { /* onclose 负责重连 */ };
  ws.onopen = () => { sim.wsRetry = 0; sim.connected = true; };
}

export function disconnectSimWs() {
  if (sim.wsTimer) { clearTimeout(sim.wsTimer); sim.wsTimer = null; }
  if (sim.ws) {
    const ws = sim.ws;
    sim.ws = null;
    ws.onclose = null;
    try { ws.close(); } catch (e) { /* noop */ }
  }
  sim.wsRetry = 0;
  sim.connected = false;
}

function onSimFrame(msg) {
  sim.frames += 1;
  const now = performance.now();
  if (now - sim.fpsStamp >= 1000) {
    sim.fps = (sim.frames * 1000) / (now - sim.fpsStamp);
    sim.frames = 0;
    sim.fpsStamp = now;
    setChip('sim-chip-fps', 'sim-fps', sim.fps >= 4 ? 'dot-live' : 'dot-idle',
      sim.fps.toFixed(0) + ' FPS');
  }

  if (msg.frame_jpeg) {
    simEls.frame.src = 'data:image/jpeg;base64,' + msg.frame_jpeg;
    simEls.frame.hidden = false;
    simEls.framePh.hidden = true;
  }

  const prev = sim.state;
  if (!prev || (msg.model_id && msg.model_id !== prev.model_id)) {
    // 模型变了：关节分组 / 预设 / 动作库都要整体重取
    loadSimState();
    return;
  }

  prev.model_name = msg.model_name || prev.model_name;
  prev.robot_type = msg.robot_type || prev.robot_type;
  prev.control_mode = msg.control_mode || prev.control_mode;
  prev.active_action = msg.active_action || null;
  if (msg.params) { prev.params = msg.params; applySimParams(msg.params); }
  if (msg.joint_values) { prev.joint_values = msg.joint_values; syncJointRows(msg.joint_values); }

  simEls.hudModel.textContent = prev.model_name || prev.model_id || '—';
  simEls.hudMode.textContent = '模式 ' + (SIM_MODE_LABEL[prev.control_mode] || prev.control_mode || '—');
  setSegActive(simEls.modeSeg, 'mode', prev.control_mode);
  applySimAction(prev.active_action);
  highlightPreset(prev.active_action);
  applySimCamera(msg.camera || null);
  if (msg.visual) applySimVisual(msg.visual);
  applySimTelemetry({
    base_z: msg.base_z,
    fell: msg.fell,
    finite: msg.finite,
    control_mode: prev.control_mode,
  });
}

export async function loadSimState() {
  try {
    const state = await api('/api/sim/state');
    applySimState(state);
    sim.warned = false;
    simEls.framePhText.textContent = '正在载入 3D 画面…';
    return state;
  } catch (err) {
    simEls.framePhText.textContent = '互动仿真引擎不可用：' + err.message;
    if (!sim.warned) {
      sim.warned = true;
      toast('err', '互动仿真台初始化失败', err.message);
    }
    return null;
  }
}

async function loadSimModel(modelId) {
  if (!modelId) return;
  try {
    const state = await postJSON('/api/sim/load', { model_id: modelId });
    sim.groupKey = '';
    applySimState(state);
    toast('ok', '已切换模型：' + (state.model_name || modelId), '默认进入站立保持');
  } catch (err) {
    toast('err', '模型加载失败', err.message);
    await loadSimState();
  }
}

async function launchSim3D() {
  const btn = $('sim-launch-3d');
  btn.disabled = true;
  try {
    const res = await postJSON('/api/sim/launch_3d', {});
    toast('ok', '已弹出独立 MuJoCo 大窗口', 'PID ' + res.pid + ' · ' + modelNameById(res.model_id));
    app.refreshHealth();
  } catch (err) {
    toast('err', '独立窗口启动失败', err.message);
  } finally {
    btn.disabled = false;
  }
}

/* ───────────────────────── 事件绑定 ───────────────────────── */

export function initStudio() {
  app.applySimState = applySimState;
  app.resetSimGroup = () => { sim.groupKey = ''; };
  app.getStudioVisual = () => {
    const aa = sim.state && sim.state.active_action;
    return {
      visual_preset: sim.visual.visual_preset,
      material_override: sim.visual.material_override,
      color_scheme: sim.visual.color_scheme,
      camera_mode: sim.visual.camera_mode,
      motion_id: aa && aa.kind === 'motion' ? aa.action_id : null,
      action_id: aa && aa.kind === 'preset' ? aa.action_id : null,
    };
  };

  initCollapsible('studio-visual-card', 'studio-visual-toggle', 'studio-visual-body');
  initCollapsible('studio-params-card', 'studio-params-toggle', 'studio-params-body');

  sim.getExportAspect = bindAspectSeg(simEls.exportAspect, '16:9');
  bindExportBar('sim');

  if (simEls.exportBtn) {
    simEls.exportBtn.addEventListener('click', () => {
      const aa = sim.state && sim.state.active_action;
      requestExport('/api/sim/export_mp4', {
        aspect_ratio: sim.getExportAspect(),
        duration_sec: 4.0,
        fps: 24,
        camera_mode: sim.visual.camera_mode,
        visual_preset: sim.visual.visual_preset,
        color_scheme: sim.visual.color_scheme,
        material_override: sim.visual.material_override,
        motion_id: aa && aa.kind === 'motion' ? aa.action_id : null,
        action_id: aa && aa.kind === 'preset' ? aa.action_id : null,
        reveal_finder: false,
      }, 'sim', '仿真视频');
    });
  }

  if (simEls.cloudBtn) simEls.cloudBtn.addEventListener('click', () => app.openCloudDrawer());
  if (simEls.cloudOpenBtn) simEls.cloudOpenBtn.addEventListener('click', () => app.openCloudDrawer());

  if (simEls.visualPresetHost) {
    simEls.visualPresetHost.querySelectorAll('.visual-pill').forEach((b) => {
      b.addEventListener('click', () => {
        const preset = b.dataset.preset;
        if (!preset) return;
        updateSimVisual({ visual_preset: preset }, '视觉风格：' + (VISUAL_PRESET_LABEL[preset] || preset));
      });
    });
  }

  if (simEls.materialOverride) {
    simEls.materialOverride.addEventListener('change', () => {
      const on = !!simEls.materialOverride.checked;
      updateSimVisual({ material_override: on }, on ? '已启用高级材质覆盖' : '已切换为原始 URDF 材质');
    });
  }

  if (simEls.colorSchemeHost) {
    simEls.colorSchemeHost.querySelectorAll('.seg-btn').forEach((b) => {
      b.addEventListener('click', () => {
        const scheme = b.dataset.scheme;
        if (!scheme) return;
        updateSimVisual({ color_scheme: scheme }, '机身配色：' + (COLOR_SCHEME_LABEL[scheme] || scheme));
      });
    });
  }

  if (simEls.cameraModeHost) {
    simEls.cameraModeHost.querySelectorAll('.visual-pill').forEach((b) => {
      b.addEventListener('click', () => {
        const cm = b.dataset.camera;
        if (!cm) return;
        updateSimVisual({ camera_mode: cm }, '电影运镜：' + (CAMERA_MODE_LABEL[cm] || cm));
      });
    });
  }

  loadSimVisual();

  simEls.model.addEventListener('change', () => loadSimModel(simEls.model.value));

  simEls.modeSeg.querySelectorAll('.seg-btn').forEach((b) => {
    b.addEventListener('click', async () => {
      const mode = b.dataset.mode;
      setSegActive(simEls.modeSeg, 'mode', mode);
      try {
        const res = await postJSON('/api/sim/mode', { control_mode: mode });
        if (sim.state) sim.state.control_mode = res.control_mode || mode;
        simEls.hudMode.textContent = '模式 ' + (SIM_MODE_LABEL[res.control_mode] || res.control_mode || mode);
        if (res.metrics) {
          applySimTelemetry({
            base_z: res.metrics.base_z,
            fell: res.metrics.fell,
            finite: res.metrics.finite,
            control_mode: res.control_mode || mode,
          });
        }
      } catch (err) {
        toast('err', '切换控制模式失败', err.message);
        await loadSimState();
      }
    });
  });

  $('sim-cam-reset').addEventListener('click', resetSimCamera);
  $('sim-launch-3d').addEventListener('click', launchSim3D);

  simEls.motionPlay.addEventListener('click', () => playMotionInStudio(simEls.motionSelect.value));
  simEls.motionSelect.addEventListener('change', updateMotionHint);

  simEls.gravitySeg.querySelectorAll('.seg-btn').forEach((b) => {
    b.addEventListener('click', () => setGravityPreset(b.dataset.gravity));
  });

  bindRange(simEls.gravityZ, (v) => {
    simEls.gravityZVal.textContent = v.toFixed(2) + ' m/s²';
    setSegActive(simEls.gravitySeg, 'gravity', 'custom');
    pushSimParams({ gravity_preset: 'custom', gravity_z: v });
  });
  bindRange(simEls.speed, (v) => {
    simEls.speedVal.textContent = v.toFixed(2) + 'x';
    pushSimParams({ speed: v });
  });
  bindRange(simEls.kp, (v) => {
    simEls.kpVal.textContent = String(Math.round(v));
    pushSimParams({ kp: v });
  });
  bindRange(simEls.kd, (v) => {
    simEls.kdVal.textContent = String(v);
    pushSimParams({ kd: v });
  });

  simEls.groupReset.addEventListener('click', resetJointGroup);

  simEls.paramTabs.querySelectorAll('.tab').forEach((b) => {
    b.addEventListener('click', () => {
      const tab = b.dataset.tab;
      simEls.paramTabs.querySelectorAll('.tab').forEach((x) => {
        const on = x === b;
        x.classList.toggle('is-active', on);
        x.setAttribute('aria-selected', on ? 'true' : 'false');
      });
      simEls.panePhysics.hidden = tab !== 'physics';
      simEls.paneJoints.hidden = tab !== 'joints';
    });
  });

  bindViewport();
}

/* 模型库刷新后同步下拉（不打断当前选择） */
export function syncSimModelOptions() {
  const state = sim.state;
  renderSimModelOptions(simEls.model,
    (state && state.model_id) || simEls.model.value,
    (state && (state.model_name || state.model_id)) || '');
}
