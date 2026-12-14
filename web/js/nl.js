/* 自然语言指挥台：本地中文引擎 / 大模型增强、快捷芯片与 API 设置弹窗 */

const V = new URL(import.meta.url).search;
const { $, el, api, postJSON, toast, setChip, openModal } = await import('./core.js' + V);
const { modelNameById } = await import('./models.js' + V);
const { applySimState, loadSimState } = await import('./studio.js' + V);

const SIM_MODE_LABEL = {
  standing_hold: '站立保持',
  pd_servo: 'PD 物理伺服',
  free_physics: '自由重力',
  paused: '暂停',
};

const GRAVITY_NAME_ZH = {
  earth: '地球', moon: '月球', mars: '火星', zero_g: '失重', custom: '自定义',
};

const PARAM_LABEL_ZH = {
  gravity_preset: '重力预设', gravity_z: '重力', speed: '倍速', kp: '刚度 Kp', kd: '阻尼 Kd',
};

const NL_MODE_LABEL = { local: '本地引擎', llm: '大模型增强', local_fallback: '本地兜底' };

const NL_DEFAULT_SUGGESTIONS = [
  '让 L7 站稳向我挥右手',
  '切换到月球重力并做深蹲',
  '放慢到 0.5 倍速播放闪身步',
  '把右手张开再慢慢握拳',
  '切到宇树 G1 并踏步',
  '恢复默认站立',
];

const nl = {
  config: null,
  suggestions: NL_DEFAULT_SUGGESTIONS.slice(),
  busy: false,
};

function renderNlEngineChip() {
  const cfg = nl.config;
  const on = !!(cfg && cfg.configured && cfg.use_llm);
  setChip('nl-engine-chip', 'nl-engine-text', on ? 'dot-live' : 'dot-ok',
    on ? '大模型增强已开启' : '本地中文引擎（免 Key 可用）');
}

function renderNlSuggestions() {
  const host = $('nl-suggestions');
  host.textContent = '';
  nl.suggestions.forEach((text) => {
    const b = el('button', 'nl-chip', text);
    b.type = 'button';
    b.title = text;
    b.disabled = nl.busy;
    b.addEventListener('click', () => sendNlCommand(text));
    host.appendChild(b);
  });
}

async function loadNlConfig() {
  try {
    nl.config = await api('/api/nl/config');
  } catch (err) {
    nl.config = null;
  }
  renderNlEngineChip();
}

async function loadNlSuggestions() {
  try {
    const data = await api('/api/nl/suggestions?limit=8');
    const list = Array.isArray(data.suggestions)
      ? data.suggestions.filter((s) => typeof s === 'string' && s.trim())
      : [];
    const merged = NL_DEFAULT_SUGGESTIONS.slice();
    list.forEach((s) => { if (merged.indexOf(s) === -1) merged.push(s); });
    nl.suggestions = merged.slice(0, 12);
  } catch (err) {
    nl.suggestions = NL_DEFAULT_SUGGESTIONS.slice();
  }
  renderNlSuggestions();
}

function nlParamsText(params) {
  return Object.keys(params).map((k) => {
    const v = params[k];
    const label = PARAM_LABEL_ZH[k] || k;
    if (k === 'gravity_preset') return label + ' ' + (GRAVITY_NAME_ZH[v] || v);
    return label + ' ' + (typeof v === 'number' ? String(Math.round(v * 100) / 100) : String(v));
  }).join(' · ');
}

function nlActionLabel(a) {
  if (!a || typeof a !== 'object') return String(a || '动作');
  const type = String(a.type || '');
  if (type === 'load_model') return '切换模型 · ' + modelNameById(a.model_id);
  if (type === 'action') return '动作 · ' + (a.label || a.action_id || '');
  if (type === 'motion') return '动作库 · ' + (a.name || a.motion_id || '');
  if (type === 'mode') return '模式 · ' + (SIM_MODE_LABEL[a.control_mode] || a.control_mode || '');
  if (type === 'params') return '参数 · ' + nlParamsText(a.params || {});
  if (type === 'joints') return '关节微调 · ' + Object.keys(a.applied || {}).length + ' 个';
  return a.label || type || '动作';
}

function appendNlMessage(role, payload) {
  const host = $('nl-messages');
  const card = el('div', 'nl-msg ' + (role === 'user' ? 'nl-user' : 'nl-bot'));

  if (role === 'user') {
    card.appendChild(el('div', 'nl-bubble', payload));
  } else {
    const mode = String(payload.mode || 'local');
    const head = el('div', 'nl-msg-head');
    const tag = el('span', 'nl-tag', NL_MODE_LABEL[mode] || '本地引擎');
    tag.classList.add(mode === 'llm' ? 'is-llm' : mode === 'local_fallback' ? 'is-fallback' : 'is-local');
    head.appendChild(tag);
    if (payload.model_id) head.appendChild(el('span', 'mono nl-tag', modelNameById(payload.model_id)));
    card.appendChild(head);
    card.appendChild(el('div', 'nl-bubble', payload.reply || '—'));

    const actions = Array.isArray(payload.actions) ? payload.actions : [];
    if (actions.length) {
      const badges = el('div', 'nl-badges');
      actions.forEach((a) => badges.appendChild(el('span', 'nl-badge', nlActionLabel(a))));
      card.appendChild(badges);
    }

    const params = payload.params_changed && typeof payload.params_changed === 'object'
      ? payload.params_changed : {};
    const keys = Object.keys(params);
    if (keys.length) {
      const badges = el('div', 'nl-badges');
      keys.forEach((k) => {
        const v = params[k];
        const text = (PARAM_LABEL_ZH[k] || k) + ' ' +
          (k === 'gravity_preset' ? (GRAVITY_NAME_ZH[v] || v)
            : (typeof v === 'number' ? String(Math.round(v * 100) / 100) : String(v)));
        badges.appendChild(el('span', 'nl-badge is-param', text));
      });
      card.appendChild(badges);
    }

    if (payload.warning) {
      card.classList.add('is-warn');
      card.appendChild(el('div', 'nl-warning', payload.warning));
    }
    if (payload.understood === false) card.classList.add('is-warn');
  }

  host.appendChild(card);
  host.scrollTop = host.scrollHeight;
}

function setNlBusy(busy) {
  nl.busy = busy;
  $('nl-send').disabled = busy;
  $('nl-send').classList.toggle('is-busy', busy);
  $('nl-send').textContent = busy ? '执行中…' : '发送';
  $('nl-input').disabled = busy;
  document.querySelectorAll('#nl-suggestions .nl-chip').forEach((b) => { b.disabled = busy; });
}

async function sendNlCommand(text) {
  const t = String(text || '').trim();
  if (!t || nl.busy) return;
  appendNlMessage('user', t);
  setNlBusy(true);
  try {
    const res = await postJSON('/api/nl/command', { text: t });
    appendNlMessage('bot', res || {});
    if (res && res.state) applySimState(res.state);
    await loadSimState();
    loadNlSuggestions();
  } catch (err) {
    appendNlMessage('bot', {
      mode: 'local',
      reply: '指令执行失败：' + err.message,
      actions: [],
      params_changed: {},
    });
    toast('err', '指令执行失败', err.message);
  } finally {
    setNlBusy(false);
  }
}

/* ───────────────────────── API 设置弹窗 ───────────────────────── */

function nlProviderRow(cfg) {
  const wrap = el('div', 'modal-field');
  wrap.appendChild(el('label', null, '服务商 provider'));
  const sel = el('select');
  sel.id = 'nl-cfg-provider';
  [['deepseek', 'DeepSeek'], ['openai', 'OpenAI'], ['custom', '自定义（OpenAI 兼容）']].forEach((pair) => {
    const o = el('option', null, pair[1]);
    o.value = pair[0];
    sel.appendChild(o);
  });
  sel.value = cfg.provider || 'deepseek';
  wrap.appendChild(sel);
  return { wrap, sel };
}

function nlTextRow(id, label, value, placeholder) {
  const wrap = el('div', 'modal-field');
  wrap.appendChild(el('label', null, label));
  const input = el('input');
  input.type = 'text';
  input.id = id;
  input.value = value || '';
  if (placeholder) input.placeholder = placeholder;
  input.autocomplete = 'off';
  input.spellcheck = false;
  wrap.appendChild(input);
  return { wrap, input };
}

async function openNlSettings() {
  let cfg = nl.config || {};
  try {
    cfg = await api('/api/nl/config');
    nl.config = cfg;
    renderNlEngineChip();
  } catch (err) {
    toast('err', '读取大模型配置失败', err.message);
  }

  const provider = nlProviderRow(cfg);
  const base = nlTextRow('nl-cfg-base-url', '接口地址 base_url', cfg.base_url, 'https://api.deepseek.com/v1');
  const model = nlTextRow('nl-cfg-model', '模型 model', cfg.model, 'deepseek-chat');

  const keyWrap = el('div', 'modal-field');
  keyWrap.appendChild(el('label', null, 'API Key（密码框，仅保存在本机）'));
  const keyInput = el('input');
  keyInput.type = 'password';
  keyInput.id = 'nl-cfg-key';
  keyInput.autocomplete = 'off';
  keyInput.placeholder = cfg.configured
    ? '已配置 ' + (cfg.masked_key || '****') + '（留空保持不变）'
    : '粘贴 API Key';
  keyWrap.appendChild(keyInput);

  const row = el('div', 'modal-row');
  row.appendChild(el('span', null, '启用大模型增强（use_llm）'));
  const sw = el('label', 'switch');
  const useInput = document.createElement('input');
  useInput.type = 'checkbox';
  useInput.id = 'nl-cfg-use-llm';
  useInput.checked = cfg.use_llm !== false;
  sw.appendChild(useInput);
  const track = el('span', 'switch-track');
  track.appendChild(el('span', 'switch-knob'));
  sw.appendChild(track);
  row.appendChild(sw);

  const note = el('div', 'modal-note');
  const b1 = el('b', null, cfg.configured ? '已配置 Key' : '未配置 Key');
  note.appendChild(b1);
  note.appendChild(document.createTextNode(
    cfg.configured
      ? '：' + (cfg.masked_key || '****') + '（来源 ' + (cfg.source || 'runtime') + '）。'
      : '：所有指令由本地中文引擎执行，无需 Key。'));
  note.appendChild(document.createElement('br'));
  note.appendChild(document.createTextNode(
    'Key 只写入本机 ~/.config/robotera-mujoco-studio/llm_config.json（0600），永不回显明文。'));

  provider.sel.addEventListener('change', () => {
    const presets = Array.isArray(cfg.providers) ? cfg.providers : [];
    const hit = presets.find((p) => p.id === provider.sel.value);
    if (hit && hit.base_url) base.input.value = hit.base_url;
    if (hit && hit.model) model.input.value = hit.model;
  });

  const save = async () => {
    const payload = {
      provider: provider.sel.value,
      base_url: base.input.value.trim(),
      model: model.input.value.trim(),
      use_llm: useInput.checked,
    };
    const key = keyInput.value.trim();
    if (key) payload.api_key = key;
    try {
      nl.config = await postJSON('/api/nl/config', payload);
      renderNlEngineChip();
      toast('ok', '大模型配置已保存',
        nl.config.configured ? '大模型增强已开启' : '未配置 Key，继续使用本地中文引擎');
    } catch (err) {
      toast('err', '保存配置失败', err.message);
    }
  };

  const clearKey = async () => {
    try {
      nl.config = await postJSON('/api/nl/config', { clear_key: true });
      renderNlEngineChip();
      keyInput.value = '';
      keyInput.placeholder = '粘贴 API Key';
      toast('info', '已清除 Key', '后续指令全部走本地中文引擎');
    } catch (err) {
      toast('err', '清除 Key 失败', err.message);
    }
  };

  openModal('大模型增强设置',
    [note, provider.wrap, base.wrap, model.wrap, keyWrap, row],
    [
      { label: '清除 Key', cls: 'btn-danger', onClick: clearKey, keepOpen: true },
      { label: '取消', cls: 'btn-ghost' },
      { label: '保存', cls: 'btn-primary', onClick: save },
    ]);
}

export function initNl() {
  $('nl-settings-btn').addEventListener('click', openNlSettings);

  $('nl-send').addEventListener('click', () => {
    const input = $('nl-input');
    const text = input.value;
    input.value = '';
    sendNlCommand(text);
  });

  $('nl-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      const input = $('nl-input');
      const text = input.value;
      input.value = '';
      sendNlCommand(text);
    }
  });

  renderNlSuggestions();
  renderNlEngineChip();
  loadNlConfig();
  loadNlSuggestions();
}
