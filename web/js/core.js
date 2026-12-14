/* Robotera MuJoCo Console — 前端基础设施
   DOM 小工具、HTTP、Toast、弹窗与导出条；零外部依赖。 */

export const $ = (id) => document.getElementById(id);

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

export function svg(path, cls) {
  const wrap = document.createElement('span');
  wrap.innerHTML =
    '<svg viewBox="0 0 16 16" aria-hidden="true"' + (cls ? ' class="' + cls + '"' : '') + '>' +
    path + '</svg>';
  return wrap.firstChild;
}

export const ICON = {
  ok: '<path d="M3.4 8.4 6.6 11.6 12.6 4.8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>',
  warn: '<path d="M8 2.2 14.4 13.2H1.6z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/><path d="M8 6.4v3.3" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="8" cy="11.4" r=".8" fill="currentColor"/>',
  err: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="m5.8 5.8 4.4 4.4m0-4.4-4.4 4.4" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>',
  info: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M8 7.2v4" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="8" cy="4.9" r=".85" fill="currentColor"/>',
  video: '<rect x="1.6" y="3.6" width="8.6" height="8.8" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M10.2 6.6 14 4.6v6.8l-3.8-2" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/>',
  play: '<path d="M5 3.4v9.2l7.2-4.6z" fill="currentColor"/>',
  trash: '<path d="M3 4.4h10M6.2 4.4V3.2h3.6v1.2M4.3 4.4l.6 8.2h6.2l.6-8.2" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>',
  humanoid: '<circle cx="8" cy="3.3" r="1.5" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M8 5v4.2M4.6 6.6 8 6l3.4.6M8 9.2 5.6 14M8 9.2 10.4 14" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>',
  hand: '<path d="M5.2 8.4V3.6a1 1 0 0 1 2 0v4M7.2 7.4V2.8a1 1 0 0 1 2 0v4.6M9.2 7.6V3.9a1 1 0 0 1 2 0v5.2M11.2 8.6V6.4a1 1 0 0 1 2 0v4.2c0 2.2-1.6 3.9-3.9 3.9H7.8c-1.4 0-2.4-.6-3.1-1.7L2.6 9.8a1 1 0 0 1 1.7-1l.9 1.3" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>',
  arm: '<path d="M2.6 13.2h3.2M4.2 13.2V9.6l4.2-3.4 3 2.6-2 2.2" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/><circle cx="8.4" cy="6.2" r="1.3" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M11.4 8.8 13.6 11v2.2" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>',
  quad: '<path d="M2.4 10.4h7.6l2.4-2.6 1.2.5" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/><path d="M4 10.4 3.2 13.6M8.2 10.4 9 13.6M10 10.4l1.4 3.2" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/><path d="M2.4 10.4 3.6 7.8h3.4" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>',
  pk: '<path d="M2.4 3.2h4.2v4.2H2.4zM9.4 3.2h4.2v4.2H9.4zM2.4 9.6h4.2v4.2H2.4zM9.4 9.6h4.2v4.2H9.4z" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/>',
};

export const CATEGORY_ICON = {
  robotera: ICON.humanoid,
  humanoid: ICON.humanoid,
  hand_arm: ICON.hand,
  quadruped_fun: ICON.quad,
};

/* 跨模块动作总线：app.js 启动时填入，避免子模块之间循环依赖 */
export const app = {
  activeView: 'studio',
  lastExportedFile: '',
  setView: () => {},
  applySimState: () => {},
  resetSimGroup: () => {},
  refreshHealth: () => {},
  onModelsChanged: () => {},
  onMotionsChanged: () => {},
  arenaSelectMotion: () => {},
  openCloudDrawer: () => {},
  syncClipToCloud: async () => null,
  refreshCloudStatus: async () => null,
  getStudioVisual: () => null,
};

/* ───────────────────────── 格式化 ───────────────────────── */

export function fmtInt(v) {
  return (v === null || v === undefined || Number.isNaN(Number(v))) ? '—' : String(Math.round(Number(v)));
}

export function fmtSeconds(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(2) + ' s' : '—';
}

export function fmtBytes(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return '—';
  if (v < 1024) return v + ' B';
  if (v < 1024 * 1024) return (v / 1024).toFixed(1) + ' KB';
  return (v / 1024 / 1024).toFixed(1) + ' MB';
}

export function fmtPct(v, digits) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '—';
  return (n * 100).toFixed(digits === undefined ? 1 : digits) + '%';
}

export function clamp01(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

export function radToDeg(v) {
  const n = Number(v);
  return Number.isFinite(n) ? (n * 180) / Math.PI : NaN;
}

export function debounce(fn, wait) {
  let timer = null;
  return function (...args) {
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => { timer = null; fn.apply(null, args); }, wait);
  };
}

export function throttle(fn, wait) {
  let last = 0;
  let timer = null;
  let pending = null;
  return function (...args) {
    pending = args;
    const elapsed = Date.now() - last;
    if (elapsed >= wait) {
      last = Date.now();
      const a = pending;
      pending = null;
      fn.apply(null, a);
      return;
    }
    if (!timer) {
      timer = setTimeout(() => {
        timer = null;
        last = Date.now();
        if (pending) {
          const a = pending;
          pending = null;
          fn.apply(null, a);
        }
      }, wait - elapsed);
    }
  };
}

/* ───────────────────────── 表单小工具 ───────────────────────── */

export function setSegActive(host, dataKey, value) {
  if (!host) return;
  host.querySelectorAll('.seg-btn').forEach((b) => {
    b.classList.toggle('is-active', b.dataset[dataKey] === value);
  });
}

export function setRangeFill(input) {
  if (!input) return;
  const min = Number(input.min);
  const max = Number(input.max);
  const span = max - min;
  const pct = span > 0 ? ((Number(input.value) - min) / span) * 100 : 0;
  input.style.setProperty('--fill', Math.min(100, Math.max(0, pct)).toFixed(1) + '%');
}

/* 滑块统一绑定：拖拽期间不回写后端数值，松开后才允许同步 */
export function bindRange(input, onValue) {
  if (!input) return;
  input.addEventListener('pointerdown', () => { input.dataset.dragging = '1'; });
  input.addEventListener('input', () => {
    input.dataset.dragging = '1';
    setRangeFill(input);
    onValue(Number(input.value));
  });
  const release = () => { delete input.dataset.dragging; };
  input.addEventListener('change', release);
  input.addEventListener('pointerup', release);
  input.addEventListener('blur', release);
  setRangeFill(input);
}

export function bindAspectSeg(host, initial, onChange) {
  let current = initial || '16:9';
  if (!host) return () => current;
  setSegActive(host, 'aspect', current);
  host.querySelectorAll('.seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      const val = b.dataset.aspect || '16:9';
      current = val;
      setSegActive(host, 'aspect', val);
      if (onChange) onChange(val);
    });
  });
  return () => current;
}

export function initCollapsible(cardId, toggleId, bodyId) {
  const card = $(cardId);
  const toggle = $(toggleId);
  const body = $(bodyId);
  if (!card || !toggle || !body) return;
  toggle.addEventListener('click', () => {
    const open = !card.classList.contains('is-open');
    card.classList.toggle('is-open', open);
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    body.hidden = !open;
  });
}

export function setChip(chipId, textId, dotCls, text) {
  const chip = $(chipId);
  if (!chip) return;
  const dot = chip.querySelector('.dot');
  if (dot) dot.className = 'dot ' + dotCls;
  const label = $(textId);
  if (label) label.textContent = text;
}

/* ───────────────────────── HTTP ───────────────────────── */

export async function api(path, options) {
  const res = await fetch(path, options || {});
  let data = null;
  const ctype = res.headers.get('content-type') || '';
  if (ctype.indexOf('application/json') !== -1) {
    data = await res.json().catch(() => null);
  } else {
    data = await res.text().catch(() => null);
  }
  if (!res.ok) {
    let detail = 'HTTP ' + res.status;
    if (data && typeof data === 'object' && data.detail !== undefined) {
      detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } else if (typeof data === 'string' && data) {
      detail = data.slice(0, 200);
    }
    const err = new Error(detail);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export function postJSON(path, body) {
  return api(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
}

/* ───────────────────────── Toast ───────────────────────── */

export function toast(kind, message, detail) {
  const host = $('toasts');
  if (!host) return;
  const node = el('div', 'toast toast-' + kind);
  const icon = svg(ICON[kind] || ICON.info, 'toast-ic');
  const text = el('div', 'toast-text');
  text.appendChild(el('div', null, message));
  if (detail) text.appendChild(el('div', 'mono', detail));
  node.appendChild(icon);
  node.appendChild(text);
  host.appendChild(node);
  const ttl = kind === 'err' ? 6000 : 3600;
  setTimeout(() => {
    node.classList.add('is-out');
    setTimeout(() => node.remove(), 200);
  }, ttl);
}

/* ───────────────────────── Modal ───────────────────────── */

const modal = $('modal');
let modalCleanup = null;

export function closeModal() {
  if (!modal) return;
  modal.hidden = true;
  $('modal-actions').textContent = '';
  $('modal-body').textContent = '';
  if (modalCleanup) { modalCleanup(); modalCleanup = null; }
}

export function openModal(title, bodyNodes, actions) {
  $('modal-title').textContent = title;
  const body = $('modal-body');
  body.textContent = '';
  bodyNodes.forEach((n) => body.appendChild(n));
  const host = $('modal-actions');
  host.textContent = '';
  actions.forEach((a) => {
    const b = el('button', 'btn ' + (a.cls || ''), a.label);
    b.type = 'button';
    b.addEventListener('click', () => {
      if (a.onClick) a.onClick();
      if (a.keepOpen !== true) closeModal();
    });
    host.appendChild(b);
  });
  modal.hidden = false;
  const onKey = (e) => {
    if (e.key === 'Escape') closeModal();
  };
  document.addEventListener('keydown', onKey);
  modalCleanup = () => document.removeEventListener('keydown', onKey);
  const primary = host.querySelector('.btn-primary') || host.querySelector('.btn');
  if (primary) primary.focus();
}

export function confirmDialog(title, lines, confirmLabel, onConfirm) {
  const nodes = lines.map((l) => (l instanceof Node ? l : el('p', null, l)));
  openModal(title, nodes, [
    { label: '取消', cls: 'btn-ghost' },
    { label: confirmLabel, cls: 'btn-danger', onClick: onConfirm },
  ]);
}

/* ───────────────────────── Lightbox ───────────────────────── */

const lightbox = $('lightbox');

export function openLightbox(title, src) {
  $('lightbox-title').textContent = title;
  $('lightbox-img').src = src;
  lightbox.hidden = false;
}

export function closeLightbox() {
  lightbox.hidden = true;
  $('lightbox-img').removeAttribute('src');
}

/* ───────────────────────── 导出结果条（多机 PK / Sim2Sim / 灵巧手共用） ───────────────────────── */

export function showExportBar(prefix, res) {
  const bar = $(prefix + '-export-bar');
  if (!bar) return;
  const filename = String(res.filename || '');
  if (filename) app.lastExportedFile = filename;
  const nameEl = $(prefix + '-export-name');
  const metaEl = $(prefix + '-export-meta');
  const dl = $(prefix + '-export-download');
  if (nameEl) nameEl.textContent = filename || '—';
  if (metaEl) {
    const parts = [];
    if (res.width && res.height) parts.push(res.width + '×' + res.height);
    if (res.aspect_ratio) parts.push(res.aspect_ratio);
    if (res.frames !== undefined && res.frames !== null) parts.push(fmtInt(res.frames) + ' 帧');
    if (res.duration_sec !== undefined && res.duration_sec !== null) parts.push(fmtSeconds(res.duration_sec));
    if (res.size_bytes !== undefined && res.size_bytes !== null) parts.push(fmtBytes(res.size_bytes));
    metaEl.textContent = parts.length ? parts.join(' · ') : (res.path || '—');
  }
  if (dl) dl.href = '/api/exports/' + encodeURIComponent(filename);
  bar.hidden = false;
}

export async function revealExport(prefix) {
  const nameEl = $(prefix + '-export-name');
  const filename = nameEl ? String(nameEl.textContent || '').trim() : '';
  if (!filename || filename === '—') {
    toast('warn', '还没有导出文件', '先点击导出 MP4');
    return;
  }
  try {
    const res = await postJSON('/api/exports/reveal', { filename });
    toast(res.revealed ? 'ok' : 'info',
      res.revealed ? '已在 Finder 中定位' : '文件已就绪（当前环境无法打开 Finder）',
      res.path || filename);
  } catch (err) {
    toast('err', 'Finder 定位失败', err.message);
  }
}

export function bindExportBar(prefix) {
  const reveal = $(prefix + '-export-reveal');
  if (reveal) reveal.addEventListener('click', () => revealExport(prefix));
  const sync = $(prefix + '-export-sync');
  if (sync) {
    sync.addEventListener('click', () => {
      const nameEl = $(prefix + '-export-name');
      const filename = nameEl ? String(nameEl.textContent || '').trim() : '';
      if (!filename || filename === '—') {
        toast('warn', '还没有导出文件', '先点击导出 MP4');
        return;
      }
      app.syncClipToCloud(filename, sync);
    });
  }
}

/* 导出 MP4 的统一调用：后端未接入时如实报错，不伪造成功 */
export async function requestExport(path, payload, prefix, label, btnOverride) {
  const btn = btnOverride || $(prefix + '-export');
  if (btn) {
    btn.disabled = true;
    btn.classList.add('is-busy');
  }
  try {
    const res = await postJSON(path, payload || {});
    showExportBar(prefix, res);
    const dimLabel = res.width && res.height ? (' (' + res.width + '×' + res.height + ')') : '';
    toast('ok', label + '已导出' + dimLabel, res.filename || res.path || '');
    app.refreshCloudStatus();
    return res;
  } catch (err) {
    toast('err', label + '失败', err.message);
    return null;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.classList.remove('is-busy');
    }
  }
}

/* ───────────────────────── 全局一次性绑定 ───────────────────────── */

export function initOverlays() {
  $('modal-backdrop').addEventListener('click', closeModal);
  $('lightbox-close').addEventListener('click', closeLightbox);
  $('lightbox-backdrop').addEventListener('click', closeLightbox);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && lightbox && !lightbox.hidden) closeLightbox();
  });
}
