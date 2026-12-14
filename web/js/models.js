/* 21 模型库：抽屉式图鉴 + 仿真台模型下拉 */

const V = new URL(import.meta.url).search;
const {
  $, el, svg, api, postJSON, toast, app, ICON, CATEGORY_ICON, fmtInt,
} = await import('./core.js' + V);

export const models = {
  all: [],
  categories: [],
  tab: 'all',
  query: '',
  loaded: false,
};

export function modelNameById(id) {
  const hit = models.all.find((m) => m.id === id);
  return hit ? hit.name : (id || '—');
}

/* ───────────────────────── 分类标签与卡片 ───────────────────────── */

function renderTabs() {
  const host = $('model-tabs');
  if (!host) return;
  host.textContent = '';
  const total = models.all.length;
  const items = [{ key: 'all', title: '全部', count: total }].concat(
    models.categories.map((c) => ({ key: c.key, title: c.title, count: c.count }))
  );
  items.forEach((it) => {
    const b = el('button', 'tab' + (models.tab === it.key ? ' is-active' : ''));
    b.type = 'button';
    b.setAttribute('role', 'tab');
    b.setAttribute('aria-selected', models.tab === it.key ? 'true' : 'false');
    b.appendChild(el('span', null, it.title));
    b.appendChild(el('span', 'tab-count', it.count));
    b.addEventListener('click', () => {
      models.tab = it.key;
      renderTabs();
      renderModels();
    });
    host.appendChild(b);
  });
}

function filteredModels() {
  const q = models.query.trim().toLowerCase();
  return models.all.filter((m) => {
    if (models.tab !== 'all' && m.category !== models.tab) return false;
    if (!q) return true;
    const hay = [m.name, m.vendor, m.description, m.id, m.category_title, m.model_path]
      .filter(Boolean).join(' ').toLowerCase();
    return hay.indexOf(q) !== -1;
  });
}

function renderModels() {
  const grid = $('model-grid');
  if (!grid) return;
  grid.textContent = '';
  const list = filteredModels();
  $('model-empty').hidden = list.length > 0;
  grid.hidden = list.length === 0;

  list.forEach((m) => {
    const card = el('article', 'model-card');

    const top = el('div', 'model-top');
    const icon = el('div', 'model-icon');
    icon.appendChild(svg(CATEGORY_ICON[m.category] || ICON.humanoid));
    top.appendChild(icon);

    const idBox = el('div', 'model-id');
    idBox.appendChild(el('div', 'model-name', m.name));
    idBox.appendChild(el('div', 'model-vendor', m.id));
    top.appendChild(idBox);

    const badge = el('span', 'badge badge-' + m.category, m.category_title || m.category);
    top.appendChild(badge);
    card.appendChild(top);

    const stats = el('div', 'model-stats');
    [['DOF', m.dof], ['nq', m.nq], ['nu', m.nu]].forEach((pair) => {
      const s = el('div', 'stat');
      s.appendChild(el('span', 'stat-k', pair[0]));
      const v = el('span', 'stat-v' + (pair[1] === null || pair[1] === undefined ? ' is-na' : ''),
        fmtInt(pair[1]));
      s.appendChild(v);
      stats.appendChild(s);
    });
    card.appendChild(stats);

    card.appendChild(el('p', 'model-desc', m.description || '—'));

    const foot = el('div', 'model-foot');
    const enter = el('button', 'btn btn-primary btn-sm', '进入仿真台');
    enter.type = 'button';
    enter.disabled = m.exists === false;
    enter.addEventListener('click', () => enterStudio(m, enter));
    foot.appendChild(enter);

    const win = el('button', 'btn btn-sm', '独立大窗口');
    win.type = 'button';
    win.disabled = m.exists === false;
    win.addEventListener('click', () => launchModel(m, win));
    foot.appendChild(win);

    if (m.exists === false) foot.appendChild(el('span', 'model-missing', '文件缺失'));
    card.appendChild(foot);

    grid.appendChild(card);
  });

  const sub = $('models-sub');
  if (sub) {
    sub.textContent = '共 ' + models.all.length + ' 个已验证 URDF / MJCF 模型 · 当前显示 ' + list.length + ' 个';
  }
}

async function enterStudio(m, btn) {
  const original = btn.textContent;
  btn.disabled = true;
  btn.classList.add('is-busy');
  btn.textContent = '载入中…';
  try {
    const state = await postJSON('/api/sim/load', { model_id: m.id });
    app.resetSimGroup();
    app.applySimState(state);
    closeModelDrawer();
    app.setView('studio');
    toast('ok', '已进入互动仿真台：' + m.name, '默认站立保持，立正显示');
  } catch (err) {
    toast('err', '载入仿真台失败：' + m.name, err.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove('is-busy');
    btn.textContent = original;
  }
}

async function launchModel(m, btn) {
  const original = btn.textContent;
  btn.disabled = true;
  btn.classList.add('is-busy');
  btn.textContent = '启动中…';
  try {
    const res = await postJSON('/api/models/' + encodeURIComponent(m.id) + '/launch', {});
    toast('ok', '已启动独立 3D 大窗口：' + m.name, 'PID ' + res.pid + ' · 独立进程运行中');
    app.refreshHealth();
  } catch (err) {
    toast('err', '启动失败：' + m.name, err.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove('is-busy');
    btn.textContent = original;
  }
}

/* ───────────────────────── 抽屉 ───────────────────────── */

export function openModelDrawer() {
  const drawer = $('model-drawer');
  if (!drawer) return;
  drawer.hidden = false;
  if (!models.loaded) loadModels();
  const search = $('model-search');
  if (search) search.focus();
}

export function closeModelDrawer() {
  const drawer = $('model-drawer');
  if (drawer) drawer.hidden = true;
}

export function initModels() {
  const searchInput = $('model-search');
  const searchClear = $('model-search-clear');

  if (searchInput) {
    searchInput.addEventListener('input', () => {
      models.query = searchInput.value;
      searchClear.hidden = searchInput.value.length === 0;
      renderModels();
    });
  }

  if (searchClear) {
    searchClear.addEventListener('click', () => {
      searchInput.value = '';
      models.query = '';
      searchClear.hidden = true;
      renderModels();
      searchInput.focus();
    });
  }

  const openBtn = $('sim-model-drawer-btn');
  if (openBtn) openBtn.addEventListener('click', openModelDrawer);

  $('model-drawer-close').addEventListener('click', closeModelDrawer);
  $('model-drawer-backdrop').addEventListener('click', closeModelDrawer);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !$('model-drawer').hidden) closeModelDrawer();
  });
}

/* ───────────────────────── 数据加载 ───────────────────────── */

export async function loadModels() {
  try {
    const data = await api('/api/models');
    models.all = Array.isArray(data.models) ? data.models : [];
    models.categories = Array.isArray(data.categories) ? data.categories : [];
    models.loaded = true;
    renderTabs();
    renderModels();
    app.onModelsChanged();
  } catch (err) {
    const sub = $('models-sub');
    if (sub) sub.textContent = '模型列表加载失败：' + err.message;
    toast('err', '模型列表加载失败', err.message);
  }
}

/* ───────────────────────── 仿真台模型下拉（4 大类 optgroup） ───────────────────────── */

export function renderSimModelOptions(host, currentId, fallbackName) {
  if (!host) return;
  const current = currentId || host.value || '';
  host.textContent = '';

  const cats = [];
  if (models.categories.length) {
    models.categories.forEach((c) => {
      const list = Array.isArray(c.models) && c.models.length
        ? c.models
        : models.all.filter((m) => m.category === c.key);
      if (list.length) cats.push({ key: c.key, title: c.title || c.key, models: list });
    });
  }
  if (!cats.length) {
    const buckets = new Map();
    models.all.forEach((m) => {
      const key = m.category || 'other';
      if (!buckets.has(key)) buckets.set(key, { key, title: m.category_title || key, models: [] });
      buckets.get(key).models.push(m);
    });
    buckets.forEach((v) => cats.push(v));
  }

  cats.forEach((c) => {
    const og = document.createElement('optgroup');
    og.label = c.title + '（' + c.models.length + '）';
    c.models.forEach((m) => {
      const o = el('option', null, m.name || m.id);
      o.value = m.id;
      og.appendChild(o);
    });
    host.appendChild(og);
  });

  if (!host.options.length) {
    // /api/models 还没回来时，先用后端已加载的模型占位，避免下拉框空白闪烁
    const o = el('option', null, fallbackName || '模型列表加载中…');
    o.value = current;
    host.appendChild(o);
    if (current) host.value = current;
  }
  if (current && Array.prototype.some.call(host.options, (o) => o.value === current)) {
    host.value = current;
  }
}
