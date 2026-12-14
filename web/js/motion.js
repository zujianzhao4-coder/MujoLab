/* 视频与动作烧录：本地视频/示例提取 + GVHMR .npz 一键微分 IK 烧录 + 动作库管理 */

const V = new URL(import.meta.url).search;
const {
  $, el, svg, api, postJSON, toast, app, ICON,
  fmtInt, fmtSeconds, fmtBytes, clamp01, confirmDialog, openLightbox,
} = await import('./core.js' + V);
const { models } = await import('./models.js' + V);
const { playMotionInStudio } = await import('./studio.js' + V);

const MOTION_MODELS = [
  { id: 'robotera_l7', label: '星动纪元 L7 (29-DoF)' },
  { id: 'robotera_star1', label: '星动纪元 STAR1 (55-DoF)' },
  { id: 'unitree_g1', label: '宇树 Unitree G1' },
  { id: 'unitree_h1', label: '宇树 Unitree H1' },
  { id: 'agibot_x2', label: '智元 AgiBot X2' },
];

const motion = {
  file: null,
  example: '',
  examples: [],
  npzFile: null,
  list: [],
  jobId: '',
  jobTimer: null,
  speed: 1,
  observer: null,
};

function populateHumanoidSelect(host) {
  if (!host) return;
  const prev = host.value || 'robotera_l7';
  host.textContent = '';

  const fromCatalog = (models.all || []).filter(
    (m) => (m.category === 'robotera' || m.category === 'humanoid') && m.exists !== false
  );
  if (fromCatalog.length) {
    fromCatalog.forEach((m) => {
      const o = el('option', null, m.name || m.id);
      o.value = m.id;
      host.appendChild(o);
    });
  } else {
    MOTION_MODELS.forEach((m) => {
      const o = el('option', null, m.label);
      o.value = m.id;
      host.appendChild(o);
    });
  }

  if (Array.prototype.some.call(host.options, (o) => o.value === prev)) {
    host.value = prev;
  } else if (Array.prototype.some.call(host.options, (o) => o.value === 'robotera_l7')) {
    host.value = 'robotera_l7';
  }
}

export function syncMotionModels() {
  populateHumanoidSelect($('motion-model'));
  populateHumanoidSelect($('npz-model'));
}

/* ───────────────────────── 视频来源选择 ───────────────────────── */

function updateSourceChip() {
  const chip = $('motion-src');
  if (!chip) return;
  if (motion.file) {
    chip.textContent = '本地文件 · ' + motion.file.name;
    chip.className = 'chip';
  } else if (motion.example) {
    chip.textContent = '示例 · ' + motion.example;
    chip.className = 'chip';
  } else {
    chip.textContent = '未选择视频';
    chip.className = 'chip';
  }
  const clearBtn = $('example-clear');
  if (clearBtn) clearBtn.hidden = !motion.example;
}

function setFile(file) {
  motion.file = file;
  motion.example = '';
  $('dz-file').textContent = file.name + ' · ' + fmtBytes(file.size);
  $('dz-file').hidden = false;
  $('dropzone').classList.add('has-file');
  renderExamples();
  updateSourceChip();
}

function clearFile() {
  motion.file = null;
  $('video-file').value = '';
  $('dz-file').hidden = true;
  $('dropzone').classList.remove('has-file');
}

function setExample(name) {
  motion.example = name;
  clearFile();
  const hit = motion.examples.find((x) => x.name === name);
  if (name && !$('motion-name').value.trim()) {
    const label = (hit && (hit.default_motion_name || hit.title)) || name.replace(/\.[^.]+$/, '');
    $('motion-name').placeholder = '留空则取「' + label + '」';
  }
  renderExamples();
  updateSourceChip();
}

function renderExamples() {
  const host = $('example-list');
  if (!host) return;
  host.textContent = '';
  if (!motion.examples.length) {
    host.appendChild(el('div', 'telemetry-empty', 'examples/ 目录下暂无示例视频。'));
    return;
  }
  motion.examples.forEach((ex) => {
    const b = el('button', 'example' + (motion.example === ex.name ? ' is-active' : ''));
    b.type = 'button';
    if (ex.description) b.title = ex.name + ' · ' + ex.description;
    b.appendChild(svg(ICON.video, 'example-ic'));
    b.appendChild(el('span', 'example-name', ex.title || ex.name));
    b.appendChild(el('span', 'example-size', fmtBytes(ex.size_bytes)));
    b.addEventListener('click', () => setExample(ex.name));
    host.appendChild(b);
  });
}

async function loadExamples() {
  try {
    const data = await api('/api/examples');
    motion.examples = Array.isArray(data.examples) ? data.examples : [];
    renderExamples();
  } catch (err) {
    const host = $('example-list');
    if (host) {
      host.textContent = '';
      host.appendChild(el('div', 'telemetry-empty', '示例列表加载失败：' + err.message));
    }
  }
}

/* ───────────────────────── 视频提取任务 ───────────────────────── */

function setJobView(visible) {
  const job = $('job');
  if (job) job.hidden = !visible;
}

function renderJob(job) {
  const pct = Math.round(clamp01(job.progress) * 100);
  $('job-stage').textContent = job.stage || '—';
  $('job-pct').textContent = pct + '%';
  const bar = $('job-bar');
  bar.style.width = pct + '%';
  bar.classList.toggle('is-failed', job.status === 'failed');

  const lines = [];
  if (job.model_id) lines.push('目标模型 ' + job.model_id);
  if (job.motion_name) lines.push('动作名 ' + job.motion_name);
  if (job.example_name) lines.push('来源 ' + job.example_name);
  if (job.motion_id) lines.push('动作 ID ' + job.motion_id);
  if (job.error) lines.push('错误 ' + job.error);
  $('job-meta').textContent = lines.join('\n');
}

function stopJobPoll() {
  if (motion.jobTimer) { clearInterval(motion.jobTimer); motion.jobTimer = null; }
  motion.jobId = '';
}

async function pollJob(jobId) {
  const btn = $('motion-submit');
  try {
    const job = await api('/api/motions/jobs/' + encodeURIComponent(jobId));
    renderJob(job);
    if (job.status === 'done') {
      stopJobPoll();
      btn.disabled = false;
      btn.classList.remove('is-busy');
      btn.textContent = '提取姿态并烧录动作';
      toast('ok', '动作烧录完成：' + job.motion_name, '动作 ID ' + job.motion_id);
      await loadMotions();
      app.onMotionsChanged(motion.list);
    } else if (job.status === 'failed') {
      stopJobPoll();
      btn.disabled = false;
      btn.classList.remove('is-busy');
      btn.textContent = '提取姿态并烧录动作';
      toast('err', '动作烧录失败', job.error || '');
    }
  } catch (err) {
    stopJobPoll();
    btn.disabled = false;
    btn.classList.remove('is-busy');
    btn.textContent = '提取姿态并烧录动作';
    toast('err', '任务状态查询失败', err.message);
  }
}

async function submitExtract() {
  if (!motion.file && !motion.example) {
    toast('warn', '请先选择视频', '拖入本地文件，或点选一个内置示例视频');
    return;
  }
  const btn = $('motion-submit');
  btn.disabled = true;
  btn.classList.add('is-busy');
  btn.textContent = '提取中…';

  const fd = new FormData();
  if (motion.file) fd.append('file', motion.file, motion.file.name);
  else fd.append('example_name', motion.example);
  fd.append('model_id', $('motion-model').value || 'robotera_l7');
  fd.append('motion_name', $('motion-name').value.trim());
  fd.append('target_fps', '30');
  fd.append('smooth_window', '9');

  try {
    const res = await api('/api/motions/extract', { method: 'POST', body: fd });
    const job = res.job || {};
    motion.jobId = job.job_id;
    renderJob(job);
    setJobView(true);
    toast('info', '已提交提取任务', '动作名 ' + (job.motion_name || '—'));
    stopJobPoll();
    motion.jobId = job.job_id;
    motion.jobTimer = setInterval(() => pollJob(job.job_id), 700);
  } catch (err) {
    btn.disabled = false;
    btn.classList.remove('is-busy');
    btn.textContent = '提取姿态并烧录动作';
    toast('err', '提交失败', err.message);
  }
}

/* ───────────────────────── GVHMR .npz 一键微分 IK 烧录 ───────────────────────── */

function setNpzFile(file) {
  motion.npzFile = file;
  const srcChip = $('npz-src');
  if (srcChip) srcChip.textContent = file ? ('已选 · ' + file.name) : '未选择文件';
  const fileLabel = $('npz-file-name');
  if (fileLabel) {
    if (file) {
      fileLabel.textContent = file.name + ' · ' + fmtBytes(file.size);
      fileLabel.hidden = false;
    } else {
      fileLabel.hidden = true;
    }
  }
  const dz = $('npz-dropzone');
  if (dz) dz.classList.toggle('has-file', !!file);
  if (file && $('npz-name') && !$('npz-name').value.trim()) {
    $('npz-name').placeholder = '留空则取「' + file.name.replace(/\.[^.]+$/, '') + '」';
  }
}

async function submitNpz() {
  if (!motion.npzFile) {
    toast('warn', '请先选择 .npz 文件', '拖入或点击选择 GVHMR 导出的 .npz 动作文件');
    return;
  }
  const btn = $('npz-submit');
  btn.disabled = true;
  btn.classList.add('is-busy');
  btn.textContent = '微分 IK 烧录中…';

  const fd = new FormData();
  fd.append('file', motion.npzFile, motion.npzFile.name);
  fd.append('model_id', ($('npz-model') && $('npz-model').value) || 'robotera_l7');
  const nameVal = $('npz-name') ? $('npz-name').value.trim() : '';
  if (nameVal) fd.append('motion_name', nameVal);

  try {
    const res = await api('/api/motions/import_npz', { method: 'POST', body: fd });
    const m = res.motion || {};
    const stats = res.stats || {};

    const resultBox = $('npz-result');
    if (resultBox) {
      resultBox.hidden = false;
      $('npz-result-title').textContent = '烧录完成 · ' + (m.name || m.motion_id || '—');
      $('npz-result-backend').textContent = stats.backend ? ('IK ' + stats.backend) : '完成';
      const lines = [];
      if (m.motion_id) lines.push('动作 ID ' + m.motion_id);
      if (m.model_id) lines.push('目标机型 ' + m.model_id);
      const frames = stats.frames !== undefined ? stats.frames : m.frame_count;
      const fps = stats.fps !== undefined ? stats.fps : m.target_fps;
      if (frames !== undefined) lines.push('帧数 ' + fmtInt(frames) + (fps ? ' @ ' + Number(fps).toFixed(0) + ' FPS' : ''));
      if (stats.mean_joint_err !== undefined && stats.mean_joint_err !== null) {
        lines.push('平均关节误差 ' + Number(stats.mean_joint_err).toFixed(4) + ' rad');
      }
      $('npz-result-meta').textContent = lines.join(' · ');
    }

    toast('ok', 'GVHMR .npz 烧录完成', (m.name || m.motion_id || '') + (stats.backend ? ' · ' + stats.backend : ''));
    await loadMotions();
    app.onMotionsChanged(motion.list);
  } catch (err) {
    toast('err', 'GVHMR .npz 烧录失败', err.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove('is-busy');
    btn.textContent = '一键微分 IK 烧录';
  }
}

/* ───────────────────────── 动作库渲染与回放 ───────────────────────── */

function previewUrl(id, frames) {
  return '/api/motions/' + encodeURIComponent(id) + '/preview?image=true&frames=' + (frames || 6);
}

function loadThumb(thumb) {
  const id = thumb.dataset.motionId;
  if (!id || thumb.dataset.loaded === '1') return;
  thumb.dataset.loaded = '1';
  thumb.classList.add('is-loading');
  const hint = thumb.querySelector('.motion-thumb-hint');
  if (hint) hint.textContent = '渲染预览中…';

  const img = new Image();
  img.alt = '动作预览';
  img.addEventListener('load', () => {
    thumb.textContent = '';
    thumb.appendChild(img);
    thumb.classList.remove('is-loading');
  });
  img.addEventListener('error', async () => {
    try {
      const data = await api('/api/motions/' + encodeURIComponent(id) + '/preview?frames=6');
      if (data && data.preview_jpeg_b64) {
        const fallback = new Image();
        fallback.alt = '动作预览';
        fallback.addEventListener('load', () => {
          thumb.textContent = '';
          thumb.appendChild(fallback);
          thumb.classList.remove('is-loading');
        });
        fallback.addEventListener('error', () => {
          thumb.classList.remove('is-loading');
          if (hint) hint.textContent = '预览不可用';
        });
        fallback.src = 'data:image/jpeg;base64,' + data.preview_jpeg_b64;
        return;
      }
    } catch (err) { /* 落到下方提示 */ }
    thumb.classList.remove('is-loading');
    if (hint) hint.textContent = '预览不可用';
  });
  img.src = previewUrl(id, 6);
}

function renderMotions() {
  const host = $('motion-list');
  if (!host) return;
  host.textContent = '';
  const list = motion.list;
  $('motion-empty').hidden = list.length > 0;
  host.hidden = list.length === 0;
  $('motion-count').textContent = list.length + ' 个动作';

  if (motion.observer) { motion.observer.disconnect(); motion.observer = null; }

  list.forEach((m) => {
    const card = el('article', 'motion-card');

    const thumb = el('div', 'motion-thumb');
    thumb.appendChild(el('span', 'motion-thumb-hint', '点击生成预览'));
    thumb.addEventListener('click', () => {
      openLightbox((m.name || m.motion_id) + ' · ' + m.model_id, previewUrl(m.motion_id, 8));
    });
    card.appendChild(thumb);

    const body = el('div', 'motion-body');
    const titleRow = el('div', 'motion-title-row');
    titleRow.appendChild(el('div', 'motion-name', m.name || m.motion_id));
    body.appendChild(titleRow);

    const meta = el('div', 'motion-meta');
    const kvs = [
      ['机型', m.model_id],
      ['帧数', fmtInt(m.frame_count)],
      ['时长', fmtSeconds(m.duration)],
      ['FPS', m.target_fps !== undefined && m.target_fps !== null ? Number(m.target_fps).toFixed(0) : '—'],
      ['nq', fmtInt(m.nq)],
      ['nu', fmtInt(m.nu)],
    ];
    kvs.forEach((pair) => {
      const kv = el('span', 'kv');
      kv.appendChild(el('span', 'kv-k', pair[0]));
      kv.appendChild(el('span', 'kv-v', pair[1]));
      meta.appendChild(kv);
    });
    body.appendChild(meta);

    body.appendChild(el('div', 'motion-path', 'motions/' + (m.dir || m.motion_id) + '/'));

    const actions = el('div', 'motion-actions');

    const studioBtn = el('button', 'btn btn-primary btn-sm');
    studioBtn.type = 'button';
    studioBtn.appendChild(svg(ICON.play));
    studioBtn.appendChild(el('span', null, '仿真台播放'));
    studioBtn.addEventListener('click', async () => {
      studioBtn.disabled = true;
      studioBtn.classList.add('is-busy');
      try {
        await playMotionInStudio(m.motion_id);
        app.setView('studio');
      } finally {
        studioBtn.disabled = false;
        studioBtn.classList.remove('is-busy');
      }
    });
    actions.appendChild(studioBtn);

    const pkBtn = el('button', 'btn btn-outline btn-sm');
    pkBtn.type = 'button';
    pkBtn.appendChild(svg(ICON.pk));
    pkBtn.appendChild(el('span', null, '多机 PK 对比'));
    pkBtn.addEventListener('click', () => app.arenaSelectMotion(m.motion_id));
    actions.appendChild(pkBtn);

    const playBtn = el('button', 'btn btn-sm');
    playBtn.type = 'button';
    playBtn.appendChild(svg(ICON.play));
    playBtn.appendChild(el('span', null, '独立 3D 窗口回放'));
    playBtn.addEventListener('click', () => playMotion(m, playBtn));
    actions.appendChild(playBtn);

    const delBtn = el('button', 'btn btn-danger btn-sm');
    delBtn.type = 'button';
    delBtn.appendChild(svg(ICON.trash));
    delBtn.appendChild(el('span', null, '删除'));
    delBtn.addEventListener('click', () => askDelete(m));
    actions.appendChild(delBtn);

    body.appendChild(actions);
    card.appendChild(body);
    host.appendChild(card);

    thumb.dataset.motionId = m.motion_id;
  });

  if ('IntersectionObserver' in window) {
    motion.observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        motion.observer.unobserve(entry.target);
        loadThumb(entry.target);
      });
    }, { rootMargin: '120px' });
    host.querySelectorAll('.motion-thumb').forEach((t) => motion.observer.observe(t));
  } else {
    host.querySelectorAll('.motion-thumb').forEach(loadThumb);
  }
}

async function playMotion(m, btn) {
  btn.disabled = true;
  btn.classList.add('is-busy');
  try {
    const res = await postJSON('/api/motions/' + encodeURIComponent(m.motion_id) + '/play', {
      mode: $('play-mode').value,
      speed: motion.speed,
      loop: $('play-loop').checked,
    });
    toast('ok', '已弹出 3D 回放：' + (m.name || m.motion_id),
      'PID ' + res.pid + ' · ' + (res.mode === 'kinematic' ? '运动学回放' : '物理 PD 跟踪') +
      ' · ' + motion.speed + 'x' + ($('play-loop').checked ? ' · 循环' : ''));
    app.refreshHealth();
  } catch (err) {
    toast('err', '回放启动失败', err.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove('is-busy');
  }
}

function askDelete(m) {
  const line1 = el('p', null, '将永久删除动作「' + (m.name || m.motion_id) + '」及其全部文件：');
  const path = el('p', 'mono', 'motions/' + (m.dir || m.motion_id) + '/');
  const line2 = el('p', null, '此操作不可撤销。');
  confirmDialog('删除动作', [line1, path, line2], '删除', async () => {
    try {
      await api('/api/motions/' + encodeURIComponent(m.motion_id), { method: 'DELETE' });
      toast('ok', '已删除动作：' + (m.name || m.motion_id));
      await loadMotions();
      app.onMotionsChanged(motion.list);
    } catch (err) {
      toast('err', '删除失败', err.message);
    }
  });
}

async function loadMotions() {
  try {
    const data = await api('/api/motions');
    motion.list = Array.isArray(data.motions) ? data.motions : [];
    renderMotions();
  } catch (err) {
    const host = $('motion-list');
    if (host) host.textContent = '';
    $('motion-empty').hidden = false;
    toast('err', '动作库加载失败', err.message);
  }
}

function bindDropzone(dz, input, pattern, onInvalid, onFile) {
  if (!dz || !input) return;
  dz.addEventListener('click', () => input.click());
  dz.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
  });
  input.addEventListener('change', () => {
    const f = input.files && input.files[0];
    if (f) onFile(f);
  });
  ['dragenter', 'dragover'].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.add('is-drag');
    });
  });
  ['dragleave', 'drop'].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.remove('is-drag');
    });
  });
  dz.addEventListener('drop', (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (!files || !files.length) return;
    const f = files[0];
    if (!pattern.test(f.name)) {
      onInvalid();
      return;
    }
    onFile(f);
  });
}

export function onMotionEnter() {
  loadExamples();
  loadMotions();
}

export function initMotion() {
  bindDropzone(
    $('dropzone'),
    $('video-file'),
    /\.(mp4|mov|m4v|avi)$/i,
    () => toast('warn', '不支持的视频格式', '仅支持 .mp4 / .mov / .m4v / .avi'),
    setFile
  );

  bindDropzone(
    $('npz-dropzone'),
    $('npz-file'),
    /\.npz$/i,
    () => toast('warn', '不支持的文件格式', '请拖入 GVHMR 导出的 .npz 文件'),
    setNpzFile
  );

  const exClear = $('example-clear');
  if (exClear) exClear.addEventListener('click', () => setExample(''));

  $('motion-submit').addEventListener('click', submitExtract);
  $('npz-submit').addEventListener('click', submitNpz);

  $('motion-refresh').addEventListener('click', () => {
    loadMotions();
    toast('info', '动作库已刷新');
  });

  document.querySelectorAll('#play-speed .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      motion.speed = Number(b.dataset.speed);
      document.querySelectorAll('#play-speed .seg-btn').forEach((x) => {
        x.classList.toggle('is-active', x === b);
      });
    });
  });

  syncMotionModels();
  updateSourceChip();
}
