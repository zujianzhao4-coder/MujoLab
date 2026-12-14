/* Level 2：Colab Blender 4K 6-DoF 轨迹包导出与 rclone 云盘同步 */

const V = new URL(import.meta.url).search;
const {
  $, el, api, postJSON, toast, app, setChip, fmtInt, fmtBytes, bindAspectSeg,
} = await import('./core.js' + V);

const cloud = {
  status: null,
};

const els = {
  drawer: $('cloud-drawer'),
  backdrop: $('cloud-drawer-backdrop'),
  closeBtn: $('cloud-drawer-close'),
  refreshBtn: $('cloud-refresh-btn'),
  rcloneText: $('cloud-rclone-text'),
  gdriveText: $('cloud-gdrive-text'),
  statusMeta: $('cloud-status-meta'),
  bundleName: $('bundle-name'),
  bundleDuration: $('bundle-duration'),
  bundleFps: $('bundle-fps'),
  bundleAspect: $('bundle-aspect'),
  bundleUpload: $('bundle-upload-toggle'),
  bundleExportBtn: $('bundle-export-btn'),
  bundleResult: $('bundle-result'),
  bundleResultName: $('bundle-result-name'),
  bundleResultBadge: $('bundle-result-badge'),
  bundleResultMeta: $('bundle-result-meta'),
  bundleResultCloud: $('bundle-result-cloud'),
  clipSelect: $('cloud-clip-select'),
  syncBtn: $('cloud-sync-btn'),
  syncResult: $('cloud-sync-result'),
  syncResultTitle: $('cloud-sync-result-title'),
  syncResultList: $('cloud-sync-result-list'),
};

function renderClipSelect(recentExports) {
  const host = els.clipSelect;
  if (!host) return;
  const prev = host.value;
  host.textContent = '';

  const autoOpt = el('option', null, '自动选择最新导出的 MP4' + (app.lastExportedFile ? (' (' + app.lastExportedFile + ')') : ''));
  autoOpt.value = '';
  host.appendChild(autoOpt);

  const list = Array.isArray(recentExports) ? recentExports : [];
  list.forEach((item) => {
    const fname = typeof item === 'string' ? item : (item && item.filename);
    if (!fname || !/\.mp4$/i.test(fname)) return;
    const sizeText = item && item.size_bytes ? (' · ' + fmtBytes(item.size_bytes)) : '';
    const opt = el('option', null, fname + sizeText);
    opt.value = fname;
    host.appendChild(opt);
  });

  if (prev && Array.prototype.some.call(host.options, (o) => o.value === prev)) {
    host.value = prev;
  } else if (app.lastExportedFile && Array.prototype.some.call(host.options, (o) => o.value === app.lastExportedFile)) {
    host.value = app.lastExportedFile;
  } else {
    host.value = '';
  }
}

function renderCloudStatus(st) {
  cloud.status = st;
  const rcloneOk = !!(st && st.rclone_available);
  const gdriveOk = !!(st && st.gdrive_main_ready);

  if (rcloneOk && gdriveOk) {
    setChip('chip-cloud', 'chip-cloud-text', 'dot-ok', '云盘已就绪');
  } else if (rcloneOk) {
    setChip('chip-cloud', 'chip-cloud-text', 'dot-warn', '云盘待配置');
  } else {
    setChip('chip-cloud', 'chip-cloud-text', 'dot-idle', '离线模式');
  }

  setChip(
    'cloud-rclone-chip',
    'cloud-rclone-text',
    rcloneOk ? 'dot-ok' : 'dot-warn',
    rcloneOk ? ('rclone 可用' + (st.rclone_path ? ' · ' + st.rclone_path : '')) : 'rclone 不可用'
  );
  setChip(
    'cloud-gdrive-chip',
    'cloud-gdrive-text',
    gdriveOk ? 'dot-ok' : 'dot-warn',
    gdriveOk ? 'gdrive-main: 已就绪' : 'gdrive-main: 未就绪'
  );

  if (els.statusMeta) {
    const lines = [];
    const remotes = Array.isArray(st && st.remotes) ? st.remotes : [];
    lines.push('remotes: ' + (remotes.length ? remotes.join(', ') : '无'));
    if (st && st.remote_bundles_dir) lines.push('场景包目录: ' + st.remote_bundles_dir);
    if (st && st.remote_clips_dir) lines.push('成品目录: ' + st.remote_clips_dir);
    if (st && st.reason) lines.push('说明: ' + st.reason);
    els.statusMeta.textContent = lines.join('\n');
  }

  renderClipSelect(st && st.recent_exports);
}

export async function refreshCloudStatus() {
  try {
    const st = await api('/api/cloud/status');
    let exportsList = Array.isArray(st.recent_exports) ? st.recent_exports : [];
    if (!exportsList.length) {
      try {
        const exp = await api('/api/exports');
        if (exp && Array.isArray(exp.exports)) exportsList = exp.exports;
      } catch (e) { /* ignore fallback errors */ }
    }
    st.recent_exports = exportsList;
    renderCloudStatus(st);
    return st;
  } catch (err) {
    setChip('chip-cloud', 'chip-cloud-text', 'dot-err', '云盘状态未知');
    if (els.statusMeta) els.statusMeta.textContent = '读取云盘状态失败：' + err.message;
    return null;
  }
}

export function openCloudDrawer(focusClip) {
  if (!els.drawer) return;
  els.drawer.hidden = false;
  if (focusClip && els.clipSelect) {
    app.lastExportedFile = focusClip;
  }
  refreshCloudStatus();
}

export function closeCloudDrawer() {
  if (els.drawer) els.drawer.hidden = true;
}

async function exportSceneBundle() {
  const btn = els.bundleExportBtn;
  if (!btn) return;
  btn.disabled = true;
  btn.classList.add('is-busy');

  const rawName = els.bundleName ? els.bundleName.value.trim() : '';
  const dur = els.bundleDuration ? Number(els.bundleDuration.value) : 3.0;
  const fps = els.bundleFps ? Number(els.bundleFps.value) : 30;
  const upload = !!(els.bundleUpload && els.bundleUpload.checked);
  const studioCtx = app.getStudioVisual ? (app.getStudioVisual() || {}) : {};

  const payload = {
    name: rawName || null,
    duration_sec: Number.isFinite(dur) && dur > 0 ? dur : 3.0,
    fps: Number.isFinite(fps) && fps > 0 ? fps : 30,
    aspect_ratio: els.getBundleAspect ? els.getBundleAspect() : '16:9',
    camera_mode: studioCtx.camera_mode || null,
    visual_preset: studioCtx.visual_preset || null,
    color_scheme: studioCtx.color_scheme || null,
    motion_id: studioCtx.motion_id || null,
    action_id: studioCtx.action_id || null,
    upload_to_cloud: upload,
  };

  try {
    const res = await postJSON('/api/export/scene_bundle', payload);
    if (els.bundleResult) els.bundleResult.hidden = false;
    if (els.bundleResultName) els.bundleResultName.textContent = res.filename || res.path || 'bundle.npz';
    if (els.bundleResultBadge) {
      els.bundleResultBadge.textContent = res.cloud_synced ? '已同步云盘' : '本地已导出';
      els.bundleResultBadge.className = 'badge ' + (res.cloud_synced ? 'badge-robotera' : '');
    }
    if (els.bundleResultMeta) {
      const parts = [
        fmtInt(res.frames) + ' 帧',
        fmtInt(res.nbody) + ' nbody',
        (res.fps ? Number(res.fps).toFixed(0) : '30') + ' FPS',
      ];
      els.bundleResultMeta.textContent = parts.join(' · ') + (res.path ? (' · ' + res.path) : '');
    }
    if (els.bundleResultCloud) {
      els.bundleResultCloud.textContent = res.remote_path
        ? ('远端路径：' + res.remote_path)
        : (res.message || '仅保存于本地 exports/bundles/，可手动上传 Colab 使用。');
    }
    toast('ok', '6-DoF 轨迹包已导出', (res.filename || '') + (res.cloud_synced ? ' · 已上传云盘' : ''));
    refreshCloudStatus();
  } catch (err) {
    toast('err', '6-DoF 轨迹包导出失败', err.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove('is-busy');
  }
}

export async function syncClipToCloud(filename, triggerBtn) {
  const btn = triggerBtn || els.syncBtn;
  if (btn) {
    btn.disabled = true;
    btn.classList.add('is-busy');
  }
  const chosen = filename !== undefined ? filename : (els.clipSelect ? els.clipSelect.value : '');
  const payload = chosen ? { filename: chosen } : {};

  try {
    const res = await postJSON('/api/cloud/sync_clip', payload);
    if (els.syncResult) els.syncResult.hidden = false;
    if (els.syncResultTitle) {
      els.syncResultTitle.textContent = res.message || ('同步目标：' + (res.remote_dir || 'gdrive-main:CreatorHub/03_Ready_Clips/'));
    }
    if (els.syncResultList) {
      els.syncResultList.textContent = '';
      const files = Array.isArray(res.synced_files) ? res.synced_files : [];
      if (!files.length) {
        els.syncResultList.appendChild(el('div', 'cloud-sync-item', res.message || '无文件同步'));
      } else {
        files.forEach((f) => {
          const row = el('div', 'cloud-sync-item');
          const left = el('div', null);
          left.appendChild(el('div', 'mono', f.filename || '—'));
          left.appendChild(el('div', null, f.remote_path || f.message || '—'));
          const badge = el('span', 'badge ' + (f.ok ? 'badge-robotera' : ''), f.ok ? '已同步' : '未同步');
          row.appendChild(left);
          row.appendChild(badge);
          els.syncResultList.appendChild(row);
        });
      }
    }
    const files = Array.isArray(res.synced_files) ? res.synced_files : [];
    const anyOk = files.some((f) => f.ok);
    const first = files[0];
    toast(
      anyOk ? 'ok' : 'warn',
      anyOk ? '已同步到云盘' : '云盘同步未完成',
      (first && (first.remote_path || first.message)) || res.message || ''
    );
    return res;
  } catch (err) {
    toast('err', '云盘同步失败', err.message);
    return null;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.classList.remove('is-busy');
    }
  }
}

export function initCloud() {
  app.openCloudDrawer = openCloudDrawer;
  app.syncClipToCloud = syncClipToCloud;
  app.refreshCloudStatus = refreshCloudStatus;

  const chip = $('chip-cloud');
  if (chip) chip.addEventListener('click', () => openCloudDrawer());

  if (els.closeBtn) els.closeBtn.addEventListener('click', closeCloudDrawer);
  if (els.backdrop) els.backdrop.addEventListener('click', closeCloudDrawer);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && els.drawer && !els.drawer.hidden) closeCloudDrawer();
  });

  if (els.refreshBtn) els.refreshBtn.addEventListener('click', refreshCloudStatus);
  els.getBundleAspect = bindAspectSeg(els.bundleAspect, '16:9');
  if (els.bundleExportBtn) els.bundleExportBtn.addEventListener('click', exportSceneBundle);
  if (els.syncBtn) els.syncBtn.addEventListener('click', () => syncClipToCloud());

  refreshCloudStatus();
}
