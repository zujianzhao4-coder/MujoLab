import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clipboard,
  ClipboardCheck,
  Download,
  ExternalLink,
  FolderOpen,
  GitBranch,
  HardDrive,
  Loader2,
  Play,
  RefreshCw,
  RotateCw,
  ShieldCheck,
  Trash2,
  WifiOff,
  X,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type {
  SystemCleanupResult,
  SystemVersionInfo,
  UpdateCheckResult,
  UpdateJobStatus,
} from '@/types';

export interface UpdateModalProps {
  open: boolean;
  versionInfo: SystemVersionInfo | null;
  updateCheck: UpdateCheckResult | null;
  onVersionInfoChange: (info: SystemVersionInfo) => void;
  onUpdateCheckChange: (result: UpdateCheckResult) => void;
  onToast: (msg: string) => void;
  onClose: () => void;
}

type UpdateJobEnvelope = UpdateJobStatus & { job?: UpdateJobStatus };

function installModeLabel(mode?: string): string {
  switch (mode) {
    case 'git':
      return 'Git 源码';
    case 'docker':
      return 'Docker';
    case 'package':
      return 'Python 包';
    default:
      return mode || '本地安装';
  }
}

function formatMb(mb?: number): string {
  if (typeof mb !== 'number' || !Number.isFinite(mb) || mb < 0) return '—';
  if (mb > 0 && mb < 0.1) return '< 0.1 MB';
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(1)} MB`;
}

function formatPublishedDate(raw?: string): string {
  if (!raw) return '';
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw;
  return d.toLocaleDateString('zh-CN', { year: 'numeric', month: '2-digit', day: '2-digit' });
}

function resolveRepoUrl(repo?: string, remoteUrl?: string): string {
  if (remoteUrl && /^https?:\/\//i.test(remoteUrl)) {
    return remoteUrl.replace(/\.git$/i, '');
  }
  if (repo && repo.includes('/')) {
    return `https://github.com/${repo}`;
  }
  return '';
}

function defaultUpgradeHint(mode?: string, repo?: string): string {
  if (mode === 'docker') {
    const image = repo ? `ghcr.io/${repo.toLowerCase()}:latest` : 'mujolab:latest';
    return `docker pull ${image} && docker compose up -d`;
  }
  if (mode === 'package') {
    return 'pip install --upgrade mujolab';
  }
  return 'git pull --ff-only';
}

function unwrapJob(raw: UpdateJobEnvelope): UpdateJobStatus | null {
  if (raw?.job && raw.job.job_id) return raw.job;
  if (raw?.job_id) return raw;
  return null;
}

export const UpdateModal: React.FC<UpdateModalProps> = ({
  open,
  versionInfo,
  updateCheck,
  onVersionInfoChange,
  onUpdateCheckChange,
  onToast,
  onClose,
}) => {
  const [checking, setChecking] = useState(false);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [startingJob, setStartingJob] = useState<false | 'dry' | 'apply'>(false);
  const [job, setJob] = useState<UpdateJobStatus | null>(null);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const [refreshingStats, setRefreshingStats] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [cleanupNotice, setCleanupNotice] = useState<string | null>(null);
  const [relaunching, setRelaunching] = useState<'idle' | 'requesting' | 'waiting' | 'failed'>('idle');
  const [relaunchError, setRelaunchError] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);
  const relaunchTimerRef = useRef<number | null>(null);
  const logBoxRef = useRef<HTMLDivElement | null>(null);
  const onCloseRef = useRef(onClose);
  const onToastRef = useRef(onToast);
  const onVersionInfoChangeRef = useRef(onVersionInfoChange);

  onCloseRef.current = onClose;
  onToastRef.current = onToast;
  onVersionInfoChangeRef.current = onVersionInfoChange;

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const refreshVersion = useCallback(async (silent = false) => {
    if (!silent) setRefreshingStats(true);
    try {
      const info = await apiFetch<SystemVersionInfo>('/api/system/version');
      onVersionInfoChangeRef.current(info);
    } catch {
      /* ignore transient */
    } finally {
      if (!silent) setRefreshingStats(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    void refreshVersion(false);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onCloseRef.current();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, refreshVersion]);

  const stopRelaunchPoll = useCallback(() => {
    if (relaunchTimerRef.current !== null) {
      window.clearTimeout(relaunchTimerRef.current);
      relaunchTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      stopPolling();
      stopRelaunchPoll();
    };
  }, [stopPolling, stopRelaunchPoll]);

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [job?.logs?.length]);

  const pollJob = useCallback(
    (jobId: string) => {
      stopPolling();
      const tick = async () => {
        try {
          const raw = await apiFetch<UpdateJobEnvelope>(
            `/api/system/update/job/${encodeURIComponent(jobId)}`,
          );
          const next = unwrapJob(raw);
          if (!next) {
            stopPolling();
            return;
          }
          setJob(next);
          if (next.status === 'queued' || next.status === 'running') {
            pollTimerRef.current = window.setTimeout(() => {
              void tick();
            }, 900);
          } else {
            stopPolling();
            if (next.status === 'done') {
              void refreshVersion(true);
              if (next.dry_run) {
                onToastRef.current('预演更新完成，未修改本地文件');
              } else {
                const verSuffix = next.new_version ? `（v${next.new_version}）` : '';
                onToastRef.current(`新版本已就绪${verSuffix}，重启后立即生效`);
              }
            } else if (next.status === 'failed') {
              onToastRef.current(next.error || '原地更新失败，请查看日志');
            }
          }
        } catch (err) {
          stopPolling();
          const msg = err instanceof Error ? err.message : '轮询更新任务失败';
          setJob((prev) =>
            prev
              ? {
                  ...prev,
                  status: 'failed',
                  error: msg,
                }
              : prev,
          );
        }
      };
      void tick();
    },
    [stopPolling, refreshVersion],
  );

  const handleCheckUpdate = async () => {
    if (checking) return;
    setChecking(true);
    setCheckError(null);
    try {
      const res = await apiFetch<UpdateCheckResult>('/api/system/update/check?force=true');
      onUpdateCheckChange(res);
      if (!res.network_ok) {
        onToastRef.current(res.note || '无法连接更新服务器');
      } else if (res.update_available) {
        onToastRef.current(`发现新版本 v${res.latest_version}`);
      } else {
        onToastRef.current(`当前已是最新版本 v${res.current_version}`);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : '检查更新失败';
      setCheckError(msg);
      onToastRef.current(msg);
    } finally {
      setChecking(false);
    }
  };

  const handleApplyUpdate = async (dryRun: boolean) => {
    if (startingJob || job?.status === 'queued' || job?.status === 'running') return;
    setStartingJob(dryRun ? 'dry' : 'apply');
    setCheckError(null);
    try {
      const raw = await postJSON<UpdateJobEnvelope>('/api/system/update/apply', {
        dry_run: dryRun,
      });
      const started = unwrapJob(raw);
      if (!started) {
        throw new Error('后端未返回有效的更新任务 ID');
      }
      setJob(started);
      if (started.status === 'queued' || started.status === 'running') {
        pollJob(started.job_id);
      } else if (started.status === 'done') {
        void refreshVersion(true);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : '启动更新任务失败';
      setCheckError(msg);
      onToastRef.current(msg);
    } finally {
      setStartingJob(false);
    }
  };

  const handleRelaunch = async () => {
    if (relaunching === 'requesting' || relaunching === 'waiting') return;
    setRelaunching('requesting');
    setRelaunchError(null);
    stopRelaunchPoll();
    try {
      const res = await postJSON<{ ok: boolean; mode?: string; message?: string }>(
        '/api/system/update/relaunch',
        {},
      );
      if (!res?.ok) {
        throw new Error(res?.message || '重启请求未能启动');
      }
      setRelaunching('waiting');
      onToastRef.current(res.message || '正在重启 MujoLab，请稍候…');

      const startedAt = Date.now();
      let sawOffline = false;
      const pollHealth = async () => {
        if (Date.now() - startedAt > 30000) {
          setRelaunching('failed');
          setRelaunchError('重启等待超时，请手动重新打开 MujoLab。');
          return;
        }
        try {
          const resp = await fetch('/api/health', { cache: 'no-store' });
          if (resp.ok && (sawOffline || Date.now() - startedAt >= 2800)) {
            stopRelaunchPoll();
            window.location.reload();
            return;
          }
          if (!resp.ok) sawOffline = true;
        } catch {
          sawOffline = true;
        }
        relaunchTimerRef.current = window.setTimeout(() => {
          void pollHealth();
        }, 700);
      };
      relaunchTimerRef.current = window.setTimeout(() => {
        void pollHealth();
      }, 1200);
    } catch (err) {
      const msg = err instanceof Error ? err.message : '重启失败，请手动重新打开 MujoLab';
      setRelaunching('failed');
      setRelaunchError(msg);
      onToastRef.current(msg);
    }
  };

  const handleCopyCommand = (cmd: string) => {
    if (!cmd) return;
    navigator.clipboard?.writeText(cmd).then(
      () => {
        setCopiedCmd(true);
        window.setTimeout(() => setCopiedCmd(false), 1800);
      },
      () => onToastRef.current('复制命令失败'),
    );
  };

  const handleCleanup = async () => {
    if (cleaning) return;
    setCleaning(true);
    setCleanupNotice(null);
    try {
      const res = await postJSON<SystemCleanupResult>('/api/system/cleanup', {
        logs: true,
        work: true,
      });
      if (res.storage && versionInfo) {
        onVersionInfoChangeRef.current({ ...versionInfo, storage: res.storage });
      }
      await refreshVersion(true);
      const freedText =
        typeof res.freed_mb === 'number' && Number.isFinite(res.freed_mb)
          ? `已释放 ${formatMb(res.freed_mb)}`
          : res.message || '临时目录与旧日志已清理';
      setCleanupNotice(freedText);
      onToastRef.current(freedText);
    } catch (err) {
      const msg = err instanceof Error ? err.message : '清理缓存失败';
      onToastRef.current(msg);
    } finally {
      setCleaning(false);
    }
  };

  if (!open) return null;

  const currentVersion = versionInfo?.version || updateCheck?.current_version || '2.1.0';
  const installMode = versionInfo?.install_mode || updateCheck?.install_mode || 'git';
  const repo = versionInfo?.repo || updateCheck?.repo || '';
  const repoUrl = resolveRepoUrl(repo, versionInfo?.git?.remote_url);
  const releasesUrl =
    updateCheck?.release_url || (repoUrl ? `${repoUrl}/releases` : '');
  const canAutoUpdate =
    updateCheck !== null ? updateCheck.can_auto_update : installMode === 'git';
  const upgradeCmd =
    updateCheck?.upgrade_hint?.trim() || defaultUpgradeHint(installMode, repo);
  const jobBusy =
    Boolean(startingJob) || job?.status === 'queued' || job?.status === 'running';
  const rawProg = typeof job?.progress === 'number' && Number.isFinite(job.progress) ? job.progress : 0;
  const progressPct = job
    ? Math.max(0, Math.min(100, Math.round(rawProg <= 1.0 ? rawProg * 100 : rawProg)))
    : 0;
  const storage = versionInfo?.storage;

  return (
    <div
      id="system-update-modal"
      role="dialog"
      aria-modal="true"
      aria-label="版本更新与工作区整理"
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-4 bg-slate-900/25 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[640px] max-h-[88vh] flex flex-col rounded-2xl bg-white border border-slate-200/90 shadow-2xl overflow-hidden text-[#1D1D1F]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="px-5 py-3.5 border-b border-slate-200/80 flex items-center justify-between gap-3 bg-white shrink-0">
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-[15px] font-semibold tracking-tight text-[#1D1D1F]">
                {versionInfo?.app_name || 'MujoLab'}
              </h2>
              <span className="px-2 py-0.5 rounded-full bg-blue-50 border border-blue-200/80 text-[11px] font-mono-num font-semibold text-[#0071E3]">
                v{currentVersion}
              </span>
              <span className="px-2 py-0.5 rounded-full bg-[#F5F7FA] border border-slate-200/80 text-[11px] font-medium text-slate-600">
                {installModeLabel(installMode)}
              </span>
            </div>
            <div className="mt-1 flex items-center gap-2 flex-wrap text-[11.5px] text-slate-500">
              {versionInfo?.git?.branch && (
                <span className="inline-flex items-center gap-1 font-mono-num">
                  <GitBranch className="w-3 h-3 text-slate-400" />
                  <span>{versionInfo.git.branch}</span>
                  {versionInfo.git.commit && (
                    <span className="text-slate-400">@ {versionInfo.git.commit.slice(0, 7)}</span>
                  )}
                </span>
              )}
              {versionInfo?.git?.dirty && (
                <span className="px-1.5 py-0.2 rounded bg-amber-50 border border-amber-200 text-amber-700 text-[10.5px] font-medium">
                  有未提交修改
                </span>
              )}
              {repoUrl && (
                <a
                  href={repoUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[#0071E3] hover:underline"
                >
                  <span>{repo || 'GitHub 仓库'}</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
              {(versionInfo?.python_version || versionInfo?.platform) && (
                <span className="text-slate-400">
                  {[
                    versionInfo.python_version ? `Python ${versionInfo.python_version}` : '',
                    versionInfo.platform || '',
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </span>
              )}
            </div>
          </div>

          <button
            type="button"
            aria-label="关闭窗口"
            onClick={onClose}
            className="p-1.5 rounded-xl text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition cursor-pointer shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5 bg-white">
          {/* Section 1: 版本与在线更新 */}
          <section className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Download className="w-4 h-4 text-[#0071E3]" />
                <h3 className="text-[13px] font-semibold text-[#1D1D1F]">版本与在线更新</h3>
              </div>
              <button
                type="button"
                disabled={checking || jobBusy}
                onClick={() => void handleCheckUpdate()}
                className="px-3 py-1.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 disabled:opacity-50 border border-slate-200/80 text-[12px] font-medium text-slate-700 flex items-center gap-1.5 transition cursor-pointer"
              >
                {checking ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-[#0071E3]" />
                ) : (
                  <RefreshCw className="w-3.5 h-3.5 text-slate-500" />
                )}
                <span>{checking ? '检查中…' : '检查更新'}</span>
              </button>
            </div>

            {checkError && (
              <div className="px-3.5 py-2.5 rounded-xl bg-rose-50 border border-rose-200/80 text-[12px] text-rose-700 flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{checkError}</span>
              </div>
            )}

            {/* Update Status Card */}
            {updateCheck ? (
              !updateCheck.network_ok ? (
                <div className="p-3.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 flex items-start gap-2.5">
                  <WifiOff className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
                  <div className="min-w-0 text-[12px] text-slate-600">
                    <div className="font-medium text-slate-800">暂无法获取远端版本信息</div>
                    {updateCheck.note && (
                      <div className="mt-0.5 text-slate-500">{updateCheck.note}</div>
                    )}
                  </div>
                </div>
              ) : !updateCheck.update_available && !updateCheck.app_needs_refresh ? (
                <div className="p-3.5 rounded-xl bg-emerald-50/70 border border-emerald-200/80 flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                    <div className="text-[12.5px] text-emerald-900">
                      <span className="font-semibold">已是最新版本</span>
                      <span className="ml-1.5 font-mono-num text-emerald-700">
                        v{updateCheck.current_version}
                      </span>
                      {updateCheck.note && (
                        <div className="text-[11.5px] text-emerald-700/80 mt-0.5">
                          {updateCheck.note}
                        </div>
                      )}
                    </div>
                  </div>
                  {releasesUrl && (
                    <a
                      href={releasesUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="text-[11.5px] font-medium text-emerald-700 hover:underline inline-flex items-center gap-1 shrink-0"
                    >
                      <span>发布记录</span>
                      <ExternalLink className="w-3 h-3" />
                    </a>
                  )}
                </div>
              ) : (
                <div className="p-3.5 rounded-xl bg-[#F5F7FA] border border-blue-200/90 space-y-2.5">
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="w-2 h-2 rounded-full bg-[#0071E3]" />
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        {updateCheck.latest_version && updateCheck.latest_version !== updateCheck.current_version
                          ? `可用新版本 v${updateCheck.latest_version}`
                          : typeof updateCheck.commits_behind === 'number' && updateCheck.commits_behind > 0
                            ? '发现远端新提交'
                            : '桌面应用包待原地同步'}
                      </span>
                      {typeof updateCheck.commits_behind === 'number' &&
                        updateCheck.commits_behind > 0 && (
                          <span className="px-1.5 py-0.5 rounded bg-blue-100/80 text-[10.5px] font-mono-num text-[#0071E3]">
                            落后 {updateCheck.commits_behind} 次提交
                          </span>
                        )}
                      {updateCheck.app_needs_refresh && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-100/90 text-[10.5px] text-amber-800 font-medium">
                          MujoLab.app 待同步
                        </span>
                      )}
                      {updateCheck.published_at && (
                        <span className="text-[11px] text-slate-400 font-mono-num">
                          {formatPublishedDate(updateCheck.published_at)}
                        </span>
                      )}
                    </div>
                    {releasesUrl && (
                      <a
                        href={releasesUrl}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[11.5px] font-medium text-[#0071E3] hover:underline inline-flex items-center gap-1"
                      >
                        <span>GitHub Release</span>
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    )}
                  </div>

                  {updateCheck.app_needs_refresh && updateCheck.app_refresh_reason && (
                    <div className="px-2.5 py-1.5 rounded-lg bg-amber-50 border border-amber-200/80 text-[11.5px] text-amber-800">
                      {updateCheck.app_refresh_reason}
                    </div>
                  )}

                  {updateCheck.note && !updateCheck.release_notes && (
                    <div className="text-[11.5px] text-slate-600">{updateCheck.note}</div>
                  )}

                  {updateCheck.release_notes && (
                    <div className="p-2.5 rounded-lg bg-white border border-slate-200/70 max-h-32 overflow-y-auto text-[11.5px] leading-relaxed text-slate-600 whitespace-pre-wrap">
                      {updateCheck.release_notes}
                    </div>
                  )}
                </div>
              )
            ) : (
              <div className="p-3.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 text-[12px] text-slate-500">
                点击右上角「检查更新」查询最新版本与发布说明。
              </div>
            )}

            {/* Auto-update Controls (Git) OR Manual Command (Docker / Pip) */}
            {canAutoUpdate ? (
              <div className="p-3.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 space-y-3">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="text-[12px] text-slate-600">
                    {versionInfo?.git?.dirty
                      ? '检测到未提交修改，建议先执行预演更新确认变更。'
                      : '支持原地拉取源码并同步前端与依赖。'}
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      disabled={jobBusy}
                      onClick={() => void handleApplyUpdate(true)}
                      className="px-3 py-1.5 rounded-xl bg-white hover:bg-slate-100 disabled:opacity-50 border border-slate-200/90 text-[12px] font-medium text-slate-700 flex items-center gap-1.5 transition cursor-pointer"
                    >
                      {startingJob === 'dry' ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Play className="w-3.5 h-3.5 text-slate-500" />
                      )}
                      <span>预演更新 (Dry Run)</span>
                    </button>
                    <button
                      type="button"
                      disabled={jobBusy}
                      onClick={() => void handleApplyUpdate(false)}
                      className="px-3 py-1.5 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:opacity-50 text-white text-[12px] font-semibold flex items-center gap-1.5 transition cursor-pointer shadow-xs"
                    >
                      {startingJob === 'apply' ||
                      (job && !job.dry_run && (job.status === 'queued' || job.status === 'running')) ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <RotateCw className="w-3.5 h-3.5" />
                      )}
                      <span>一键原地更新</span>
                    </button>
                  </div>
                </div>

                {/* Live Update Job Progress & Terminal Log Box */}
                {job && (
                  <div className="space-y-2 pt-1 border-t border-slate-200/70">
                    <div className="flex items-center justify-between gap-2 text-[11.5px]">
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10.5px] font-medium ${
                            job.status === 'done'
                              ? 'bg-emerald-100 text-emerald-700'
                              : job.status === 'failed'
                                ? 'bg-rose-100 text-rose-700'
                                : 'bg-blue-100 text-[#0071E3]'
                          }`}
                        >
                          {job.dry_run ? '预演 · ' : ''}
                          {job.status === 'queued'
                            ? '排队中'
                            : job.status === 'running'
                              ? '执行中'
                              : job.status === 'done'
                                ? '已完成'
                                : '失败'}
                        </span>
                        <span className="text-slate-600 truncate">{job.step || '准备中…'}</span>
                      </div>
                      <span className="font-mono-num text-slate-500 shrink-0">{progressPct}%</span>
                    </div>

                    <div className="h-1.5 w-full rounded-full bg-slate-200/90 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          job.status === 'failed'
                            ? 'bg-rose-500'
                            : job.status === 'done'
                              ? 'bg-emerald-500'
                              : 'bg-[#0071E3]'
                        }`}
                        style={{ width: `${progressPct}%` }}
                      />
                    </div>

                    {job.error && (
                      <div className="px-3 py-2 rounded-lg bg-rose-50 border border-rose-200 text-[11.5px] text-rose-700">
                        {job.error}
                      </div>
                    )}

                    {job.status === 'done' && job.restart_required && !job.dry_run && (
                      <div className="px-3 py-2.5 rounded-lg bg-emerald-50 border border-emerald-200 text-[12px] text-emerald-900 flex items-center justify-between gap-3 flex-wrap">
                        <div className="flex items-center gap-2 min-w-0">
                          {relaunching === 'requesting' || relaunching === 'waiting' ? (
                            <Loader2 className="w-4 h-4 text-emerald-600 animate-spin shrink-0" />
                          ) : (
                            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                          )}
                          <span>
                            {relaunching === 'requesting' || relaunching === 'waiting'
                              ? '正在重启 MujoLab，请稍候…'
                              : relaunchError
                                ? relaunchError
                                : `新版本已就绪${job.new_version ? `（v${job.new_version}）` : ''}，重启后立即生效`}
                          </span>
                        </div>
                        <button
                          type="button"
                          disabled={relaunching === 'requesting' || relaunching === 'waiting'}
                          onClick={() => void handleRelaunch()}
                          className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-60 text-white text-[12px] font-semibold flex items-center gap-1.5 transition cursor-pointer shrink-0 shadow-xs"
                        >
                          {relaunching === 'requesting' || relaunching === 'waiting' ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <RotateCw className="w-3.5 h-3.5" />
                          )}
                          <span>
                            {relaunching === 'requesting' || relaunching === 'waiting'
                              ? '重启中…'
                              : '立即重启生效'}
                          </span>
                        </button>
                      </div>
                    )}

                    <div
                      ref={logBoxRef}
                      className="max-h-44 overflow-y-auto rounded-xl bg-[#0F172A] text-slate-200 p-3 font-mono text-[11px] leading-relaxed space-y-0.5"
                    >
                      {job.logs && job.logs.length > 0 ? (
                        job.logs.map((line, idx) => (
                          <div key={idx} className="whitespace-pre-wrap break-all">
                            {line}
                          </div>
                        ))
                      ) : (
                        <div className="text-slate-400">等待任务日志输出…</div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="p-3.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium text-slate-700">
                    当前为 {installModeLabel(installMode)} 安装，请在终端执行以下命令升级：
                  </span>
                  {releasesUrl && (
                    <a
                      href={releasesUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="text-[11.5px] font-medium text-[#0071E3] hover:underline inline-flex items-center gap-1 shrink-0"
                    >
                      <span>GitHub Releases</span>
                      <ExternalLink className="w-3 h-3" />
                    </a>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <code className="flex-1 px-3 py-2 rounded-lg bg-white border border-slate-200/90 font-mono text-[11.5px] text-slate-800 overflow-x-auto whitespace-nowrap">
                    {upgradeCmd}
                  </code>
                  <button
                    type="button"
                    onClick={() => handleCopyCommand(upgradeCmd)}
                    className="px-2.5 py-2 rounded-lg bg-white hover:bg-slate-100 border border-slate-200/90 text-[11.5px] font-medium text-slate-700 flex items-center gap-1 transition cursor-pointer shrink-0"
                  >
                    {copiedCmd ? (
                      <>
                        <ClipboardCheck className="w-3.5 h-3.5 text-emerald-600" />
                        <span className="text-emerald-700">已复制</span>
                      </>
                    ) : (
                      <>
                        <Clipboard className="w-3.5 h-3.5 text-slate-500" />
                        <span>复制</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            )}
          </section>

          <hr className="border-slate-200/80" />

          {/* Section 2: 工作区目录与缓存整理 */}
          <section className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <HardDrive className="w-4 h-4 text-[#0071E3]" />
                <h3 className="text-[13px] font-semibold text-[#1D1D1F]">工作区目录与缓存整理</h3>
              </div>
              {refreshingStats && (
                <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                  <Loader2 className="w-3 h-3 animate-spin" />
                  <span>刷新占用中…</span>
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
              {/* logs/ */}
              <div className="p-3 rounded-xl bg-[#F5F7FA] border border-slate-200/80">
                <div className="flex items-center justify-between gap-1 text-[11.5px] text-slate-500">
                  <span className="font-mono-num font-medium text-slate-700">logs/</span>
                  <span>日志</span>
                </div>
                <div className="mt-1.5 text-[15px] font-semibold font-mono-num text-[#1D1D1F]">
                  {formatMb(storage?.logs_mb)}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500">
                  {typeof storage?.logs_files === 'number' ? `${storage.logs_files} 个文件` : '—'}
                </div>
              </div>

              {/* work/ */}
              <div className="p-3 rounded-xl bg-[#F5F7FA] border border-slate-200/80">
                <div className="flex items-center justify-between gap-1 text-[11.5px] text-slate-500">
                  <span className="font-mono-num font-medium text-slate-700">work/</span>
                  <span>临时目录</span>
                </div>
                <div className="mt-1.5 text-[15px] font-semibold font-mono-num text-[#1D1D1F]">
                  {formatMb(storage?.work_mb)}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500">
                  {typeof storage?.work_dirs === 'number' ? `${storage.work_dirs} 个目录` : '—'}
                </div>
              </div>

              {/* exports/ */}
              <div className="p-3 rounded-xl bg-[#F5F7FA] border border-slate-200/80">
                <div className="flex items-center justify-between gap-1 text-[11.5px] text-slate-500">
                  <span className="font-mono-num font-medium text-slate-700">exports/</span>
                  <span className="inline-flex items-center gap-0.5 text-[10.5px] text-emerald-700">
                    <ShieldCheck className="w-3 h-3" />
                    <span>只读保护</span>
                  </span>
                </div>
                <div className="mt-1.5 text-[15px] font-semibold font-mono-num text-[#1D1D1F]">
                  {formatMb(storage?.exports_mb)}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500">
                  {typeof storage?.exports_files === 'number'
                    ? `${storage.exports_files} 个导出文件`
                    : '—'}
                </div>
              </div>

              {/* models/ */}
              <div className="p-3 rounded-xl bg-[#F5F7FA] border border-slate-200/80">
                <div className="flex items-center justify-between gap-1 text-[11.5px] text-slate-500">
                  <span className="font-mono-num font-medium text-slate-700">models/</span>
                  <span>模型资产</span>
                </div>
                <div className="mt-1.5 text-[15px] font-semibold font-mono-num text-[#1D1D1F]">
                  {formatMb(storage?.models_mb)}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500 inline-flex items-center gap-1">
                  <FolderOpen className="w-3 h-3 text-slate-400" />
                  <span>长期保留</span>
                </div>
              </div>

              {/* policies/ */}
              <div className="p-3 rounded-xl bg-[#F5F7FA] border border-slate-200/80">
                <div className="flex items-center justify-between gap-1 text-[11.5px] text-slate-500">
                  <span className="font-mono-num font-medium text-slate-700">policies/</span>
                  <span>RL 策略</span>
                </div>
                <div className="mt-1.5 text-[15px] font-semibold font-mono-num text-[#1D1D1F]">
                  {formatMb(storage?.policies_mb)}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500 inline-flex items-center gap-1">
                  <FolderOpen className="w-3 h-3 text-slate-400" />
                  <span>长期保留</span>
                </div>
              </div>
            </div>

            <div className="p-3.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 flex items-center justify-between gap-3 flex-wrap">
              <div className="space-y-0.5 min-w-0">
                <div className="text-[12px] text-slate-600 flex items-center gap-1.5">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                  <span>永不删除 exports/ 演示视频、models/ 与 policies/</span>
                </div>
                {cleanupNotice && (
                  <div className="text-[11.5px] text-emerald-700 font-medium">{cleanupNotice}</div>
                )}
              </div>
              <button
                type="button"
                disabled={cleaning}
                onClick={() => void handleCleanup()}
                className="px-3 py-1.5 rounded-xl bg-white hover:bg-rose-50 hover:text-rose-700 hover:border-rose-200 disabled:opacity-50 border border-slate-200/90 text-[12px] font-medium text-slate-700 flex items-center gap-1.5 transition cursor-pointer shrink-0"
              >
                {cleaning ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Trash2 className="w-3.5 h-3.5" />
                )}
                <span>{cleaning ? '清理中…' : '清理临时目录与旧日志'}</span>
              </button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
