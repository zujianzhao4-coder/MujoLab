import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clipboard,
  ClipboardCheck,
  Download,
  ExternalLink,
  HardDrive,
  Loader2,
  Play,
  RefreshCw,
  Server,
  ShieldAlert,
  Square,
  Terminal,
  Wrench,
  X,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type {
  EnvComponentStatus,
  EnvDeployJob,
  EnvStatusReport,
} from '@/types';

interface EnvDrawerProps {
  open: boolean;
  envStatus: EnvStatusReport | null;
  loading: boolean;
  onRefresh: () => Promise<void>;
  onDeployed: () => Promise<void>;
  onToast: (msg: string) => void;
  onClose: () => void;
}

const STATUS_SORT_ORDER: Record<EnvComponentStatus['status'], number> = {
  error: 0,
  missing: 1,
  outdated: 2,
  warning: 3,
  ok: 4,
};

const STATUS_STYLE: Record<
  EnvComponentStatus['status'],
  { label: string; badge: string; dot: string }
> = {
  ok: {
    label: '就绪',
    badge: 'bg-emerald-50 text-emerald-700 border-emerald-200/80',
    dot: 'bg-emerald-500',
  },
  missing: {
    label: '缺失',
    badge: 'bg-rose-50 text-rose-700 border-rose-200/80',
    dot: 'bg-rose-500',
  },
  outdated: {
    label: '版本不符',
    badge: 'bg-amber-50 text-amber-700 border-amber-200/80',
    dot: 'bg-amber-500',
  },
  warning: {
    label: '提醒',
    badge: 'bg-amber-50 text-amber-700 border-amber-200/80',
    dot: 'bg-amber-500',
  },
  error: {
    label: '异常',
    badge: 'bg-rose-50 text-rose-700 border-rose-200/80',
    dot: 'bg-rose-600',
  },
};

export const EnvDrawer: React.FC<EnvDrawerProps> = ({
  open,
  envStatus,
  loading,
  onRefresh,
  onDeployed,
  onToast,
  onClose,
}) => {
  const [filterCat, setFilterCat] = useState<string>('issues');
  const [mirrorKey, setMirrorKey] = useState<string>('tsinghua');
  const [customMirrorUrl, setCustomMirrorUrl] = useState<string>('');
  const [includeOptional, setIncludeOptional] = useState<boolean>(false);
  const [activeJob, setActiveJob] = useState<EnvDeployJob | null>(null);
  const [starting, setStarting] = useState<boolean>(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [expandedCmds, setExpandedCmds] = useState<Record<string, boolean>>({});

  const logEndRef = useRef<HTMLDivElement | null>(null);
  const lastDoneJobRef = useRef<string | null>(null);
  const userPickedFilterRef = useRef<boolean>(false);
  const onDeployedRef = useRef(onDeployed);
  const onToastRef = useRef(onToast);
  const onCloseRef = useRef(onClose);
  onDeployedRef.current = onDeployed;
  onToastRef.current = onToast;
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCloseRef.current();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  // Auto-default filter to 'issues' whenever issues exist on drawer open (user can 1-click toggle to 'all')
  useEffect(() => {
    if (!open) {
      userPickedFilterRef.current = false;
      return;
    }
    if (userPickedFilterRef.current || !envStatus) return;
    const sum = envStatus.summary;
    const issueCount =
      (sum?.missing_required ?? 0) + (sum?.missing_optional ?? 0) + (sum?.warnings ?? 0);
    setFilterCat(issueCount > 0 ? 'issues' : 'all');
  }, [open, envStatus?.summary?.missing_required, envStatus?.summary?.missing_optional, envStatus?.summary?.warnings]);

  useEffect(() => {
    if (envStatus?.mirror?.key) {
      setMirrorKey(envStatus.mirror.key);
      if (envStatus.mirror.key === 'custom' && envStatus.mirror.index_url) {
        setCustomMirrorUrl(envStatus.mirror.index_url);
      }
    }
  }, [envStatus?.mirror?.key, envStatus?.mirror?.index_url]);

  // Recover active deployment job if drawer re-opens mid-run
  useEffect(() => {
    if (!open) return;
    if (envStatus?.active_job_id && (!activeJob || activeJob.job_id !== envStatus.active_job_id)) {
      apiFetch<{ ok: boolean; job: EnvDeployJob }>(`/api/env/jobs/${envStatus.active_job_id}`)
        .then((res) => {
          if (res.job) setActiveJob(res.job);
        })
        .catch(() => {});
    }
  }, [open, envStatus?.active_job_id]);

  // Poll active deployment job cleanly while running (deps stay stable across 60Hz WebGL frames)
  const jobId = activeJob?.job_id ?? null;
  const jobRunning = activeJob?.status === 'queued' || activeJob?.status === 'running';

  useEffect(() => {
    if (!jobId || !jobRunning) return;
    let alive = true;
    let timer = 0;

    const pollOnce = async () => {
      try {
        const res = await apiFetch<{ ok: boolean; job: EnvDeployJob }>(`/api/env/jobs/${jobId}`);
        if (!alive || !res.job) return;
        setActiveJob(res.job);
        if (res.job.status === 'done' || res.job.status === 'failed' || res.job.status === 'cancelled') {
          window.clearInterval(timer);
          if (lastDoneJobRef.current !== res.job.job_id) {
            lastDoneJobRef.current = res.job.job_id;
            if (res.job.status === 'done') {
              onToastRef.current(
                res.job.dry_run ? '部署预演完成，可查看下方命令清单' : '本地环境部署完成，已刷新状态',
              );
            } else if (res.job.status === 'failed') {
              onToastRef.current(`部署失败：${res.job.error || '请查看终端日志'}`);
            } else {
              onToastRef.current('部署任务已取消');
            }
            await onDeployedRef.current();
          }
        }
      } catch {
        /* ignore transient poll error */
      }
    };

    void pollOnce();
    timer = window.setInterval(() => {
      void pollOnce();
    }, 450);

    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [jobId, jobRunning]);

  // Auto-scroll live log terminal
  useEffect(() => {
    if (logEndRef.current) {
      logEndRef.current.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [activeJob?.log_count]);

  const components = envStatus?.components ?? [];
  const sortedComponents = useMemo(() => {
    return components
      .map((item, idx) => ({ item, idx }))
      .sort((a, b) => {
        const pa = STATUS_SORT_ORDER[a.item.status] ?? 3;
        const pb = STATUS_SORT_ORDER[b.item.status] ?? 3;
        if (pa !== pb) return pa - pb;
        if (a.item.status !== 'ok' && a.item.required !== b.item.required) {
          return a.item.required ? -1 : 1;
        }
        return a.idx - b.idx;
      })
      .map((entry) => entry.item);
  }, [components]);

  const filteredComponents = useMemo(() => {
    if (filterCat === 'all') return sortedComponents;
    if (filterCat === 'issues') {
      return sortedComponents.filter((c) => c.status !== 'ok');
    }
    return sortedComponents.filter((c) => c.category === filterCat);
  }, [sortedComponents, filterCat]);

  const deployableTargets = useMemo(() => {
    return sortedComponents.filter((c) => {
      if (c.status !== 'missing' && c.status !== 'outdated' && c.status !== 'error') return false;
      if (!c.can_auto_deploy) return false;
      if (!includeOptional && !c.required) return false;
      return true;
    });
  }, [sortedComponents, includeOptional]);

  const optionalDeployableTargets = useMemo(() => {
    return sortedComponents.filter(
      (c) =>
        !c.required &&
        (c.status === 'missing' || c.status === 'outdated' || c.status === 'error') &&
        c.can_auto_deploy,
    );
  }, [sortedComponents]);

  const estimatedMb = useMemo(
    () => deployableTargets.reduce((acc, c) => acc + (c.estimated_size_mb || 0), 0),
    [deployableTargets],
  );

  const optionalEstimatedMb = useMemo(
    () => optionalDeployableTargets.reduce((acc, c) => acc + (c.estimated_size_mb || 0), 0),
    [optionalDeployableTargets],
  );

  const handleMirrorSelect = async (nextKey: string) => {
    setMirrorKey(nextKey);
    if (nextKey === 'custom') return;
    try {
      await postJSON('/api/env/mirror', { mirror: nextKey });
      onToast(`已切换镜像源：${envStatus?.mirrors?.find((m) => m.key === nextKey)?.label ?? nextKey}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '切换镜像源失败');
    }
  };

  const handleSaveCustomMirror = async () => {
    try {
      await postJSON('/api/env/mirror', { mirror: 'custom', custom_url: customMirrorUrl });
      onToast('已启用自定义 PyPI 镜像源');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '自定义镜像地址无效');
    }
  };

  const triggerDeploy = async (componentIds: string[] | null, dryRun: boolean) => {
    if (starting || jobRunning) return;
    setStarting(true);
    try {
      const mirrorPayload: Record<string, unknown> = { mirror: mirrorKey, dry_run: dryRun };
      if (mirrorKey === 'custom') {
        mirrorPayload.custom_mirror_url = customMirrorUrl;
      }
      const res = componentIds
        ? await postJSON<{ ok: boolean; job?: EnvDeployJob; noop?: boolean; message?: string }>(
            '/api/env/deploy',
            { component_ids: componentIds, ...mirrorPayload },
          )
        : await postJSON<{ ok: boolean; job?: EnvDeployJob; noop?: boolean; message?: string }>(
            '/api/env/deploy_all',
            { include_optional: includeOptional, ...mirrorPayload },
          );
      if (res.noop || !res.job) {
        onToast(res.message || '当前范围内所有自动部署项均已就绪');
        return;
      }
      setActiveJob(res.job);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '启动部署失败');
    } finally {
      setStarting(false);
    }
  };

  const handleCancelJob = async () => {
    if (!activeJob) return;
    try {
      const res = await postJSON<{ ok: boolean; job: EnvDeployJob }>(
        `/api/env/jobs/${activeJob.job_id}/cancel`,
        {},
      );
      if (res.job) setActiveJob(res.job);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '取消失败');
    }
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard?.writeText(text).then(
      () => {
        setCopiedId(id);
        window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1500);
      },
      () => onToast('复制失败，请手动选中命令'),
    );
  };

  if (!open) return null;

  const readiness = envStatus?.readiness ?? 'degraded';
  const summary = envStatus?.summary;
  const sys = envStatus?.system;

  return (
    <div
      id="env-drawer"
      className="fixed inset-0 z-50 flex justify-end bg-slate-900/20 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl h-full bg-white shadow-2xl border-l border-slate-200 flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Drawer Header */}
        <div className="px-5 py-4 border-b border-slate-100 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div
              className={`w-9 h-9 rounded-xl flex items-center justify-center shrink-0 ${
                readiness === 'ready'
                  ? 'bg-emerald-50 text-emerald-600'
                  : readiness === 'missing_required'
                    ? 'bg-rose-50 text-rose-600'
                    : 'bg-blue-50 text-blue-600'
              }`}
            >
              {readiness === 'ready' ? (
                <CheckCircle2 className="w-5 h-5" />
              ) : readiness === 'missing_required' ? (
                <ShieldAlert className="w-5 h-5" />
              ) : (
                <Wrench className="w-5 h-5" />
              )}
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-slate-900 truncate">本地环境配置</h2>
              <p className="text-[11px] text-slate-500 truncate">
                检查本机 Python、MuJoCo、机器人模型与设备权限，支持自动安装缺失组件
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              disabled={loading}
              onClick={() => void onRefresh()}
              className="px-2.5 py-1.5 rounded-xl bg-slate-100 hover:bg-slate-200/80 text-slate-700 text-[11px] font-medium flex items-center gap-1.5 transition cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>重新检测</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="关闭环境中心"
              className="w-8 h-8 rounded-xl hover:bg-slate-100 flex items-center justify-center text-slate-500 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {/* System & Readiness Summary */}
          <div className="rounded-2xl border border-slate-200/80 bg-slate-50/70 p-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span
                  className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${
                    readiness === 'ready'
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                      : readiness === 'missing_required'
                        ? 'bg-rose-50 text-rose-700 border-rose-200'
                        : 'bg-amber-50 text-amber-700 border-amber-200'
                  }`}
                >
                  {readiness === 'ready'
                    ? '全部就绪'
                    : readiness === 'missing_required'
                      ? `缺少 ${summary?.missing_required ?? 0} 项必要环境`
                      : `核心就绪 · 可选缺 ${summary?.missing_optional ?? 0} 项`}
                </span>
                {summary && (
                  <span className="text-[11px] text-slate-500 font-mono-num">
                    通过 {summary.ok}/{summary.total}
                    {summary.warnings > 0 ? ` · ${summary.warnings} 项提醒` : ''}
                  </span>
                )}
              </div>
              {sys && (
                <div className="flex items-center gap-3 text-[11px] text-slate-500 font-mono-num">
                  <span className="flex items-center gap-1">
                    <Server className="w-3 h-3 text-slate-400" />
                    {sys.os} {sys.arch}
                  </span>
                  <span>Py {sys.python_version}</span>
                  {sys.disk_free_gb !== null && (
                    <span className="flex items-center gap-1">
                      <HardDrive className="w-3 h-3 text-slate-400" />
                      余 {sys.disk_free_gb} GB
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Mirror Picker & One-Click Deploy Controls */}
            <div className="pt-2.5 border-t border-slate-200/70 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1">
                  <span className="text-[11px] text-slate-500 mr-1">下载源:</span>
                  {(envStatus?.mirrors ?? []).map((m) => (
                    <button
                      key={m.key}
                      type="button"
                      onClick={() => void handleMirrorSelect(m.key)}
                      className={`px-2 py-0.5 rounded-lg text-[11px] font-medium transition cursor-pointer ${
                        mirrorKey === m.key
                          ? 'bg-blue-600 text-white'
                          : 'bg-white border border-slate-200 text-slate-600 hover:border-blue-300'
                      }`}
                    >
                      {m.label.replace(' (国内推荐)', '')}
                    </button>
                  ))}
                  <button
                    type="button"
                    onClick={() => setMirrorKey('custom')}
                    className={`px-2 py-0.5 rounded-lg text-[11px] font-medium transition cursor-pointer ${
                      mirrorKey === 'custom'
                        ? 'bg-blue-600 text-white'
                        : 'bg-white border border-slate-200 text-slate-600 hover:border-blue-300'
                    }`}
                  >
                    自定义
                  </button>
                </div>

                <label className="flex items-center gap-1.5 text-[11px] text-slate-600 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={includeOptional}
                    onChange={(e) => setIncludeOptional(e.target.checked)}
                    className="rounded border-slate-300 text-blue-600"
                  />
                  <span>含可选组件</span>
                </label>
              </div>

              {mirrorKey === 'custom' && (
                <div className="flex items-center gap-1.5">
                  <input
                    value={customMirrorUrl}
                    onChange={(e) => setCustomMirrorUrl(e.target.value)}
                    placeholder="https://your-mirror.example.com/simple"
                    className="flex-1 px-2.5 py-1.5 rounded-xl bg-white border border-slate-200 text-xs outline-none focus:border-blue-400"
                  />
                  <button
                    type="button"
                    onClick={() => void handleSaveCustomMirror()}
                    className="px-3 py-1.5 rounded-xl bg-slate-900 text-white text-[11px] font-medium hover:bg-slate-800 cursor-pointer"
                  >
                    保存镜像
                  </button>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                {(() => {
                  const missingReq = summary?.missing_required ?? 0;
                  const missingOpt = summary?.missing_optional ?? 0;
                  const canCompleteOptional = missingReq === 0 && missingOpt > 0 && !includeOptional;
                  if (deployableTargets.length > 0) {
                    return (
                      <button
                        type="button"
                        disabled={starting || jobRunning}
                        onClick={() => void triggerDeploy(null, false)}
                        className="px-3.5 py-2 rounded-xl bg-[#0071E3] hover:bg-blue-700 text-white text-xs font-semibold flex items-center gap-1.5 shadow-xs transition cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                      >
                        {jobRunning ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Download className="w-3.5 h-3.5" />
                        )}
                        <span>
                          {`一键部署缺失项 (${deployableTargets.length}${estimatedMb > 0 ? ` · ~${estimatedMb}MB` : ''})`}
                        </span>
                      </button>
                    );
                  }
                  if (canCompleteOptional) {
                    return (
                      <button
                        type="button"
                        disabled={starting || jobRunning}
                        onClick={() => {
                          setIncludeOptional(true);
                          if (optionalDeployableTargets.length > 0) {
                            void triggerDeploy(
                              optionalDeployableTargets.map((c) => c.id),
                              false,
                            );
                          } else {
                            userPickedFilterRef.current = true;
                            setFilterCat('issues');
                            onToast('已展开可选组件，请查看下方安装命令');
                          }
                        }}
                        className="px-3.5 py-2 rounded-xl bg-[#0071E3] hover:bg-blue-700 text-white text-xs font-semibold flex items-center gap-1.5 shadow-xs transition cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                      >
                        {jobRunning ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Download className="w-3.5 h-3.5" />
                        )}
                        <span>
                          {`安装 ${missingOpt} 项可选组件${optionalEstimatedMb > 0 ? ` · ~${optionalEstimatedMb}MB` : ''}`}
                        </span>
                      </button>
                    );
                  }
                  return (
                    <button
                      type="button"
                      disabled
                      className="px-3.5 py-2 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-700 text-xs font-semibold flex items-center gap-1.5 cursor-not-allowed"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      <span>
                        {missingReq === 0 && missingOpt === 0 ? '本地环境已全部就绪' : '剩余项需按下方命令手动配置'}
                      </span>
                    </button>
                  );
                })()}

                <button
                  type="button"
                  disabled={starting || jobRunning}
                  onClick={() =>
                    void triggerDeploy(
                      deployableTargets.length > 0
                        ? deployableTargets.map((c) => c.id)
                        : ['core_python_deps', 'generated_mjcf'],
                      true,
                    )
                  }
                  className="px-3 py-2 rounded-xl bg-white hover:bg-slate-100 text-slate-700 border border-slate-200 text-xs font-medium flex items-center gap-1.5 transition cursor-pointer disabled:opacity-45"
                  title="仅预览部署命令，不实际下载或改动本地环境"
                >
                  <Play className="w-3 h-3" />
                  <span>命令预演 (Dry-Run)</span>
                </button>
              </div>
            </div>
          </div>

          {/* Live Deployment Console */}
          {activeJob && (
            <div className="rounded-2xl border border-slate-200 bg-white overflow-hidden shadow-xs">
              <div className="px-3.5 py-2.5 bg-slate-50 border-b border-slate-200/80 flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <Terminal className="w-3.5 h-3.5 text-blue-600 shrink-0" />
                  <span className="text-xs font-semibold text-slate-800 truncate">
                    {activeJob.dry_run ? '[预演] ' : ''}
                    {activeJob.current_step}
                  </span>
                  <span className="text-[11px] font-mono-num text-slate-500 shrink-0">
                    {Math.round((activeJob.progress || 0) * 100)}%
                  </span>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {jobRunning ? (
                    <button
                      type="button"
                      onClick={() => void handleCancelJob()}
                      className="px-2 py-1 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-700 text-[11px] font-medium flex items-center gap-1 cursor-pointer"
                    >
                      <Square className="w-3 h-3" />
                      <span>取消</span>
                    </button>
                  ) : (
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                        activeJob.status === 'done'
                          ? 'bg-emerald-100 text-emerald-700'
                          : activeJob.status === 'cancelled'
                            ? 'bg-slate-200 text-slate-600'
                            : 'bg-rose-100 text-rose-700'
                      }`}
                    >
                      {activeJob.status === 'done'
                        ? '已完成'
                        : activeJob.status === 'cancelled'
                          ? '已取消'
                          : '失败'}
                    </span>
                  )}
                </div>
              </div>
              <div className="h-1 bg-slate-100">
                <div
                  className={`h-full transition-all duration-300 ${
                    activeJob.status === 'failed'
                      ? 'bg-rose-500'
                      : activeJob.status === 'done'
                        ? 'bg-emerald-500'
                        : 'bg-blue-600'
                  }`}
                  style={{ width: `${Math.round((activeJob.progress || 0) * 100)}%` }}
                />
              </div>
              <div className="bg-slate-950 text-slate-100 p-3 max-h-44 overflow-y-auto font-mono text-[11px] leading-relaxed">
                {activeJob.logs.length > 0 ? (
                  activeJob.logs.map((line, i) => (
                    <div key={i} className="whitespace-pre-wrap break-all">
                      {line}
                    </div>
                  ))
                ) : (
                  <div className="text-slate-400">正在等待部署输出…</div>
                )}
                <div ref={logEndRef} />
              </div>
            </div>
          )}

          {/* Category Filter Chips */}
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => {
                userPickedFilterRef.current = true;
                setFilterCat('issues');
              }}
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium transition cursor-pointer ${
                filterCat === 'issues'
                  ? 'bg-rose-600 text-white'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200/80'
              }`}
            >
              仅缺失/提醒 ({sortedComponents.filter((c) => c.status !== 'ok').length})
            </button>
            <button
              type="button"
              onClick={() => {
                userPickedFilterRef.current = true;
                setFilterCat('all');
              }}
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium transition cursor-pointer ${
                filterCat === 'all'
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200/80'
              }`}
            >
              全部 ({sortedComponents.length})
            </button>
            {(envStatus?.categories ?? []).map((cat) => (
              <button
                key={cat.key}
                type="button"
                onClick={() => {
                  userPickedFilterRef.current = true;
                  setFilterCat(cat.key);
                }}
                className={`px-2.5 py-1 rounded-full text-[11px] font-medium transition cursor-pointer ${
                  filterCat === cat.key
                    ? 'bg-blue-600 text-white'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200/80'
                }`}
              >
                {cat.title} ({cat.ok}/{cat.total})
              </button>
            ))}
          </div>

          {/* Component Checklist */}
          <div className="space-y-2.5">
            {filteredComponents.length === 0 && (
              <div className="rounded-2xl border border-emerald-200/80 bg-emerald-50/50 p-5 text-center space-y-2">
                <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>{filterCat === 'issues' ? '当前无缺失或告警项' : '暂无匹配组件'}</span>
                </div>
                {filterCat === 'issues' && sortedComponents.length > 0 && (
                  <div>
                    <button
                      type="button"
                      onClick={() => {
                        userPickedFilterRef.current = true;
                        setFilterCat('all');
                      }}
                      className="px-3 py-1 rounded-lg bg-white border border-emerald-200 hover:bg-emerald-50 text-[11px] font-medium text-emerald-700 cursor-pointer transition"
                    >
                      查看全部 {sortedComponents.length} 项检测详情
                    </button>
                  </div>
                )}
              </div>
            )}
            {filteredComponents.map((comp) => {
              const stStyle = STATUS_STYLE[comp.status] ?? STATUS_STYLE.warning;
              const isDeployingThis = jobRunning && activeJob?.current_component === comp.id;
              return (
                <div
                  key={comp.id}
                  className="p-3.5 rounded-2xl border border-slate-200/80 bg-white hover:border-slate-300 transition space-y-2"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className={`w-2 h-2 rounded-full shrink-0 ${stStyle.dot}`} />
                        <span className="text-xs font-bold text-slate-900">{comp.name}</span>
                        <span
                          className={`px-1.5 py-0.2 rounded-md text-[10px] font-medium border ${stStyle.badge}`}
                        >
                          {stStyle.label}
                        </span>
                        <span
                          className={`px-1.5 py-0.2 rounded-md text-[10px] font-medium ${
                            comp.required
                              ? 'bg-blue-50 text-blue-700'
                              : 'bg-slate-100 text-slate-500'
                          }`}
                        >
                          {comp.required ? '必需' : '可选'}
                        </span>
                        {comp.estimated_size_mb > 0 && comp.status !== 'ok' && (
                          <span className="text-[10px] font-mono-num text-slate-400">
                            ~{comp.estimated_size_mb} MB
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] text-slate-600 leading-relaxed">{comp.detail}</p>
                      {comp.hint && comp.status !== 'ok' && (
                        <p className="text-[11px] text-slate-400 flex items-center gap-1">
                          <AlertTriangle className="w-3 h-3 text-amber-500 shrink-0" />
                          <span>{comp.hint}</span>
                        </p>
                      )}
                    </div>

                    {/* Right Action */}
                    <div className="flex flex-col items-end gap-1.5 shrink-0">
                      {comp.can_auto_deploy && (
                        <button
                          type="button"
                          disabled={starting || jobRunning}
                          onClick={() => void triggerDeploy([comp.id], false)}
                          className={`px-2.5 py-1.5 rounded-xl text-[11px] font-semibold flex items-center gap-1 transition cursor-pointer disabled:opacity-45 ${
                            comp.status === 'ok'
                              ? 'bg-slate-100 hover:bg-slate-200/80 text-slate-600'
                              : 'bg-[#0071E3] hover:bg-blue-700 text-white shadow-xs'
                          }`}
                        >
                          {isDeployingThis ? (
                            <Loader2 className="w-3 h-3 animate-spin" />
                          ) : (
                            <Download className="w-3 h-3" />
                          )}
                          <span>{comp.status === 'ok' ? '重装/校验' : comp.deploy_action_label}</span>
                        </button>
                      )}
                      {comp.docs_url && (
                        <a
                          href={comp.docs_url}
                          target="_blank"
                          rel="noreferrer"
                          className="text-[10px] text-blue-600 hover:underline flex items-center gap-0.5"
                        >
                          <span>安装文档</span>
                          <ExternalLink className="w-2.5 h-2.5" />
                        </a>
                      )}
                    </div>
                  </div>

                  {/* Version & Full Unclipped Terminal Command Fallback */}
                  <div className="pt-1.5 border-t border-slate-100 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-400 font-mono-num">
                      <span>
                        当前：{comp.installed_version || '—'} · 期望：{comp.expected_version || '—'}
                      </span>
                      {comp.manual_command && (
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => handleCopy(comp.id, comp.manual_command)}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-slate-50 hover:bg-slate-100 border border-slate-200/80 text-slate-700 font-sans font-medium cursor-pointer"
                            title="复制完整终端命令"
                          >
                            {copiedId === comp.id ? (
                              <ClipboardCheck className="w-3 h-3 text-emerald-600 shrink-0" />
                            ) : (
                              <Clipboard className="w-3 h-3 text-slate-500 shrink-0" />
                            )}
                            <span>{copiedId === comp.id ? '已复制' : '复制命令'}</span>
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedCmds((prev) => ({ ...prev, [comp.id]: !prev[comp.id] }))
                            }
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-white hover:bg-slate-100 border border-slate-200/80 text-slate-600 font-sans font-medium cursor-pointer"
                          >
                            <Terminal className="w-3 h-3 text-slate-400 shrink-0" />
                            <span>{expandedCmds[comp.id] ? '收起命令' : '展开命令'}</span>
                            {expandedCmds[comp.id] ? (
                              <ChevronUp className="w-3 h-3 text-slate-400" />
                            ) : (
                              <ChevronDown className="w-3 h-3 text-slate-400" />
                            )}
                          </button>
                        </div>
                      )}
                    </div>
                    {comp.manual_command && expandedCmds[comp.id] && (
                      <pre className="p-2.5 rounded-xl bg-slate-900 text-slate-100 text-[10.5px] font-mono leading-relaxed whitespace-pre-wrap break-all select-all">
                        {comp.manual_command}
                      </pre>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
