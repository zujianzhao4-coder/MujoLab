import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  Cloud,
  Cpu,
  KeyRound,
  Loader2,
  Plus,
  RefreshCw,
  Server,
  Terminal,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type {
  ComputeProbeResponse,
  ComputeProbeResult,
  ComputeTarget,
  RLFrameworkInfo,
  RLFrameworksResponse,
} from '@/types';
import { FALLBACK_RL_FRAMEWORKS } from '@/views/rlLabHelpers';

interface ComputeBackendModalProps {
  open: boolean;
  targets: ComputeTarget[];
  selectedTargetId: string;
  probes: Record<string, ComputeProbeResult>;
  loadingTargets?: boolean;
  frameworks?: RLFrameworkInfo[];
  selectedFramework?: string;
  onSelectFramework?: (frameworkId: string) => void;
  onSelectTarget: (targetId: string) => void;
  onTargetsChanged: () => Promise<void> | void;
  onProbeUpdated: (results: ComputeProbeResult[]) => void;
  onToast: (msg: string) => void;
  onClose: () => void;
}

function kindMeta(kind: string): {
  label: string;
  badge: string;
  Icon: React.ComponentType<{ className?: string }>;
} {
  switch (kind) {
    case 'local':
      return {
        label: '本机 GPU / CPU',
        badge: 'bg-blue-50 text-[#0071E3] border-blue-200/80',
        Icon: Cpu,
      };
    case 'ssh':
      return {
        label: '远程 SSH 服务器',
        badge: 'bg-indigo-50 text-indigo-700 border-indigo-200/80',
        Icon: Server,
      };
    case 'colab':
      return {
        label: 'Google Colab',
        badge: 'bg-amber-50 text-amber-800 border-amber-200/80',
        Icon: Cloud,
      };
    default:
      return {
        label: '自定义节点',
        badge: 'bg-slate-100 text-slate-700 border-slate-200/80',
        Icon: Terminal,
      };
  }
}

function probeStatusMeta(status?: string): {
  label: string;
  pill: string;
  Icon: React.ComponentType<{ className?: string }>;
} {
  if (status === 'ready') {
    return {
      label: '就绪',
      pill: 'bg-emerald-50 text-emerald-700 border-emerald-200/80',
      Icon: CheckCircle2,
    };
  }
  if (status === 'degraded') {
    return {
      label: '受限',
      pill: 'bg-amber-50 text-amber-800 border-amber-200/80',
      Icon: AlertTriangle,
    };
  }
  return {
    label: '不可用',
    pill: 'bg-rose-50 text-rose-700 border-rose-200/80',
    Icon: XCircle,
  };
}

export const ComputeBackendModal: React.FC<ComputeBackendModalProps> = ({
  open,
  targets,
  selectedTargetId,
  probes,
  loadingTargets = false,
  frameworks,
  selectedFramework,
  onSelectFramework,
  onSelectTarget,
  onTargetsChanged,
  onProbeUpdated,
  onToast,
  onClose,
}) => {
  const [probingId, setProbingId] = useState<string | null>(null);
  const [probingAll, setProbingAll] = useState(false);
  const [showAddForm, setShowAddForm] = useState(false);
  const [savingSsh, setSavingSsh] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [fetchedFrameworks, setFetchedFrameworks] = useState<RLFrameworkInfo[]>(
    frameworks && frameworks.length > 0 ? frameworks : FALLBACK_RL_FRAMEWORKS,
  );
  const [localFrameworkId, setLocalFrameworkId] = useState<string>(selectedFramework || 'mjx');

  // Remote SSH server form state
  const [sshName, setSshName] = useState('');
  const [sshHost, setSshHost] = useState('');
  const [sshPort, setSshPort] = useState('22');
  const [sshUser, setSshUser] = useState('');
  const [sshIdentityFile, setSshIdentityFile] = useState('');
  const [sshRemoteWorkdir, setSshRemoteWorkdir] = useState('~/mujolab_rl_runs');
  const [sshPythonBin, setSshPythonBin] = useState('python3');
  const [sshCondaEnv, setSshCondaEnv] = useState('');
  const [sshGpuHint, setSshGpuHint] = useState('');
  const [sshDescription, setSshDescription] = useState('');
  const [formError, setFormError] = useState<string | null>(null);

  const onCloseRef = useRef(onClose);
  const onTargetsChangedRef = useRef(onTargetsChanged);
  onCloseRef.current = onClose;
  onTargetsChangedRef.current = onTargetsChanged;

  useEffect(() => {
    if (frameworks && frameworks.length > 0) {
      setFetchedFrameworks(frameworks);
    }
  }, [frameworks]);

  useEffect(() => {
    if (!open) return;
    void onTargetsChangedRef.current();
    apiFetch<RLFrameworksResponse | RLFrameworkInfo[]>('/api/rl/frameworks')
      .then((res) => {
        const list = Array.isArray(res) ? res : Array.isArray(res?.frameworks) ? res.frameworks : [];
        if (list.length > 0) setFetchedFrameworks(list);
      })
      .catch(() => {
        /* keep fallback frameworks */
      });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCloseRef.current();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  useEffect(() => {
    if (!confirmDeleteId) return;
    const t = window.setTimeout(() => setConfirmDeleteId(null), 3500);
    return () => window.clearTimeout(t);
  }, [confirmDeleteId]);

  const handleProbe = async (targetId?: string) => {
    if (targetId) setProbingId(targetId);
    else setProbingAll(true);
    try {
      const res = await postJSON<ComputeProbeResponse>(
        '/api/rl/compute/probe',
        targetId ? { target_id: targetId } : {},
      );
      if (Array.isArray(res.results)) {
        onProbeUpdated(res.results);
        if (targetId) {
          const hit = res.results.find((r) => r.target_id === targetId) || res.results[0];
          if (hit) {
            onToast(
              hit.available
                ? `探测完成：${hit.accelerator} (${hit.gpus.length} 块显卡)`
                : `探测完成：${hit.detail || '当前节点不可用'}`,
            );
          }
        } else {
          const readyCount = res.results.filter((r) => r.status === 'ready').length;
          onToast(`算力探测完成：${readyCount}/${res.results.length} 个节点就绪`);
        }
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : '探测算力失败');
    } finally {
      setProbingId(null);
      setProbingAll(false);
    }
  };

  const resetSshForm = () => {
    setSshName('');
    setSshHost('');
    setSshPort('22');
    setSshUser('');
    setSshIdentityFile('');
    setSshRemoteWorkdir('~/mujolab_rl_runs');
    setSshPythonBin('python3');
    setSshCondaEnv('');
    setSshGpuHint('');
    setSshDescription('');
    setFormError(null);
  };

  const handleAddSshTarget = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    const name = sshName.trim();
    const host = sshHost.trim();
    const user = sshUser.trim();
    const portNum = parseInt(sshPort, 10);

    if (!name || !host || !user) {
      setFormError('请填写显示名称、Host/IP 与用户名');
      return;
    }
    if (!Number.isFinite(portNum) || portNum < 1 || portNum > 65535) {
      setFormError('SSH 端口需在 1–65535 之间');
      return;
    }

    setSavingSsh(true);
    try {
      const rawSlug = `${host}_${name}`
        .toLowerCase()
        .replace(/[^a-z0-9_.-]+/g, '_')
        .replace(/^[._-]+|[._-]+$/g, '')
        .slice(0, 48);
      const targetId = `ssh_${rawSlug || Date.now().toString(36)}`;
      const payload: Record<string, unknown> = {
        id: targetId,
        name,
        kind: 'ssh',
        host,
        port: portNum,
        user,
      };
      if (sshIdentityFile.trim()) payload.identity_file = sshIdentityFile.trim();
      if (sshRemoteWorkdir.trim()) payload.remote_workdir = sshRemoteWorkdir.trim();
      if (sshPythonBin.trim()) payload.python_bin = sshPythonBin.trim();
      if (sshCondaEnv.trim()) payload.conda_env = sshCondaEnv.trim();
      if (sshGpuHint.trim()) payload.gpu_hint = sshGpuHint.trim();
      if (sshDescription.trim()) payload.description = sshDescription.trim();

      const res = await postJSON<{ ok: boolean; target?: ComputeTarget }>('/api/rl/compute/targets', payload);
      await onTargetsChanged();
      if (res.target?.id) {
        onSelectTarget(res.target.id);
      }
      resetSshForm();
      setShowAddForm(false);
      onToast(`已添加远程 SSH 算力节点：${name}`);
      if (res.target?.id) {
        void handleProbe(res.target.id);
      }
    } catch (err) {
      setFormError(err instanceof Error ? err.message : '添加 SSH 算力节点失败');
    } finally {
      setSavingSsh(false);
    }
  };

  const handleDeleteTarget = async (target: ComputeTarget) => {
    if (confirmDeleteId !== target.id) {
      setConfirmDeleteId(target.id);
      return;
    }
    setConfirmDeleteId(null);
    setDeletingId(target.id);
    try {
      await apiFetch(`/api/rl/compute/targets/${encodeURIComponent(target.id)}`, {
        method: 'DELETE',
      });
      await onTargetsChanged();
      if (selectedTargetId === target.id) {
        const fallback = targets.find((t) => t.id !== target.id && t.enabled)?.id || 'local';
        onSelectTarget(fallback);
      }
      onToast(`已移除算力节点：${target.name}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '删除节点失败');
    } finally {
      setDeletingId(null);
    }
  };

  if (!open) return null;

  const activeTarget = targets.find((t) => t.id === selectedTargetId);
  const frameworkList = fetchedFrameworks.length > 0 ? fetchedFrameworks : FALLBACK_RL_FRAMEWORKS;
  const activeFrameworkId = selectedFramework ?? localFrameworkId;
  const activeFramework = frameworkList.find((f) => f.id === activeFrameworkId) ?? frameworkList[0];
  const handleSelectFw = (fwId: string) => {
    setLocalFrameworkId(fwId);
    onSelectFramework?.(fwId);
  };

  return (
    <div
      id="compute-backend-modal"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/25 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl max-h-[88vh] bg-[#F6F8FB] rounded-2xl shadow-2xl border border-slate-200/90 flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-5 py-4 bg-white border-b border-slate-200/80 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-xl bg-blue-50 text-[#0071E3] flex items-center justify-center shrink-0">
              <Server className="w-5 h-5" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-[#1D1D1F] truncate">算力节点与 BYOGPU 管理</h2>
              <p className="text-[11px] text-slate-500 truncate">
                选择本机 GPU/CPU、远程 SSH 服务器或 Google Colab 执行 RL 训练
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              disabled={probingAll}
              onClick={() => void handleProbe()}
              className="h-8 px-3 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:opacity-50 text-white text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer"
            >
              {probingAll ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Activity className="w-3.5 h-3.5" />}
              <span>探测算力 / 显卡</span>
            </button>
            <button
              type="button"
              disabled={loadingTargets}
              onClick={() => void onTargetsChanged()}
              title="刷新节点列表"
              className="h-8 w-8 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-600 inline-flex items-center justify-center transition cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingTargets ? 'animate-spin text-[#0071E3]' : ''}`} />
            </button>
            <button
              type="button"
              onClick={onClose}
              title="关闭"
              className="h-8 w-8 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-500 hover:text-slate-800 inline-flex items-center justify-center transition cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Scrollable Content */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {/* Training Framework Selector */}
          <div className="rounded-2xl bg-white border border-slate-200/80 p-3.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[#1D1D1F]">训练框架</span>
              <div
                role="radiogroup"
                aria-label="训练框架"
                className="inline-flex items-center bg-slate-200/65 p-0.5 rounded-xl gap-0.5"
              >
                {frameworkList.map((fw) => {
                  const selected = fw.id === activeFrameworkId;
                  const tip = fw.installed
                    ? fw.description
                    : `本机未安装${fw.install_hint ? ` · 安装命令：${fw.install_hint}` : ''}`;
                  return (
                    <button
                      key={fw.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      title={tip}
                      onClick={() => handleSelectFw(fw.id)}
                      className={`px-3 py-1 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer whitespace-nowrap ${
                        selected
                          ? 'bg-white text-[#1D1D1F] shadow-2xs'
                          : 'text-slate-600 hover:text-[#1D1D1F]'
                      }`}
                    >
                      <span
                        className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                          fw.installed ? 'bg-emerald-500' : 'bg-amber-400'
                        }`}
                      />
                      <span>{fw.name}</span>
                    </button>
                  );
                })}
              </div>
            </div>
            {activeFramework && (
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
                <span>{activeFramework.description}</span>
                {!activeFramework.installed && activeFramework.install_hint && (
                  <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-lg bg-amber-50 border border-amber-200/80 text-amber-800 font-mono-num text-[10.5px]">
                    <span>本机未安装：</span>
                    <code>{activeFramework.install_hint}</code>
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Targets List */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-700">
                可用算力节点（{targets.length}）
              </span>
              <button
                type="button"
                onClick={() => setShowAddForm((v) => !v)}
                className="h-7.5 px-2.5 rounded-lg bg-white hover:bg-blue-50 border border-slate-200/80 hover:border-blue-300 text-[#0071E3] text-xs font-medium inline-flex items-center gap-1 transition cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>{showAddForm ? '收起添加表单' : '添加远程 SSH GPU 服务器'}</span>
              </button>
            </div>

            {targets.length === 0 ? (
              <div className="rounded-2xl bg-white border border-slate-200/80 py-8 text-center text-xs text-slate-400">
                {loadingTargets ? '正在读取算力节点…' : '暂未检测到算力节点，请点击右上角刷新或添加 SSH 服务器'}
              </div>
            ) : (
              <div className="space-y-2.5">
                {targets.map((target) => {
                  const isSelected = target.id === selectedTargetId;
                  const meta = kindMeta(target.kind);
                  const KindIcon = meta.Icon;
                  const probe = probes[target.id];
                  const statusMeta = probe ? probeStatusMeta(probe.status) : null;
                  const StatusIcon = statusMeta?.Icon;
                  const isProbingThis = probingId === target.id || probingAll;
                  const isConfirmDelete = confirmDeleteId === target.id;
                  const isDeletingThis = deletingId === target.id;

                  return (
                    <div
                      key={target.id}
                      onClick={() => target.enabled && onSelectTarget(target.id)}
                      className={`rounded-2xl bg-white border p-4 transition ${
                        isSelected
                          ? 'border-[#0071E3] ring-2 ring-[#0071E3]/15 shadow-xs'
                          : 'border-slate-200/80 hover:border-slate-300'
                      } ${target.enabled ? 'cursor-pointer' : 'opacity-65'}`}
                    >
                      <div className="flex items-start justify-between gap-3 flex-wrap">
                        <div className="flex items-start gap-3 min-w-0">
                          <div
                            className={`w-9 h-9 rounded-xl flex items-center justify-center shrink-0 mt-0.5 ${
                              isSelected ? 'bg-[#0071E3] text-white' : 'bg-[#F5F7FA] text-slate-600'
                            }`}
                          >
                            <KindIcon className="w-4 h-4" />
                          </div>
                          <div className="min-w-0 space-y-1">
                            <div className="flex items-center gap-2 flex-wrap">
                              <span className="text-[13px] font-semibold text-[#1D1D1F]">{target.name}</span>
                              <span className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${meta.badge}`}>
                                {meta.label}
                              </span>
                              {target.gpu_hint && (
                                <span className="px-2 py-0.5 rounded-md bg-[#F5F7FA] text-slate-600 font-mono-num text-[10px] font-medium">
                                  {target.gpu_hint}
                                </span>
                              )}
                              {isSelected && (
                                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-blue-50 text-[#0071E3] text-[10px] font-semibold">
                                  <Check className="w-3 h-3" />
                                  当前训练节点
                                </span>
                              )}
                            </div>

                            {target.description && (
                              <p className="text-xs text-slate-500 leading-relaxed">{target.description}</p>
                            )}

                            {target.kind === 'ssh' && target.host && (
                              <div className="flex items-center gap-2 flex-wrap text-[11px] font-mono-num text-slate-500 pt-0.5">
                                <span className="px-2 py-0.5 rounded-md bg-[#F5F7FA] text-slate-700">
                                  {target.user || 'user'}@{target.host}:{target.port ?? 22}
                                </span>
                                {target.remote_workdir && (
                                  <span className="text-slate-400">dir: {target.remote_workdir}</span>
                                )}
                                {target.python_bin && (
                                  <span className="text-slate-400">py: {target.python_bin}</span>
                                )}
                                {target.conda_env && (
                                  <span className="text-slate-400">conda: {target.conda_env}</span>
                                )}
                              </div>
                            )}
                          </div>
                        </div>

                        <div
                          className="flex items-center gap-1.5 shrink-0"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            disabled={isProbingThis}
                            onClick={() => void handleProbe(target.id)}
                            className="h-7.5 px-2.5 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 disabled:opacity-50 text-slate-700 text-[11px] font-medium inline-flex items-center gap-1 transition cursor-pointer"
                          >
                            {isProbingThis ? (
                              <Loader2 className="w-3 h-3 animate-spin text-[#0071E3]" />
                            ) : (
                              <Activity className="w-3 h-3 text-slate-500" />
                            )}
                            <span>探测</span>
                          </button>

                          {!isSelected && target.enabled && (
                            <button
                              type="button"
                              onClick={() => onSelectTarget(target.id)}
                              className="h-7.5 px-2.5 rounded-lg bg-blue-50 hover:bg-blue-100/80 text-[#0071E3] text-[11px] font-medium transition cursor-pointer"
                            >
                              选用
                            </button>
                          )}

                          {!target.builtin && (
                            <button
                              type="button"
                              disabled={isDeletingThis}
                              onClick={() => void handleDeleteTarget(target)}
                              title="删除此 SSH 节点"
                              className={`h-7.5 px-2 rounded-lg text-[11px] font-medium inline-flex items-center gap-1 transition cursor-pointer ${
                                isConfirmDelete
                                  ? 'bg-rose-600 text-white'
                                  : 'bg-[#F5F7FA] hover:bg-rose-50 text-slate-500 hover:text-rose-600'
                              }`}
                            >
                              {isDeletingThis ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Trash2 className="w-3 h-3" />
                              )}
                              {isConfirmDelete && <span>确认删除</span>}
                            </button>
                          )}
                        </div>
                      </div>

                      {/* Probe Result Panel */}
                      {probe && statusMeta && StatusIcon && (
                        <div className="mt-3 pt-3 border-t border-slate-100 space-y-2">
                          <div className="flex items-center justify-between gap-2 flex-wrap text-[11px]">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span
                                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border font-medium ${statusMeta.pill}`}
                              >
                                <StatusIcon className="w-3 h-3" />
                                <span>{statusMeta.label}</span>
                              </span>
                              <span className="px-2 py-0.5 rounded-md bg-[#F5F7FA] font-mono-num font-semibold text-[#1D1D1F]">
                                {probe.accelerator || 'CPU'}
                              </span>
                              {probe.python_version && (
                                <span className="px-2 py-0.5 rounded-md bg-[#F5F7FA] font-mono-num text-slate-600">
                                  Python {probe.python_version}
                                </span>
                              )}
                            </div>

                            <div className="flex items-center gap-1.5 font-mono-num">
                              <span
                                className={`px-2 py-0.5 rounded-md border text-[10px] font-medium ${
                                  probe.jax_mjx_ready
                                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200/80'
                                    : 'bg-slate-50 text-slate-400 border-slate-200/70'
                                }`}
                              >
                                JAX/MJX {probe.jax_mjx_ready ? '✓' : '×'}
                              </span>
                              <span
                                className={`px-2 py-0.5 rounded-md border text-[10px] font-medium ${
                                  probe.torch_ready
                                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200/80'
                                    : 'bg-slate-50 text-slate-400 border-slate-200/70'
                                }`}
                              >
                                PyTorch {probe.torch_ready ? '✓' : '×'}
                              </span>
                            </div>
                          </div>

                          {probe.gpus && probe.gpus.length > 0 && (
                            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                              {probe.gpus.map((gpu, gi) => (
                                <div
                                  key={`${gpu.name}-${gpu.index ?? gi}`}
                                  className="rounded-xl bg-[#F5F7FA] px-3 py-1.5 flex items-center justify-between gap-2 text-[11px] font-mono-num"
                                >
                                  <span className="font-medium text-[#1D1D1F] truncate">
                                    {gpu.index !== undefined ? `GPU${gpu.index}: ` : ''}
                                    {gpu.name}
                                  </span>
                                  <span className="text-slate-500 shrink-0">
                                    {typeof gpu.vram_gb === 'number' && Number.isFinite(gpu.vram_gb)
                                      ? `${gpu.vram_gb.toFixed(1)} GB`
                                      : 'VRAM —'}
                                    {typeof gpu.utilization_pct === 'number' && Number.isFinite(gpu.utilization_pct)
                                      ? ` · ${Math.round(gpu.utilization_pct)}%`
                                      : ''}
                                  </span>
                                </div>
                              ))}
                            </div>
                          )}

                          {probe.detail && (
                            <div className="text-[11px] text-slate-500 leading-relaxed">{probe.detail}</div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Add Remote SSH GPU Server Form */}
          {showAddForm && (
            <form
              onSubmit={(e) => void handleAddSshTarget(e)}
              className="rounded-2xl bg-white border border-blue-200/80 shadow-xs p-4 space-y-3.5"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="text-xs font-bold text-[#1D1D1F] flex items-center gap-1.5">
                  <Server className="w-4 h-4 text-[#0071E3]" />
                  <span>注册远程 SSH GPU 服务器</span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setShowAddForm(false);
                    setFormError(null);
                  }}
                  className="text-slate-400 hover:text-slate-700 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="rounded-xl bg-blue-50/70 border border-blue-200/70 px-3 py-2 flex items-center gap-2 text-[11px] text-blue-900">
                <KeyRound className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
                <span>仅使用 SSH 密钥或 ssh-agent，不保存明文密码</span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                <label className="space-y-1">
                  <span className="text-[11px] font-medium text-slate-600">显示名称 *</span>
                  <input
                    type="text"
                    required
                    value={sshName}
                    onChange={(e) => setSshName(e.target.value)}
                    placeholder="如：实验室 A100 服务器"
                    className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] text-[#1D1D1F] outline-none"
                  />
                </label>

                <div className="grid grid-cols-3 gap-2">
                  <label className="col-span-2 space-y-1">
                    <span className="text-[11px] font-medium text-slate-600">Host / IP *</span>
                    <input
                      type="text"
                      required
                      value={sshHost}
                      onChange={(e) => setSshHost(e.target.value)}
                      placeholder="10.0.0.12"
                      className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] font-mono-num text-[#1D1D1F] outline-none"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] font-medium text-slate-600">Port</span>
                    <input
                      type="number"
                      min={1}
                      max={65535}
                      value={sshPort}
                      onChange={(e) => setSshPort(e.target.value)}
                      className="w-full h-9 px-2.5 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] font-mono-num text-[#1D1D1F] outline-none"
                    />
                  </label>
                </div>

                <label className="space-y-1">
                  <span className="text-[11px] font-medium text-slate-600">用户名 *</span>
                  <input
                    type="text"
                    required
                    value={sshUser}
                    onChange={(e) => setSshUser(e.target.value)}
                    placeholder="ubuntu"
                    className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] font-mono-num text-[#1D1D1F] outline-none"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] font-medium text-slate-600">SSH 私钥路径（可选）</span>
                  <input
                    type="text"
                    value={sshIdentityFile}
                    onChange={(e) => setSshIdentityFile(e.target.value)}
                    placeholder="~/.ssh/id_ed25519（留空用 ssh-agent）"
                    className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] font-mono-num text-[#1D1D1F] outline-none"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] font-medium text-slate-600">远程工作目录</span>
                  <input
                    type="text"
                    value={sshRemoteWorkdir}
                    onChange={(e) => setSshRemoteWorkdir(e.target.value)}
                    placeholder="~/mujolab_rl_runs"
                    className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] font-mono-num text-[#1D1D1F] outline-none"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] font-medium text-slate-600">Python 路径</span>
                  <input
                    type="text"
                    value={sshPythonBin}
                    onChange={(e) => setSshPythonBin(e.target.value)}
                    placeholder="python3"
                    className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] font-mono-num text-[#1D1D1F] outline-none"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] font-medium text-slate-600">显卡备注</span>
                  <input
                    type="text"
                    value={sshGpuHint}
                    onChange={(e) => setSshGpuHint(e.target.value)}
                    placeholder="如：2× RTX 4090 / A100 80G"
                    className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] text-[#1D1D1F] outline-none"
                  />
                </label>

                <label className="space-y-1">
                  <span className="text-[11px] font-medium text-slate-600">Conda 环境（可选）</span>
                  <input
                    type="text"
                    value={sshCondaEnv}
                    onChange={(e) => setSshCondaEnv(e.target.value)}
                    placeholder="如：mujoco_rl"
                    className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] font-mono-num text-[#1D1D1F] outline-none"
                  />
                </label>
              </div>

              <label className="block space-y-1 text-xs">
                <span className="text-[11px] font-medium text-slate-600">节点说明（可选）</span>
                <input
                  type="text"
                  value={sshDescription}
                  onChange={(e) => setSshDescription(e.target.value)}
                  placeholder="用途或所在机房备注"
                  className="w-full h-9 px-3 rounded-xl bg-[#F5F7FA] focus:bg-white border border-slate-200/80 focus:border-[#0071E3] text-[#1D1D1F] outline-none"
                />
              </label>

              {formError && (
                <div className="text-xs text-rose-600 bg-rose-50 border border-rose-200/80 rounded-xl px-3 py-2">
                  {formError}
                </div>
              )}

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    resetSshForm();
                    setShowAddForm(false);
                  }}
                  className="h-8.5 px-3.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium cursor-pointer"
                >
                  取消
                </button>
                <button
                  type="submit"
                  disabled={savingSsh}
                  className="h-8.5 px-4 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:opacity-50 text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  {savingSsh && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  <span>保存并添加 SSH 节点</span>
                </button>
              </div>
            </form>
          )}
        </div>

        {/* Footer */}
        <div className="px-5 py-3 bg-white border-t border-slate-200/80 flex items-center justify-between gap-3 shrink-0">
          <div className="text-xs text-slate-500 truncate">
            当前训练算力：
            <span className="font-semibold text-[#1D1D1F] ml-1">
              {activeTarget?.name || selectedTargetId}
            </span>
            {activeFramework && (
              <>
                <span className="mx-1.5 text-slate-300">·</span>
                <span>框架：</span>
                <span className="font-semibold text-[#1D1D1F] ml-0.5">{activeFramework.name}</span>
              </>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="h-8.5 px-4 rounded-xl bg-[#1D1D1F] hover:bg-slate-800 text-white text-xs font-medium cursor-pointer"
          >
            完成
          </button>
        </div>
      </div>
    </div>
  );
};
