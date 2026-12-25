import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  Cloud,
  Cpu,
  Loader2,
  Plus,
  Power,
  RefreshCw,
  Server,
  Sparkles,
  Thermometer,
  X,
} from 'lucide-react';
import type {
  ColabStatus,
  ComputeProbeResult,
  ComputeTarget,
  RLFrameworkInfo,
  RLNLPlanResponse,
} from '@/types';
import { FALLBACK_RL_FRAMEWORKS, isFiniteNum } from '@/views/rlLabHelpers';

export interface NormalizedGpuStats {
  name: string;
  util?: number;
  memUsed?: number;
  memTotal?: number;
  temp?: number;
}

interface ComputePillProps {
  colab: ColabStatus;
  colabReady: boolean;
  isJobLive: boolean;
  gpuStats: NormalizedGpuStats | null;
  liveFps?: number;
  loading: boolean;
  confirmStopSession: string | null;
  stoppingSessionName: string | null;
  activeTargetId?: string;
  activeTargetName?: string;
  activeTargetKind?: string;
  activeProbe?: ComputeProbeResult | null;
  computeTargets?: ComputeTarget[];
  onSelectComputeTarget?: (targetId: string) => void;
  onRefresh: () => void;
  onStopSession: (name: string) => void;
  onOpenComputeManager?: () => void;
}

export const ComputeStatusPill: React.FC<ComputePillProps> = ({
  colab,
  colabReady,
  isJobLive,
  gpuStats,
  liveFps,
  loading,
  confirmStopSession,
  stoppingSessionName,
  activeTargetId = 'local',
  activeTargetName,
  activeTargetKind,
  activeProbe,
  computeTargets = [],
  onSelectComputeTarget,
  onRefresh,
  onStopSession,
  onOpenComputeManager,
}) => {
  const [open, setOpen] = useState(false);
  const boxRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const resolvedKind =
    activeTargetKind || (activeTargetId === 'colab' ? 'colab' : activeTargetId === 'local' ? 'local' : 'ssh');

  const vramPct =
    gpuStats?.memTotal && gpuStats.memTotal > 0
      ? Math.min(100, Math.round(((gpuStats.memUsed ?? 0) / gpuStats.memTotal) * 100))
      : 0;

  let pillText = '本机算力';
  if (isJobLive && (gpuStats?.util !== undefined || isFiniteNum(liveFps))) {
    const label = (gpuStats?.name || 'GPU').replace(/^NVIDIA\s+/i, '');
    const parts = [gpuStats?.util !== undefined ? `${label} ${gpuStats.util}%` : label];
    if (isFiniteNum(liveFps) && liveFps > 0) parts.push(`${(liveFps / 1000).toFixed(1)}k FPS`);
    pillText = parts.join(' · ');
  } else if (resolvedKind === 'local') {
    const firstGpu = activeProbe?.gpus?.[0]?.name?.replace(/^NVIDIA\s+/i, '');
    pillText = firstGpu ? `本机算力 · ${firstGpu}` : '本机算力';
  } else if (resolvedKind === 'ssh') {
    pillText = `SSH: ${activeTargetName || activeTargetId}`;
  } else if (isFiniteNum(colab.balance)) {
    pillText = `Colab · ${Math.round(colab.balance).toLocaleString()} CU`;
  } else {
    pillText = colabReady ? 'Colab · 已连接' : 'Colab · 待机';
  }

  const dotClass = isJobLive
    ? 'bg-[#0071E3] animate-pulse'
    : resolvedKind === 'colab'
      ? colab.sessions.length > 0
        ? 'bg-emerald-500 animate-pulse'
        : colabReady
          ? 'bg-emerald-500'
          : 'bg-slate-400'
      : activeProbe?.status === 'ready'
        ? 'bg-emerald-500'
        : activeProbe?.status === 'degraded'
          ? 'bg-amber-500'
          : activeProbe?.status === 'unavailable'
            ? 'bg-rose-500'
            : 'bg-emerald-500';

  const NodeIcon = resolvedKind === 'local' ? Cpu : resolvedKind === 'colab' ? Cloud : Server;
  const showColabSection = resolvedKind === 'colab' || colab.sessions.length > 0;

  return (
    <div ref={boxRef} className="relative shrink-0 max-w-full">
      <button
        id="btn-compute-manager"
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={`h-10 px-3.5 rounded-xl border text-xs font-medium inline-flex items-center gap-2 transition cursor-pointer whitespace-nowrap ${
          isJobLive
            ? 'bg-blue-50/70 border-blue-200/80 text-[#0071E3]'
            : 'bg-[#F5F7FA] hover:bg-blue-50/60 border-slate-200/80 hover:border-blue-200 text-[#1D1D1F]'
        }`}
      >
        <span className={`w-2 h-2 rounded-full shrink-0 ${dotClass}`} />
        <NodeIcon className="w-3.5 h-3.5 text-slate-500 shrink-0" />
        <span className="font-mono-num max-w-[180px] truncate">{pillText}</span>
        {colab.sessions.length > 0 && resolvedKind !== 'colab' && (
          <span className="px-1.5 py-0.5 rounded-md bg-amber-50 border border-amber-200/80 text-amber-700 text-[10px] font-mono-num">
            {colab.sessions.length} 云GPU
          </span>
        )}
        <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
      </button>

      {open && (
        <div className="absolute right-0 top-full mt-2 w-80 max-w-[calc(100vw-2rem)] z-40 rounded-2xl bg-white/95 backdrop-blur-xl border border-slate-200/80 shadow-xl p-4 space-y-3.5">
          {/* Active Compute Target Switcher */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold text-[#1D1D1F]">算力节点切换</div>
              <button
                type="button"
                onClick={onRefresh}
                title="刷新算力状态"
                className="p-1.5 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-600 cursor-pointer"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-[#0071E3]' : ''}`} />
              </button>
            </div>

            {computeTargets.length > 0 && onSelectComputeTarget ? (
              <div className="space-y-1.5">
                {computeTargets.map((t) => {
                  const selected = t.id === activeTargetId;
                  const TIcon = t.kind === 'local' ? Cpu : t.kind === 'colab' ? Cloud : Server;
                  const sub =
                    t.kind === 'colab'
                      ? isFiniteNum(colab.balance)
                        ? `${Math.round(colab.balance).toLocaleString()} CU`
                        : colabReady
                          ? '已连接'
                          : '待机'
                      : t.kind === 'local'
                        ? '本机直连'
                        : t.host || 'SSH 节点';
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => onSelectComputeTarget(t.id)}
                      className={`w-full px-3 py-2 rounded-xl border text-left flex items-center justify-between gap-2 transition cursor-pointer ${
                        selected
                          ? 'bg-blue-50/75 border-blue-300 text-[#0071E3]'
                          : 'bg-[#F5F7FA] border-slate-200/70 hover:bg-white text-[#1D1D1F]'
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <TIcon className="w-3.5 h-3.5 shrink-0 opacity-80" />
                        <div className="min-w-0">
                          <div className="text-xs font-semibold truncate">{t.name}</div>
                          <div className="text-[10px] font-mono-num text-slate-400 truncate">{sub}</div>
                        </div>
                      </div>
                      {selected && <Check className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />}
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="rounded-xl bg-[#F5F7FA] px-3 py-2 text-xs text-slate-600">
                当前节点：<b className="text-[#1D1D1F]">{activeTargetName || '本机算力'}</b>
              </div>
            )}
          </div>

          {gpuStats && (
            <div className="rounded-xl bg-[#F5F7FA] p-3 space-y-2 text-[11px] font-mono-num">
              <div className="flex items-center justify-between text-[#1D1D1F] font-semibold">
                <span>{gpuStats.name}</span>
                {gpuStats.temp !== undefined && (
                  <span className="inline-flex items-center gap-0.5 text-slate-600">
                    <Thermometer className="w-3 h-3" />
                    {gpuStats.temp}°C
                  </span>
                )}
              </div>
              {gpuStats.util !== undefined && (
                <div className="space-y-1">
                  <div className="flex justify-between text-slate-500">
                    <span>GPU 利用率</span>
                    <span className="text-[#1D1D1F]">{gpuStats.util}%</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-200 overflow-hidden">
                    <div className="h-full rounded-full bg-[#0071E3]" style={{ width: `${Math.min(100, gpuStats.util)}%` }} />
                  </div>
                </div>
              )}
              {gpuStats.memTotal !== undefined && gpuStats.memTotal > 0 && (
                <div className="space-y-1">
                  <div className="flex justify-between text-slate-500">
                    <span>显存</span>
                    <span className="text-[#1D1D1F]">
                      {gpuStats.memUsed ?? 0} / {gpuStats.memTotal} MB
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-200 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${vramPct > 85 ? 'bg-amber-500' : 'bg-emerald-500'}`}
                      style={{ width: `${vramPct}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {showColabSection && (
            <div className="space-y-2 pt-2 border-t border-slate-100">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-slate-500">Colab 云端会话</span>
                <span className="font-mono-num text-slate-500">
                  {isFiniteNum(colab.balance) ? `${colab.balance.toFixed(1)} CU` : colabReady ? '已连接' : '未连接'}
                  {isFiniteNum(colab.usage_rate) && ` · ${colab.usage_rate.toFixed(2)} CU/h`}
                </span>
              </div>
              {colab.sessions.length === 0 ? (
                <div className="text-xs text-slate-400 bg-[#F5F7FA] rounded-xl px-3 py-2">当前无运行中的云端会话</div>
              ) : (
                colab.sessions.map((sess) => {
                  const confirming = confirmStopSession === sess.name;
                  const stopping = stoppingSessionName === sess.name;
                  return (
                    <div key={sess.name} className="flex items-center justify-between gap-2 rounded-xl bg-[#F5F7FA] px-3 py-2 text-xs">
                      <div className="min-w-0">
                        <div className="font-mono-num font-semibold text-[#1D1D1F]">{sess.gpu}</div>
                        <div className="text-[10px] font-mono-num text-slate-400 truncate">{sess.name}</div>
                      </div>
                      <button
                        type="button"
                        disabled={stopping}
                        onClick={() => onStopSession(sess.name)}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-medium inline-flex items-center gap-1 transition cursor-pointer shrink-0 ${
                          confirming
                            ? 'bg-rose-600 text-white'
                            : 'bg-white hover:bg-rose-50 hover:text-rose-600 text-slate-700 border border-slate-200/80'
                        }`}
                      >
                        {stopping ? <Loader2 className="w-3 h-3 animate-spin" /> : <Power className="w-3 h-3" />}
                        <span>{confirming ? '确认释放' : '释放 GPU'}</span>
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          )}

          {onOpenComputeManager && (
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onOpenComputeManager();
              }}
              className="w-full h-9 px-3 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] text-white text-xs font-medium inline-flex items-center justify-center gap-1.5 transition cursor-pointer"
            >
              <Server className="w-3.5 h-3.5" />
              <span>管理本机 / SSH / 云端算力</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
};

interface RLPlanCardProps {
  plan: RLNLPlanResponse;
  task: 'stand' | 'walk' | 'shanshenbu';
  gpu: string;
  iterations: number;
  numEnvs: number;
  policyId: string;
  overrides: Record<string, number>;
  keepSession: boolean;
  submitting: boolean;
  disabled: boolean;
  computeTargetLabel?: string;
  computeTargetKind?: string;
  frameworks?: RLFrameworkInfo[];
  selectedFramework?: string;
  onFrameworkChange?: (frameworkId: string) => void;
  onOpenComputeManager?: () => void;
  onTaskChange: (v: 'stand' | 'walk' | 'shanshenbu') => void;
  onGpuChange: (v: string) => void;
  onIterationsChange: (v: number) => void;
  onPolicyIdChange: (v: string) => void;
  onOverridesChange: (v: Record<string, number>) => void;
  onKeepSessionChange: (v: boolean) => void;
  onSubmit: () => void;
  onClose: () => void;
  onToast: (msg: string) => void;
}

const GPU_CU_HR: Record<string, number> = { T4: 1.9, L4: 4.8, A100: 11.8, H100: 18.0 };
const GPU_SEC_ITER_2048: Record<string, number> = { T4: 7.5, L4: 3.5, A100: 1.6, H100: 1.0 };

function estimatePlanCost(task: string, gpu: string, iterations: number, numEnvs: number) {
  const gpuK = gpu in GPU_CU_HR ? gpu : 'L4';
  const mult = task === 'shanshenbu' ? 1.35 : task === 'walk' ? 1.05 : 1.0;
  const jit = task === 'shanshenbu' ? 95 : 75;
  const envScale = Math.pow(Math.max(0.4, numEnvs / 2048), 0.72);
  const totalSec = jit + Math.max(20, iterations) * GPU_SEC_ITER_2048[gpuK] * mult * envScale;
  return {
    minutes: Math.round((totalSec / 60) * 10) / 10,
    cu: Math.round((totalSec / 3600) * GPU_CU_HR[gpuK] * 100) / 100,
  };
}

export const RLPlanCard: React.FC<RLPlanCardProps> = ({
  plan,
  task,
  gpu,
  iterations,
  numEnvs,
  policyId,
  overrides,
  keepSession,
  submitting,
  disabled,
  computeTargetLabel,
  computeTargetKind,
  frameworks = FALLBACK_RL_FRAMEWORKS,
  selectedFramework = 'mjx',
  onFrameworkChange,
  onOpenComputeManager,
  onTaskChange,
  onGpuChange,
  onIterationsChange,
  onPolicyIdChange,
  onOverridesChange,
  onKeepSessionChange,
  onSubmit,
  onClose,
  onToast,
}) => {
  const [adding, setAdding] = useState(false);
  const [newKey, setNewKey] = useState('');
  const [newVal, setNewVal] = useState('');

  const isLlmPlan = plan.planner_source === 'llm';
  const isColabNode = !computeTargetKind || computeTargetKind === 'colab';
  const costEst = estimatePlanCost(task, gpu, iterations, numEnvs);

  const rewardNotes = (() => {
    const raw = plan.reward_notes;
    if (!raw) return [];
    if (Array.isArray(raw)) {
      return raw
        .map((item) => {
          if (!item || typeof item !== 'object') return null;
          const rec = item as unknown as Record<string, unknown>;
          const key = String(rec.key ?? rec.param ?? '').trim();
          const reason = String(rec.reason ?? rec.note ?? rec.explanation ?? '').trim();
          if (!key || !reason) return null;
          const liveVal = overrides[key];
          const rawVal = typeof rec.value === 'number' && Number.isFinite(rec.value) ? rec.value : undefined;
          return { key, value: isFiniteNum(liveVal) ? liveVal : rawVal, reason };
        })
        .filter((x): x is { key: string; value: number | undefined; reason: string } => x !== null);
    }
    if (typeof raw === 'object') {
      return Object.entries(raw)
        .filter(([k, r]) => Boolean(k && typeof r === 'string' && r.trim()))
        .map(([key, reason]) => ({
          key,
          value: isFiniteNum(overrides[key]) ? overrides[key] : plan.reward_overrides?.[key],
          reason: reason.trim(),
        }));
    }
    return [];
  })();

  const diagnosis = (() => {
    const d = plan.diagnosis;
    if (!d) return null;
    if (Array.isArray(d)) return d.length ? { summary: '', items: d } : null;
    const items = [
      ...(d.issues ?? []).map((x) => (typeof x === 'string' ? x : x.detail ? `${x.title || ''}: ${x.detail}` : x.title || '')),
      ...(d.suggestions ?? []),
    ].filter(Boolean);
    return d.summary_zh || items.length ? { summary: d.summary_zh || '', items } : null;
  })();

  const handleAdd = () => {
    const k = newKey.trim();
    const v = parseFloat(newVal);
    if (!k || !Number.isFinite(v)) {
      onToast('请输入有效的权重名与数值');
      return;
    }
    onOverridesChange({ ...overrides, [k]: v });
    setNewKey('');
    setNewVal('');
    setAdding(false);
  };

  return (
    <div className="rounded-2xl bg-white border border-blue-200/70 shadow-xs p-3.5 space-y-2.5">
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <div className="text-[13px] font-semibold text-[#1D1D1F]">训练方案确认</div>
            {isLlmPlan ? (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200/80 text-[11px] font-medium text-emerald-700">
                <Sparkles className="w-3 h-3 text-emerald-600 shrink-0" />
                <span>AI 实时分析 · {plan.planner_model || 'MujoLab Agent'}</span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-slate-100 border border-slate-200/80 text-[11px] font-medium text-slate-500">
                <span>离线物理规则（未连大模型）</span>
              </span>
            )}
          </div>
          {(plan.explanation_zh || plan.rationale || plan.summary) && (
            <p className="text-xs text-slate-600 leading-relaxed">
              {plan.explanation_zh || plan.rationale || plan.summary}
            </p>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer shrink-0"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {diagnosis && (
        <div className="rounded-xl bg-[#F5F7FA] px-3 py-2 space-y-1 text-xs text-slate-700 max-h-32 overflow-y-auto">
          {diagnosis.summary && <div className="font-medium text-[#1D1D1F]">{diagnosis.summary}</div>}
          {diagnosis.items.slice(0, 3).map((item, idx) => (
            <div key={idx} className="text-slate-600 leading-snug">
              · {item}
            </div>
          ))}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-[11px] font-medium text-slate-500">训练框架</span>
          <div
            role="radiogroup"
            aria-label="训练框架"
            className="inline-flex items-center bg-slate-200/65 p-0.5 rounded-xl gap-0.5"
          >
            {(frameworks.length > 0 ? frameworks : FALLBACK_RL_FRAMEWORKS).map((fw) => {
              const selected = fw.id === selectedFramework;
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
                  onClick={() => onFrameworkChange?.(fw.id)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-medium inline-flex items-center gap-1.5 transition cursor-pointer whitespace-nowrap ${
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
        {(() => {
          const activeFw = (frameworks.length > 0 ? frameworks : FALLBACK_RL_FRAMEWORKS).find(
            (f) => f.id === selectedFramework,
          );
          if (!activeFw || activeFw.installed || !activeFw.install_hint) return null;
          return (
            <span className="text-[10.5px] font-mono-num text-amber-800 bg-amber-50 border border-amber-200/80 px-2 py-0.5 rounded-lg">
              未安装：{activeFw.install_hint}
            </span>
          );
        })()}
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
        <label className="space-y-1">
          <span className="text-[11px] text-slate-500">任务</span>
          <div className="relative">
            <select
              value={task}
              onChange={(e) => onTaskChange(e.target.value as 'stand' | 'walk' | 'shanshenbu')}
              className="w-full h-8.5 pl-2.5 pr-7 rounded-xl bg-[#F5F7FA] border border-slate-200/80 text-[#1D1D1F] appearance-none cursor-pointer"
            >
              <option value="stand">抗推站立</option>
              <option value="walk">全向行走</option>
              <option value="shanshenbu">闪身步模仿</option>
            </select>
            <ChevronDown className="w-3.5 h-3.5 text-slate-400 pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" />
          </div>
        </label>
        {isColabNode ? (
          <label className="space-y-1">
            <span className="text-[11px] text-slate-500">云端 GPU</span>
            <div className="relative">
              <select
                value={gpu}
                onChange={(e) => onGpuChange(e.target.value)}
                className="w-full h-8.5 pl-2.5 pr-7 rounded-xl bg-[#F5F7FA] border border-slate-200/80 font-mono-num text-[#1D1D1F] appearance-none cursor-pointer"
              >
                <option value="L4">L4</option>
                <option value="A100">A100</option>
                <option value="H100">H100</option>
                <option value="T4">T4</option>
              </select>
              <ChevronDown className="w-3.5 h-3.5 text-slate-400 pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" />
            </div>
          </label>
        ) : (
          <div className="space-y-1">
            <span className="text-[11px] text-slate-500 block">算力设备</span>
            <button
              type="button"
              onClick={() => onOpenComputeManager?.()}
              title={computeTargetLabel || (computeTargetKind === 'local' ? '本机算力' : '远程 SSH')}
              className="w-full h-8.5 px-2.5 rounded-xl bg-[#F5F7FA] hover:bg-blue-50/70 border border-slate-200/80 text-left text-xs font-medium text-[#1D1D1F] truncate cursor-pointer"
            >
              {computeTargetKind === 'local'
                ? '本机算力 (Local)'
                : (computeTargetLabel || '远程 SSH').replace(/\s*\([^)]{10,}\)$/, '')}
            </button>
          </div>
        )}
        <label className="space-y-1">
          <span className="text-[11px] text-slate-500">轮次</span>
          <input
            type="number"
            min={20}
            max={2000}
            step={20}
            value={iterations}
            onChange={(e) => onIterationsChange(parseInt(e.target.value, 10) || 120)}
            className="w-full h-8.5 px-2.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 font-mono-num text-[#1D1D1F]"
          />
        </label>
        <label className="space-y-1">
          <span className="text-[11px] text-slate-500">策略名</span>
          <input
            type="text"
            value={policyId}
            onChange={(e) => onPolicyIdChange(e.target.value)}
            className="w-full h-8.5 px-2.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 font-mono-num text-[#1D1D1F]"
          />
        </label>
      </div>

      {rewardNotes.length > 0 && (
        <div className="rounded-xl bg-[#F5F7FA] border border-slate-200/60 px-3 py-2 space-y-1.5">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <span className="text-[11px] font-semibold text-slate-600">参数调优依据（{rewardNotes.length} 项）</span>
            <span className="text-[10px] text-slate-400">下方可直接修改数值后再提交</span>
          </div>
          <ul className="space-y-1 max-h-28 overflow-y-auto pr-1">
            {rewardNotes.map((note) => (
              <li key={note.key} className="flex items-start gap-2 text-xs leading-relaxed">
                <span className="px-1.5 py-0.5 rounded-md bg-white border border-slate-200/80 font-mono-num text-[11px] font-medium text-[#1D1D1F] shrink-0">
                  {note.key}
                  {isFiniteNum(note.value) ? ` = ${note.value}` : ''}
                </span>
                <span className="text-slate-600 min-w-0">{note.reason}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="flex items-center gap-1.5 flex-wrap">
        {Object.entries(overrides).map(([k, v]) => (
          <span
            key={k}
            className="inline-flex items-center gap-1.5 pl-2.5 pr-1.5 py-1 rounded-full bg-[#F5F7FA] border border-slate-200/80 text-[11px] font-mono-num text-[#1D1D1F]"
          >
            <span className="text-slate-500">{k}</span>
            <input
              type="number"
              step="0.05"
              value={v}
              onChange={(e) => {
                const nv = parseFloat(e.target.value);
                if (Number.isFinite(nv)) onOverridesChange({ ...overrides, [k]: nv });
              }}
              className="w-12 bg-transparent font-semibold text-[#1D1D1F] focus:outline-none"
            />
            <button
              type="button"
              onClick={() => {
                const next = { ...overrides };
                delete next[k];
                onOverridesChange(next);
              }}
              className="text-slate-400 hover:text-rose-600 cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          </span>
        ))}

        {adding ? (
          <span className="inline-flex items-center gap-1 bg-[#F5F7FA] border border-slate-200 rounded-full px-2 py-0.5 text-[11px]">
            <input
              type="text"
              placeholder="权重名"
              value={newKey}
              onChange={(e) => setNewKey(e.target.value)}
              className="w-24 bg-transparent font-mono-num focus:outline-none"
            />
            <input
              type="number"
              step="0.1"
              placeholder="值"
              value={newVal}
              onChange={(e) => setNewVal(e.target.value)}
              className="w-14 bg-transparent font-mono-num focus:outline-none"
            />
            <button type="button" onClick={handleAdd} className="text-[#0071E3] font-medium px-1 cursor-pointer">
              确定
            </button>
          </span>
        ) : (
          <button
            type="button"
            onClick={() => setAdding(true)}
            className="px-2.5 py-1 rounded-full border border-dashed border-slate-300 text-[11px] text-slate-500 hover:text-[#1D1D1F] inline-flex items-center gap-1 cursor-pointer"
          >
            <Plus className="w-3 h-3" />
            <span>调整权重</span>
          </button>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
        <div className="flex flex-wrap items-center gap-2.5">
          {computeTargetLabel && (
            <button
              type="button"
              onClick={() => onOpenComputeManager?.()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-blue-50/70 hover:bg-blue-100/70 border border-blue-200/70 text-[11px] font-medium text-[#0071E3] transition cursor-pointer"
            >
              <Server className="w-3 h-3 shrink-0" />
              <span>节点：{computeTargetLabel}</span>
            </button>
          )}
          {isColabNode && (
            <label className="inline-flex items-center gap-2 text-xs text-slate-500 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={keepSession}
                onChange={(e) => onKeepSessionChange(e.target.checked)}
                className="rounded border-slate-300 text-[#0071E3]"
              />
              <span>训练后保留 GPU</span>
            </label>
          )}
          <span className="text-[11px] font-mono-num text-slate-500 bg-[#F5F7FA] px-2 py-0.5 rounded-lg">
            {numEnvs} envs · ≈ {costEst.minutes.toFixed(1)} min
            {isColabNode && ` · ${costEst.cu.toFixed(2)} CU`}
          </span>
        </div>
        <button
          type="button"
          disabled={submitting || disabled}
          onClick={onSubmit}
          className="h-9 px-4 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
        >
          {submitting && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
          <span>
            {computeTargetKind === 'local'
              ? '提交本机训练'
              : computeTargetKind === 'ssh'
                ? '提交远程 SSH 训练'
                : '提交云端训练'}
          </span>
        </button>
      </div>
    </div>
  );
};
