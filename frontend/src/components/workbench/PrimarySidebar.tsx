import React, { useMemo, useState } from 'react';
import {
  Activity,
  BookOpen,
  CheckCircle2,
  Cpu,
  Flame,
  Gamepad2,
  GitCompare,
  Layers,
  Play,
  RefreshCw,
  Search,
  Server,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Target,
  Video,
  Wind,
} from 'lucide-react';
import { postJSON } from '@/api/client';
import type {
  ComputeTarget,
  Frame3D,
  GravityPreset,
  ModelSpec,
  MotionItem,
  RLRunSummary,
  Sim2RealReadinessReport,
  SimState,
  SurfacePreset,
} from '@/types';
import type { ActivityId, AgentContextPill, CenterTabId } from './types';

interface PrimarySidebarProps {
  activity: ActivityId;
  width: number;
  simState: SimState | null;
  latestFrame: Frame3D | null;
  models: ModelSpec[];
  motions: MotionItem[];
  rlRuns: RLRunSummary[];
  activeRlRunId: string | null;
  computeTargets: ComputeTarget[];
  readinessReport: Sim2RealReadinessReport | null;
  loadingReadiness: boolean;
  compareRunIds: string[];
  onToggleCompareRun: (runId: string) => void;
  onOpenRunDiff: (runIds: string[]) => void;
  onSelectModel: (modelId: string) => void;
  onOpenModelDrawer: () => void;
  onSelectRlRun: (runId: string) => void;
  onOpenCenterTab: (tab: CenterTabId) => void;
  onRefreshState: () => void;
  onRefreshReadiness: (runId?: string) => void;
  onSendWs: (payload: Record<string, unknown>) => boolean;
  onRunMjcfAudit: () => void;
  auditingMjcf: boolean;
  onCitePill: (pill: AgentContextPill) => void;
  onAskAgent: (prompt: string, extraCtx?: Record<string, unknown>) => void;
  onToast: (msg: string) => void;
}

const GRAVITY_BTNS: Array<{ id: GravityPreset; label: string; g: string }> = [
  { id: 'earth', label: '地球', g: '-9.81' },
  { id: 'moon', label: '月球', g: '-1.62' },
  { id: 'mars', label: '火星', g: '-3.72' },
  { id: 'zero_g', label: '失重', g: '0.0' },
];

const SURFACE_BTNS: Array<{ id: SurfacePreset; label: string; mu: string }> = [
  { id: 'asphalt', label: '柏油', mu: '0.9' },
  { id: 'rubber', label: '橡胶', mu: '1.2' },
  { id: 'wet_tile', label: '湿滑', mu: '0.3' },
  { id: 'ice', label: '冰面', mu: '0.05' },
];

export const PrimarySidebar: React.FC<PrimarySidebarProps> = ({
  activity,
  width,
  simState,
  latestFrame,
  models,
  motions,
  rlRuns,
  activeRlRunId,
  computeTargets,
  readinessReport,
  loadingReadiness,
  compareRunIds,
  onToggleCompareRun,
  onOpenRunDiff,
  onSelectModel,
  onOpenModelDrawer,
  onSelectRlRun,
  onOpenCenterTab,
  onRefreshState,
  onRefreshReadiness,
  onSendWs,
  onRunMjcfAudit,
  auditingMjcf,
  onCitePill,
  onAskAgent,
  onToast,
}) => {
  const [sceneSubTab, setSceneSubTab] = useState<'controls' | 'joints'>('controls');
  const [jointFilter, setJointFilter] = useState('');
  const [composingScene, setComposingScene] = useState<string | null>(null);

  const quickComposeScene = async (presetId: string) => {
    if (composingScene) return;
    setComposingScene(presetId);
    try {
      const res = await postJSON<{ model_id: string }>('/api/scene/compose', {
        preset_id: presetId,
        base_model_id: simState?.model_id ?? 'mujolab_sandbox_biped',
        load_into_studio: true,
      });
      onSelectModel(res.model_id);
      onRefreshState();
      onToast(`已通过 MjSpec 载入场景: ${presetId}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '组合场景失败');
    } finally {
      setComposingScene(null);
    }
  };

  const params = simState?.params ?? { gravity_preset: 'earth', gravity_z: -9.81, speed: 1.0, kp: 120, kd: 8 };
  const env = latestFrame?.environment ?? simState?.environment ?? {
    gravity_preset: params.gravity_preset as GravityPreset,
    gravity_z: params.gravity_z,
    surface_preset: 'asphalt' as SurfacePreset,
    friction_mu: 0.9,
    slope_deg: 0,
    wind_n: 0,
  };

  const liveJointMap = useMemo(() => {
    const map = new Map<string, number>();
    if (latestFrame?.joint_values) {
      for (const [k, v] of Object.entries(latestFrame.joint_values)) {
        if (typeof v === 'number' && Number.isFinite(v)) map.set(k, v);
      }
    }
    if (latestFrame?.joint_states) {
      for (const js of latestFrame.joint_states) {
        if (typeof js.q === 'number' && Number.isFinite(js.q)) map.set(js.name, js.q);
      }
    }
    return map;
  }, [latestFrame?.joint_values, latestFrame?.joint_states]);

  const joints = useMemo(() => {
    const raw = latestFrame?.joints ?? simState?.joints ?? [];
    if (!jointFilter.trim()) return raw;
    const q = jointFilter.trim().toLowerCase();
    return raw.filter((j) =>
      `${j.name} ${j.label_zh ?? ''} ${j.label ?? ''}`.toLowerCase().includes(q),
    );
  }, [latestFrame?.joints, simState?.joints, jointFilter]);

  const updatePd = async (patch: Partial<{ kp: number; kd: number }>) => {
    if (!onSendWs({ kind: 'params', ...patch })) {
      await postJSON('/api/sim/params', patch).catch(() => {});
    }
    onRefreshState();
  };

  const updateEnv = async (patch: Record<string, unknown>) => {
    try {
      await postJSON('/api/sim/environment', patch);
      onRefreshState();
    } catch {
      if (patch.gravity_preset) {
        await postJSON('/api/sim/params', { gravity_preset: patch.gravity_preset }).catch(() => {});
        onRefreshState();
      }
    }
  };

  const playPreset = async (actionId: string) => {
    try {
      await postJSON('/api/sim/action', { action_id: actionId, loop: true });
      onRefreshState();
    } catch (err) {
      onToast(err instanceof Error ? err.message : '动作执行失败');
    }
  };

  const quickPush = async (forceN: number) => {
    try {
      await postJSON('/api/sim/push', { force_n: forceN, direction_deg: 0, duration_s: 0.24 });
      onRefreshState();
      onToast(`已施加 ${forceN}N 水平推力`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '推力施加失败');
    }
  };

  const quickBall = async () => {
    try {
      await postJSON('/api/sim/throw_ball', { mass_kg: 3.5, speed_mps: 10.5, azimuth_deg: 20, target_height_m: 1.05 });
      onRefreshState();
      onToast('已发射 3.5kg 物理软球');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '发射软球失败');
    }
  };

  const headerTitle: Record<ActivityId, string> = {
    scene: 'SCENE & ASSETS',
    motion: 'MOTION & DATASET',
    train: 'TRAIN & RUNS',
    verify: 'VERIFY & SIM2REAL',
    labs: 'LABS & SANDBOX',
  };

  return (
    <aside
      style={{ width: `${width}px` }}
      className="h-full bg-[var(--ide-panel)] border-r border-[var(--ide-border)] flex flex-col shrink-0 overflow-hidden select-none"
    >
      {/* Explorer Header */}
      <div className="h-[34px] px-3 border-b border-[var(--ide-border)] flex items-center justify-between shrink-0">
        <span className="text-[11px] font-semibold tracking-wider text-[var(--ide-ink-muted)]">
          {headerTitle[activity]}
        </span>
        {activity === 'scene' && (
          <button
            type="button"
            disabled={auditingMjcf}
            onClick={onRunMjcfAudit}
            title="执行当前机器人 MJCF 物理资产检查并将异常推送到底部 Problems 面板"
            className="px-1.5 py-0.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10px] font-medium text-[var(--ide-accent)] cursor-pointer disabled:opacity-50"
          >
            {auditingMjcf ? '审计中…' : 'MJCF 审计'}
          </button>
        )}
        {activity === 'verify' && (
          <button
            type="button"
            onClick={() => onRefreshReadiness(activeRlRunId ?? undefined)}
            title="刷新当前策略 Sim2Real 检查"
            className="p-1 rounded hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
          >
            <RefreshCw className={`w-3 h-3 ${loadingReadiness ? 'animate-spin' : ''}`} />
          </button>
        )}
      </div>

      {/* Explorer Content */}
      <div className="flex-1 min-h-0 overflow-y-auto flex flex-col">
        {activity === 'scene' && (
          <div className="flex-1 min-h-0 flex flex-col">
            {/* Aligned 34px Sub-Tab Switcher (Controls vs Joints — eliminates 3-section crowding!) */}
            <div className="h-[34px] px-2 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => setSceneSubTab('controls')}
                className={`flex-1 h-6 rounded text-[11px] font-medium transition cursor-pointer ${
                  sceneSubTab === 'controls'
                    ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] border border-[var(--ide-border)] shadow-2xs'
                    : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                }`}
              >
                物理控制
              </button>
              <button
                type="button"
                onClick={() => setSceneSubTab('joints')}
                className={`flex-1 h-6 rounded text-[11px] font-medium transition cursor-pointer ${
                  sceneSubTab === 'joints'
                    ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] border border-[var(--ide-border)] shadow-2xs'
                    : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                }`}
              >
                关节 ({joints.length})
              </button>
            </div>

            {sceneSubTab === 'controls' ? (
              <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-3">
                {/* Compact Active Robot Row */}
                <div className="p-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] space-y-1.5">
                  <div className="flex items-center justify-between text-[10px] uppercase tracking-wider font-semibold text-[var(--ide-ink-subtle)]">
                    <span>当前机器人</span>
                    <button
                      type="button"
                      onClick={onOpenModelDrawer}
                      className="text-[var(--ide-accent)] hover:underline cursor-pointer inline-flex items-center gap-0.5 normal-case font-medium"
                    >
                      <Layers className="w-2.5 h-2.5" />
                      模型库 ({models.length || 21})
                    </button>
                  </div>
                  <select
                    value={simState?.model_id ?? 'robotera_l7'}
                    onChange={(e) => onSelectModel(e.target.value)}
                    className="w-full h-7 px-2 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[11.5px] font-medium text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)] cursor-pointer"
                  >
                    {(models.length > 0 ? models : []).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name.replace(/\s*[（(][^）)]*[）)]\s*/g, '').trim() || m.id}
                        {m.dof ? ` · ${m.dof} DoF` : ''}
                      </option>
                    ))}
                  </select>
                  <div className="pt-1 border-t border-[var(--ide-border)] space-y-1">
                    <div className="text-[9.5px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                      MjSpec 快速场景
                    </div>
                    <div className="grid grid-cols-2 gap-1">
                      {[
                        { id: 'so101_tabletop', label: 'SO-101 抓取台' },
                        { id: 'stairs_course', label: '阶梯地形' },
                        { id: 'rough_cobble', label: '碎石起伏' },
                        { id: 'tabletop_manipulation', label: '前向操作台' },
                      ].map((sc) => (
                        <button
                          key={sc.id}
                          type="button"
                          disabled={composingScene !== null}
                          onClick={() => void quickComposeScene(sc.id)}
                          className="py-1 px-1.5 rounded text-[10px] font-medium bg-[var(--ide-panel)] hover:bg-[var(--ide-accent-soft)] hover:text-[var(--ide-accent)] border border-[var(--ide-border)] truncate cursor-pointer transition disabled:opacity-50"
                        >
                          {composingScene === sc.id ? '生成中…' : sc.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Preset Actions */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between px-0.5">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                      动作预设
                    </span>
                    <button
                      type="button"
                      onClick={() => void playPreset('reset')}
                      className="text-[10.5px] text-[var(--ide-accent)] hover:underline cursor-pointer"
                    >
                      复位站立
                    </button>
                  </div>
                  <div className="grid grid-cols-3 gap-1">
                    {(simState?.presets ?? [])
                      .filter((p) => p.id !== 'reset')
                      .slice(0, 6)
                      .map((p) => {
                        const active = (simState?.active_action?.action_id ?? simState?.active_action?.id) === p.id;
                        return (
                          <button
                            key={p.id}
                            type="button"
                            onClick={() => void playPreset(p.id)}
                            className={`py-1.5 px-1.5 rounded text-[10.5px] font-medium border truncate cursor-pointer transition ${
                              active
                                ? 'bg-[var(--ide-accent)] text-white border-[var(--ide-accent)]'
                                : 'bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] border-[var(--ide-border)]'
                            }`}
                          >
                            {p.label}
                          </button>
                        );
                      })}
                  </div>
                </div>

                {/* PD Sliders */}
                <div className="p-2.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] space-y-2.5">
                  <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                    <span>PD 阻抗参数</span>
                    <button
                      type="button"
                      onClick={() => void updatePd({ kp: 120, kd: 8 })}
                      className="text-[10px] normal-case font-medium text-[var(--ide-accent)] hover:underline cursor-pointer"
                    >
                      默认
                    </button>
                  </div>
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-[var(--ide-ink-muted)]">刚度 Kp</span>
                      <span className="font-mono-num font-semibold text-[var(--ide-ink)]">{Math.round(params.kp)}</span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={400}
                      step={5}
                      value={params.kp}
                      onChange={(e) => void updatePd({ kp: parseFloat(e.target.value) })}
                      className="w-full studio-slider"
                    />
                  </div>
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-[var(--ide-ink-muted)]">阻尼 Kd</span>
                      <span className="font-mono-num font-semibold text-[var(--ide-ink)]">{params.kd.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.5}
                      max={40}
                      step={0.5}
                      value={params.kd}
                      onChange={(e) => void updatePd({ kd: parseFloat(e.target.value) })}
                      className="w-full studio-slider"
                    />
                  </div>
                </div>

                {/* Gravity & Surface */}
                <div className="space-y-1.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)] px-0.5">
                    重力与地面摩擦
                  </div>
                  <div className="grid grid-cols-4 gap-1">
                    {GRAVITY_BTNS.map((g) => (
                      <button
                        key={g.id}
                        type="button"
                        onClick={() => void updateEnv({ gravity_preset: g.id })}
                        className={`py-1.5 rounded text-center border cursor-pointer transition ${
                          env.gravity_preset === g.id
                            ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/60 text-[var(--ide-accent)]'
                            : 'bg-[var(--ide-surface)] border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)]'
                        }`}
                      >
                        <div className="text-[10.5px] font-medium">{g.label}</div>
                        <div className="text-[9px] font-mono-num opacity-75">{g.g}</div>
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-4 gap-1">
                    {SURFACE_BTNS.map((s) => (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => void updateEnv({ surface_preset: s.id })}
                        className={`py-1.5 rounded text-center border cursor-pointer transition ${
                          env.surface_preset === s.id
                            ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/60 text-[var(--ide-accent)]'
                            : 'bg-[var(--ide-surface)] border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)]'
                        }`}
                      >
                        <div className="text-[10.5px] font-medium">{s.label}</div>
                        <div className="text-[9px] font-mono-num opacity-75">μ={s.mu}</div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Impulse Perturbations */}
                <div className="space-y-1.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)] px-0.5">
                    外力扰动注入
                  </div>
                  <div className="grid grid-cols-3 gap-1">
                    <button
                      type="button"
                      onClick={() => void quickPush(65)}
                      className="py-1.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-warn-soft)] border border-[var(--ide-border)] text-[10.5px] font-medium text-[var(--ide-warn)] flex items-center justify-center gap-1 cursor-pointer transition"
                    >
                      <Wind className="w-3 h-3" />
                      65N
                    </button>
                    <button
                      type="button"
                      onClick={() => void quickPush(125)}
                      className="py-1.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-danger-soft)] border border-[var(--ide-border)] text-[10.5px] font-medium text-[var(--ide-danger)] flex items-center justify-center gap-1 cursor-pointer transition"
                    >
                      <Flame className="w-3 h-3" />
                      125N
                    </button>
                    <button
                      type="button"
                      onClick={() => void quickBall()}
                      className="py-1.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-accent-soft)] border border-[var(--ide-border)] text-[10.5px] font-medium text-[var(--ide-accent)] flex items-center justify-center gap-1 cursor-pointer transition"
                    >
                      <Target className="w-3 h-3" />
                      软球
                    </button>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex-1 min-h-0 flex flex-col p-2 gap-2 overflow-hidden">
                <div className="relative shrink-0">
                  <Search className="w-3 h-3 text-[var(--ide-ink-subtle)] absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    value={jointFilter}
                    onChange={(e) => setJointFilter(e.target.value)}
                    placeholder="筛选 knee / hip / wrist…"
                    className="w-full pl-6 pr-2 py-1 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] focus:border-[var(--ide-accent)] text-[11px] text-[var(--ide-ink)] outline-none"
                  />
                </div>
                <div className="flex-1 min-h-0 overflow-y-auto space-y-1 pr-0.5">
                  {joints.map((j) => {
                    const lo = j.min ?? j.lo ?? -3.14;
                    const hi = j.max ?? j.hi ?? 3.14;
                    const val = liveJointMap.get(j.name) ?? j.value ?? 0;
                    return (
                      <div
                        key={j.name}
                        className="px-2 py-1.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] space-y-1"
                      >
                        <div className="flex items-center justify-between gap-1 text-[10.5px]">
                          <span className="truncate text-[var(--ide-ink)] font-medium" title={j.name}>
                            {j.label_zh || j.label || j.name}
                          </span>
                          <div className="flex items-center gap-1 shrink-0">
                            <span className="font-mono-num text-[var(--ide-accent)] font-medium">
                              {((val * 180) / Math.PI).toFixed(1)}°
                            </span>
                            <button
                              type="button"
                              title={`将关节 ${j.name} 引用至 Agent`}
                              onClick={() =>
                                onCitePill({
                                  id: `body:${j.name}`,
                                  kind: 'body',
                                  label: `@joint:${j.name}`,
                                  value: j.name,
                                  payload: { joint_name: j.name, angle_rad: val },
                                })
                              }
                              className="px-1 rounded hover:bg-[var(--ide-surface-active)] text-[9.5px] font-mono-num text-[var(--ide-ink-subtle)] hover:text-[var(--ide-accent)] cursor-pointer"
                            >
                              @
                            </button>
                          </div>
                        </div>
                        <input
                          type="range"
                          min={lo}
                          max={hi}
                          step={0.01}
                          value={val}
                          onChange={(e) => {
                            const nextVal = parseFloat(e.target.value);
                            if (!onSendWs({ kind: 'joints', joints: { [j.name]: nextVal } })) {
                              postJSON('/api/sim/joints', { joints: { [j.name]: nextVal } }).catch(() => {});
                            }
                          }}
                          className="w-full studio-slider"
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {activity === 'motion' && (
          <div className="p-2 space-y-2">
            <button
              type="button"
              onClick={() => onOpenCenterTab('motion')}
              className="w-full py-1.5 px-2.5 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Video className="w-3.5 h-3.5" />
              打开视频重定向与逐帧校对台
            </button>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)] px-1 pt-1">
              已保存轨迹 ({motions.length})
            </div>
            <div className="space-y-1">
              {motions.map((m) => (
                <div
                  key={m.motion_id}
                  className="p-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[11.5px] font-medium text-[var(--ide-ink)] truncate" title={m.motion_id}>
                      {m.name || m.motion_id}
                    </span>
                    <span className="text-[9.5px] font-mono-num text-[var(--ide-ink-subtle)] shrink-0">
                      {m.duration ? `${m.duration.toFixed(1)}s` : ''}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 text-[10px] font-mono-num text-[var(--ide-ink-muted)]">
                    <span>{m.model_id}</span>
                    {typeof m.foot_skating_mm_s === 'number' && (
                      <span>滑脚 {m.foot_skating_mm_s.toFixed(0)}mm/s</span>
                    )}
                  </div>
                  <div className="flex items-center gap-1 pt-0.5">
                    <button
                      type="button"
                      onClick={() => {
                        void postJSON('/api/sim/action', { motion_id: m.motion_id, loop: true }).then(() => {
                          onRefreshState();
                          onOpenCenterTab('stage');
                        });
                      }}
                      className="px-1.5 py-0.5 rounded bg-[var(--ide-surface-hover)] text-[10px] text-[var(--ide-ink)] flex items-center gap-0.5 cursor-pointer"
                    >
                      <Play className="w-2.5 h-2.5" />
                      3D 播放
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onAskAgent(`请检查动作 ${m.motion_id} 的轨迹质量并给出是否适合导出 LeRobot 数据集的建议。`, {
                          motion_id: m.motion_id,
                        })
                      }
                      className="px-1.5 py-0.5 rounded bg-[var(--ide-accent-soft)] text-[10px] text-[var(--ide-accent)] cursor-pointer"
                    >
                      质检
                    </button>
                  </div>
                </div>
              ))}
              {motions.length === 0 && (
                <div className="text-xs text-[var(--ide-ink-subtle)] p-4 text-center">暂无已迁移轨迹</div>
              )}
            </div>
          </div>
        )}

        {activity === 'train' && (
          <div className="p-2 space-y-3">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onOpenCenterTab('rl_lab')}
                className="flex-1 py-1.5 px-2 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer"
              >
                <Cpu className="w-3.5 h-3.5" />
                RL 训练控制台
              </button>
              <button
                type="button"
                onClick={() =>
                  onOpenRunDiff(
                    compareRunIds.length >= 2
                      ? compareRunIds
                      : rlRuns.slice(0, 3).map((r) => r.run_id),
                  )
                }
                className="py-1.5 px-2 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] font-medium text-[var(--ide-ink)] flex items-center gap-1 cursor-pointer"
                title="在中央工作区打开多 Run Diff 对比"
              >
                <GitCompare className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                Diff ({compareRunIds.length})
              </button>
            </div>

            {/* Compute Targets */}
            <div className="space-y-1">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)] px-1">
                算力节点 ({computeTargets.length})
              </div>
              {computeTargets.map((ct) => (
                <div
                  key={ct.id}
                  className="px-2 py-1.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] flex items-center justify-between gap-2 text-[11px]"
                >
                  <span className="inline-flex items-center gap-1.5 truncate text-[var(--ide-ink)]">
                    <Server className="w-3 h-3 text-[var(--ide-accent)] shrink-0" />
                    <span className="truncate">{ct.name || ct.id}</span>
                  </span>
                  <span className="text-[9.5px] font-mono-num text-[var(--ide-ink-subtle)] uppercase">{ct.kind}</span>
                </div>
              ))}
            </div>

            {/* Experiment Runs Tree */}
            <div className="space-y-1">
              <div className="flex items-center justify-between px-1">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                  实验运行 Runs ({rlRuns.length})
                </span>
                <span className="text-[9.5px] text-[var(--ide-ink-subtle)]">勾选可 Diff</span>
              </div>
              {rlRuns.map((run) => {
                const active = run.run_id === activeRlRunId;
                const checked = compareRunIds.includes(run.run_id);
                return (
                  <div
                    key={run.run_id}
                    className={`px-2 py-1.5 rounded border transition ${
                      active
                        ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/50'
                        : 'bg-[var(--ide-surface)] border-[var(--ide-border)] hover:bg-[var(--ide-surface-hover)]'
                    }`}
                  >
                    <div className="flex items-center gap-1.5">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => onToggleCompareRun(run.run_id)}
                        aria-label={`选择对比 ${run.run_id}`}
                        className="accent-[var(--ide-accent)] cursor-pointer shrink-0"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          onSelectRlRun(run.run_id);
                          onOpenCenterTab('rl_lab');
                        }}
                        className="flex-1 min-w-0 text-left cursor-pointer"
                      >
                        <div className="text-[11.5px] font-mono-num font-medium text-[var(--ide-ink)] truncate">
                          {run.run_id}
                        </div>
                        <div className="flex items-center gap-1.5 text-[9.5px] text-[var(--ide-ink-subtle)]">
                          <span>{run.task}</span>
                          {run.has_onnx && <span className="text-[var(--ide-ok)] font-medium">ONNX</span>}
                          {run.sim2sim_eval?.max_survived_push_n !== undefined && (
                            <span className="font-mono-num">
                              抗推 {Math.round(run.sim2sim_eval.max_survived_push_n)}N
                            </span>
                          )}
                        </div>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {activity === 'verify' && (
          <div className="p-2 space-y-2.5">
            <div className="space-y-1">
              <label className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)] px-0.5 block">
                当前验证策略 / Run
              </label>
              <select
                value={activeRlRunId ?? ''}
                onChange={(e) => onSelectRlRun(e.target.value)}
                className="w-full px-2 py-1.5 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
              >
                {rlRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} ({r.task})
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => onOpenCenterTab('sim2real')}
                className="py-1.5 px-2 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer"
              >
                <ShieldCheck className="w-3.5 h-3.5" />
                7 项检查
              </button>
              <button
                type="button"
                onClick={() => onOpenCenterTab('sim2sim')}
                className="py-1.5 px-2 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] font-medium text-[var(--ide-ink)] flex items-center justify-center gap-1 cursor-pointer"
              >
                <Activity className="w-3.5 h-3.5 text-[var(--ide-ok)]" />
                Sim2Sim
              </button>
            </div>

            {/* 7-Gate Live Checklist */}
            <div className="space-y-1 pt-1">
              <div className="flex items-center justify-between px-0.5">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                  Sim2Real 检查摘要
                </span>
                {readinessReport && (
                  <span
                    className="px-1.5 py-0.5 rounded text-[10px] font-mono-num font-bold"
                    style={{
                      backgroundColor: readinessReport.ready
                        ? 'var(--ide-ok-soft)'
                        : readinessReport.verdict === 'blocked'
                          ? 'var(--ide-danger-soft)'
                          : 'var(--ide-warn-soft)',
                      color: readinessReport.ready
                        ? 'var(--ide-ok)'
                        : readinessReport.verdict === 'blocked'
                          ? 'var(--ide-danger)'
                          : 'var(--ide-warn)',
                    }}
                  >
                    {readinessReport.score}/100 · {readinessReport.grade}
                  </span>
                )}
              </div>

              {(readinessReport?.gates ?? []).map((g) => (
                <button
                  key={g.id}
                  type="button"
                  onClick={() => {
                    onOpenCenterTab('sim2real');
                    if (g.status !== 'pass') {
                      onCitePill({
                        id: `gate:${g.id}`,
                        kind: 'gate',
                        label: `@gate:${g.id}(${g.status.toUpperCase()})`,
                        value: `${activeRlRunId}:${g.id}`,
                        payload: { run_id: activeRlRunId, gate_id: g.id, status: g.status, detail: g.detail },
                      });
                    }
                  }}
                  className="w-full px-2 py-1.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-left flex items-center justify-between gap-2 cursor-pointer"
                >
                  <div className="min-w-0">
                    <div className="text-[11px] font-medium text-[var(--ide-ink)] truncate">{g.name}</div>
                    <div className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)] truncate">
                      {g.measured_display || g.detail}
                    </div>
                  </div>
                  {g.status === 'pass' ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-[var(--ide-ok)] shrink-0" />
                  ) : g.status === 'fail' ? (
                    <ShieldAlert className="w-3.5 h-3.5 text-[var(--ide-danger)] shrink-0" />
                  ) : (
                    <ShieldAlert className="w-3.5 h-3.5 text-[var(--ide-warn)] shrink-0" />
                  )}
                </button>
              ))}
            </div>

            {activeRlRunId && (
              <button
                type="button"
                onClick={() =>
                  onAskAgent(
                    `请对 ${activeRlRunId} 做 DR 域随机化鲁棒性扫描（摩擦/质量网格）并结合当前 Sim2Real 检查结果给出真机部署改进建议。`,
                    { run_id: activeRlRunId },
                  )
                }
                className="w-full py-1.5 px-2 rounded bg-[var(--ide-accent-soft)] hover:bg-[var(--ide-accent)] text-[var(--ide-accent)] hover:text-white text-[11px] font-medium flex items-center justify-center gap-1 transition cursor-pointer"
              >
                <Sparkles className="w-3 h-3" />
                让 Agent 跑 DR 鲁棒性扫描
              </button>
            )}
          </div>
        )}

        {activity === 'labs' && (
          <div className="p-2.5 space-y-2">
            <div className="text-[11px] text-[var(--ide-ink-muted)] leading-relaxed px-0.5">
              教学微课与物理沙盒已归档至次级入口，不影响主工程工作区。
            </div>
            <button
              type="button"
              onClick={() => onOpenCenterTab('learn')}
              className="w-full p-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-left space-y-1 cursor-pointer"
            >
              <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--ide-ink)]">
                <BookOpen className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                具身仿真互动微课 (6 Lab)
              </div>
              <p className="text-[10.5px] text-[var(--ide-ink-muted)]">
                MJCF、PD 伺服、微分 IK、接触力与视频重定向对照实验
              </p>
            </button>
            <button
              type="button"
              data-tab="playground"
              onClick={() => onOpenCenterTab('playground')}
              className="w-full p-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-left space-y-1 cursor-pointer"
            >
              <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--ide-ink)]">
                <Gamepad2 className="w-3.5 h-3.5 text-[var(--ide-ok)]" />
                物理游乐场与真物理对照 (Showdown)
              </div>
              <p className="text-[10.5px] text-[var(--ide-ink-muted)]">
                外力推击、软球波次挑战、星球环境沙盒与 PD/WBC/RL 三方对照
              </p>
            </button>
          </div>
        )}
      </div>
    </aside>
  );
};
