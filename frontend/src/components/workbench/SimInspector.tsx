import React, { useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Flame,
  Layers,
  RefreshCw,
  Search,
  ShieldCheck,
  Target,
  Wind,
} from 'lucide-react';
import { postJSON } from '@/api/client';
import type {
  ControlMode,
  Frame3D,
  GravityPreset,
  ModelSpec,
  SimState,
  SurfacePreset,
} from '@/types';
import type { AgentContextPill } from './types';

interface SimInspectorProps {
  width: number;
  simState: SimState | null;
  latestFrame: Frame3D | null;
  models: ModelSpec[];
  auditingMjcf: boolean;
  onSelectModel: (modelId: string) => void;
  onOpenModelDrawer: () => void;
  onControlModeChange: (mode: ControlMode) => void;
  onRefreshState: () => void;
  onSendWs: (payload: Record<string, unknown>) => boolean;
  onRunMjcfAudit: () => void;
  onCitePill: (pill: AgentContextPill) => void;
  onToast: (msg: string) => void;
}

const CONTROL_MODES: Array<{ id: ControlMode; label: string }> = [
  { id: 'standing_hold', label: '站立' },
  { id: 'pd_servo', label: '真物理' },
  { id: 'free_physics', label: '自由' },
  { id: 'paused', label: '暂停' },
];

const PRESET_ACTIONS: Array<{ id: string; label: string }> = [
  { id: 'stand', label: '立正站稳' },
  { id: 'wave', label: '挥手' },
  { id: 'raise_hands', label: '举高' },
  { id: 'march', label: '原地踏步' },
  { id: 'squat', label: '深蹲' },
  { id: 'twist', label: '扭腰' },
];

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

export const SimInspector: React.FC<SimInspectorProps> = ({
  width,
  simState,
  latestFrame,
  models,
  auditingMjcf,
  onSelectModel,
  onOpenModelDrawer,
  onControlModeChange,
  onRefreshState,
  onSendWs,
  onRunMjcfAudit,
  onCitePill,
  onToast,
}) => {
  const [pdOpen, setPdOpen] = useState(false);
  const [jointsOpen, setJointsOpen] = useState(false);
  const [jointFilter, setJointFilter] = useState('');

  const activeModelId = latestFrame?.model_id ?? simState?.model_id ?? 'robotera_l7';
  const activeMode: ControlMode = (latestFrame?.control_mode ?? simState?.control_mode ?? 'standing_hold') as ControlMode;
  const kp = latestFrame?.params?.kp ?? simState?.params?.kp ?? 120;
  const kd = latestFrame?.params?.kd ?? simState?.params?.kd ?? 8;
  const env = latestFrame?.environment ?? simState?.environment ?? {
    gravity_preset: 'earth' as GravityPreset,
    gravity_z: -9.81,
    surface_preset: 'asphalt' as SurfacePreset,
    friction_mu: 0.9,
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

  const allJoints = latestFrame?.joints ?? simState?.joints ?? [];
  const filteredJoints = useMemo(() => {
    const q = jointFilter.trim().toLowerCase();
    if (!q) return allJoints;
    return allJoints.filter((j) => `${j.name} ${j.label_zh ?? ''} ${j.label ?? ''}`.toLowerCase().includes(q));
  }, [allJoints, jointFilter]);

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
      await postJSON('/api/sim/throw_ball', {
        mass_kg: 3.5,
        speed_mps: 10.5,
        azimuth_deg: 20,
        target_height_m: 1.05,
      });
      onRefreshState();
      onToast('已发射 3.5kg 物理软球');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '发射软球失败');
    }
  };

  return (
    <aside
      aria-label="仿真控制栏"
      style={{ width: `${width}px` }}
      className="h-full bg-[var(--ide-panel)] border-r border-[var(--ide-border)] flex flex-col shrink-0 overflow-hidden select-none"
    >
      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-4">
        {/* 1. Robot Model (Single Source of Truth) */}
        <section className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[var(--ide-ink-muted)]">机器人</span>
            <button
              type="button"
              onClick={onOpenModelDrawer}
              className="text-[11px] text-[var(--ide-accent)] hover:underline inline-flex items-center gap-1 cursor-pointer"
            >
              <Layers className="w-3 h-3" />
              模型库 ({models.length || 21})
            </button>
          </div>
          <select
            aria-label="选择机器人模型"
            value={activeModelId}
            onChange={(e) => onSelectModel(e.target.value)}
            className="w-full h-8 px-2.5 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[12px] font-medium text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)] cursor-pointer"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name.replace(/\s*[（(][^）)]*[）)]\s*/g, '').trim() || m.id}
                {m.dof ? ` · ${m.dof} DoF` : ''}
              </option>
            ))}
          </select>
        </section>

        {/* 2. Control Mode */}
        <section className="space-y-1.5">
          <span className="text-[11px] font-semibold text-[var(--ide-ink-muted)] block">仿真模式</span>
          <div className="grid grid-cols-4 bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded-md p-0.5 gap-0.5">
            {CONTROL_MODES.map((m) => {
              const active = activeMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onControlModeChange(m.id)}
                  className={`h-6.5 rounded text-[11px] font-medium transition cursor-pointer ${
                    active
                      ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                      : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>
        </section>

        {/* 3. Quick Actions */}
        <section className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[var(--ide-ink-muted)]">快捷动作</span>
            <button
              type="button"
              onClick={() => void playPreset('reset')}
              className="text-[10.5px] text-[var(--ide-ink-muted)] hover:text-[var(--ide-accent)] inline-flex items-center gap-0.5 cursor-pointer"
            >
              <RefreshCw className="w-2.5 h-2.5" />
              复位
            </button>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {PRESET_ACTIONS.map((a) => (
              <button
                key={a.id}
                type="button"
                onClick={() => void playPreset(a.id)}
                className="h-7 px-1.5 rounded-md bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] text-[var(--ide-ink)] transition cursor-pointer truncate"
              >
                {a.label}
              </button>
            ))}
          </div>
        </section>

        {/* 4. Physics Environment & Disturbance */}
        <section className="space-y-2">
          <span className="text-[11px] font-semibold text-[var(--ide-ink-muted)] block">物理环境与扰动</span>
          <div className="grid grid-cols-4 gap-1">
            {GRAVITY_BTNS.map((g) => {
              const active = env.gravity_preset === g.id;
              return (
                <button
                  key={g.id}
                  type="button"
                  onClick={() => void updateEnv({ gravity_preset: g.id })}
                  className={`py-1.5 rounded-md border text-[10.5px] flex flex-col items-center leading-tight cursor-pointer transition ${
                    active
                      ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/50 text-[var(--ide-accent)] font-semibold'
                      : 'bg-[var(--ide-surface)] border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                  }`}
                >
                  <span>{g.label}</span>
                  <span className="text-[9px] font-mono-num opacity-75">{g.g}</span>
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-4 gap-1">
            {SURFACE_BTNS.map((s) => {
              const active = env.surface_preset === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => void updateEnv({ surface_preset: s.id })}
                  className={`py-1.5 rounded-md border text-[10.5px] flex flex-col items-center leading-tight cursor-pointer transition ${
                    active
                      ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/50 text-[var(--ide-accent)] font-semibold'
                      : 'bg-[var(--ide-surface)] border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                  }`}
                >
                  <span>{s.label}</span>
                  <span className="text-[9px] font-mono-num opacity-75">μ={s.mu}</span>
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-3 gap-1 pt-0.5">
            <button
              type="button"
              onClick={() => void quickPush(65)}
              className="h-7 rounded-md bg-[var(--ide-surface)] hover:bg-[var(--ide-warn-soft)] border border-[var(--ide-border)] text-[11px] font-mono-num text-[var(--ide-warn)] inline-flex items-center justify-center gap-1 cursor-pointer transition"
            >
              <Wind className="w-3 h-3" />
              65N
            </button>
            <button
              type="button"
              onClick={() => void quickPush(125)}
              className="h-7 rounded-md bg-[var(--ide-surface)] hover:bg-[var(--ide-danger-soft)] border border-[var(--ide-border)] text-[11px] font-mono-num text-[var(--ide-danger)] inline-flex items-center justify-center gap-1 cursor-pointer transition"
            >
              <Flame className="w-3 h-3" />
              125N
            </button>
            <button
              type="button"
              onClick={() => void quickBall()}
              className="h-7 rounded-md bg-[var(--ide-surface)] hover:bg-[var(--ide-accent-soft)] border border-[var(--ide-border)] text-[11px] text-[var(--ide-accent)] inline-flex items-center justify-center gap-1 cursor-pointer transition"
            >
              <Target className="w-3 h-3" />
              软球
            </button>
          </div>
        </section>

        {/* 5. Tucked Advanced Controls (Collapsed by Default!) */}
        <section className="pt-2 border-t border-[var(--ide-border)] space-y-1.5">
          {/* 5a. PD Sliders */}
          <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] overflow-hidden">
            <button
              type="button"
              onClick={() => setPdOpen((v) => !v)}
              className="w-full px-2.5 py-2 flex items-center justify-between text-[11px] font-medium text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
            >
              <span className="flex items-center gap-1.5">
                {pdOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <span>PD 刚度与阻尼</span>
              </span>
              <span className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)]">
                {Math.round(kp)} / {Number(kd).toFixed(1)}
              </span>
            </button>
            {pdOpen && (
              <div className="px-2.5 pb-2.5 pt-1 border-t border-[var(--ide-border)] space-y-2">
                <div className="space-y-1">
                  <div className="flex justify-between text-[10.5px]">
                    <span className="text-[var(--ide-ink-muted)]">刚度 Kp</span>
                    <span className="font-mono-num font-semibold text-[var(--ide-ink)]">{Math.round(kp)}</span>
                  </div>
                  <input
                    type="range"
                    min={20}
                    max={300}
                    step={5}
                    value={kp}
                    onChange={(e) => void updatePd({ kp: parseFloat(e.target.value) })}
                    className="w-full studio-slider"
                  />
                </div>
                <div className="space-y-1">
                  <div className="flex justify-between text-[10.5px]">
                    <span className="text-[var(--ide-ink-muted)]">阻尼 Kd</span>
                    <span className="font-mono-num font-semibold text-[var(--ide-ink)]">{Number(kd).toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={40}
                    step={0.5}
                    value={kd}
                    onChange={(e) => void updatePd({ kd: parseFloat(e.target.value) })}
                    className="w-full studio-slider"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => void updatePd({ kp: 120, kd: 8 })}
                  className="text-[10.5px] text-[var(--ide-accent)] hover:underline cursor-pointer"
                >
                  恢复默认 (120 / 8.0)
                </button>
              </div>
            )}
          </div>

          {/* 5b. Manual Joints & MJCF Audit */}
          <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] overflow-hidden">
            <button
              type="button"
              onClick={() => setJointsOpen((v) => !v)}
              className="w-full px-2.5 py-2 flex items-center justify-between text-[11px] font-medium text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
            >
              <span className="flex items-center gap-1.5">
                {jointsOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <span>关节微调与资产审计</span>
              </span>
              <span className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)]">{allJoints.length}</span>
            </button>
            {jointsOpen && (
              <div className="px-2.5 pb-2.5 pt-1.5 border-t border-[var(--ide-border)] space-y-2">
                <button
                  type="button"
                  disabled={auditingMjcf}
                  onClick={onRunMjcfAudit}
                  className="w-full h-7 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] font-medium text-[var(--ide-accent)] inline-flex items-center justify-center gap-1 cursor-pointer disabled:opacity-50"
                >
                  <ShieldCheck className="w-3.5 h-3.5" />
                  {auditingMjcf ? '审计中…' : '运行 MJCF 物理资产审计'}
                </button>

                <div className="relative">
                  <Search className="w-3 h-3 text-[var(--ide-ink-subtle)] absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    value={jointFilter}
                    onChange={(e) => setJointFilter(e.target.value)}
                    placeholder="过滤关节…"
                    className="w-full h-6.5 pl-6 pr-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
                  />
                </div>

                <div className="max-h-56 overflow-y-auto space-y-1.5 pr-0.5">
                  {filteredJoints.map((j) => {
                    const q = liveJointMap.get(j.name) ?? j.value ?? 0;
                    const lo = j.lo ?? -2.0;
                    const hi = j.hi ?? 2.0;
                    return (
                      <div key={j.name} className="space-y-0.5">
                        <div className="flex items-center justify-between gap-1 text-[10px]">
                          <span className="truncate text-[var(--ide-ink-muted)]" title={j.name}>
                            {j.label_zh || j.label || j.name}
                          </span>
                          <div className="flex items-center gap-1 shrink-0">
                            <span className="font-mono-num text-[var(--ide-ink)]">{q.toFixed(2)}</span>
                            <button
                              type="button"
                              title={`引用 @joint:${j.name} 到 Agent`}
                              onClick={() =>
                                onCitePill({
                                  id: `joint:${j.name}`,
                                  kind: 'body',
                                  label: `@joint:${j.name}`,
                                  value: j.name,
                                  payload: { joint_name: j.name, q, lo, hi },
                                })
                              }
                              className="px-1 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-accent-soft)] text-[9.5px] text-[var(--ide-accent)] cursor-pointer"
                            >
                              @
                            </button>
                          </div>
                        </div>
                        <input
                          type="range"
                          min={lo}
                          max={hi}
                          step={0.02}
                          value={Math.max(lo, Math.min(hi, q))}
                          onChange={(e) => {
                            const val = parseFloat(e.target.value);
                            if (!onSendWs({ kind: 'joints', values: { [j.name]: val } })) {
                              postJSON('/api/sim/joints', { values: { [j.name]: val } }).catch(() => {});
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
        </section>
      </div>
    </aside>
  );
};
