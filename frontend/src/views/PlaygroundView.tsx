import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowUpRight,
  Award,
  Cpu,
  Flame,
  Gauge,
  Globe2,
  Loader2,
  Mountain,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Target,
  Trash2,
  Wind,
  Zap,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import { MiniChart } from '@/components/MiniChart';
import { ShowdownReplay3D } from '@/components/ShowdownReplay3D';
import { StageViewport } from '@/components/StageViewport';
import { pickLatestPolicyId } from '@/views/rlLabHelpers';
import type {
  ControlMode,
  Frame3D,
  GravityPreset,
  ModelSpec,
  MotionItem,
  PointerMode,
  RenderMode,
  RLPolicySummary,
  ShowdownResult,
  SimOverlays,
  SimState,
  SurfacePreset,
  ViewTab,
} from '@/types';

type PlaygroundSubMode = 'push_ball' | 'sandbox' | 'showdown';

interface PlaygroundViewProps {
  simState: SimState | null;
  latestFrame: Frame3D | null;
  models: ModelSpec[];
  motions: MotionItem[];
  initialSubMode?: PlaygroundSubMode;
  initialShowdownMotionId?: string;
  renderMode: RenderMode;
  onRenderModeChange: (mode: RenderMode) => void;
  pointerMode: PointerMode;
  onPointerModeChange: (mode: PointerMode) => void;
  onSelectModel: (modelId: string) => void;
  onOpenModelDrawer: () => void;
  onControlModeChange: (mode: ControlMode) => void;
  onSpeedChange: (speed: number) => void;
  onReset: () => void;
  onStepOnce: () => void;
  onToggleOverlay: (key: keyof SimOverlays) => void;
  onCameraPreset: (preset: 'hero' | 'front' | 'side' | 'top' | 'reset') => void;
  onSendWs: (payload: Record<string, unknown>) => boolean;
  onRefreshState: () => void;
  onGoToRLLab?: () => void;
  onNavigateTab?: (tab: ViewTab) => void;
  onOpenSim2Real?: (runId: string) => void;
  onOpenGlobalAgent?: (prefillPrompt?: string, extraContext?: Record<string, unknown>) => void;
  onToast: (msg: string) => void;
  onClearToasts?: () => void;
}

function pickPreferredShowdownMotion(motions: MotionItem[]): string {
  if (!motions.length) return 'preset:squat';
  const preferred =
    motions.find((m) => m.motion_id === '闪身步_原版视频_robotera_l7') ??
    motions.find(
      (m) =>
        m.model_id === 'robotera_l7' &&
        ((m.name && m.name.includes('闪身步')) || m.motion_id.includes('闪身步')),
    ) ??
    motions.find((m) => (m.name && m.name.includes('闪身步')) || m.motion_id.includes('闪身步')) ??
    motions.find((m) => Boolean(m.has_video) && m.model_id === 'robotera_l7') ??
    motions.find((m) => !m.motion_id.toLowerCase().startsWith('smplx_')) ??
    motions[0];
  return preferred?.motion_id || 'preset:squat';
}

const PLANETS: Array<{ id: GravityPreset; name: string; g: string; desc: string }> = [
  { id: 'earth', name: '地球 Earth', g: '-9.81 m/s²', desc: '标准 1G 重力' },
  { id: 'moon', name: '月球 Moon', g: '-1.62 m/s²', desc: '轻盈腾空 1/6G' },
  { id: 'mars', name: '火星 Mars', g: '-3.72 m/s²', desc: '低重弹跳 0.38G' },
  { id: 'jupiter', name: '木星 Jupiter', g: '-24.79 m/s²', desc: '超重极限考验' },
  { id: 'zero_g', name: '失重 Zero-G', g: '0.00 m/s²', desc: '太空漂浮态' },
];

const SURFACES: Array<{ id: SurfacePreset; name: string; mu: number; desc: string; swatch: string }> = [
  { id: 'asphalt', name: '柏油地面', mu: 0.9, desc: '标准高抓地力', swatch: 'bg-slate-400' },
  { id: 'rubber', name: '橡胶体操垫', mu: 1.4, desc: '超强防滑止步', swatch: 'bg-emerald-500' },
  { id: 'wet_tile', name: '湿滑瓷砖', mu: 0.3, desc: '急转极易侧滑', swatch: 'bg-sky-400' },
  { id: 'ice', name: '镜面真冰', mu: 0.05, desc: '极限零抓地打滑', swatch: 'bg-cyan-300' },
];

export const PlaygroundView: React.FC<PlaygroundViewProps> = ({
  simState,
  latestFrame,
  models,
  motions,
  initialSubMode = 'push_ball',
  initialShowdownMotionId,
  renderMode,
  onRenderModeChange,
  pointerMode,
  onPointerModeChange,
  onSelectModel,
  onOpenModelDrawer,
  onControlModeChange,
  onSpeedChange,
  onReset,
  onStepOnce,
  onToggleOverlay,
  onCameraPreset,
  onSendWs,
  onRefreshState,
  onGoToRLLab,
  onOpenGlobalAgent,
  onToast,
  onClearToasts,
}) => {
  const [subMode, setSubMode] = useState<PlaygroundSubMode>(initialSubMode);

  // Mode 1: Push & Ball Arena
  const [pushForce, setPushForce] = useState(95);
  const [pushAngle, setPushAngle] = useState(0);
  const [ballMass, setBallMass] = useState(3.5);
  const [ballSpeed, setBallSpeed] = useState(11.0);
  const [ballHeight, setBallHeight] = useState(1.05);
  const [gauntletOn, setGauntletOn] = useState(false);

  // Mode 2: Planet & Surface Sandbox
  const [slopeDeg, setSlopeDeg] = useState(0);
  const [windN, setWindN] = useState(0);

  // Mode 3: Kinematic vs Real-Physics Showdown (3-Way: PD Only vs PD+WBC vs System-0 RL)
  const [showdownMotion, setShowdownMotion] = useState<string>(
    initialShowdownMotionId || pickPreferredShowdownMotion(motions),
  );
  const userPickedMotionRef = useRef(Boolean(initialShowdownMotionId));
  const [showdownCtrl, setShowdownCtrl] = useState<'pd_wbc' | 'pd_only' | 'rl_policy'>('pd_wbc');
  const [showdownPolicies, setShowdownPolicies] = useState<RLPolicySummary[]>([]);
  const [showdownPolicyId, setShowdownPolicyId] = useState<string>('');
  const [showdownKp, setShowdownKp] = useState(140);
  const [showdownKd, setShowdownKd] = useState(10);
  const [showdownRunning, setShowdownRunning] = useState(false);
  const [showdownResult, setShowdownResult] = useState<ShowdownResult | null>(null);
  const [showdownHistory, setShowdownHistory] = useState<ShowdownResult[]>([]);

  useEffect(() => {
    if (initialSubMode) setSubMode(initialSubMode);
  }, [initialSubMode]);

  useEffect(() => {
    if (initialShowdownMotionId) {
      userPickedMotionRef.current = true;
      setShowdownMotion(initialShowdownMotionId);
      setSubMode('showdown');
    }
  }, [initialShowdownMotionId]);

  useEffect(() => {
    if (!userPickedMotionRef.current && motions.length > 0) {
      const preferred = pickPreferredShowdownMotion(motions);
      setShowdownMotion((cur) =>
        !cur || cur === 'preset:squat' || cur.toLowerCase().includes('smplx_sidestep') ? preferred : cur,
      );
    }
  }, [motions]);

  // Ensure clean upright live physics when entering Sandbox (clear leftover ball impulses & stale toasts)
  useEffect(() => {
    onClearToasts?.();
    if (subMode === 'sandbox') {
      postJSON('/api/sim/clear_balls')
        .then(() => postJSON('/api/sim/mode', { control_mode: 'pd_servo' }))
        .then(() => postJSON('/api/sim/action', { action_id: 'reset' }))
        .then(() => onRefreshState())
        .catch(() => {});
      return;
    }
    if (subMode === 'showdown') {
      apiFetch<{ policies?: RLPolicySummary[] }>('/api/policy/list')
        .then((res) => {
          const list = res.policies ?? [];
          setShowdownPolicies(list);
          const ids = list.map((p) => p.policy_id);
          const defaultPid =
            pickLatestPolicyId(ids, 'l7_shanshenbu') ||
            list.find((p) => p.policy_id.toLowerCase().includes('shanshenbu'))?.policy_id ||
            pickLatestPolicyId(ids, 'l7_stand') ||
            list[0]?.policy_id ||
            '';
          setShowdownPolicyId((cur) => cur || defaultPid);
        })
        .catch(() => {});
    }
    if (subMode !== 'showdown' && simState?.control_mode === 'paused') {
      postJSON('/api/sim/mode', { control_mode: 'pd_servo' })
        .then(() => onRefreshState())
        .catch(() => {});
    }
  }, [subMode]);

  const telemetry = latestFrame?.telemetry ?? simState?.telemetry;
  const arenaStats = telemetry?.arena_stats;
  const env = latestFrame?.environment ?? simState?.environment ?? {
    gravity_preset: 'earth' as GravityPreset,
    gravity_z: -9.81,
    surface_preset: 'asphalt' as SurfacePreset,
    friction_mu: 0.9,
    slope_deg: 0,
    wind_n: 0,
  };

  const doPush = async (overrideAngle?: number) => {
    const ang = overrideAngle ?? pushAngle;
    try {
      await postJSON('/api/sim/push', { force_n: pushForce, direction_deg: ang, duration_s: 0.26 });
      onRefreshState();
      onToast(`推力冲击：${pushForce}N @ ${ang}°`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '推力施加失败');
    }
  };

  const doThrowBall = async (overrideAzimuth?: number, overrideHeight?: number) => {
    const az = overrideAzimuth ?? pushAngle;
    const h = overrideHeight ?? ballHeight;
    try {
      await postJSON('/api/sim/throw_ball', {
        mass_kg: ballMass,
        speed_mps: ballSpeed,
        azimuth_deg: az,
        elevation_deg: 10,
        target_height_m: h,
      });
      onRefreshState();
      onToast(`发射 ${ballMass}kg 物理软球 (${ballSpeed}m/s)！`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '发射软球失败');
    }
  };

  const clearBalls = async () => {
    await postJSON('/api/sim/clear_balls').catch(() => {});
    onReset();
  };

  const toggleGauntlet = async () => {
    const next = !gauntletOn;
    try {
      await postJSON('/api/sim/gauntlet', { action: next ? 'start' : 'stop', difficulty: 'normal' });
      setGauntletOn(next);
      onRefreshState();
      onToast(next ? '生存波次挑战已启动！' : '生存挑战已停止');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '挑战切换失败');
    }
  };

  const updateEnvironment = async (patch: Record<string, unknown>) => {
    try {
      await postJSON('/api/sim/environment', patch);
      onRefreshState();
    } catch (err) {
      onToast(err instanceof Error ? err.message : '环境更新失败');
    }
  };

  const runShowdown = async () => {
    setShowdownRunning(true);
    try {
      const res = await postJSON<ShowdownResult>('/api/sim/showdown/run', {
        motion_id: showdownMotion,
        controller: showdownCtrl,
        ...(showdownCtrl === 'rl_policy' && showdownPolicyId ? { policy_id: showdownPolicyId } : {}),
        kp: showdownKp,
        kd: showdownKd,
        gravity_preset: env.gravity_preset,
        surface_preset: env.surface_preset,
        max_duration_s: 5.0,
      });
      setShowdownResult(res);
      setShowdownHistory((prev) => {
        const key = `${res.motion_id}:${res.controller}:${res.policy_id ?? ''}`;
        return [res, ...prev.filter((r) => `${r.motion_id}:${r.controller}:${r.policy_id ?? ''}` !== key)].slice(0, 3);
      });
      onToast(`真物理对照完成：可行性评分 ${Math.round(res.feasibility_score)}/100`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '对照评测失败');
    } finally {
      setShowdownRunning(false);
    }
  };

  const runShowdownThreeWay = async () => {
    setShowdownRunning(true);
    try {
      const modes: Array<'pd_only' | 'pd_wbc' | 'rl_policy'> = ['pd_only', 'pd_wbc', 'rl_policy'];
      const results: ShowdownResult[] = [];
      for (const ctrl of modes) {
        try {
          const r = await postJSON<ShowdownResult>('/api/sim/showdown/run', {
            motion_id: showdownMotion,
            controller: ctrl,
            ...(ctrl === 'rl_policy' && showdownPolicyId ? { policy_id: showdownPolicyId } : {}),
            kp: showdownKp,
            kd: showdownKd,
            gravity_preset: env.gravity_preset,
            surface_preset: env.surface_preset,
            max_duration_s: 5.0,
          });
          results.push(r);
        } catch {
          /* skip incompatible controller cleanly */
        }
      }
      if (results.length > 0) {
        const ordered = results.reverse();
        setShowdownHistory(ordered);
        setShowdownResult(ordered[0]);
        setShowdownCtrl(ordered[0].controller as 'pd_wbc' | 'pd_only' | 'rl_policy');
        onToast(`三方真物理对照完成：共评测 ${results.length} 种控制器`);
      }
    } finally {
      setShowdownRunning(false);
    }
  };

  const askAgentToDiagnose = () => {
    if (!showdownResult) return;
    const ctrlLabel =
      showdownResult.controller === 'rl_policy'
        ? `RL 闭环策略 (${showdownResult.policy_id || 'ONNX'})`
        : showdownResult.controller === 'pd_wbc'
          ? 'PD + 全身平衡 WBC'
          : '纯开环 PD';
    const motionTitle = showdownResult.motion_name || showdownResult.motion_id;
    const compareLines =
      showdownHistory.length > 1
        ? `\n三方对比记录：${showdownHistory
            .map(
              (r) =>
                `${r.controller}=${Math.round(r.feasibility_score)}分(存活${r.survival_pct.toFixed(0)}%, 倾角${r.max_tilt_deg.toFixed(1)}°, RMSE ${r.joint_rmse_deg.toFixed(1)}°)`,
            )
            .join(' | ')}`
        : '';
    const text = `我刚在真物理对照中评测了「${motionTitle}」（控制器=${ctrlLabel}, Kp=${showdownKp}, Kd=${showdownKd}），可行性评分=${showdownResult.feasibility_score.toFixed(
      0,
    )}/100，关节RMSE=${showdownResult.joint_rmse_deg.toFixed(1)}°，质心偏移=${(
      showdownResult.root_drift_m * 100
    ).toFixed(1)}cm，存活率=${showdownResult.survival_pct.toFixed(0)}%，最大倾角=${showdownResult.max_tilt_deg.toFixed(
      1,
    )}°，力矩饱和=${showdownResult.torque_saturation_pct.toFixed(1)}%。${compareLines}\n请帮我分析核心失衡原因，并给出针对性的调参或 RL 闭环优化方案。`;

    if (onOpenGlobalAgent) {
      onOpenGlobalAgent(text, {
        view: 'playground',
        sub_mode: 'showdown',
        showdown_result: showdownResult,
        showdown_history: showdownHistory,
      });
    } else {
      onToast('请在右侧 Agent 工作区查看诊断结果');
    }
  };

  const navigateToRLLab = () => {
    if (onGoToRLLab) {
      onGoToRLLab();
    } else {
      const btn = document.querySelector('[data-tab="rl_lab"]') as HTMLElement | null;
      btn?.click();
    }
  };

  const activePlanetLabel = PLANETS.find((p) => p.id === env.gravity_preset)?.name.split(' ')[0] || '自定义重力';
  const activeSurfaceLabel = SURFACES.find((s) => s.id === env.surface_preset)?.name || '自定义地面';

  return (
    <section id="view-playground" className="h-full flex flex-col gap-2.5 p-2.5 lg:p-3 overflow-hidden">
      {/* SUB-MODE SWITCHER */}
      <div className="studio-card rounded-2xl p-1 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-1">
          {[
            { id: 'push_ball' as const, label: '推一把 & 软球竞技场', icon: Target, desc: '抗扰动评分与生存波次' },
            { id: 'sandbox' as const, label: '物理星球 & 地形沙盒', icon: Globe2, desc: '重力/冰面摩擦/斜坡横风' },
            { id: 'showdown' as const, label: '真物理对照', icon: Zap, desc: '运动学动画 vs 真实动力学' },
          ].map((m) => {
            const Icon = m.icon;
            const active = subMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => setSubMode(m.id)}
                className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition cursor-pointer ${
                  active
                    ? 'bg-blue-600 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{m.label}</span>
                <span className={`hidden xl:inline text-[10px] ${active ? 'text-blue-100' : 'text-slate-400'}`}>
                  {m.desc}
                </span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 px-2 text-[11px] text-slate-500">
          {subMode === 'push_ball' && (
            <span className="flex items-center gap-1 text-blue-700 font-medium">
              <Target className="w-3.5 h-3.5" />
              提示：切到顶部「扔球」指针，直接点击 3D 机器人任意部位砸软球！
            </span>
          )}
          {subMode === 'sandbox' && (
            <span className="font-mono-num">
              当前环境：{activePlanetLabel} ({env.gravity_z}m/s²) · {activeSurfaceLabel} (μ={env.friction_mu})
            </span>
          )}
        </div>
      </div>

      {/* BODY */}
      {subMode !== 'showdown' ? (
        <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3">
          {/* LEFT: Live 3D Arena Stage */}
          <div className="flex-1 min-w-0 min-h-[340px]">
            <StageViewport
              simState={simState}
              latestFrame={latestFrame}
              renderMode={renderMode}
              onRenderModeChange={onRenderModeChange}
              pointerMode={pointerMode}
              onPointerModeChange={onPointerModeChange}
              models={models}
              onSelectModel={onSelectModel}
              onOpenModelDrawer={onOpenModelDrawer}
              onControlModeChange={onControlModeChange}
              onSpeedChange={onSpeedChange}
              onReset={onReset}
              onStepOnce={onStepOnce}
              onToggleOverlay={onToggleOverlay}
              onCameraPreset={onCameraPreset}
              onSendWs={onSendWs}
              compact
              allowThrowMode={subMode === 'push_ball'}
              onThrowClick={(az, h) => void doThrowBall(az, h)}
            />
          </div>

          {/* RIGHT: Compact Interactive Arena Deck (100% above the fold at 1280x720) */}
          <aside className="w-full lg:w-[320px] shrink-0 h-full overflow-y-auto space-y-2 pr-0.5 pb-2">
            {subMode === 'push_ball' ? (
              <>
                {/* Controller Mode Clarity Banner */}
                <div className="rounded-xl bg-blue-50/80 border border-blue-200/80 px-2.5 py-1.5 flex items-center justify-between gap-2 text-[11px]">
                  <span className="inline-flex items-center gap-1.5 text-slate-700 font-medium truncate">
                    <Cpu className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
                    <span>当前：开环 PD 伺服</span>
                  </span>
                  <button
                    type="button"
                    onClick={navigateToRLLab}
                    className="inline-flex items-center gap-0.5 text-[#0071E3] hover:text-blue-800 font-semibold shrink-0 cursor-pointer whitespace-nowrap"
                  >
                    <span>闭环 RL 抗扰请前往 RL 训练台</span>
                    <ArrowUpRight className="w-3 h-3" />
                  </button>
                </div>

                {/* Live Stability Scorecard */}
                <div className="studio-card rounded-2xl p-2.5 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                      <Award className="w-3.5 h-3.5 text-amber-500" />
                      抗扰动实时评分板
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                        telemetry?.fell
                          ? 'bg-rose-100 text-rose-700'
                          : 'bg-emerald-100 text-emerald-700'
                      }`}
                    >
                      {telemetry?.fell ? '已倒地 · 请重置' : '站立稳健'}
                    </span>
                  </div>

                  <div className="grid grid-cols-3 gap-1.5">
                    <div className="rounded-xl bg-blue-50/70 border border-blue-200/70 py-1.5 px-2 text-center">
                      <div className="text-[10px] text-blue-600 font-medium">稳态评分</div>
                      <div className="text-base font-mono-num font-bold text-blue-800 leading-tight mt-0.5">
                        {Math.round(arenaStats?.stability_score ?? (telemetry?.fell ? 20 : 96))}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200/70 py-1.5 px-2 text-center">
                      <div className="text-[10px] text-slate-500 font-medium">抗击次数</div>
                      <div className="text-base font-mono-num font-bold text-slate-800 leading-tight mt-0.5">
                        {arenaStats?.impacts_survived ?? 0}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200/70 py-1.5 px-2 text-center">
                      <div className="text-[10px] text-slate-500 font-medium">峰值倾角</div>
                      <div className="text-base font-mono-num font-bold text-slate-800 leading-tight mt-0.5">
                        {(arenaStats?.max_tilt_deg ?? telemetry?.tilt_deg ?? 0).toFixed(1)}°
                      </div>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => void toggleGauntlet()}
                    className={`w-full py-1.5 rounded-xl text-xs font-bold flex items-center justify-center gap-1.5 transition shadow-xs cursor-pointer ${
                      gauntletOn
                        ? 'bg-rose-600 hover:bg-rose-700 text-white'
                        : 'bg-indigo-600 hover:bg-indigo-700 text-white'
                    }`}
                  >
                    {gauntletOn ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    {gauntletOn
                      ? `停止波次挑战 (第 ${arenaStats?.wave ?? arenaStats?.gauntlet_wave ?? 1} 波)`
                      : '启动递增生存波次挑战 (Gauntlet)'}
                  </button>
                </div>

                {/* Directional Push Impulse */}
                <div className="studio-card rounded-2xl p-2.5 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-bold text-slate-900 flex items-center gap-1.5">
                      <Flame className="w-3.5 h-3.5 text-rose-500" />
                      定向推力脉冲 (Push Impulse)
                    </span>
                    <span className="font-mono-num font-bold text-rose-600">{pushForce} N</span>
                  </div>
                  <input
                    type="range"
                    min={20}
                    max={240}
                    step={5}
                    value={pushForce}
                    onChange={(e) => setPushForce(parseInt(e.target.value, 10))}
                    className="w-full studio-slider"
                  />
                  <div className="grid grid-cols-4 gap-1.5">
                    {[
                      { label: '前推 0°', deg: 0 },
                      { label: '左侧 90°', deg: 90 },
                      { label: '后推 180°', deg: 180 },
                      { label: '右侧 270°', deg: 270 },
                    ].map((d) => (
                      <button
                        key={d.deg}
                        type="button"
                        onClick={() => {
                          setPushAngle(d.deg);
                          void doPush(d.deg);
                        }}
                        className="py-1.5 rounded-xl bg-rose-50 hover:bg-rose-100 border border-rose-200 text-rose-700 text-[11px] font-semibold transition cursor-pointer"
                      >
                        {d.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Physics Softball Cannon */}
                <div className="studio-card rounded-2xl p-2.5 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                      <Target className="w-3.5 h-3.5 text-blue-600" />
                      物理软球发射炮 (Ball Cannon)
                    </span>
                    <button
                      type="button"
                      onClick={() => onPointerModeChange(pointerMode === 'throw' ? 'orbit' : 'throw')}
                      className={`px-2 py-0.5 rounded-lg text-[10px] font-semibold cursor-pointer ${
                        pointerMode === 'throw'
                          ? 'bg-blue-600 text-white'
                          : 'bg-blue-50 text-blue-700 hover:bg-blue-100'
                      }`}
                    >
                      {pointerMode === 'throw' ? '3D点哪砸哪：已开' : '开启3D点哪砸哪'}
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="space-y-0.5">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-slate-600">软球质量</span>
                        <span className="font-mono-num font-bold text-slate-800">{ballMass.toFixed(1)} kg</span>
                      </div>
                      <input
                        type="range"
                        min={1.0}
                        max={8.0}
                        step={0.5}
                        value={ballMass}
                        onChange={(e) => setBallMass(parseFloat(e.target.value))}
                        className="w-full studio-slider"
                      />
                    </div>
                    <div className="space-y-0.5">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-slate-600">发射初速</span>
                        <span className="font-mono-num font-bold text-slate-800">{ballSpeed.toFixed(1)} m/s</span>
                      </div>
                      <input
                        type="range"
                        min={4}
                        max={18}
                        step={0.5}
                        value={ballSpeed}
                        onChange={(e) => setBallSpeed(parseFloat(e.target.value))}
                        className="w-full studio-slider"
                      />
                    </div>
                  </div>

                  <div className="space-y-0.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-600">瞄准高度</span>
                      <span className="font-mono-num font-bold text-slate-800">{ballHeight.toFixed(2)} m</span>
                    </div>
                    <input
                      type="range"
                      min={0.4}
                      max={1.55}
                      step={0.05}
                      value={ballHeight}
                      onChange={(e) => setBallHeight(parseFloat(e.target.value))}
                      className="w-full studio-slider"
                    />
                  </div>

                  <div className="flex items-center gap-2 pt-0.5">
                    <button
                      type="button"
                      onClick={() => void doThrowBall()}
                      className="flex-1 py-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold flex items-center justify-center gap-1.5 shadow-xs transition cursor-pointer"
                    >
                      <Target className="w-3.5 h-3.5" />
                      发射物理软球！
                    </button>
                    <button
                      type="button"
                      onClick={() => void clearBalls()}
                      title="清空软球并重置机器人"
                      className="px-3 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium flex items-center gap-1 cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      重置
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <>
                {/* Mode 2: Gravity & Surface Sandbox */}
                <div className="studio-card rounded-2xl p-4 space-y-2.5">
                  <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                    <Globe2 className="w-4 h-4 text-blue-600" />
                    星际重力一键切换
                  </span>
                  <div className="grid grid-cols-1 gap-1.5">
                    {PLANETS.map((p) => {
                      const active = env.gravity_preset === p.id;
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => void updateEnvironment({ gravity_preset: p.id })}
                          className={`px-3 py-2 rounded-xl border flex items-center justify-between transition cursor-pointer ${
                            active
                              ? 'bg-blue-50 border-blue-500 text-blue-900'
                              : 'bg-white border-slate-200/80 hover:bg-slate-50 text-slate-700'
                          }`}
                        >
                          <div className="text-left">
                            <div className="text-xs font-bold">{p.name}</div>
                            <div className="text-[10px] text-slate-500">{p.desc}</div>
                          </div>
                          <span className="font-mono-num text-xs font-bold text-blue-700">{p.g}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="studio-card rounded-2xl p-4 space-y-2.5">
                  <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                    <Activity className="w-4 h-4 text-sky-600" />
                    地面摩擦材质（实时改写 MuJoCo 接触优先摩擦）
                  </span>
                  <div className="grid grid-cols-2 gap-2">
                    {SURFACES.map((s) => {
                      const active = env.surface_preset === s.id;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          onClick={() => void updateEnvironment({ surface_preset: s.id })}
                          className={`p-2.5 rounded-xl border text-left transition cursor-pointer ${
                            active
                              ? 'bg-sky-50 border-sky-500 shadow-2xs'
                              : 'bg-white border-slate-200/80 hover:bg-slate-50'
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-900">{s.name}</span>
                            <span className={`w-2.5 h-2.5 rounded-full ${s.swatch}`} />
                          </div>
                          <div className="text-[10px] font-mono-num text-sky-700 font-semibold mt-0.5">
                            μ = {s.mu}
                          </div>
                          <div className="text-[10px] text-slate-500">{s.desc}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="studio-card rounded-2xl p-4 space-y-3">
                  <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                    <Mountain className="w-4 h-4 text-indigo-600" />
                    斜坡坡度与持续横风
                  </span>
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-600">地形坡度 (Slope)</span>
                      <span className="font-mono-num font-bold text-slate-800">{slopeDeg}°</span>
                    </div>
                    <input
                      type="range"
                      min={-15}
                      max={15}
                      step={1}
                      value={slopeDeg}
                      onChange={(e) => {
                        const v = parseInt(e.target.value, 10);
                        setSlopeDeg(v);
                        void updateEnvironment({ slope_deg: v });
                      }}
                      className="w-full studio-slider"
                    />
                  </div>
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-600 flex items-center gap-1">
                        <Wind className="w-3 h-3" />
                        持续侧风力 (Crosswind)
                      </span>
                      <span className="font-mono-num font-bold text-slate-800">{windN} N</span>
                    </div>
                    <input
                      type="range"
                      min={-60}
                      max={60}
                      step={5}
                      value={windN}
                      onChange={(e) => {
                        const v = parseInt(e.target.value, 10);
                        setWindN(v);
                        void updateEnvironment({ wind_n: v });
                      }}
                      className="w-full studio-slider"
                    />
                  </div>

                  {/* Live Slip & Friction Cone Telemetry */}
                  <div className="grid grid-cols-2 gap-2 pt-1">
                    <div className="rounded-xl bg-slate-50 border border-slate-200/70 p-2.5">
                      <div className="text-[10px] text-slate-500">足底实时滑移速度</div>
                      <div className="text-sm font-mono-num font-bold text-slate-900">
                        {(telemetry?.foot_slip_mps ?? 0).toFixed(3)} m/s
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200/70 p-2.5">
                      <div className="text-[10px] text-slate-500">摩擦锥利用率</div>
                      <div
                        className={`text-sm font-mono-num font-bold ${
                          (telemetry?.friction_utilization ?? 0) > 0.85 ? 'text-rose-600' : 'text-emerald-700'
                        }`}
                      >
                        {Math.min(100, Math.round((telemetry?.friction_utilization ?? 0) * 100))}%
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-1.5 pt-1">
                    {[
                      { id: 'squat', label: '测试深蹲' },
                      { id: 'march', label: '测试踏步' },
                      { id: 'wave', label: '测试挥手' },
                    ].map((a) => (
                      <button
                        key={a.id}
                        type="button"
                        onClick={async () => {
                          await postJSON('/api/sim/mode', { control_mode: 'pd_servo' }).catch(() => {});
                          await postJSON('/api/sim/action', { action_id: a.id, loop: true }).catch(() => {});
                          onRefreshState();
                        }}
                        className="py-1.5 rounded-xl bg-blue-50 hover:bg-blue-100 border border-blue-200 text-blue-700 text-[11px] font-semibold cursor-pointer"
                      >
                        {a.label}
                      </button>
                    ))}
                  </div>
                </div>
              </>
            )}
          </aside>
        </div>
      ) : (
        /* MODE 3: KINEMATIC VS REAL-PHYSICS SHOWDOWN */
        <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3.5 overflow-hidden">
          <div className="flex-1 min-w-0 h-full overflow-y-auto space-y-3.5 pr-0.5">
            {/* Showdown Launcher Bar */}
            <div className="studio-card rounded-2xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                    <Gauge className="w-4 h-4 text-blue-600" />
                    真物理对照（纯动画回放 vs 真实重力/摩擦动力学追踪）
                  </h2>
                  <p className="text-xs text-slate-500">
                    一键把任意视频重定向动作或预设动作放到真实 MuJoCo 动力学中检验：哪些动作物理可行？哪些会失衡？
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    disabled={showdownRunning}
                    onClick={() => void runShowdownThreeWay()}
                    className="px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-50 text-white text-xs font-semibold flex items-center gap-1.5 shadow-xs transition cursor-pointer whitespace-nowrap"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-amber-300" />
                    一键三方对比
                  </button>
                  <button
                    type="button"
                    disabled={showdownRunning}
                    onClick={() => void runShowdown()}
                    className="px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white text-xs font-bold flex items-center gap-1.5 shadow-xs transition cursor-pointer whitespace-nowrap"
                  >
                    {showdownRunning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Zap className="w-4 h-4" />}
                    {showdownRunning ? '正在双引擎并行评测…' : '运行真物理对照评测'}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-4 gap-3 pt-1">
                <div>
                  <label className="text-[10px] font-semibold text-slate-500 block mb-1">待测动作</label>
                  <select
                    value={showdownMotion}
                    onChange={(e) => {
                      userPickedMotionRef.current = true;
                      setShowdownMotion(e.target.value);
                    }}
                    className="w-full rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs font-medium text-slate-800"
                  >
                    <optgroup label="视频迁移动作">
                      {motions.map((m) => (
                        <option key={m.motion_id} value={m.motion_id}>
                          {m.name || m.motion_id}
                        </option>
                      ))}
                    </optgroup>
                    <optgroup label="内置标准基准动作">
                      <option value="preset:squat">深蹲 · 内置基准</option>
                      <option value="preset:march">原地踏步 · 内置基准</option>
                      <option value="preset:wave">右臂挥手 · 内置基准</option>
                      <option value="preset:twist">扭腰热身 · 内置基准</option>
                    </optgroup>
                  </select>
                </div>

                <div>
                  <label className="text-[10px] font-semibold text-slate-500 block mb-1">控制器类型</label>
                  <select
                    value={showdownCtrl}
                    onChange={(e) => setShowdownCtrl(e.target.value as 'pd_wbc' | 'pd_only' | 'rl_policy')}
                    className="w-full rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs font-medium text-slate-800"
                  >
                    <option value="pd_wbc">PD + 全身平衡 WBC</option>
                    <option value="pd_only">纯开环 PD（无平衡补偿）</option>
                    <option value="rl_policy">System-0 RL 闭环策略 (ONNX)</option>
                  </select>
                </div>

                {showdownCtrl === 'rl_policy' ? (
                  <>
                    <div>
                      <label className="text-[10px] font-semibold text-slate-500 block mb-1">RL ONNX 策略</label>
                      <select
                        value={showdownPolicyId}
                        onChange={(e) => setShowdownPolicyId(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-slate-50 pl-2.5 pr-7 py-2 text-xs font-medium text-slate-800 truncate"
                      >
                        <option value="">自动匹配最优策略</option>
                        {showdownPolicies.map((p) => {
                          const shortId = p.policy_id.toLowerCase();
                          const ver = shortId.match(/[_-]v(\d+)$/)?.[1];
                          const verSuffix = ver ? ` v${ver}` : '';
                          const shortName = shortId.includes('shanshenbu')
                            ? `闪身步 · ${p.action_dim}轴${verSuffix}`
                            : shortId.startsWith('l7_walk')
                              ? `全向行走 · ${p.action_dim}轴${verSuffix}`
                              : shortId.startsWith('l7_stand')
                                ? `抗推站立 · ${p.action_dim}轴${verSuffix}`
                                : `${p.policy_id} (${p.action_dim}轴)`;
                          return (
                            <option key={p.policy_id} value={p.policy_id}>
                              {shortName}
                            </option>
                          );
                        })}
                      </select>
                    </div>
                    <div className="flex items-end">
                      <div className="w-full rounded-xl bg-blue-50/70 border border-blue-200/70 px-3 py-2 text-[11px] text-blue-800 leading-snug">
                        50Hz ONNX 闭环推理 → 500Hz PD 力矩直驱（自动采用策略训练内建增益）
                      </div>
                    </div>
                  </>
                ) : (
                  <>
                    <div>
                      <div className="flex justify-between text-[10px] font-semibold text-slate-500 mb-1">
                        <span>刚度 Kp</span>
                        <span className="font-mono-num text-slate-800">{showdownKp}</span>
                      </div>
                      <input
                        type="range"
                        min={40}
                        max={340}
                        step={10}
                        value={showdownKp}
                        onChange={(e) => setShowdownKp(parseInt(e.target.value, 10))}
                        className="w-full studio-slider mt-2"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-[10px] font-semibold text-slate-500 mb-1">
                        <span>阻尼 Kd</span>
                        <span className="font-mono-num text-slate-800">{showdownKd}</span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={30}
                        step={1}
                        value={showdownKd}
                        onChange={(e) => setShowdownKd(parseInt(e.target.value, 10))}
                        className="w-full studio-slider mt-2"
                      />
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* Showdown Results */}
            {showdownResult ? (
              <div className="space-y-3.5">
                {/* 3-Way Controller Comparison Strip (dynamic grid columns for zero blank gap) */}
                {showdownHistory.length > 1 && (
                  <div
                    className={`grid grid-cols-1 gap-2.5 ${
                      showdownHistory.length === 2 ? 'md:grid-cols-2' : 'md:grid-cols-3'
                    }`}
                  >
                    {showdownHistory.map((item, idx) => {
                      const active =
                        item.controller === showdownResult.controller &&
                        item.motion_id === showdownResult.motion_id &&
                        (item.policy_id ?? '') === (showdownResult.policy_id ?? '');
                      const ctrlName =
                        item.controller === 'rl_policy'
                          ? `System-0 RL · ${item.policy_id || 'ONNX'}`
                          : item.controller === 'pd_wbc'
                            ? 'PD + 全身平衡 WBC'
                            : '纯开环 PD';
                      return (
                        <button
                          key={`${item.controller}-${item.policy_id ?? idx}-${item.motion_id}`}
                          type="button"
                          onClick={() => {
                            setShowdownResult(item);
                            if (item.controller === 'pd_only' || item.controller === 'pd_wbc' || item.controller === 'rl_policy') {
                              setShowdownCtrl(item.controller);
                            }
                          }}
                          className={`text-left rounded-xl px-3 py-2 border transition cursor-pointer ${
                            active
                              ? 'bg-blue-50/70 border-blue-300 shadow-2xs'
                              : 'bg-white border-slate-200/80 hover:border-slate-300'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2 text-[11px]">
                            <span className="font-semibold text-slate-800 truncate">{ctrlName}</span>
                            <span
                              className={`font-mono-num font-bold ${
                                item.feasibility_score >= 75
                                  ? 'text-emerald-600'
                                  : item.feasibility_score >= 45
                                    ? 'text-amber-600'
                                    : 'text-rose-600'
                              }`}
                            >
                              {Math.round(item.feasibility_score)}/100
                            </span>
                          </div>
                          <div className="text-[10px] font-mono-num text-slate-500 mt-0.5">
                            存活 {item.survival_pct.toFixed(0)}% · 倾角 {item.max_tilt_deg.toFixed(1)}° · RMSE {item.joint_rmse_deg.toFixed(1)}°
                          </div>
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Score & KPI Strip */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <div className="studio-card rounded-2xl p-4 flex items-center gap-3 col-span-2 md:col-span-1">
                    <div
                      className={`w-14 h-14 rounded-2xl flex flex-col items-center justify-center font-mono-num font-bold text-white shrink-0 ${
                        showdownResult.feasibility_score >= 75
                          ? 'bg-emerald-600'
                          : showdownResult.feasibility_score >= 45
                            ? 'bg-amber-500'
                            : 'bg-rose-600'
                      }`}
                    >
                      <span className="text-xl leading-none">{Math.round(showdownResult.feasibility_score)}</span>
                      <span className="text-[9px] opacity-80">/100</span>
                    </div>
                    <div>
                      <div className="text-[10px] font-semibold text-slate-400">物理可行性评分</div>
                      <div className="text-xs font-bold text-slate-900 mt-0.5">{showdownResult.verdict}</div>
                    </div>
                  </div>

                  <div className="studio-card rounded-2xl p-3.5">
                    <div className="text-[10px] text-slate-500">关节追踪误差 RMSE</div>
                    <div className="text-lg font-mono-num font-bold text-slate-900 mt-0.5">
                      {showdownResult.joint_rmse_deg.toFixed(1)}°
                    </div>
                    <div className="text-[10px] text-slate-400">
                      根节点偏移 {(showdownResult.root_drift_m * 100).toFixed(1)} cm
                    </div>
                  </div>

                  <div className="studio-card rounded-2xl p-3.5">
                    <div className="text-[10px] text-slate-500">存活完成率</div>
                    <div className="text-lg font-mono-num font-bold text-blue-700 mt-0.5">
                      {showdownResult.survival_pct.toFixed(0)}%
                    </div>
                    <div className="text-[10px] text-slate-400">
                      最大倾角 {showdownResult.max_tilt_deg.toFixed(1)}°
                    </div>
                  </div>

                  <div className="studio-card rounded-2xl p-3.5">
                    <div className="text-[10px] text-slate-500">力矩饱和 / 自碰撞</div>
                    <div className="text-lg font-mono-num font-bold text-slate-900 mt-0.5">
                      {showdownResult.torque_saturation_pct.toFixed(1)}% · {showdownResult.self_collision_frames}帧
                    </div>
                    <div className="text-[10px] text-slate-400">
                      峰值力矩 {showdownResult.peak_torque_nm.toFixed(1)} N·m
                    </div>
                  </div>
                </div>

                {/* 3D Real-Physics vs Kinematic Ghost Replay */}
                {showdownResult && showdownResult.timeline?.some((pt) => pt.geom_xpos_b64) && (
                  <ShowdownReplay3D
                    result={showdownResult}
                    activeModelId={simState?.model_id}
                    surfacePreset={env.surface_preset}
                  />
                )}

                {/* Dual Timeline Charts */}
                {showdownResult.timeline && showdownResult.timeline.length > 2 && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                    <MiniChart
                      title="质心高度：运动学参考 vs 真物理"
                      unit="m"
                      labelA="纯运动学参考"
                      labelB="真物理动力学"
                      points={showdownResult.timeline.map((pt) => ({
                        t: pt.t,
                        a: pt.kin_base_z,
                        b: pt.phy_base_z,
                      }))}
                      height={138}
                    />
                    <MiniChart
                      title="躯干倾角 vs 关节追踪误差"
                      unit="°"
                      labelA="躯干倾角"
                      labelB="关节RMSE"
                      points={showdownResult.timeline.map((pt) => ({
                        t: pt.t,
                        a: pt.tilt_deg,
                        b: pt.joint_rmse_deg,
                      }))}
                      height={138}
                      clampZero
                    />
                  </div>
                )}

                {/* Engineering Diagnostics + 1-Click Studio Agent Analysis */}
                <div className="studio-card rounded-2xl p-4 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                      {showdownResult.feasibility_score >= 70 ? (
                        <ShieldCheck className="w-4 h-4 text-emerald-600" />
                      ) : (
                        <ShieldAlert className="w-4 h-4 text-amber-600" />
                      )}
                      物理可行性力学诊断报告
                    </span>
                    <button
                      type="button"
                      onClick={askAgentToDiagnose}
                      className="px-3.5 py-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      ✦ 用 MujoLab Agent 分析对照结果
                    </button>
                  </div>
                  <ul className="space-y-1.5">
                    {showdownResult.diagnostics.map((d, i) => (
                      <li
                        key={i}
                        className="text-xs text-slate-700 bg-slate-50 rounded-xl px-3 py-2 border border-slate-200/60"
                      >
                        {d}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            ) : (
              <div className="studio-card rounded-2xl p-10 text-center space-y-2">
                <div className="w-12 h-12 mx-auto rounded-2xl bg-blue-50 text-blue-600 flex items-center justify-center">
                  <Zap className="w-6 h-6" />
                </div>
                <div className="text-sm font-bold text-slate-900">准备就绪：真物理对照</div>
                <p className="text-xs text-slate-500 max-w-md mx-auto leading-relaxed">
                  选择一段视频重定向动作（如闪身步）或深蹲/踏步，点击右上角 <b>「运行真物理对照评测」</b>，即刻量化对比纯动画回放与真实重力、惯性、摩擦下的动力学表现。
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
};
