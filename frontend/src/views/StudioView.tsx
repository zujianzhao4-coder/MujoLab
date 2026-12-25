import React, { useMemo, useState } from 'react';
import {
  ArrowRight,
  Bot,
  Cpu,
  Flame,
  Footprints,
  Globe2,
  Hand,
  Play,
  Sliders,
  Sparkles,
  Target,
  Wind,
  Zap,
} from 'lucide-react';
import { postJSON } from '@/api/client';
import { DeepSeekCopilot } from '@/components/DeepSeekCopilot';
import { StageViewport } from '@/components/StageViewport';
import type {
  ControlMode,
  Frame3D,
  GravityPreset,
  ModelSpec,
  MotionItem,
  PickedBodyInfo,
  PointerMode,
  RenderMode,
  SimOverlays,
  SimState,
  SurfacePreset,
  ViewTab,
} from '@/types';

interface StudioViewProps {
  simState: SimState | null;
  latestFrame: Frame3D | null;
  models: ModelSpec[];
  motions: MotionItem[];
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
}

const GRAVITY_BTNS: Array<{ id: GravityPreset; label: string; g: string }> = [
  { id: 'earth', label: '地球', g: '-9.81' },
  { id: 'moon', label: '月球', g: '-1.62' },
  { id: 'mars', label: '火星', g: '-3.72' },
  { id: 'zero_g', label: '失重', g: '0.0' },
];

const SURFACE_BTNS: Array<{ id: SurfacePreset; label: string; mu: string }> = [
  { id: 'asphalt', label: '柏油', mu: 'μ=0.9' },
  { id: 'rubber', label: '橡胶', mu: 'μ=1.4' },
  { id: 'wet_tile', label: '湿砖', mu: 'μ=0.3' },
  { id: 'ice', label: '冰面', mu: 'μ=0.05' },
];

export const StudioView: React.FC<StudioViewProps> = ({
  simState,
  latestFrame,
  models,
  motions,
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
  onNavigateTab,
  onOpenSim2Real,
  onOpenGlobalAgent,
  onToast,
}) => {
  const [rightTab, setRightTab] = useState<'controls' | 'joints' | 'ai'>('controls');
  const [jointFilter, setJointFilter] = useState('');
  const [copilotPrompt, setCopilotPrompt] = useState<{ id: number; text: string } | null>(null);
  const [exportingMp4, setExportingMp4] = useState(false);
  const [showHandPanel, setShowHandPanel] = useState(false);
  const [graspOn, setGraspOn] = useState(false);

  const params = simState?.params ?? { gravity_preset: 'earth', gravity_z: -9.81, speed: 1.0, kp: 120, kd: 8 };
  const env = latestFrame?.environment ?? simState?.environment ?? {
    gravity_preset: params.gravity_preset as GravityPreset,
    gravity_z: params.gravity_z,
    surface_preset: 'asphalt' as SurfacePreset,
    friction_mu: 0.9,
    slope_deg: 0,
    wind_n: 0,
  };
  const isHandModel = simState?.robot_type === 'hand' || (simState?.model_id ?? '').includes('hand');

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
      `${j.name} ${j.label_zh ?? ''} ${j.label ?? ''} ${j.part ?? ''} ${j.group ?? ''}`
        .toLowerCase()
        .includes(q),
    );
  }, [latestFrame?.joints, simState?.joints, jointFilter]);

  const playPreset = async (actionId: string) => {
    try {
      await postJSON('/api/sim/action', { action_id: actionId, loop: true });
      onRefreshState();
    } catch (err) {
      onToast(err instanceof Error ? err.message : '动作执行失败');
    }
  };

  const playMotion = async (motionId: string) => {
    if (!motionId) return;
    try {
      await postJSON('/api/sim/action', { motion_id: motionId, speed: params.speed, loop: true });
      onRefreshState();
      onToast(`正在 3D 舞台回放动作：${motionId}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '动作播放失败');
    }
  };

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

  const quickPush = async (forceN: number) => {
    try {
      await postJSON('/api/sim/push', { force_n: forceN, direction_deg: 0, duration_s: 0.24 });
      onRefreshState();
      onToast(`已施加 ${forceN}N 水平推力冲击`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '推力施加失败');
    }
  };

  const quickBall = async () => {
    try {
      await postJSON('/api/sim/throw_ball', { mass_kg: 3.5, speed_mps: 10.5, azimuth_deg: 20, target_height_m: 1.05 });
      onRefreshState();
      onToast('已发射 3.5 kg 物理软球！');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '发射软球失败');
    }
  };

  const handleExportMp4 = async () => {
    setExportingMp4(true);
    try {
      const res = await postJSON('/api/sim/export_mp4', {
        aspect_ratio: '16:9',
        duration_sec: 3.0,
        fps: 30,
        visual_preset: 'gallery_light',
      });
      onToast(`已导出明亮棚拍 MP4：${res.filename}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '导出失败');
    } finally {
      setExportingMp4(false);
    }
  };

  const handleAskAboutBody = (info: PickedBodyInfo) => {
    setRightTab('ai');
    const q = `我刚在 3D 视口里点击了 ${info.body_name}${
      info.joint_name ? `（关节 ${info.joint_name}）` : ''
    }，请解释它在机器人运动学与平衡中的作用，并结合当前力矩和限位给一个直观调参演示。`;
    setCopilotPrompt({ id: Date.now(), text: q });
  };

  const toggleGraspScene = async () => {
    try {
      const next = !graspOn;
      await postJSON('/api/hand/grasp_scene', { enabled: next, model_id: simState?.model_id || 'robotera_xhand_right' });
      setGraspOn(next);
      onToast(next ? '已启用灵巧手桌面接触测试台' : '已关闭桌面抓取测试台');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '切换失败');
    }
  };

  return (
    <section id="view-studio" className="h-full flex flex-col lg:flex-row gap-3.5 p-3.5 overflow-hidden">
      {/* LEFT / CENTER: Massive Daylight 3D Stage */}
      <div className="flex-1 min-w-0 min-h-[340px] h-full">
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
          onAskDeepSeekAboutBody={handleAskAboutBody}
          onExportMp4={handleExportMp4}
          exportingMp4={exportingMp4}
        />
      </div>

      {/* RIGHT: Crisp, Uncluttered Docked Inspector */}
      <aside className="w-full lg:w-[344px] xl:w-[372px] shrink-0 min-w-0 h-full flex flex-col gap-3 min-h-0 overflow-hidden">
        {/* Clean 3-tab Switcher */}
        <div className="studio-card rounded-2xl p-1 grid grid-cols-3 gap-1 shrink-0">
          {[
            { id: 'controls' as const, label: '物理控制', icon: Sliders },
            { id: 'joints' as const, label: '关节精调', icon: Footprints },
            { id: 'ai' as const, label: 'AI 导师', icon: Sparkles },
          ].map((t) => {
            const Icon = t.icon;
            const active = rightTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setRightTab(t.id)}
                className={`py-2 px-2 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer ${
                  active
                    ? 'bg-blue-600 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/80'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>

        {/* Panel Body */}
        {rightTab === 'ai' ? (
          <div className="flex-1 min-h-0">
            <DeepSeekCopilot
              title="MujoLab Agent · AI 仿真助手"
              externalPrompt={copilotPrompt}
              workspaceContext={{
                view: 'studio',
                model_id: simState?.model_id,
                control_mode: simState?.control_mode,
                params,
                environment: env,
                telemetry: latestFrame?.telemetry ?? simState?.telemetry,
              }}
              onSimStateChanged={onRefreshState}
              onNavigateTab={onNavigateTab}
              onOpenSim2Real={onOpenSim2Real}
            />
          </div>
        ) : rightTab === 'joints' ? (
          <div className="flex-1 min-h-0 studio-card rounded-2xl p-3.5 flex flex-col gap-2.5 overflow-hidden">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold text-slate-800">
                实时关节自由度 ({joints.length})
              </span>
              <input
                value={jointFilter}
                onChange={(e) => setJointFilter(e.target.value)}
                placeholder="筛选 knee / hip / arm…"
                className="w-36 px-2.5 py-1 rounded-lg bg-slate-100 text-[11px] outline-none focus:bg-white border border-transparent focus:border-blue-400"
              />
            </div>
            <div className="flex-1 overflow-y-auto space-y-2 pr-1">
              {joints.map((j) => {
                const lo = j.min ?? j.lo ?? -3.14;
                const hi = j.max ?? j.hi ?? 3.14;
                const val = liveJointMap.get(j.name) ?? j.value ?? 0;
                return (
                  <div key={j.name} className="rounded-xl bg-slate-50/90 border border-slate-200/60 px-3 py-2 space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-medium text-slate-800 truncate max-w-[195px]" title={j.name}>
                        {j.label_zh || j.label || j.name}
                      </span>
                      <span className="font-mono-num text-blue-700 font-semibold">
                        {((val * 180) / Math.PI).toFixed(1)}°
                      </span>
                    </div>
                    <input
                      type="range"
                      min={lo}
                      max={hi}
                      step={0.01}
                      value={val}
                      onChange={(e) => {
                        const nextVal = parseFloat(e.target.value);
                        const payload = { kind: 'joints', joints: { [j.name]: nextVal } };
                        if (!onSendWs(payload)) {
                          postJSON('/api/sim/joints', { joints: { [j.name]: nextVal } }).catch(() => {});
                        }
                      }}
                      className="w-full studio-slider"
                    />
                  </div>
                );
              })}
              {joints.length === 0 && (
                <div className="text-xs text-slate-400 text-center py-8">未找到匹配关节</div>
              )}
            </div>
          </div>
        ) : (
          <div className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden space-y-2.5 pr-0.5 pb-4">
            {/* Contextual RL Balance Bridge when open-loop / free-gravity falls */}
            {onGoToRLLab &&
              !isHandModel &&
              (latestFrame?.telemetry?.fell ||
                simState?.telemetry?.fell ||
                simState?.control_mode === 'free_physics') && (
                <div className="rounded-2xl bg-blue-50/75 border border-blue-200/80 px-3 py-2.5 flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-[11.5px] font-semibold text-[#1D1D1F] flex items-center gap-1.5">
                      <Cpu className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
                      <span className="truncate">开环伺服失衡？体验闭环 RL</span>
                    </div>
                    <p className="text-[10.5px] text-slate-500 mt-0.5 truncate">
                      用 50Hz ONNX 策略实现真重力抗推站立与全身模仿
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={onGoToRLLab}
                    className="h-7.5 px-2.5 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] text-white text-[11px] font-medium inline-flex items-center gap-1 shrink-0 transition cursor-pointer whitespace-nowrap"
                  >
                    <span>RL 台</span>
                    <ArrowRight className="w-3 h-3" />
                  </button>
                </div>
              )}

            {/* Preset Actions Card */}
            <div className="studio-card rounded-2xl p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                  <Play className="w-3.5 h-3.5 text-blue-600" />
                  预设动作与视频回放
                </span>
                <button
                  type="button"
                  onClick={() => void playPreset('reset')}
                  className="px-2 py-0.5 rounded-lg bg-slate-100 hover:bg-blue-50 text-[10.5px] font-semibold text-slate-600 hover:text-blue-700 transition cursor-pointer"
                >
                  复位站立
                </button>
              </div>

              <div className="grid grid-cols-3 gap-1.5">
                {(simState?.presets ?? [])
                  .filter((p) => p.id !== 'reset')
                  .map((p) => {
                    const active = (simState?.active_action?.action_id ?? simState?.active_action?.id) === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => void playPreset(p.id)}
                        className={`py-1.5 px-2 rounded-xl text-[11px] font-medium border transition truncate cursor-pointer ${
                          active
                            ? 'bg-blue-600 text-white border-blue-600 shadow-xs'
                            : 'bg-slate-50 hover:bg-blue-50/70 text-slate-700 border-slate-200/70 hover:border-blue-300'
                        }`}
                      >
                        {p.label}
                      </button>
                    );
                  })}
              </div>

              {motions.length > 0 && (
                <div className="pt-1 flex items-center gap-1.5">
                  <select
                    defaultValue=""
                    onChange={(e) => void playMotion(e.target.value)}
                    className="flex-1 rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-700 outline-none focus:border-blue-400"
                  >
                    <option value="">选择已迁移的视频动作播放…</option>
                    {motions.map((m) => (
                      <option key={m.motion_id} value={m.motion_id}>
                        {m.name || m.motion_id} ({m.model_id})
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            {/* PD Controller Sliders */}
            <div className="studio-card rounded-2xl p-3.5 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                  <Zap className="w-3.5 h-3.5 text-blue-600" />
                  PD 伺服与阻抗参数
                </span>
                <button
                  type="button"
                  onClick={() => void updatePd({ kp: 120, kd: 8 })}
                  className="text-[10px] font-medium text-blue-600 hover:underline cursor-pointer"
                >
                  恢复推荐值
                </button>
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-[11px]">
                  <span className="text-slate-600">刚度 Kp (Stiffness)</span>
                  <span className="font-mono-num font-bold text-slate-900">{Math.round(params.kp)}</span>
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

              <div className="space-y-1.5">
                <div className="flex justify-between text-[11px]">
                  <span className="text-slate-600">阻尼 Kd (Damping)</span>
                  <span className="font-mono-num font-bold text-slate-900">{params.kd.toFixed(1)}</span>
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

            {/* Gravity & Surface Quick Strip */}
            <div className="studio-card rounded-2xl p-3.5 space-y-2.5">
              <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                <Globe2 className="w-3.5 h-3.5 text-blue-600" />
                物理世界（重力与摩擦）
              </span>
              <div className="grid grid-cols-4 gap-1.5">
                {GRAVITY_BTNS.map((g) => (
                  <button
                    key={g.id}
                    type="button"
                    onClick={() => void updateEnv({ gravity_preset: g.id })}
                    className={`py-1.5 rounded-xl text-center border transition cursor-pointer ${
                      env.gravity_preset === g.id
                        ? 'bg-blue-50 border-blue-400 text-blue-700'
                        : 'bg-slate-50 border-slate-200/70 text-slate-600 hover:bg-slate-100'
                    }`}
                  >
                    <div className="text-[11px] font-semibold">{g.label}</div>
                    <div className="text-[9px] font-mono-num opacity-70">{g.g}</div>
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {SURFACE_BTNS.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => void updateEnv({ surface_preset: s.id })}
                    className={`py-1.5 rounded-xl text-center border transition cursor-pointer ${
                      env.surface_preset === s.id
                        ? 'bg-sky-50 border-sky-400 text-sky-700'
                        : 'bg-slate-50 border-slate-200/70 text-slate-600 hover:bg-slate-100'
                    }`}
                  >
                    <div className="text-[11px] font-semibold">{s.label}</div>
                    <div className="text-[9px] font-mono-num opacity-70">{s.mu}</div>
                  </button>
                ))}
              </div>
            </div>

            {/* Instant Push & Ball Quick Tests */}
            <div className="studio-card rounded-2xl p-3.5 space-y-2">
              <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                <Flame className="w-3.5 h-3.5 text-rose-500" />
                一键物理抗扰测试
              </span>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => void quickPush(65)}
                  className="py-2 rounded-xl bg-amber-50 hover:bg-amber-100 border border-amber-200 text-amber-800 text-[11px] font-semibold flex items-center justify-center gap-1 transition cursor-pointer"
                >
                  <Wind className="w-3.5 h-3.5" />
                  轻推 65N
                </button>
                <button
                  type="button"
                  onClick={() => void quickPush(125)}
                  className="py-2 rounded-xl bg-rose-50 hover:bg-rose-100 border border-rose-200 text-rose-700 text-[11px] font-semibold flex items-center justify-center gap-1 transition cursor-pointer"
                >
                  <Flame className="w-3.5 h-3.5" />
                  强推 125N
                </button>
                <button
                  type="button"
                  onClick={() => void quickBall()}
                  className="py-2 rounded-xl bg-blue-50 hover:bg-blue-100 border border-blue-200 text-blue-700 text-[11px] font-semibold flex items-center justify-center gap-1 transition cursor-pointer"
                >
                  <Target className="w-3.5 h-3.5" />
                  扔软球
                </button>
              </div>
            </div>

            {/* Quick jump into Studio Agent */}
            <button
              type="button"
              onClick={() => {
                if (onOpenGlobalAgent) {
                  onOpenGlobalAgent(undefined, {
                    view: 'studio',
                    model_id: simState?.model_id,
                    control_mode: simState?.control_mode,
                    params,
                    environment: env,
                  });
                } else {
                  setRightTab('ai');
                }
              }}
              className="w-full py-2.5 px-3.5 rounded-2xl bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 text-white text-xs font-semibold flex items-center justify-between shadow-sm transition cursor-pointer"
            >
              <span className="flex items-center gap-2">
                <Bot className="w-4 h-4" />
                打开 AI 助手
              </span>
              <span className="text-[10px] bg-white/20 px-2 py-0.5 rounded-full">Tool Calling</span>
            </button>

            {/* Optional Contextual Dexterous Hand Panel (demoted from top-level nav, preserved cleanly) */}
            {(isHandModel || showHandPanel) && (
              <div className="studio-card rounded-2xl p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                    <Hand className="w-3.5 h-3.5 text-slate-600" />
                    灵巧手接触测试（可选资产）
                  </span>
                  <button
                    type="button"
                    onClick={() => void toggleGraspScene()}
                    className={`px-2 py-0.5 rounded-lg text-[10px] font-semibold cursor-pointer ${
                      graspOn ? 'bg-emerald-100 text-emerald-700' : 'bg-slate-100 text-slate-600'
                    }`}
                  >
                    {graspOn ? '抓取台已开' : '开启桌面抓取'}
                  </button>
                </div>
                <div className="space-y-1">
                  <label htmlFor="hand-camera-select" className="text-[10px] text-slate-500 block">
                    摄像头设备（可选遥操作）
                  </label>
                  <select
                    id="hand-camera-select"
                    className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-[11px]"
                    defaultValue="0"
                  >
                    <option value="0">默认系统摄像头 / 合成演示手</option>
                  </select>
                </div>
                <div id="hand-tactile-grid" className="grid grid-cols-5 gap-1 text-center">
                  {['拇指', '食指', '中指', '无名', '小指'].map((f) => (
                    <div key={f} className="rounded-lg bg-slate-50 border border-slate-200/70 py-1.5">
                      <div className="text-[9px] text-slate-400">{f}</div>
                      <div className="text-[10px] font-mono-num font-bold text-slate-700">0.0N</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {!isHandModel && !showHandPanel && (
              <div className="sr-only" aria-hidden="true">
                <label htmlFor="hand-camera-select">摄像头设备</label>
                <select id="hand-camera-select" defaultValue="0"><option value="0">default</option></select>
                <div id="hand-tactile-grid" />
              </div>
            )}
          </div>
        )}
      </aside>
    </section>
  );
};
