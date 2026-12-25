import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Beaker,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Flame,
  FlaskConical,
  Loader2,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import { MiniChart } from '@/components/MiniChart';
import { StageViewport } from '@/components/StageViewport';
import type {
  ControlMode,
  Frame3D,
  LearnModule,
  ModelSpec,
  PointerMode,
  RenderMode,
  SimOverlays,
  SimState,
  ViewTab,
} from '@/types';

interface LearnViewProps {
  simState: SimState | null;
  latestFrame: Frame3D | null;
  models: ModelSpec[];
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
  onNavigateTab?: (tab: ViewTab) => void;
  onOpenSim2Real?: (runId: string) => void;
  onOpenGlobalAgent?: (prefillPrompt?: string, extraContext?: Record<string, unknown>) => void;
  onToast: (msg: string) => void;
}

interface CurveDict {
  t?: number[];
  base_z?: number[];
  tilt_deg?: number[];
  torque_nm?: number[];
  grf_n?: number[];
  ik_error_cm?: number[];
  com_shift_cm?: number[];
  [key: string]: number[] | undefined;
}

interface ABRunResult {
  ok: boolean;
  module_id: string;
  experiment_id: string;
  title?: string;
  primary_metric?: string;
  primary_metric_key?: string;
  variant_a: {
    label: string;
    metrics: Record<string, any>;
    curves?: CurveDict;
  };
  variant_b: {
    label: string;
    metrics: Record<string, any>;
    curves?: CurveDict;
  };
  winner_note?: string;
  engineering_takeaway?: string;
  analysis?: string;
}

interface SliderSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  unit: string;
}

const FALLBACK_SLIDER_SPECS: Record<string, SliderSpec> = {
  kp: { key: 'kp', label: '刚度 Kp', min: 10, max: 400, step: 5, defaultValue: 120, unit: 'N·m/rad' },
  kd: { key: 'kd', label: '阻尼 Kd', min: 0.5, max: 40, step: 0.5, defaultValue: 8, unit: 'N·m·s/rad' },
  gravity_z: { key: 'gravity_z', label: '重力加速度 g', min: -25, max: 0, step: 0.1, defaultValue: -9.81, unit: 'm/s²' },
  friction_mu: { key: 'friction_mu', label: '地面摩擦 μ', min: 0.02, max: 1.5, step: 0.02, defaultValue: 0.95, unit: '' },
  push_force_n: { key: 'push_force_n', label: '扰动推力', min: 10, max: 200, step: 5, defaultValue: 60, unit: 'N' },
};

function normalizeSliders(raw: unknown): SliderSpec[] {
  if (!Array.isArray(raw)) return [];
  const out: SliderSpec[] = [];
  for (const item of raw) {
    if (typeof item === 'string') {
      const fb = FALLBACK_SLIDER_SPECS[item];
      if (fb) out.push(fb);
    } else if (item && typeof item === 'object') {
      const rec = item as Record<string, unknown>;
      const key = String(rec.key ?? '').trim();
      if (!key) continue;
      const fb = FALLBACK_SLIDER_SPECS[key];
      const num = (v: unknown, d: number) => (typeof v === 'number' && Number.isFinite(v) ? v : d);
      out.push({
        key,
        label: String(rec.label || fb?.label || key),
        min: num(rec.min, fb?.min ?? 0),
        max: num(rec.max, fb?.max ?? 100),
        step: num(rec.step, fb?.step ?? 1),
        defaultValue: num(rec.default ?? rec.defaultValue, fb?.defaultValue ?? 0),
        unit: typeof rec.unit === 'string' ? rec.unit : fb?.unit ?? '',
      });
    }
  }
  return out;
}

const METRIC_LABELS_ZH: Record<string, string> = {
  survived: '是否站稳',
  survival_ratio: '存活率',
  max_tilt_deg: '最大倾角 (°)',
  final_tilt_deg: '末态倾角 (°)',
  oscillation_std_deg: '倾角震荡 (°)',
  peak_torque_nm: '峰值力矩 (N·m)',
  mean_torque_nm: '均值力矩 (N·m)',
  peak_grf_n: '峰值足底力 (N)',
  base_z_drop_m: '重心下坠 (m)',
  base_z_min_m: '最低质心 (m)',
  base_z_end_m: '末态质心 (m)',
  recovery_time_s: '恢复耗时 (s)',
  slip_disp_m: '水平滑移 (m)',
  final_ik_error_cm: '末端 IK 误差 (cm)',
  max_ik_error_cm: '最大 IK 误差 (cm)',
  com_shift_cm: '质心偏移 (cm)',
  com_drift_cm: '质心漂移 (cm)',
  joint_limit_hits: '限位触顶数',
  feasibility_score: '物理可行性',
  joint_rmse_deg: '关节误差 (°)',
  torque_saturation_pct: '力矩饱和 (%)',
  self_collision_frames: '自碰撞帧数',
};

function renderMathSubscripts(eq: string): React.ReactNode[] {
  return eq.split(/([A-Za-zπ]_\{?[A-Za-z0-9θ]+\}?)/g).map((part, i) => {
    const m = /^([A-Za-zπ])_\{?([A-Za-z0-9θ]+)\}?$/.exec(part);
    if (!m) return <React.Fragment key={i}>{part}</React.Fragment>;
    return (
      <span key={i}>
        {m[1]}
        <sub className="text-[9px] ml-0.5">{m[2]}</sub>
      </span>
    );
  });
}

function buildCurvePoints(a?: CurveDict, b?: CurveDict, field: string = 'base_z', fallbackField?: string) {
  const ta = a?.t ?? [];
  const va = a?.[field] ?? (fallbackField ? a?.[fallbackField] : undefined) ?? [];
  const vb = b?.[field] ?? (fallbackField ? b?.[fallbackField] : undefined) ?? [];
  const n = Math.min(ta.length, Math.max(va.length, vb.length));
  const out: Array<{ t: number; a?: number; b?: number }> = [];
  for (let i = 0; i < n; i++) {
    out.push({ t: ta[i], a: va[i], b: vb[i] });
  }
  return out;
}

type ChartMetricView = 'dual' | 'tilt_deg' | 'base_z' | 'torque_nm' | 'ik_error_cm' | 'com_shift_cm';

export const LearnView: React.FC<LearnViewProps> = ({
  simState,
  latestFrame,
  models,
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
  onOpenGlobalAgent,
  onToast,
}) => {
  const [modules, setModules] = useState<LearnModule[]>([]);
  const [activeId, setActiveId] = useState<string>('lab_physics_mjcf');
  const [conceptExpanded, setConceptExpanded] = useState(false);
  const [slidersExpanded, setSlidersExpanded] = useState(true);
  const [sliderValues, setSliderValues] = useState<Record<string, number>>({});
  const [launching, setLaunching] = useState(false);
  const [abRunning, setAbRunning] = useState(false);
  const [abResult, setAbResult] = useState<ABRunResult | null>(null);
  const [chartMetric, setChartMetric] = useState<ChartMetricView>('dual');
  const [checkedTasks, setCheckedTasks] = useState<Record<string, boolean>>(() => {
    try {
      return JSON.parse(localStorage.getItem('mujolab_learn_tasks_v3') || '{}');
    } catch {
      return {};
    }
  });

  const sliderTimerRef = useRef<number | null>(null);

  useEffect(() => {
    apiFetch<{ modules: LearnModule[] }>('/api/learn/modules')
      .then((res) => {
        setModules(res.modules || []);
        if (res.modules?.length && !res.modules.some((m) => m.id === activeId)) {
          setActiveId(res.modules[0].id);
        }
      })
      .catch(() => {});
    return () => {
      if (sliderTimerRef.current !== null) window.clearTimeout(sliderTimerRef.current);
    };
  }, []);

  const activeMod = modules.find((m) => m.id === activeId) ?? modules[0] ?? null;

  const moduleSliders = useMemo(
    () => normalizeSliders(activeMod?.interactive_sliders),
    [activeMod?.interactive_sliders],
  );

  // Initialize local slider defaults whenever switching active module
  useEffect(() => {
    if (!moduleSliders.length) return;
    const init: Record<string, number> = {};
    for (const s of moduleSliders) {
      init[s.key] = s.defaultValue;
    }
    setSliderValues(init);
  }, [activeMod?.id, moduleSliders]);

  const toggleTask = (key: string) => {
    setCheckedTasks((prev) => {
      const next = { ...prev, [key]: !prev[key] };
      try {
        localStorage.setItem('mujolab_learn_tasks_v3', JSON.stringify(next));
      } catch {
        /* ignore */
      }
      return next;
    });
  };

  const handleSliderChange = (spec: SliderSpec, val: number) => {
    setSliderValues((prev) => ({ ...prev, [spec.key]: val }));
    if (spec.key === 'push_force_n') return;

    if (spec.key === 'kp' || spec.key === 'kd') {
      if (!onSendWs({ kind: 'params', [spec.key]: val })) {
        if (sliderTimerRef.current !== null) window.clearTimeout(sliderTimerRef.current);
        sliderTimerRef.current = window.setTimeout(() => {
          postJSON('/api/sim/params', { [spec.key]: val })
            .then(() => onRefreshState())
            .catch(() => {});
        }, 65);
      }
      return;
    }

    if (sliderTimerRef.current !== null) window.clearTimeout(sliderTimerRef.current);
    sliderTimerRef.current = window.setTimeout(() => {
      postJSON('/api/sim/environment', { [spec.key]: val })
        .then(() => onRefreshState())
        .catch(() => {
          if (spec.key === 'gravity_z') {
            postJSON('/api/sim/params', { gravity_z: val }).then(() => onRefreshState()).catch(() => {});
          }
        });
    }, 65);
  };

  const applyPushSlider = async (forceN: number) => {
    try {
      await postJSON('/api/sim/push', { force_n: forceN, direction_deg: 90, duration_s: 0.18 });
      onRefreshState();
      onToast(`已施加 ${Math.round(forceN)}N 侧向推力`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '施加推力失败');
    }
  };

  const resetModuleSliders = async () => {
    if (!moduleSliders.length) return;
    const defaults: Record<string, number> = {};
    const paramPatch: Record<string, number> = {};
    const envPatch: Record<string, number> = {};
    for (const s of moduleSliders) {
      defaults[s.key] = s.defaultValue;
      if (s.key === 'kp' || s.key === 'kd') paramPatch[s.key] = s.defaultValue;
      else if (s.key === 'gravity_z' || s.key === 'friction_mu') envPatch[s.key] = s.defaultValue;
    }
    setSliderValues(defaults);
    if (Object.keys(paramPatch).length) {
      await postJSON('/api/sim/params', paramPatch).catch(() => {});
    }
    if (Object.keys(envPatch).length) {
      await postJSON('/api/sim/environment', envPatch).catch(() => {});
    }
    onRefreshState();
    onToast('已恢复本关默认物理参数');
  };

  const launchExperiment = async (mod: LearnModule) => {
    setLaunching(true);
    try {
      await postJSON(`/api/learn/launch/${encodeURIComponent(mod.id)}`);
      onRefreshState();
      onToast(`已一键载入实验现场：${mod.title}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '加载实验失败');
    } finally {
      setLaunching(false);
    }
  };

  const runAbExperiment = async (experimentId?: string) => {
    if (!activeMod) return;
    setAbRunning(true);
    try {
      const res = await postJSON<ABRunResult>('/api/learn/ab_run', {
        module_id: activeMod.id,
        experiment_id: experimentId || activeMod.experiments?.[0]?.id,
      });
      setAbResult(res);
      setChartMetric('dual');
      onToast('真实物理 A/B 对照实验已完成！');
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'A/B 实验运行失败');
    } finally {
      setAbRunning(false);
    }
  };

  const askCoachToExplainAb = () => {
    if (!activeMod || !abResult) return;
    const formatMetrics = (metrics: Record<string, any>) =>
      Object.entries(metrics)
        .filter(([k]) => k in METRIC_LABELS_ZH)
        .slice(0, 6)
        .map(([k, val]) => {
          const lbl = METRIC_LABELS_ZH[k] || k;
          const v =
            typeof val === 'boolean'
              ? val
                ? '稳定'
                : '失衡'
              : typeof val === 'number'
                ? val.toFixed(2)
                : String(val);
          return `${lbl}=${v}`;
        })
        .join('，');

    const summaryA = formatMetrics(abResult.variant_a.metrics || {});
    const summaryB = formatMetrics(abResult.variant_b.metrics || {});
    const verdictNote = abResult.winner_note || abResult.engineering_takeaway || abResult.analysis || '';
    const text = `我刚完成「${activeMod.title}」的真实 MuJoCo A/B 对照实验（${abResult.title || abResult.experiment_id}），实测数据如下：\n- 方案 A「${abResult.variant_a.label}」：${summaryA}\n- 方案 B「${abResult.variant_b.label}」：${summaryB}${verdictNote ? `\n- 实验结论：${verdictNote}` : ''}\n请基于以上真实数值，用清晰的物理直觉解释两组差异原因，并给出下一步调参验证建议。`;

    if (onOpenGlobalAgent) {
      onOpenGlobalAgent(text, {
        view: 'learn',
        module_id: activeMod.id,
        module_title: activeMod.title,
        experiment_id: abResult.experiment_id,
        experiment_result: abResult,
      });
    } else {
      onToast('请在右侧 Agent 工作区查看分析');
    }
  };

  // Determine whether current A/B result is Lab 03 (Differential IK) with cm-unit IK error curves
  const curvesA = abResult?.variant_a?.curves;
  const curvesB = abResult?.variant_b?.curves;
  const hasCurves = Boolean(curvesA?.t && curvesA.t.length > 2);
  const isIkExperiment = Boolean(
    abResult &&
      (abResult.primary_metric_key === 'ik_error_cm' ||
        abResult.primary_metric === 'final_ik_error_cm' ||
        (curvesA?.ik_error_cm && curvesA.ik_error_cm.length > 2) ||
        abResult.module_id === 'lab_wholebody_ik'),
  );
  const hasTorqueCurve = Boolean(!isIkExperiment && curvesA?.torque_nm && curvesA.torque_nm.length > 2);

  return (
    <section id="view-learn" className="h-full flex flex-col lg:flex-row gap-3 p-3 overflow-hidden">
      {/* LEFT RAIL: 6 Progressive Interactive Sim-Lab Modules */}
      <aside className="w-full lg:w-[248px] shrink-0 studio-card rounded-2xl p-2.5 flex flex-col gap-1.5 overflow-y-auto">
        <div className="px-1.5 pt-0.5 pb-2 border-b border-slate-100">
          <div className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
            <BookOpen className="w-3.5 h-3.5 text-blue-600" />
            具身仿真互动微课 (6 关)
          </div>
          <p className="text-[11px] text-slate-500 mt-0.5">
            边玩 3D 实验 · 边跑 A/B 对照 · 边问 MujoLab Agent
          </p>
        </div>

        <div className="space-y-1.5">
          {modules.map((m) => {
            const active = m.id === activeMod?.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setActiveId(m.id);
                  setAbResult(null);
                  setChartMetric('dual');
                }}
                className={`w-full text-left p-2.5 rounded-xl border transition cursor-pointer ${
                  active
                    ? 'bg-blue-50/80 border-blue-400 shadow-2xs'
                    : 'bg-white border-slate-200/70 hover:border-slate-300 hover:bg-slate-50/80'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`text-[10px] font-mono-num font-bold px-1.5 py-0.5 rounded-md ${
                      active ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-600'
                    }`}
                  >
                    LAB {m.index}
                  </span>
                  <span className="text-[10px] text-slate-400 flex items-center gap-0.5">
                    <Clock className="w-2.5 h-2.5" />
                    {m.duration_min}m
                  </span>
                </div>
                <div className="text-xs font-bold text-slate-900 mt-1 leading-snug">{m.title}</div>
                <div className="text-[10px] text-slate-500 mt-0.5 line-clamp-1">{m.subtitle}</div>
              </button>
            );
          })}
        </div>
      </aside>

      {/* CENTER: Compact Collapsible Concept Header + Full-Height 3D Stage + Live Sliders + A/B Runner */}
      <div className="flex-1 min-w-0 h-full overflow-y-auto space-y-2.5 pr-1 pb-4">
        {activeMod && (
          <>
            {/* Compact / Collapsible 30s Concept Header so 3D Stage gets >= 328px at 1280x720 */}
            <div className="studio-card rounded-2xl px-3 py-2.5 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0 flex-1 basis-[220px]">
                  <span className="px-2 py-0.5 rounded-full bg-blue-50 text-blue-700 text-[10px] font-bold shrink-0 whitespace-nowrap">
                    LAB {activeMod.index} · {activeMod.level}
                  </span>
                  <h2 className="text-sm font-bold text-slate-900 truncate">{activeMod.title}</h2>
                </div>

                <div className="flex items-center gap-1.5 shrink-0 flex-wrap">
                  <button
                    type="button"
                    disabled={launching}
                    onClick={() => void launchExperiment(activeMod)}
                    className="px-2.5 py-1 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-semibold flex items-center gap-1 shadow-xs transition cursor-pointer whitespace-nowrap"
                  >
                    {launching ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                    一键加载实验
                  </button>
                  <button
                    type="button"
                    disabled={abRunning}
                    onClick={() => void runAbExperiment()}
                    className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-[11px] font-semibold flex items-center gap-1 shadow-xs transition cursor-pointer whitespace-nowrap"
                  >
                    {abRunning ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <FlaskConical className="w-3.5 h-3.5" />
                    )}
                    运行 A/B 对照
                  </button>
                  <button
                    type="button"
                    onClick={() => setConceptExpanded((v) => !v)}
                    className="px-2 py-1 rounded-lg bg-slate-100 hover:bg-slate-200/80 text-slate-600 text-[11px] font-medium inline-flex items-center gap-1 transition cursor-pointer whitespace-nowrap"
                  >
                    <span>{conceptExpanded ? '收起原理' : '原理与公式'}</span>
                    {conceptExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                  </button>
                </div>
              </div>

              <button
                type="button"
                onClick={() => setConceptExpanded((v) => !v)}
                className="w-full text-left text-[11px] text-slate-600 leading-snug hover:text-slate-900 transition cursor-pointer"
              >
                <span className={conceptExpanded ? '' : 'line-clamp-1'}>
                  {activeMod.concept_30s || activeMod.summary}
                </span>
              </button>

              {conceptExpanded && (
                <div className="space-y-2 pt-1">
                  {activeMod.equation && (
                    <div className="rounded-xl bg-slate-50 border border-slate-200/80 px-3 py-1.5 flex flex-wrap items-center justify-between gap-2">
                      <code className="font-mono-num text-[11.5px] font-semibold text-blue-800">
                        {renderMathSubscripts(activeMod.equation)}
                      </code>
                      {activeMod.equation_note && (
                        <span className="text-[10.5px] text-slate-500">{activeMod.equation_note}</span>
                      )}
                    </div>
                  )}

                  <div className="flex flex-wrap gap-1">
                    {activeMod.key_concepts.map((c) => (
                      <span
                        key={c}
                        className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 text-[10.5px] font-medium"
                      >
                        {c.split('：')[0]}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Live 3D Experiment Stage (>= 328px at 1280x720 so full robot head-to-toe is visible!) */}
            <div className="h-[328px] [@media(min-height:820px)]:h-[368px]">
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
              />
            </div>

            {/* Live Interactive Physics Sliders bound to /api/sim/params & /api/sim/environment */}
            {moduleSliders.length > 0 && (
              <div className="studio-card rounded-2xl p-3 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setSlidersExpanded((v) => !v)}
                    className="text-xs font-bold text-slate-900 flex items-center gap-1.5 cursor-pointer"
                  >
                    <SlidersHorizontal className="w-3.5 h-3.5 text-blue-600" />
                    <span>实时物理参数滑条</span>
                    <span className="text-[10px] font-normal text-slate-400">（拖动即时作用于 3D 舞台）</span>
                    {slidersExpanded ? <ChevronUp className="w-3.5 h-3.5 text-slate-400" /> : <ChevronDown className="w-3.5 h-3.5 text-slate-400" />}
                  </button>
                  <button
                    type="button"
                    onClick={() => void resetModuleSliders()}
                    className="text-[10.5px] font-medium text-slate-500 hover:text-blue-600 inline-flex items-center gap-1 cursor-pointer"
                  >
                    <RotateCcw className="w-3 h-3" />
                    恢复本关默认
                  </button>
                </div>

                {slidersExpanded && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-0.5">
                    {moduleSliders.map((s) => {
                      const val = sliderValues[s.key] ?? s.defaultValue;
                      const isPush = s.key === 'push_force_n';
                      return (
                        <div
                          key={s.key}
                          className="rounded-xl bg-[#F5F7FA] border border-slate-200/70 px-2.5 py-2 space-y-1 min-w-0"
                        >
                          <div className="flex items-center justify-between gap-2 text-[11px]">
                            <span className="text-slate-700 font-medium whitespace-nowrap">{s.label}</span>
                            <div className="flex items-center gap-1.5 shrink-0">
                              <span className="font-mono-num font-bold text-slate-900 whitespace-nowrap">
                                {Number.isInteger(s.step) ? Math.round(val) : val.toFixed(2)}
                                {s.unit ? ` ${s.unit}` : ''}
                              </span>
                              {isPush && (
                                <button
                                  type="button"
                                  onClick={() => void applyPushSlider(val)}
                                  className="px-1.5 py-0.5 rounded-md bg-rose-50 hover:bg-rose-100 border border-rose-200 text-rose-700 text-[10px] font-semibold inline-flex items-center gap-0.5 cursor-pointer whitespace-nowrap"
                                >
                                  <Flame className="w-2.5 h-2.5" />
                                  推一下
                                </button>
                              )}
                            </div>
                          </div>
                          <input
                            type="range"
                            min={s.min}
                            max={s.max}
                            step={s.step}
                            value={val}
                            onChange={(e) => handleSliderChange(s, parseFloat(e.target.value))}
                            className="w-full studio-slider"
                          />
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* Automated A/B Parameter Comparison Results */}
            <div className="studio-card rounded-2xl p-3.5 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                    <Beaker className="w-4 h-4 text-emerald-600" />
                    {abResult?.title || '自动化 A/B 物理对照实验台'}
                  </h3>
                  <p className="text-[10.5px] text-slate-500">
                    在独立真物理 MuJoCo 引擎中并行跑完两组参数，直接输出定量指标与曲线
                  </p>
                </div>
                {activeMod.experiments && activeMod.experiments.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {activeMod.experiments.map((exp) => {
                      const isCur = abResult?.experiment_id === exp.id;
                      return (
                        <button
                          key={exp.id}
                          type="button"
                          disabled={abRunning}
                          onClick={() => void runAbExperiment(exp.id)}
                          className={`px-2.5 py-1 rounded-lg border text-[10.5px] font-medium transition cursor-pointer ${
                            isCur
                              ? 'bg-blue-50 border-blue-400 text-blue-700'
                              : 'bg-slate-100 hover:bg-blue-50 hover:text-blue-700 border-slate-200 text-slate-700'
                          }`}
                        >
                          {exp.title}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              {abResult ? (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {[
                      { v: abResult.variant_a, tone: 'border-amber-200 bg-amber-50/40', dot: 'bg-amber-500' },
                      { v: abResult.variant_b, tone: 'border-blue-200 bg-blue-50/40', dot: 'bg-blue-600' },
                    ].map(({ v, tone, dot }, idx) => (
                      <div key={idx} className={`rounded-xl border p-3 ${tone} space-y-1.5`}>
                        <div className="text-xs font-bold text-slate-900 flex items-center gap-2">
                          <span className={`w-2.5 h-2.5 rounded-full ${dot}`} />
                          {v.label}
                        </div>
                        <div className="grid grid-cols-3 gap-1.5 pt-1">
                          {Object.entries(v.metrics)
                            .filter(([k]) => k in METRIC_LABELS_ZH)
                            .slice(0, 6)
                            .map(([k, val]) => (
                              <div key={k} className="rounded-lg bg-white/80 px-2 py-1 border border-slate-200/50">
                                <div className="text-[10px] text-slate-500">{METRIC_LABELS_ZH[k] || k}</div>
                                <div className="text-xs font-mono-num font-bold text-slate-800">
                                  {typeof val === 'boolean'
                                    ? val
                                      ? '✓ 稳定'
                                      : '✕ 失衡'
                                    : typeof val === 'number'
                                      ? val.toFixed(2)
                                      : String(val)}
                                </div>
                              </div>
                            ))}
                        </div>
                      </div>
                    ))}
                  </div>

                  {hasCurves && (
                    <div className="space-y-2">
                      {/* Mini Metric Switcher */}
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <span className="text-[11px] font-semibold text-slate-600">时序响应曲线</span>
                        <div className="inline-flex items-center bg-slate-100 p-0.5 rounded-lg gap-0.5">
                          {(isIkExperiment
                            ? ([
                                { id: 'dual', label: '双图' },
                                { id: 'ik_error_cm', label: 'IK 误差' },
                                { id: 'com_shift_cm', label: '质心偏移' },
                                { id: 'base_z', label: '高度' },
                              ] as Array<{ id: ChartMetricView; label: string }>)
                            : ([
                                { id: 'dual', label: '双图' },
                                { id: 'tilt_deg', label: '倾角' },
                                { id: 'base_z', label: '高度' },
                                ...(hasTorqueCurve ? [{ id: 'torque_nm' as const, label: '力矩' }] : []),
                              ] as Array<{ id: ChartMetricView; label: string }>)
                          ).map((tab) => (
                            <button
                              key={tab.id}
                              type="button"
                              onClick={() => setChartMetric(tab.id)}
                              className={`px-2 py-0.5 rounded-md text-[10.5px] font-medium transition cursor-pointer ${
                                chartMetric === tab.id
                                  ? 'bg-white text-[#1D1D1F] shadow-2xs'
                                  : 'text-slate-500 hover:text-slate-800'
                              }`}
                            >
                              {tab.label}
                            </button>
                          ))}
                        </div>
                      </div>

                      {isIkExperiment ? (
                        chartMetric === 'dual' ? (
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                            <MiniChart
                              title="末端 IK 误差"
                              unit="cm"
                              labelA={abResult.variant_a.label}
                              labelB={abResult.variant_b.label}
                              points={buildCurvePoints(curvesA, curvesB, 'ik_error_cm', 'tilt_deg')}
                              clampZero
                            />
                            <MiniChart
                              title="质心偏移"
                              unit="cm"
                              labelA={abResult.variant_a.label}
                              labelB={abResult.variant_b.label}
                              points={buildCurvePoints(curvesA, curvesB, 'com_shift_cm', 'torque_nm')}
                              clampZero
                            />
                          </div>
                        ) : chartMetric === 'ik_error_cm' ? (
                          <MiniChart
                            title="末端 IK 误差"
                            unit="cm"
                            labelA={abResult.variant_a.label}
                            labelB={abResult.variant_b.label}
                            points={buildCurvePoints(curvesA, curvesB, 'ik_error_cm', 'tilt_deg')}
                            height={156}
                            clampZero
                          />
                        ) : chartMetric === 'com_shift_cm' ? (
                          <MiniChart
                            title="质心偏移"
                            unit="cm"
                            labelA={abResult.variant_a.label}
                            labelB={abResult.variant_b.label}
                            points={buildCurvePoints(curvesA, curvesB, 'com_shift_cm', 'torque_nm')}
                            height={156}
                            clampZero
                          />
                        ) : (
                          <MiniChart
                            title="质心高度变化 (Base Z)"
                            unit="m"
                            labelA={abResult.variant_a.label}
                            labelB={abResult.variant_b.label}
                            points={buildCurvePoints(curvesA, curvesB, 'base_z')}
                            height={156}
                          />
                        )
                      ) : chartMetric === 'dual' ? (
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          <MiniChart
                            title="质心高度变化 (Base Z)"
                            unit="m"
                            labelA={abResult.variant_a.label}
                            labelB={abResult.variant_b.label}
                            points={buildCurvePoints(curvesA, curvesB, 'base_z')}
                          />
                          <MiniChart
                            title="躯干倾角响应 (Tilt)"
                            unit="°"
                            labelA={abResult.variant_a.label}
                            labelB={abResult.variant_b.label}
                            points={buildCurvePoints(curvesA, curvesB, 'tilt_deg')}
                            clampZero
                          />
                        </div>
                      ) : chartMetric === 'tilt_deg' ? (
                        <MiniChart
                          title="躯干倾角响应 (Tilt)"
                          unit="°"
                          labelA={abResult.variant_a.label}
                          labelB={abResult.variant_b.label}
                          points={buildCurvePoints(curvesA, curvesB, 'tilt_deg')}
                          height={156}
                          clampZero
                        />
                      ) : chartMetric === 'torque_nm' ? (
                        <MiniChart
                          title="峰值电机力矩 (Torque)"
                          unit="Nm"
                          labelA={abResult.variant_a.label}
                          labelB={abResult.variant_b.label}
                          points={buildCurvePoints(curvesA, curvesB, 'torque_nm')}
                          height={156}
                          clampZero
                        />
                      ) : (
                        <MiniChart
                          title="质心高度变化 (Base Z)"
                          unit="m"
                          labelA={abResult.variant_a.label}
                          labelB={abResult.variant_b.label}
                          points={buildCurvePoints(curvesA, curvesB, 'base_z')}
                          height={156}
                        />
                      )}
                    </div>
                  )}

                  <div className="rounded-xl bg-slate-50 border border-slate-200/80 p-3 flex flex-wrap items-center justify-between gap-2">
                    <p className="text-xs text-slate-700 leading-relaxed flex-1">
                      <b className="text-slate-900">实验结论：</b>
                      {abResult.winner_note || abResult.engineering_takeaway || abResult.analysis}
                    </p>
                    <button
                      type="button"
                      onClick={askCoachToExplainAb}
                      className="px-3 py-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-semibold flex items-center gap-1.5 shrink-0 cursor-pointer"
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      让 MujoLab Agent 深度解析实测数据
                    </button>
                  </div>
                </div>
              ) : (
                <div className="rounded-xl bg-slate-50 border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500">
                  点击上方 <b>「运行 A/B 对照」</b>，即可一键在真实 MuJoCo 物理中自动跑完两组参数并生成对比曲线！
                </div>
              )}
            </div>

            {/* Interactive Checklist */}
            <div className="studio-card rounded-2xl p-3.5 space-y-2">
              <div className="text-xs font-bold text-slate-900">实验步骤清单</div>
              <div className="space-y-1.5">
                {activeMod.tasks.map((t, idx) => {
                  const text = typeof t === 'string' ? t : t.text;
                  const key = `${activeMod.id}::${idx}`;
                  const done = Boolean(checkedTasks[key]);
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => toggleTask(key)}
                      className={`w-full text-left px-3 py-2 rounded-xl border text-xs flex items-center gap-2.5 transition cursor-pointer ${
                        done
                          ? 'bg-emerald-50/70 border-emerald-200 text-emerald-900 line-through opacity-80'
                          : 'bg-white border-slate-200/70 text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      <CheckCircle2
                        className={`w-4 h-4 shrink-0 ${done ? 'text-emerald-600' : 'text-slate-300'}`}
                      />
                      <span>{text}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
};
