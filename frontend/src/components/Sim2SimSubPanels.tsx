import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Loader2,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react';
import type { PolicyEnvironment, PolicyStressReport, PolicyTelemetryHistory } from '@/types';

/* ---------------------------------------------------------------------------
 * 0. Compact 2D Virtual Joystick Pad (Apple-HIG 112×112 touch/pointer pad)
 * -------------------------------------------------------------------------*/

interface VirtualJoystickPadProps {
  vx: number;
  vy: number;
  disabled?: boolean;
  onChange: (vx: number, vy: number, immediate?: boolean) => void;
}

const PAD_SIZE = 112;
const PAD_CENTER = PAD_SIZE / 2;
const PUCK_MAX_R = 36;

export const VirtualJoystickPad: React.FC<VirtualJoystickPadProps> = ({
  vx,
  vy,
  disabled = false,
  onChange,
}) => {
  const padRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const lastEmitRef = useRef(0);
  const [dragging, setDragging] = useState(false);
  const [dragVisual, setDragVisual] = useState<{ x: number; y: number; vx: number; vy: number } | null>(null);

  const computeAndEmit = (clientX: number, clientY: number, forceImmediate: boolean) => {
    const el = padRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    let dx = clientX - cx;
    let dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > PUCK_MAX_R) {
      const scale = PUCK_MAX_R / dist;
      dx *= scale;
      dy *= scale;
    }
    const nx = dx / PUCK_MAX_R; // +1 right, -1 left
    const ny = dy / PUCK_MAX_R; // -1 up (forward), +1 down (backward)

    const rawVx = ny <= 0 ? -ny * 1.0 : -ny * 0.5;
    const rawVy = -nx * 0.45;
    const nextVx = Math.round(Math.max(-0.5, Math.min(1.0, rawVx)) * 100) / 100;
    const nextVy = Math.round(Math.max(-0.45, Math.min(0.45, rawVy)) * 100) / 100;

    setDragVisual({ x: dx, y: dy, vx: nextVx, vy: nextVy });

    const now = performance.now();
    if (forceImmediate || now - lastEmitRef.current >= 45) {
      lastEmitRef.current = now;
      onChange(nextVx, nextVy, true);
    }
  };

  // Map current (vx, vy) back into puck offset so sliders/WASD/presets reflect on pad
  let dispNx = Math.max(-1, Math.min(1, -vy / 0.45));
  let dispNy = vx >= 0 ? -Math.min(1, vx / 1.0) : Math.min(1, -vx / 0.5);
  const dispNorm = Math.hypot(dispNx, dispNy);
  if (dispNorm > 1) {
    dispNx /= dispNorm;
    dispNy /= dispNorm;
  }
  const puckX = dragVisual ? dragVisual.x : dispNx * PUCK_MAX_R;
  const puckY = dragVisual ? dragVisual.y : dispNy * PUCK_MAX_R;
  const shownVx = dragVisual ? dragVisual.vx : vx;
  const shownVy = dragVisual ? dragVisual.vy : vy;
  const isActive = dragging || Math.hypot(shownVx, shownVy) > 0.02;

  const releaseToZero = () => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    setDragging(false);
    setDragVisual(null);
    lastEmitRef.current = performance.now();
    onChange(0, 0, true);
  };

  return (
    <div className="flex flex-col items-center gap-1.5 shrink-0 select-none">
      <div
        ref={padRef}
        role="slider"
        aria-label="二维速度虚拟摇杆"
        aria-valuetext={`vx ${vx.toFixed(2)}, vy ${vy.toFixed(2)}`}
        onPointerDown={(e) => {
          if (disabled) return;
          e.preventDefault();
          draggingRef.current = true;
          setDragging(true);
          e.currentTarget.setPointerCapture(e.pointerId);
          computeAndEmit(e.clientX, e.clientY, true);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current || disabled) return;
          computeAndEmit(e.clientX, e.clientY, false);
        }}
        onPointerUp={releaseToZero}
        onPointerCancel={releaseToZero}
        className={`relative w-[112px] h-[112px] rounded-full bg-white border border-slate-200/90 shadow-[inset_0_1px_3px_rgba(15,23,42,0.06)] touch-none ${
          disabled ? 'opacity-45 cursor-not-allowed' : dragging ? 'cursor-grabbing border-[#0071E3]/50' : 'cursor-grab'
        }`}
      >
        {/* Crosshair, subtle concentric ring, and active vector */}
        <svg viewBox="0 0 112 112" className="absolute inset-0 w-full h-full pointer-events-none">
          <circle cx={PAD_CENTER} cy={PAD_CENTER} r={PUCK_MAX_R} fill="none" stroke="#E2E8F0" strokeWidth="1" strokeDasharray="3 3" />
          <line x1={PAD_CENTER} y1="14" x2={PAD_CENTER} y2="98" stroke="#E2E8F0" strokeWidth="1" />
          <line x1="14" y1={PAD_CENTER} x2="98" y2={PAD_CENTER} stroke="#E2E8F0" strokeWidth="1" />
          {isActive && (
            <line
              x1={PAD_CENTER}
              y1={PAD_CENTER}
              x2={PAD_CENTER + puckX}
              y2={PAD_CENTER + puckY}
              stroke="#0071E3"
              strokeOpacity="0.45"
              strokeWidth="2"
              strokeLinecap="round"
            />
          )}
          <circle cx={PAD_CENTER} cy={PAD_CENTER} r="2.2" fill="#CBD5E1" />
        </svg>

        {/* Crisp axis labels */}
        <span className="absolute top-1.5 left-1/2 -translate-x-1/2 text-[9px] font-semibold text-slate-500 pointer-events-none">
          前
        </span>
        <span className="absolute bottom-1.5 left-1/2 -translate-x-1/2 text-[9px] font-semibold text-slate-500 pointer-events-none">
          后
        </span>
        <span className="absolute left-2 top-1/2 -translate-y-1/2 text-[9px] font-semibold text-slate-500 pointer-events-none">
          左
        </span>
        <span className="absolute right-2 top-1/2 -translate-y-1/2 text-[9px] font-semibold text-slate-500 pointer-events-none">
          右
        </span>

        {/* Active Apple-Blue Puck */}
        <div
          className={`absolute top-1/2 left-1/2 w-7 h-7 -ml-3.5 -mt-3.5 rounded-full pointer-events-none flex items-center justify-center ${
            dragging ? 'transition-none' : 'transition-transform duration-150 ease-out'
          } ${
            isActive
              ? 'bg-[#0071E3] shadow-[0_2px_10px_rgba(0,113,227,0.36)] ring-4 ring-[#0071E3]/15'
              : 'bg-[#0071E3]/90 shadow-xs ring-2 ring-blue-100'
          }`}
          style={{ transform: `translate3d(${puckX.toFixed(1)}px, ${puckY.toFixed(1)}px, 0)` }}
        >
          <span className="w-2 h-2 rounded-full bg-white/90" />
        </div>
      </div>

      <div className="flex items-center justify-center gap-1.5 text-[10px] font-mono-num text-slate-500">
        <span>
          vx <strong className="font-semibold text-[#1D1D1F]">{shownVx >= 0 ? '+' : ''}{shownVx.toFixed(2)}</strong>
        </span>
        <span className="text-slate-300">·</span>
        <span>
          vy <strong className="font-semibold text-[#1D1D1F]">{shownVy >= 0 ? '+' : ''}{shownVy.toFixed(2)}</strong>
        </span>
      </div>
    </div>
  );
};

/* ---------------------------------------------------------------------------
 * 1. Compact Live Engineering Waveform Sparklines (4-up SVG)
 * -------------------------------------------------------------------------*/

interface SparklineCardProps {
  label: string;
  unit: string;
  values: number[];
  color: string;
  fixedMin?: number;
  fixedMax?: number;
  decimals?: number;
}

const SparklineCard: React.FC<SparklineCardProps> = ({
  label,
  unit,
  values,
  color,
  fixedMin,
  fixedMax,
  decimals = 1,
}) => {
  const recent = values.slice(-90);
  const latest = recent.length > 0 ? recent[recent.length - 1] : 0;
  let path = '';
  if (recent.length >= 2) {
    const lo = fixedMin !== undefined ? fixedMin : Math.min(...recent);
    const hi = fixedMax !== undefined ? fixedMax : Math.max(...recent);
    const span = Math.max(hi - lo, 1e-4);
    path = recent
      .map((v, i) => {
        const x = (i / (recent.length - 1)) * 100;
        const y = 26 - ((Math.max(lo, Math.min(hi, v)) - lo) / span) * 22;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }

  return (
    <div className="rounded-xl bg-[#F5F7FA] border border-slate-200/70 px-2.5 py-2 space-y-1 min-w-0">
      <div className="flex items-baseline justify-between gap-1">
        <span className="text-[10px] text-slate-500 truncate">{label}</span>
        <span className="text-[11px] font-mono-num font-semibold text-[#1D1D1F] shrink-0">
          {latest.toFixed(decimals)}
          <span className="text-[9.5px] font-normal text-slate-400 ml-0.5">{unit}</span>
        </span>
      </div>
      <svg viewBox="0 0 100 28" className="w-full h-7 overflow-visible" preserveAspectRatio="none">
        {path ? (
          <path d={path} fill="none" stroke={color} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        ) : (
          <line x1="0" y1="15" x2="100" y2="15" stroke="#CBD5E1" strokeWidth="1" strokeDasharray="3 3" />
        )}
      </svg>
    </div>
  );
};

export const PolicySparklines: React.FC<{ history?: PolicyTelemetryHistory }> = ({ history }) => (
  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
    <SparklineCard
      label="质心高度"
      unit="m"
      values={history?.base_z ?? []}
      color="#0071E3"
      fixedMin={0.4}
      fixedMax={1.1}
      decimals={2}
    />
    <SparklineCard
      label="躯干倾角"
      unit="°"
      values={history?.tilt_deg ?? []}
      color="#D97706"
      fixedMin={0}
      fixedMax={35}
      decimals={1}
    />
    <SparklineCard
      label="力矩 RMS"
      unit="Nm"
      values={history?.torque_rms ?? []}
      color="#7C3AED"
      fixedMin={0}
      decimals={1}
    />
    <SparklineCard
      label="足底总 GRF"
      unit="N"
      values={history?.grf_total ?? []}
      color="#059669"
      fixedMin={0}
      decimals={0}
    />
  </div>
);

/* ---------------------------------------------------------------------------
 * 2. Live Sim2Real Physics Environment Panel
 * -------------------------------------------------------------------------*/

const SURFACE_PRESETS = [
  { id: 'asphalt', label: '柏油', mu: '0.9' },
  { id: 'rubber', label: '橡胶', mu: '1.4' },
  { id: 'wet_tile', label: '湿砖', mu: '0.3' },
  { id: 'ice', label: '冰面', mu: '0.08' },
];

const GRAVITY_PRESETS = [
  { id: 'earth', label: '地球', g: '-9.81' },
  { id: 'mars', label: '火星', g: '-3.72' },
  { id: 'moon', label: '月球', g: '-1.62' },
  { id: 'heavy', label: '超重', g: '-12.0' },
];

const DELAY_OPTIONS = [
  { steps: 0, label: '0ms' },
  { steps: 1, label: '20ms' },
  { steps: 2, label: '40ms' },
];

interface PolicyEnvPanelProps {
  env: PolicyEnvironment;
  disabled: boolean;
  onPatch: (patch: Record<string, unknown>) => void;
}

export const PolicyEnvPanel: React.FC<PolicyEnvPanelProps> = ({ env, disabled, onPatch }) => (
  <div className="space-y-3">
    {/* Surface & Gravity Presets */}
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px]">
          <span className="text-slate-500">地面摩擦 μ</span>
          <span className="font-mono-num font-semibold text-[#1D1D1F]">{env.friction_mu.toFixed(2)}</span>
        </div>
        <div className="grid grid-cols-4 gap-1">
          {SURFACE_PRESETS.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={disabled}
              onClick={() => onPatch({ surface_preset: s.id })}
              className={`py-1 rounded-lg text-[10.5px] font-medium border transition cursor-pointer disabled:opacity-40 ${
                env.surface_preset === s.id
                  ? 'bg-[#1D1D1F] text-white border-[#1D1D1F]'
                  : 'bg-white text-slate-600 hover:text-[#1D1D1F] border-slate-200/75'
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px]">
          <span className="text-slate-500">重力场</span>
          <span className="font-mono-num font-semibold text-[#1D1D1F]">{env.gravity_z.toFixed(2)}</span>
        </div>
        <div className="grid grid-cols-4 gap-1">
          {GRAVITY_PRESETS.map((g) => (
            <button
              key={g.id}
              type="button"
              disabled={disabled}
              onClick={() => onPatch({ gravity_preset: g.id })}
              className={`py-1 rounded-lg text-[10.5px] font-medium border transition cursor-pointer disabled:opacity-40 ${
                env.gravity_preset === g.id
                  ? 'bg-[#1D1D1F] text-white border-[#1D1D1F]'
                  : 'bg-white text-slate-600 hover:text-[#1D1D1F] border-slate-200/75'
              }`}
            >
              {g.label}
            </button>
          ))}
        </div>
      </div>
    </div>

    {/* Physical Load & Wind Sliders */}
    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
      <label className="space-y-1">
        <div className="flex justify-between text-[11px]">
          <span className="text-slate-500">躯干负重</span>
          <span className="font-mono-num font-semibold text-[#1D1D1F]">+{env.payload_kg.toFixed(0)} kg</span>
        </div>
        <input
          type="range"
          min={0}
          max={15}
          step={1}
          disabled={disabled}
          value={env.payload_kg}
          onChange={(e) => onPatch({ payload_kg: parseFloat(e.target.value) })}
          className="studio-slider w-full"
        />
      </label>

      <label className="space-y-1">
        <div className="flex justify-between text-[11px]">
          <span className="text-slate-500">持续横风</span>
          <span className="font-mono-num font-semibold text-[#1D1D1F]">{env.wind_n.toFixed(0)} N</span>
        </div>
        <input
          type="range"
          min={0}
          max={60}
          step={5}
          disabled={disabled}
          value={env.wind_n}
          onChange={(e) => onPatch({ wind_n: parseFloat(e.target.value) })}
          className="studio-slider w-full"
        />
      </label>

      <label className="space-y-1">
        <div className="flex justify-between text-[11px]">
          <span className="text-slate-500">伺服 Kp 缩放</span>
          <span className="font-mono-num font-semibold text-[#1D1D1F]">{env.kp_scale.toFixed(2)}×</span>
        </div>
        <input
          type="range"
          min={0.6}
          max={1.4}
          step={0.05}
          disabled={disabled}
          value={env.kp_scale}
          onChange={(e) => onPatch({ kp_scale: parseFloat(e.target.value) })}
          className="studio-slider w-full"
        />
      </label>
    </div>

    {/* Hardware Gap: Latency + Sensor Noise (balanced 2-col) + Reset */}
    <div className="pt-1.5 border-t border-slate-200/70 space-y-2">
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 items-center">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] text-slate-500 shrink-0">通信延迟</span>
          <div className="inline-flex bg-white border border-slate-200/75 rounded-lg p-0.5 gap-0.5">
            {DELAY_OPTIONS.map((opt) => (
              <button
                key={opt.steps}
                type="button"
                disabled={disabled}
                onClick={() => onPatch({ action_delay_steps: opt.steps })}
                className={`px-2 py-0.5 rounded-md text-[10.5px] font-mono-num font-medium transition cursor-pointer disabled:opacity-40 ${
                  env.action_delay_steps === opt.steps
                    ? 'bg-[#0071E3] text-white'
                    : 'text-slate-600 hover:text-[#1D1D1F]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <label className="space-y-1 min-w-0">
          <div className="flex justify-between text-[11px]">
            <span className="text-slate-500">IMU 噪声</span>
            <span className="font-mono-num font-semibold text-[#1D1D1F]">
              {env.obs_noise_scale.toFixed(1)}×
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.25}
            disabled={disabled}
            value={env.obs_noise_scale}
            onChange={(e) => onPatch({ obs_noise_scale: parseFloat(e.target.value) })}
            className="studio-slider w-full"
          />
        </label>
      </div>

      <div className="flex justify-end">
        <button
          type="button"
          disabled={disabled}
          onClick={() => onPatch({ reset_defaults: true })}
          className="h-7 px-2.5 rounded-lg bg-white hover:bg-slate-100 border border-slate-200/80 text-[11px] font-medium text-slate-600 inline-flex items-center gap-1 transition cursor-pointer disabled:opacity-40"
        >
          <RotateCcw className="w-3 h-3" />
          <span>恢复标称</span>
        </button>
      </div>
    </div>
  </div>
);

/* ---------------------------------------------------------------------------
 * 3. Automated 5-Scenario Sim2Real QA Stress Suite Panel
 * -------------------------------------------------------------------------*/

interface PolicyStressPanelProps {
  policyId: string;
  running: boolean;
  report: PolicyStressReport | null;
  onRun: () => void;
  onOptimizeBottlenecks?: (report: PolicyStressReport) => void;
}

export const PolicyStressPanel: React.FC<PolicyStressPanelProps> = ({
  policyId,
  running,
  report,
  onRun,
  onOptimizeBottlenecks,
}) => {
  const handleDownloadJson = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${report.policy_id}_sim2real_qa.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const verdictStyle =
    report?.verdict === 'READY'
      ? 'bg-emerald-50 text-emerald-700 border-emerald-200/80'
      : report?.verdict === 'CONDITIONAL'
        ? 'bg-amber-50 text-amber-800 border-amber-200/80'
        : 'bg-rose-50 text-rose-700 border-rose-200/80';

  const verdictLabel =
    report?.verdict === 'READY'
      ? '可部署'
      : report?.verdict === 'CONDITIONAL'
        ? '基本通过'
        : '未通过';

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-[11px] text-slate-500">
          独立隔离仿真：标称 · 100N 侧推 · 湿砖 · +8kg 负重 · +20ms 延迟
        </div>
        <div className="flex items-center gap-1.5">
          {report && (
            <button
              type="button"
              onClick={handleDownloadJson}
              className="h-7.5 px-2.5 rounded-lg bg-white hover:bg-slate-100 border border-slate-200/80 text-[11px] font-medium text-slate-700 inline-flex items-center gap-1 transition cursor-pointer"
            >
              <Download className="w-3 h-3 text-slate-500" />
              <span>QA JSON</span>
            </button>
          )}
          <button
            type="button"
            disabled={!policyId || running}
            onClick={onRun}
            className="h-7.5 px-3 rounded-lg bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-[11px] font-medium inline-flex items-center gap-1.5 transition cursor-pointer"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ShieldCheck className="w-3.5 h-3.5" />}
            <span>{running ? '正在运行鲁棒性测试…' : '运行鲁棒性测试'}</span>
          </button>
        </div>
      </div>

      {report && (
        <div className="rounded-xl bg-white border border-slate-200/80 p-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-base font-mono-num font-bold text-[#1D1D1F]">
                {report.readiness_score.toFixed(1)}
                <span className="text-[11px] font-normal text-slate-400"> /100</span>
              </span>
              <span className={`px-2 py-0.5 rounded-full border text-[10.5px] font-medium ${verdictStyle}`}>
                {verdictLabel}
              </span>
            </div>
            <span className="text-[11px] font-mono-num text-slate-500">
              {report.passed_count}/{report.total_count} 项通过
            </span>
          </div>

          <div className="divide-y divide-slate-100">
            {report.scenarios.map((sc) => (
              <div key={sc.id} className="py-1 flex items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-1.5 min-w-0">
                  {sc.passed ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                  ) : (
                    <XCircle className="w-3.5 h-3.5 text-rose-500 shrink-0" />
                  )}
                  <span className="font-medium text-[#1D1D1F] truncate">{sc.label}</span>
                </div>
                <div className="flex items-center gap-2 font-mono-num text-[10.5px] text-slate-500 shrink-0">
                  <span>{sc.survived_s.toFixed(1)}s</span>
                  <span className={sc.max_tilt_deg > 25 ? 'text-rose-600 font-semibold' : ''}>
                    {sc.max_tilt_deg.toFixed(1)}°
                  </span>
                  <span className={sc.mean_slip_mm_s > 150 ? 'text-amber-600 font-semibold' : ''}>
                    {Math.round(sc.mean_slip_mm_s)}mm/s
                  </span>
                </div>
              </div>
            ))}
          </div>

          {report.bottlenecks.length > 0 && (
            <div className="rounded-lg bg-amber-50/80 border border-amber-200/70 px-2.5 py-2 space-y-1">
              {report.bottlenecks.map((b, i) => (
                <div key={i} className="flex items-start gap-1.5 text-[11px] text-amber-900">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
                  <span>{b}</span>
                </div>
              ))}
            </div>
          )}

          {onOptimizeBottlenecks && (report.bottlenecks.length > 0 || report.verdict !== 'READY') && (
            <div className="pt-1 border-t border-slate-100">
              <button
                type="button"
                onClick={() => onOptimizeBottlenecks(report)}
                className="w-full h-8 px-3 rounded-xl bg-blue-50 hover:bg-blue-100/80 border border-blue-200/75 text-[#0071E3] text-[11.5px] font-medium inline-flex items-center justify-center gap-1.5 transition cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5 shrink-0" />
                <span>用 AI 针对短板生成下一代方案</span>
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
