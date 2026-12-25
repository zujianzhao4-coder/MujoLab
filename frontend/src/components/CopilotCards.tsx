import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clipboard,
  ClipboardCheck,
  Compass,
  Cpu,
  ExternalLink,
  FileCode2,
  Film,
  Flame,
  Grid3X3,
  Maximize2,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  X,
  XCircle,
} from 'lucide-react';
import type { RichCardItem, Sim2RealGateCheck, ViewTab } from '@/types';

export interface CopilotCardCallbacks {
  onNavigateTab?: (tab: ViewTab) => void;
  onOpenSim2Real?: (runId: string) => void;
  onSendPrompt?: (prompt: string) => void;
}

/* =========================================================================
 * Tool -> RichCard auto-extraction helpers
 * ========================================================================= */

const TOOL_TO_CARD_TYPE: Record<string, RichCardItem['card_type']> = {
  check_sim2real_readiness: 'sim2real',
  run_dr_robustness_sweep: 'dr_sweep',
  capture_sim_filmstrip: 'filmstrip',
  propose_rl_experiment: 'rl_plan',
  compare_rl_runs: 'rl_compare',
  audit_mjcf_asset: 'mjcf_audit',
  audit_sim2sim_contract: 'sim2sim_audit',
};

export function normalizeCardType(rawType: string): RichCardItem['card_type'] {
  const s = String(rawType || '').trim().toLowerCase();
  switch (s) {
    case 'sim2real':
    case 'sim2real_readiness':
      return 'sim2real';
    case 'dr_sweep':
    case 'dr_robustness_sweep':
      return 'dr_sweep';
    case 'filmstrip':
    case 'sim_filmstrip':
      return 'filmstrip';
    case 'rl_plan':
    case 'rl_experiment_plan':
      return 'rl_plan';
    case 'rl_compare':
    case 'rl_run_comparison':
      return 'rl_compare';
    case 'mjcf_audit':
      return 'mjcf_audit';
    case 'sim2sim_audit':
    case 'sim2sim_contract_audit':
      return 'sim2sim_audit';
    case 'ab_comparison':
    case 'motion_feasibility':
      return 'ab_comparison';
    default:
      return s;
  }
}

export function normalizeToolName(raw: string): string {
  const s = String(raw || '').trim();
  for (const prefix of ['mcp__mujolab__', 'mujolab__', 'mujolab_studio__']) {
    if (s.startsWith(prefix)) return s.slice(prefix.length);
  }
  return s;
}

export function parseToolResultObject(raw: unknown): Record<string, any> | null {
  if (!raw) return null;
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed.startsWith('{')) return null;
    try {
      const parsed = JSON.parse(trimmed);
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
    } catch {
      return null;
    }
  }
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    const obj = raw as Record<string, any>;
    if (typeof obj.text === 'string' && obj.text.trim().startsWith('{')) {
      try {
        const inner = JSON.parse(obj.text);
        if (inner && typeof inner === 'object' && !Array.isArray(inner)) {
          return inner;
        }
      } catch {
        /* keep outer object */
      }
    }
    return obj;
  }
  return null;
}

export function extractRichCardFromToolResult(
  rawToolName: string,
  rawResult: unknown,
  idSeed?: string,
): RichCardItem | null {
  const tool = normalizeToolName(rawToolName);
  const cardType = TOOL_TO_CARD_TYPE[tool];
  if (!cardType) return null;
  const parsed = parseToolResultObject(rawResult);
  if (!parsed || parsed.ok === false || (parsed.error && !parsed.checks && !parsed.gates && !parsed.url)) {
    return null;
  }
  const payload = parsed.card && typeof parsed.card === 'object' ? parsed.card : parsed;
  return {
    id: idSeed || `${cardType}:${tool}:${Date.now()}`,
    card_type: cardType,
    tool,
    data: payload,
  };
}

/* =========================================================================
 * Shared formatting utilities
 * ========================================================================= */

function fmtCompactVal(val: unknown): string {
  if (val === null || val === undefined) return '—';
  if (typeof val === 'boolean') return val ? '通过' : '未通过';
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return '—';
    return Number.isInteger(val) ? String(val) : val.toFixed(2);
  }
  if (typeof val === 'string') return val || '—';
  if (Array.isArray(val)) return val.slice(0, 3).map(fmtCompactVal).join(', ');
  if (typeof val === 'object') {
    return Object.entries(val as Record<string, unknown>)
      .slice(0, 2)
      .map(([k, v]) => `${k}=${fmtCompactVal(v)}`)
      .join(' · ');
  }
  return String(val);
}

function gradeBadgeClasses(grade?: string): { box: string; bar: string } {
  switch (String(grade || '').toUpperCase()) {
    case 'A':
      return { box: 'bg-emerald-50 text-emerald-700 border-emerald-200', bar: 'bg-emerald-500' };
    case 'B':
      return { box: 'bg-blue-50 text-[#0071E3] border-blue-200', bar: 'bg-[#0071E3]' };
    case 'C':
      return { box: 'bg-amber-50 text-amber-800 border-amber-200', bar: 'bg-amber-500' };
    default:
      return { box: 'bg-rose-50 text-rose-700 border-rose-200', bar: 'bg-rose-500' };
  }
}

/* =========================================================================
 * 1. Sim2RealScorecardCard
 * ========================================================================= */

function resolveSim2RealVerdict(
  data: any,
  checks: Sim2RealGateCheck[],
): { code: 'ready' | 'conditional' | 'incomplete' | 'blocked'; label: string; pill: string } {
  const raw = String(data?.verdict || '').toLowerCase();
  let code: 'ready' | 'conditional' | 'incomplete' | 'blocked';
  if (raw === 'ready' || raw === 'conditional' || raw === 'incomplete' || raw === 'blocked') {
    code = raw;
  } else {
    const hasFail = checks.some((c) => c.status === 'fail');
    const hasFixAction = checks.some((c) => c.fix_action === 'run_eval' || c.fix_action === 'run_stress');
    const hasMissingWarn = checks.some(
      (c) =>
        c.status === 'warn' &&
        /未运行|尚未|缺失|暂无|未执行|缺少/.test(`${c.detail || ''} ${c.measured_display || ''}`),
    );
    if (hasFail) code = 'blocked';
    else if (hasFixAction || hasMissingWarn) code = 'incomplete';
    else if (data?.ready) code = 'ready';
    else code = 'conditional';
  }

  switch (code) {
    case 'ready':
      return {
        code,
        label: '可部署',
        pill: 'bg-emerald-50 text-emerald-700 border-emerald-200/90',
      };
    case 'conditional':
      return {
        code,
        label: '基本通过',
        pill: 'bg-blue-50 text-[#0071E3] border-blue-200/90',
      };
    case 'incomplete':
      return {
        code,
        label: '待完成测试',
        pill: 'bg-amber-50 text-amber-800 border-amber-200/90',
      };
    default:
      return {
        code: 'blocked',
        label: '未通过',
        pill: 'bg-rose-50 text-rose-700 border-rose-200/90',
      };
  }
}

export const Sim2RealScorecardCard: React.FC<{
  data: any;
  onOpenSim2Real?: (runId: string) => void;
  onSendPrompt?: (prompt: string) => void;
}> = ({ data, onOpenSim2Real, onSendPrompt }) => {
  const runId = String(data?.run_id || data?.policy_id || '').trim();
  const score = Math.max(0, Math.min(100, Math.round(Number(data?.score ?? 0))));
  const grade = String(data?.grade || (score >= 90 ? 'A' : score >= 75 ? 'B' : score >= 60 ? 'C' : 'F'));
  const checks: Sim2RealGateCheck[] = Array.isArray(data?.checks)
    ? data.checks
    : Array.isArray(data?.gates)
      ? data.gates
      : [];

  const verdict = resolveSim2RealVerdict(data, checks);
  const gStyle = gradeBadgeClasses(grade);
  const passCount = checks.filter((c) => c.status === 'pass').length;
  const needsEval = checks.some((c) => c.fix_action === 'run_eval');
  const needsStress =
    checks.some((c) => c.fix_action === 'run_stress') ||
    verdict.code === 'incomplete' ||
    verdict.code === 'conditional' ||
    verdict.code === 'blocked';
  const targetRobot = data?.target_robot || data?.model_id;
  const hz = data?.control_hz ?? data?.contract?.control_hz;

  return (
    <div className="w-full rounded-2xl bg-white border border-slate-200/90 shadow-2xs overflow-hidden">
      {/* Header Row */}
      <div className="px-3 py-2.5 bg-[#F6F8FB] border-b border-slate-200/70 flex items-center justify-between gap-2.5">
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className={`w-10 h-10 rounded-xl border font-mono-num text-lg font-extrabold flex items-center justify-center shrink-0 ${gStyle.box}`}
          >
            {grade}
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="text-xs font-bold text-slate-900">Sim2Real 部署检查</span>
              <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${verdict.pill}`}>
                {verdict.label}
              </span>
            </div>
            <div className="text-[10.5px] text-slate-500 font-mono-num truncate mt-0.5">
              {runId || 'policy'}
              {targetRobot ? ` · ${targetRobot}` : ''}
              {hz ? ` · ${hz}Hz` : ''}
            </div>
          </div>
        </div>
        <div className="text-right shrink-0">
          <div className="text-sm font-extrabold font-mono-num text-slate-900">
            {score}
            <span className="text-[10px] font-medium text-slate-400">/100</span>
          </div>
          {checks.length > 0 && (
            <div className="text-[10px] text-slate-500 font-mono-num">
              通过 {passCount}/{checks.length}
            </div>
          )}
        </div>
      </div>

      {/* Progress Bar */}
      <div className="h-1 bg-slate-100">
        <div className={`h-full transition-all ${gStyle.bar}`} style={{ width: `${score}%` }} />
      </div>

      {/* 7-Gate Compact Badges */}
      <div className="p-3 space-y-2.5">
        {checks.length > 0 && (
          <div className="grid grid-cols-2 gap-1.5">
            {checks.map((chk, idx) => {
              const isPass = chk.status === 'pass';
              const isWarn = chk.status === 'warn';
              const pillCls = isPass
                ? 'bg-emerald-50/70 border-emerald-200/80 text-emerald-800'
                : isWarn
                  ? 'bg-amber-50/80 border-amber-200/80 text-amber-800'
                  : 'bg-rose-50/80 border-rose-200/80 text-rose-800';
              const Icon = isPass ? CheckCircle2 : isWarn ? AlertTriangle : XCircle;
              const measuredText =
                chk.measured_display || (chk.measured !== null && chk.measured !== undefined ? fmtCompactVal(chk.measured) : '');
              return (
                <div
                  key={chk.id || idx}
                  title={`${chk.name}: ${chk.detail || measuredText}`}
                  className={`px-2 py-1.5 rounded-xl border text-[10.5px] flex items-center justify-between gap-1.5 min-w-0 ${pillCls}`}
                >
                  <span className="inline-flex items-center gap-1 min-w-0 font-medium">
                    <Icon className="w-3 h-3 shrink-0" />
                    <span className="truncate">{chk.name}</span>
                  </span>
                  {measuredText && (
                    <span className="font-mono-num text-[9.5px] opacity-80 truncate max-w-[68px] shrink-0">
                      {measuredText}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {Array.isArray(data?.recommendations) && data.recommendations.length > 0 && (
          <div className="rounded-xl bg-slate-50 border border-slate-200/60 px-2.5 py-1.5 text-[10.5px] text-slate-600 leading-relaxed">
            {String(data.recommendations[0])}
          </div>
        )}

        {/* Action Buttons */}
        <div className="flex flex-wrap items-center gap-2 pt-0.5">
          {runId && onOpenSim2Real && (
            <button
              type="button"
              onClick={() => onOpenSim2Real(runId)}
              className="flex-1 min-w-[140px] h-8 px-3 rounded-xl bg-[#0071E3] hover:bg-blue-700 text-white text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 shadow-2xs transition cursor-pointer"
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>打开部署检查与导出</span>
            </button>
          )}
          {runId && onSendPrompt && needsStress && (
            <button
              type="button"
              onClick={() =>
                onSendPrompt(
                  needsEval
                    ? `请对 ${runId} 运行仿真评估与鲁棒性测试，然后重新执行 Sim2Real 部署检查。`
                    : `请对 ${runId} 运行 8 方向抗推测试与域随机化扫描，并重新执行 Sim2Real 部署检查。`,
                )
              }
              className="h-8 px-3 rounded-xl bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 transition cursor-pointer"
            >
              <Flame className="w-3.5 h-3.5" />
              <span>运行鲁棒性测试</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

/* =========================================================================
 * 2. DRSweepHeatmapCard (2D Grid Matrix + 8-Direction Polar Push Polygon)
 * ========================================================================= */

interface GridCellView {
  survived: boolean;
  tiltDeg?: number;
  passRate?: number;
  label: string;
  tooltip: string;
}

function extractGridModel(data: any): {
  xLabel: string;
  yLabel: string;
  xValues: string[];
  yValues: string[];
  rows: GridCellView[][];
  passRatePct: number;
} | null {
  const xAxisObj = typeof data?.x_axis === 'object' && data.x_axis ? data.x_axis : null;
  const yAxisObj = typeof data?.y_axis === 'object' && data.y_axis ? data.y_axis : null;
  const xLabel = String(
    data?.axis_x ??
      data?.x_label ??
      xAxisObj?.label ??
      xAxisObj?.name ??
      data?.x_param ??
      (typeof data?.x_axis === 'string' ? data.x_axis : '摩擦系数 μ'),
  );
  const yLabel = String(
    data?.axis_y ??
      data?.y_label ??
      yAxisObj?.label ??
      yAxisObj?.name ??
      data?.y_param ??
      (typeof data?.y_axis === 'string' ? data.y_axis : '负载 / 质量倍率'),
  );

  const rawX: unknown[] =
    data?.values_x ?? data?.x_values ?? xAxisObj?.values ?? data?.friction_values ?? data?.cols ?? [];
  const rawY: unknown[] =
    data?.values_y ??
    data?.y_values ??
    yAxisObj?.values ??
    data?.mass_scales ??
    data?.kp_scales ??
    data?.rows_labels ??
    [];

  const matrix = Array.isArray(data?.grid)
    ? data.grid
    : Array.isArray(data?.matrix)
      ? data.matrix
      : null;

  const toCell = (c: any, xText: string, yText: string): GridCellView => {
    if (typeof c === 'number') {
      const survived = c >= 0.5;
      return {
        survived,
        passRate: c <= 1 ? c * 100 : c,
        label: c <= 1 ? `${Math.round(c * 100)}%` : `${c.toFixed(0)}`,
        tooltip: `${yLabel}=${yText}, ${xLabel}=${xText}: ${c}`,
      };
    }
    if (typeof c === 'boolean') {
      return {
        survived: c,
        label: c ? '✓' : '×',
        tooltip: `${yLabel}=${yText}, ${xLabel}=${xText}: ${c ? '通过' : '倒地'}`,
      };
    }
    const obj = (c && typeof c === 'object' ? c : {}) as Record<string, any>;
    const survived =
      obj.survived !== undefined
        ? Boolean(obj.survived)
        : obj.passed !== undefined
          ? Boolean(obj.passed)
          : obj.fell !== undefined
            ? !Boolean(obj.fell)
            : Number(obj.survival_rate ?? obj.pass_rate ?? 0) >= 0.5;
    const tilt =
      typeof obj.max_tilt_deg === 'number'
        ? obj.max_tilt_deg
        : typeof obj.tilt_deg === 'number'
          ? obj.tilt_deg
          : undefined;
    const rate =
      typeof obj.survival_rate === 'number'
        ? obj.survival_rate <= 1
          ? obj.survival_rate * 100
          : obj.survival_rate
        : undefined;
    const label = !survived
      ? '倒'
      : tilt !== undefined && Number.isFinite(tilt)
        ? `${tilt.toFixed(0)}°`
        : rate !== undefined
          ? `${Math.round(rate)}%`
          : '✓';
    const extraParts = [
      `${yLabel}=${yText}`,
      `${xLabel}=${xText}`,
      survived ? '站稳' : '失衡倒地',
      tilt !== undefined && Number.isFinite(tilt) ? `最大倾角 ${tilt.toFixed(1)}°` : '',
      typeof obj.survived_s === 'number' ? `存活 ${obj.survived_s.toFixed(1)}s` : '',
    ].filter(Boolean);
    return { survived, tiltDeg: tilt, passRate: rate, label, tooltip: extraParts.join(' · ') };
  };

  let rows: GridCellView[][] = [];
  let xValues = rawX.map((v) => fmtCompactVal(v));
  let yValues = rawY.map((v) => fmtCompactVal(v));

  if (matrix && matrix.length > 0 && Array.isArray(matrix[0])) {
    if (yValues.length === 0) yValues = matrix.map((_: any, i: number) => `R${i + 1}`);
    if (xValues.length === 0) xValues = matrix[0].map((_: any, i: number) => `C${i + 1}`);
    rows = matrix.map((row: any[], ri: number) =>
      row.map((cell: any, ci: number) => toCell(cell, xValues[ci] ?? `${ci}`, yValues[ri] ?? `${ri}`)),
    );
  } else {
    const flat: any[] = Array.isArray(data?.cells)
      ? data.cells
      : Array.isArray(data?.results)
        ? data.results
        : [];
    if (flat.length === 0) return null;
    const xKeys: string[] = [];
    const yKeys: string[] = [];
    const map = new Map<string, any>();
    for (const item of flat) {
      const xv = fmtCompactVal(item.x_val ?? item.x ?? item.friction ?? item.friction_mu ?? item.x_idx ?? 0);
      const yv = fmtCompactVal(item.y_val ?? item.y ?? item.mass_scale ?? item.kp_scale ?? item.payload_kg ?? item.y_idx ?? 0);
      if (!xKeys.includes(xv)) xKeys.push(xv);
      if (!yKeys.includes(yv)) yKeys.push(yv);
      map.set(`${yv}::${xv}`, item);
    }
    if (xValues.length === 0) xValues = xKeys;
    if (yValues.length === 0) yValues = yKeys;
    rows = yValues.map((yv) =>
      xValues.map((xv) => toCell(map.get(`${yv}::${xv}`) ?? { survived: false }, xv, yv)),
    );
  }

  let total = 0;
  let passed = 0;
  for (const r of rows) {
    for (const c of r) {
      total += 1;
      if (c.survived) passed += 1;
    }
  }
  const rawRate = data?.pass_rate_pct ?? data?.pass_rate ?? data?.summary?.pass_rate;
  const passRatePct =
    typeof rawRate === 'number' && Number.isFinite(rawRate)
      ? Math.round(rawRate <= 1 ? rawRate * 100 : rawRate)
      : total > 0
        ? Math.round((passed / total) * 100)
        : 0;

  return { xLabel, yLabel, xValues, yValues, rows, passRatePct };
}

interface PolarPoint {
  angleDeg: number;
  label: string;
  forceN: number;
}

const DEFAULT_DIR_LABELS: Record<number, string> = {
  0: '0° 前',
  45: '45°',
  90: '90° 左',
  135: '135°',
  180: '180° 后',
  225: '225°',
  270: '270° 右',
  315: '315°',
};

function extractPolarPoints(data: any): PolarPoint[] {
  const arr = Array.isArray(data?.directions)
    ? data.directions
    : Array.isArray(data?.polar)
      ? data.polar
      : Array.isArray(data?.angles)
        ? data.angles
        : Array.isArray(data?.results)
          ? data.results
          : null;

  if (arr && arr.length > 0) {
    return arr
      .map((item: any, i: number) => {
        const deg = Number(item.angle_deg ?? item.azimuth_deg ?? item.angle ?? i * (360 / arr.length));
        const force = Number(
          item.max_survived_n ??
            item.max_survived_force_n ??
            item.max_force_n ??
            item.survived_force_n ??
            item.max_push_n ??
            item.force_n ??
            0,
        );
        const normDeg = ((Math.round(deg) % 360) + 360) % 360;
        const label = String(item.label ?? item.direction ?? DEFAULT_DIR_LABELS[normDeg] ?? `${normDeg}°`);
        return {
          angleDeg: Number.isFinite(deg) ? deg : i * 45,
          label,
          forceN: Number.isFinite(force) ? Math.max(0, force) : 0,
        };
      })
      .sort((a: PolarPoint, b: PolarPoint) => a.angleDeg - b.angleDeg);
  }

  const dict = data?.polar_forces ?? data?.max_force_by_angle;
  if (dict && typeof dict === 'object' && !Array.isArray(dict)) {
    return Object.entries(dict)
      .map(([k, v]) => {
        const deg = Number(k);
        const force = Number(v);
        const normDeg = ((Math.round(deg) % 360) + 360) % 360;
        return {
          angleDeg: Number.isFinite(deg) ? deg : 0,
          label: DEFAULT_DIR_LABELS[normDeg] ?? `${normDeg}°`,
          forceN: Number.isFinite(force) ? Math.max(0, force) : 0,
        };
      })
      .sort((a, b) => a.angleDeg - b.angleDeg);
  }
  return [];
}

export const DRSweepHeatmapCard: React.FC<{ data: any }> = ({ data }) => {
  const mode = useMemo<'grid' | 'polar_push'>(() => {
    const m = String(data?.mode || '').toLowerCase();
    if (m === 'polar_push' || m === 'polar') return 'polar_push';
    if (m === 'grid' || m === 'matrix') return 'grid';
    if (data?.directions || data?.polar || data?.polar_forces || data?.max_force_by_angle) return 'polar_push';
    return 'grid';
  }, [data]);

  const runId = String(data?.run_id || data?.policy_id || data?.model_id || '').trim();

  if (mode === 'polar_push') {
    const pts = extractPolarPoints(data);
    const maxForce = pts.reduce((m, p) => Math.max(m, p.forceN), 0);
    const minPt = pts.reduce<PolarPoint | null>(
      (best, p) => (!best || p.forceN < best.forceN ? p : best),
      null,
    );
    const meanForce =
      typeof data?.mean_max_force_n === 'number' && Number.isFinite(data.mean_max_force_n)
        ? data.mean_max_force_n
        : pts.length > 0
          ? pts.reduce((acc, p) => acc + p.forceN, 0) / pts.length
          : 0;
    const levelsMax =
      Array.isArray(data?.force_levels_n) && data.force_levels_n.length > 0
        ? Math.max(...data.force_levels_n.map((n: any) => Number(n) || 0))
        : 0;
    const scaleMax = Math.max(
      20,
      Number(data?.max_tested_force_n ?? data?.scale_max_n ?? levelsMax) || Math.ceil((maxForce || 100) / 20) * 20,
    );

    const cx = 125;
    const cy = 108;
    const maxR = 72;

    const polyPoints = pts
      .map((p) => {
        const rad = ((p.angleDeg - 90) * Math.PI) / 180;
        const r = (Math.min(p.forceN, scaleMax) / scaleMax) * maxR;
        return `${(cx + r * Math.cos(rad)).toFixed(1)},${(cy + r * Math.sin(rad)).toFixed(1)}`;
      })
      .join(' ');

    return (
      <div className="w-full rounded-2xl bg-white border border-slate-200/90 shadow-2xs overflow-hidden">
        <div className="px-3 py-2 bg-[#F6F8FB] border-b border-slate-200/70 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Compass className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
            <span className="text-xs font-bold text-slate-900 truncate">8 方向抗推极坐标包络</span>
          </div>
          {runId && (
            <span className="px-2 py-0.5 rounded-md bg-white border border-slate-200 text-[10px] font-mono-num text-slate-600 truncate max-w-[130px]">
              {runId}
            </span>
          )}
        </div>

        <div className="p-3 space-y-2">
          {pts.length >= 3 ? (
            <div className="flex justify-center">
              <svg viewBox="0 0 250 216" className="w-full max-w-[260px] h-auto">
                {[0.25, 0.5, 0.75, 1.0].map((frac) => (
                  <g key={frac}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r={maxR * frac}
                      fill="none"
                      stroke="#E2E8F0"
                      strokeDasharray={frac === 1 ? undefined : '2 2'}
                      strokeWidth={1}
                    />
                    {frac === 0.5 || frac === 1 ? (
                      <text
                        x={cx + 3}
                        y={cy - maxR * frac + 9}
                        fontSize="8"
                        fill="#94A3B8"
                        fontFamily="ui-monospace, SFMono-Regular, monospace"
                      >
                        {Math.round(scaleMax * frac)}N
                      </text>
                    ) : null}
                  </g>
                ))}

                {/* Radial spokes & direction labels */}
                {pts.map((p) => {
                  const rad = ((p.angleDeg - 90) * Math.PI) / 180;
                  const x2 = cx + maxR * Math.cos(rad);
                  const y2 = cy + maxR * Math.sin(rad);
                  const lx = cx + (maxR + 18) * Math.cos(rad);
                  const ly = cy + (maxR + 15) * Math.sin(rad);
                  return (
                    <g key={`spoke-${p.angleDeg}`}>
                      <line x1={cx} y1={cy} x2={x2} y2={y2} stroke="#E2E8F0" strokeWidth={1} />
                      <text
                        x={lx}
                        y={ly + 3}
                        textAnchor="middle"
                        fontSize="8.5"
                        fontWeight="600"
                        fill="#475569"
                      >
                        {p.label}
                      </text>
                    </g>
                  );
                })}

                {/* Push-recovery envelope polygon */}
                <polygon
                  points={polyPoints}
                  fill="rgba(37, 99, 235, 0.16)"
                  stroke="#2563EB"
                  strokeWidth={2}
                  strokeLinejoin="round"
                />

                {/* Vertices + force values */}
                {pts.map((p) => {
                  const rad = ((p.angleDeg - 90) * Math.PI) / 180;
                  const r = (Math.min(p.forceN, scaleMax) / scaleMax) * maxR;
                  const vx = cx + r * Math.cos(rad);
                  const vy = cy + r * Math.sin(rad);
                  const isWeakest = minPt && p.angleDeg === minPt.angleDeg;
                  return (
                    <g key={`pt-${p.angleDeg}`}>
                      <circle
                        cx={vx}
                        cy={vy}
                        r={isWeakest ? 4 : 3}
                        fill={isWeakest ? '#E11D48' : '#2563EB'}
                        stroke="#FFFFFF"
                        strokeWidth={1.2}
                      >
                        <title>{`${p.label}: 最大抗推 ${p.forceN.toFixed(0)} N`}</title>
                      </circle>
                    </g>
                  );
                })}
              </svg>
            </div>
          ) : (
            <div className="text-[11px] text-slate-500 text-center py-4">暂无有效极坐标推力数据</div>
          )}

          {/* Per-angle concise chips */}
          {pts.length > 0 && (
            <div className="grid grid-cols-4 gap-1 text-[10px]">
              {pts.map((p) => {
                const isWeak = minPt && p.angleDeg === minPt.angleDeg;
                return (
                  <div
                    key={`chip-${p.angleDeg}`}
                    className={`px-1.5 py-1 rounded-lg border text-center font-mono-num ${
                      isWeak
                        ? 'bg-rose-50 border-rose-200 text-rose-700 font-semibold'
                        : 'bg-slate-50 border-slate-200/70 text-slate-700'
                    }`}
                  >
                    <div className="text-[9px] text-slate-400 truncate">{p.label}</div>
                    <div>{Math.round(p.forceN)}N</div>
                  </div>
                );
              })}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-1.5 pt-1 border-t border-slate-100 text-[10.5px] font-mono-num">
            <span className="text-slate-600">
              均值 <b className="text-slate-900">{meanForce.toFixed(0)}N</b> · 峰值{' '}
              <b className="text-blue-700">{maxForce.toFixed(0)}N</b>
            </span>
            {minPt && (
              <span className="text-rose-700 font-semibold">
                最弱: {minPt.label} ({Math.round(minPt.forceN)}N)
              </span>
            )}
          </div>
        </div>
      </div>
    );
  }

  // 2D Grid Heatmap Mode
  const grid = extractGridModel(data);
  if (!grid) {
    return (
      <div className="w-full rounded-2xl bg-white border border-slate-200/90 p-3 text-xs text-slate-500">
        域随机化扫描已完成（未解析到矩阵单元格数据）。
      </div>
    );
  }

  return (
    <div className="w-full rounded-2xl bg-white border border-slate-200/90 shadow-2xs overflow-hidden">
      <div className="px-3 py-2 bg-[#F6F8FB] border-b border-slate-200/70 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Grid3X3 className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
          <span className="text-xs font-bold text-slate-900 truncate">域随机化 2D 鲁棒性矩阵</span>
        </div>
        <span
          className={`px-2 py-0.5 rounded-full text-[10px] font-mono-num font-semibold border shrink-0 ${
            grid.passRatePct >= 80
              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
              : grid.passRatePct >= 50
                ? 'bg-amber-50 text-amber-800 border-amber-200'
                : 'bg-rose-50 text-rose-700 border-rose-200'
          }`}
        >
          通过率 {grid.passRatePct}%
        </span>
      </div>

      <div className="p-3 space-y-2">
        <div className="flex items-center justify-between text-[10px] text-slate-500">
          <span>
            纵轴: <b className="text-slate-700">{grid.yLabel}</b> · 横轴:{' '}
            <b className="text-slate-700">{grid.xLabel}</b>
          </span>
          {runId && <span className="font-mono-num text-slate-400 truncate max-w-[110px]">{runId}</span>}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-1 text-[10px] font-mono-num">
            <tbody>
              {grid.rows.map((row, ri) => (
                <tr key={ri}>
                  <td className="pr-1.5 text-right text-slate-500 font-semibold whitespace-nowrap">
                    {grid.yValues[ri] ?? ri}
                  </td>
                  {row.map((cell, ci) => {
                    const cls = !cell.survived
                      ? 'bg-rose-100/90 text-rose-800 border-rose-200'
                      : cell.tiltDeg !== undefined && cell.tiltDeg > 15
                        ? 'bg-amber-100/90 text-amber-900 border-amber-200'
                        : 'bg-emerald-100/90 text-emerald-800 border-emerald-200';
                    return (
                      <td
                        key={ci}
                        title={cell.tooltip}
                        className={`px-1.5 py-1.5 rounded-lg border text-center font-semibold ${cls}`}
                      >
                        {cell.label}
                      </td>
                    );
                  })}
                </tr>
              ))}
              <tr>
                <td />
                {grid.xValues.map((xv, ci) => (
                  <td key={ci} className="pt-0.5 text-center text-slate-500 font-semibold">
                    {xv}
                  </td>
                ))}
              </tr>
            </tbody>
          </table>
        </div>

        {data?.failure_boundary_summary && (
          <div className="rounded-xl bg-slate-50 border border-slate-200/60 px-2.5 py-1.5 text-[10.5px] text-slate-600 leading-relaxed">
            {String(data.failure_boundary_summary)}
          </div>
        )}

        <div className="flex items-center justify-between text-[10px] text-slate-500 pt-1 border-t border-slate-100">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-xs bg-emerald-400" />
              稳定通过
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-xs bg-amber-400" />
              偏斜预警
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-xs bg-rose-400" />
              失衡倒地
            </span>
          </div>
          <span>悬停格点查看详情</span>
        </div>
      </div>
    </div>
  );
};

/* =========================================================================
 * 3. FilmstripCard (Multi-Frame Diagnostic Image + Failure Tags + Telemetry)
 * ========================================================================= */

function failureTagClass(tag: string): string {
  const low = tag.toLowerCase();
  if (low.includes('ok') || low.includes('stable') || low.includes('pass')) {
    return 'bg-emerald-50 text-emerald-700 border-emerald-200';
  }
  if (low.includes('fell') || low.includes('self_contact') || low.includes('collision') || low.includes('nan')) {
    return 'bg-rose-50 text-rose-700 border-rose-200';
  }
  return 'bg-amber-50 text-amber-800 border-amber-200';
}

export const FilmstripCard: React.FC<{ data: any }> = ({ data }) => {
  const [zoomed, setZoomed] = useState(false);
  const [imgErr, setImgErr] = useState(false);

  const imgMime = String(data?.image_mime || 'image/png');
  const imgUrl =
    data?.url ||
    data?.image_url ||
    data?.filmstrip_url ||
    (data?.image_b64 ? `data:${imgMime};base64,${data.image_b64}` : '');
  const tags: string[] = Array.isArray(data?.failure_tags)
    ? data.failure_tags.map(String)
    : Array.isArray(data?.tags)
      ? data.tags.map(String)
      : [];
  const frames: any[] = Array.isArray(data?.frame_metrics)
    ? data.frame_metrics
    : Array.isArray(data?.frames)
      ? data.frames
      : Array.isArray(data?.frame_telemetry)
        ? data.frame_telemetry
        : [];
  const titleLabel = String(data?.title || data?.model_id || '多帧物理诊断序列');

  return (
    <div className="w-full rounded-2xl bg-white border border-slate-200/90 shadow-2xs overflow-hidden">
      <div className="px-3 py-2 bg-[#F6F8FB] border-b border-slate-200/70 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Film className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
          <span className="text-xs font-bold text-slate-900 truncate">{titleLabel}</span>
        </div>
        {imgUrl && !imgErr && (
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => setZoomed(true)}
              className="px-1.5 py-0.5 rounded-md bg-white hover:bg-slate-100 border border-slate-200 text-[10px] text-slate-600 inline-flex items-center gap-1 cursor-pointer"
              title="放大诊断胶片"
            >
              <Maximize2 className="w-2.5 h-2.5" />
              <span>放大</span>
            </button>
            <a
              href={imgUrl}
              target="_blank"
              rel="noreferrer"
              className="p-1 rounded-md bg-white hover:bg-slate-100 border border-slate-200 text-slate-500"
              title="在新标签页打开原图"
            >
              <ExternalLink className="w-2.5 h-2.5" />
            </a>
          </div>
        )}
      </div>

      <div className="p-3 space-y-2.5">
        {imgUrl && !imgErr ? (
          <img
            src={imgUrl}
            alt="多帧物理诊断胶片"
            onClick={() => setZoomed(true)}
            onError={() => setImgErr(true)}
            className="w-full rounded-xl border border-slate-200/80 bg-slate-50 object-contain cursor-zoom-in"
          />
        ) : (
          <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50 py-5 text-center text-[11px] text-slate-400">
            诊断帧图像暂不可用
          </div>
        )}

        {/* Failure / Diagnostic Tag Pills */}
        {tags.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {tags.map((tag, i) => (
              <span
                key={`${tag}-${i}`}
                className={`px-2 py-0.5 rounded-full text-[10px] font-mono-num font-semibold border ${failureTagClass(tag)}`}
              >
                {tag}
              </span>
            ))}
          </div>
        )}

        {/* Per-Frame Telemetry Badges */}
        {frames.length > 0 && (
          <div className="grid grid-cols-2 gap-1.5">
            {frames.slice(0, 8).map((fr, idx) => {
              const tVal = fr.t ?? fr.t_s ?? fr.time_s ?? fr.sim_time;
              const tilt = fr.tilt_deg;
              const baseZ = fr.base_z;
              const selfCol = fr.self_collision_count ?? fr.self_collisions ?? 0;
              const fell = Boolean(fr.fell);
              return (
                <div
                  key={idx}
                  className={`px-2 py-1 rounded-lg border text-[10px] font-mono-num flex items-center justify-between gap-1 ${
                    fell
                      ? 'bg-rose-50/70 border-rose-200 text-rose-800'
                      : selfCol > 0
                        ? 'bg-amber-50/70 border-amber-200 text-amber-800'
                        : 'bg-slate-50 border-slate-200/70 text-slate-700'
                  }`}
                >
                  <span className="font-semibold text-slate-500">
                    {typeof tVal === 'number' ? `t=${tVal.toFixed(2)}s` : `#${idx + 1}`}
                  </span>
                  <span className="truncate">
                    {typeof tilt === 'number' ? `${tilt.toFixed(1)}°` : ''}
                    {typeof baseZ === 'number' ? ` · z=${baseZ.toFixed(2)}m` : ''}
                    {fell ? ' · 倒' : selfCol > 0 ? ` · 碰${selfCol}` : ''}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Lightbox Preview */}
      {zoomed && imgUrl && (
        <div
          className="fixed inset-0 z-[70] bg-slate-900/70 backdrop-blur-xs flex items-center justify-center p-4"
          onClick={() => setZoomed(false)}
        >
          <div
            className="relative max-w-5xl w-full bg-white rounded-2xl p-3 shadow-2xl border border-slate-200"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-2 mb-2 border-b border-slate-100">
              <span className="text-xs font-bold text-slate-800">{titleLabel}</span>
              <button
                type="button"
                onClick={() => setZoomed(false)}
                className="w-7 h-7 rounded-lg hover:bg-slate-100 flex items-center justify-center text-slate-500 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <img src={imgUrl} alt="诊断胶片大图" className="w-full max-h-[78vh] object-contain rounded-xl bg-slate-50" />
          </div>
        </div>
      )}
    </div>
  );
};

/* =========================================================================
 * 4. RLPlanOrCompareCard (Eureka Reward Diffs OR Multi-Run Comparison)
 * ========================================================================= */

interface RewardDiffEntry {
  key: string;
  oldVal?: number | string;
  newVal: number | string;
  reason?: string;
}

function extractRewardDiffs(data: any): RewardDiffEntry[] {
  const entries: RewardDiffEntry[] = [];
  const rawDiff = data?.reward_diff ?? data?.overrides_diff;
  const notesMap: Record<string, string> = {};
  if (Array.isArray(data?.reward_notes)) {
    for (const n of data.reward_notes) {
      if (n?.key && n?.reason) notesMap[String(n.key)] = String(n.reason);
    }
  } else if (data?.reward_notes && typeof data.reward_notes === 'object') {
    for (const [k, v] of Object.entries(data.reward_notes)) {
      notesMap[k] = String(v);
    }
  }

  if (Array.isArray(rawDiff)) {
    for (const item of rawDiff) {
      if (!item?.key) continue;
      entries.push({
        key: String(item.key),
        oldVal: item.old ?? item.before ?? item.baseline,
        newVal: item.new ?? item.after ?? item.value ?? '—',
        reason: item.reason ?? notesMap[String(item.key)],
      });
    }
    return entries;
  }

  const overrides: Record<string, any> =
    data?.reward_overrides ?? data?.train_config?.reward_overrides ?? {};
  const baseline: Record<string, any> =
    data?.baseline_reward_config ?? data?.base_reward_config ?? data?.old_rewards ?? {};

  for (const [k, v] of Object.entries(overrides)) {
    if (v === undefined || v === null) continue;
    entries.push({
      key: k,
      oldVal: baseline[k],
      newVal: typeof v === 'number' || typeof v === 'string' ? v : fmtCompactVal(v),
      reason: notesMap[k],
    });
  }
  return entries;
}

export const RLPlanOrCompareCard: React.FC<{
  data: any;
  cardType?: string;
  onNavigateTab?: (tab: ViewTab) => void;
}> = ({ data, cardType, onNavigateTab }) => {
  const compareRows: any[] = Array.isArray(data?.runs)
    ? data.runs
    : Array.isArray(data?.rows)
      ? data.rows
      : Array.isArray(data?.comparison)
        ? data.comparison
        : [];
  const isCompare = cardType === 'rl_compare' || (cardType !== 'rl_plan' && compareRows.length > 0);

  if (isCompare) {
    const winnerId = String(data?.winner ?? data?.best_run_id ?? data?.recommended_run_id ?? '');
    const rewardDiffObj =
      data?.reward_config_diff && typeof data.reward_config_diff === 'object'
        ? (data.reward_config_diff as Record<string, Record<string, unknown>>)
        : null;
    const rewardDiffEntries: Array<[string, Record<string, unknown>]> = rewardDiffObj
      ? Object.entries(rewardDiffObj).slice(0, 6)
      : Array.isArray(data?.changed_weights)
        ? (data.changed_weights as Array<{ key?: string; values?: Record<string, unknown> }>)
            .filter((item) => item && typeof item.key === 'string')
            .slice(0, 6)
            .map((item) => [String(item.key), (item.values ?? {}) as Record<string, unknown>])
        : [];
    const hasSim2RealCol = compareRows.some((r) => r?.sim2real?.score !== undefined && r?.sim2real?.score !== null);

    return (
      <div className="w-full rounded-2xl bg-white border border-slate-200/90 shadow-2xs overflow-hidden">
        <div className="px-3 py-2 bg-[#F6F8FB] border-b border-slate-200/70 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Activity className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
            <span className="text-xs font-bold text-slate-900 truncate">多轮 RL 运行指标对比</span>
          </div>
          <span className="text-[10px] font-mono-num text-slate-500 shrink-0">
            {compareRows.length} 个策略
          </span>
        </div>

        <div className="p-3 space-y-2.5">
          {compareRows.length > 0 ? (
            <div className="rounded-xl border border-slate-200/80 overflow-x-auto">
              <table className="w-full text-[10.5px]">
                <thead>
                  <tr className="bg-slate-50 text-slate-500 text-left">
                    <th className="px-2 py-1.5 font-semibold">Run ID</th>
                    <th className="px-2 py-1.5 font-semibold text-right">
                      {hasSim2RealCol ? '部署评分' : '存活'}
                    </th>
                    <th className="px-2 py-1.5 font-semibold text-right">倾角</th>
                    <th className="px-2 py-1.5 font-semibold text-right">
                      {hasSim2RealCol ? '鲁棒/抗推' : '抗推'}
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono-num">
                  {compareRows.slice(0, 6).map((row, idx) => {
                    const rid = String(row.run_id ?? row.policy_id ?? row.name ?? `run_${idx + 1}`);
                    const isBest = Boolean(winnerId && rid === winnerId);
                    const s2rScore = row.sim2real?.score;
                    const s2rGrade = row.sim2real?.grade;
                    const s2s = row.sim2sim ?? row.sim2sim_eval;
                    const survSec = row.survived_sec ?? row.unperturbed?.survived_sec ?? s2s?.survived_sec;
                    const survBool = s2s?.survived ?? s2s?.survived_full;
                    const tilt =
                      row.mean_tilt_deg ??
                      row.max_tilt_deg ??
                      row.unperturbed?.mean_tilt_deg ??
                      s2s?.mean_tilt_deg ??
                      s2s?.max_tilt_deg;
                    const push = row.max_survived_push_n ?? row.push_n ?? s2s?.max_survived_push_n;
                    const stressScore = row.stress_test?.readiness_score ?? row.stress?.readiness_score;
                    return (
                      <tr key={rid} className={isBest ? 'bg-emerald-50/50' : ''}>
                        <td className="px-2 py-1.5 font-sans font-semibold text-slate-800 max-w-[130px] truncate">
                          <span className="inline-flex items-center gap-1">
                            {isBest && (
                              <span className="px-1 py-0.2 rounded bg-emerald-100 text-emerald-700 text-[9px] font-bold">
                                优
                              </span>
                            )}
                            <span className="truncate">{rid}</span>
                          </span>
                        </td>
                        <td className="px-2 py-1.5 text-right text-slate-700">
                          {hasSim2RealCol && typeof s2rScore === 'number'
                            ? `${Math.round(s2rScore)}${s2rGrade ? ` (${s2rGrade})` : ''}`
                            : typeof survSec === 'number'
                              ? `${survSec.toFixed(1)}s`
                              : typeof survBool === 'boolean'
                                ? survBool
                                  ? '稳定'
                                  : '跌倒'
                                : '—'}
                        </td>
                        <td className="px-2 py-1.5 text-right text-slate-700">
                          {typeof tilt === 'number' ? `${tilt.toFixed(1)}°` : '—'}
                        </td>
                        <td className="px-2 py-1.5 text-right text-blue-700 font-semibold">
                          {typeof push === 'number'
                            ? `${Math.round(push)}N`
                            : typeof stressScore === 'number'
                              ? `${Math.round(stressScore)}分`
                              : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-[11px] text-slate-500">暂无可对比的运行记录。</div>
          )}

          {rewardDiffEntries.length > 0 && (
            <div className="space-y-1">
              <div className="text-[10px] font-semibold text-slate-500">关键奖励权重差异</div>
              <div className="flex flex-wrap gap-1">
                {rewardDiffEntries.map(([k, valMap]) => (
                  <span
                    key={k}
                    className="px-2 py-0.5 rounded-lg bg-slate-50 border border-slate-200/80 text-[10px] font-mono-num text-slate-700"
                  >
                    {k}:{' '}
                    {Object.values(valMap || {})
                      .map((v) => fmtCompactVal(v))
                      .join(' → ')}
                  </span>
                ))}
              </div>
            </div>
          )}

          {(data?.summary || data?.conclusion) && (
            <div className="rounded-xl bg-slate-50 border border-slate-200/60 px-2.5 py-1.5 text-[10.5px] text-slate-600 leading-relaxed">
              {String(data.summary || data.conclusion)}
            </div>
          )}

          {onNavigateTab && (
            <button
              type="button"
              onClick={() => onNavigateTab('rl_lab')}
              className="w-full h-8 px-3 rounded-xl bg-[#0071E3] hover:bg-blue-700 text-white text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 transition cursor-pointer"
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>前往 RL 训练台</span>
              <ArrowRight className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>
    );
  }

  // Eureka RL Experiment Plan Card
  const task = String(data?.task ?? data?.train_config?.task ?? 'walk');
  const policyId = String(data?.policy_id ?? data?.train_config?.policy_id ?? '');
  const gpu = data?.gpu ?? data?.train_config?.gpu;
  const iterations = data?.iterations ?? data?.train_config?.iterations;
  const numEnvs = data?.num_envs ?? data?.train_config?.num_envs;
  const diffs = extractRewardDiffs(data);
  const note = data?.explanation_zh || data?.rationale || data?.summary;

  return (
    <div className="w-full rounded-2xl bg-white border border-slate-200/90 shadow-2xs overflow-hidden">
      <div className="px-3 py-2 bg-[#F6F8FB] border-b border-slate-200/70 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Sliders className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
          <span className="text-xs font-bold text-slate-900 truncate">Eureka RL 奖励与实验方案</span>
        </div>
        <span className="px-2 py-0.5 rounded-full bg-blue-50 text-[#0071E3] border border-blue-200/80 text-[10px] font-mono-num font-semibold shrink-0">
          {task}
        </span>
      </div>

      <div className="p-3 space-y-2.5">
        {/* Config summary pills */}
        <div className="flex flex-wrap gap-1.5 text-[10px] font-mono-num">
          {policyId && (
            <span className="px-2 py-0.5 rounded-lg bg-slate-100 text-slate-700 font-semibold">
              {policyId}
            </span>
          )}
          {gpu && <span className="px-2 py-0.5 rounded-lg bg-slate-100 text-slate-600">GPU {gpu}</span>}
          {iterations && (
            <span className="px-2 py-0.5 rounded-lg bg-slate-100 text-slate-600">{iterations} iters</span>
          )}
          {numEnvs && (
            <span className="px-2 py-0.5 rounded-lg bg-slate-100 text-slate-600">{numEnvs} envs</span>
          )}
        </div>

        {/* Reward override diff badges (old -> new) */}
        {diffs.length > 0 && (
          <div className="space-y-1">
            <div className="text-[10px] font-semibold text-slate-500">奖励权重调整</div>
            <div className="flex flex-wrap gap-1.5">
              {diffs.slice(0, 10).map((d) => (
                <div
                  key={d.key}
                  title={d.reason || d.key}
                  className="px-2 py-1 rounded-lg bg-blue-50/60 border border-blue-200/80 text-[10.5px] font-mono-num flex items-center gap-1"
                >
                  <span className="text-slate-600 font-medium">{d.key}</span>
                  {d.oldVal !== undefined ? (
                    <>
                      <span className="text-slate-400 line-through">{fmtCompactVal(d.oldVal)}</span>
                      <ArrowRight className="w-2.5 h-2.5 text-blue-500 shrink-0" />
                      <span className="text-blue-700 font-bold">{fmtCompactVal(d.newVal)}</span>
                    </>
                  ) : (
                    <span className="text-blue-700 font-bold">= {fmtCompactVal(d.newVal)}</span>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {note && (
          <div className="rounded-xl bg-slate-50 border border-slate-200/60 px-2.5 py-1.5 text-[10.5px] text-slate-600 leading-relaxed line-clamp-3">
            {String(note)}
          </div>
        )}

        {onNavigateTab && (
          <button
            type="button"
            onClick={() => onNavigateTab('rl_lab')}
            className="w-full h-8 px-3 rounded-xl bg-[#0071E3] hover:bg-blue-700 text-white text-[11px] font-semibold inline-flex items-center justify-center gap-1.5 transition cursor-pointer"
          >
            <Cpu className="w-3.5 h-3.5" />
            <span>前往 RL 训练台</span>
            <ArrowRight className="w-3 h-3" />
          </button>
        )}
      </div>
    </div>
  );
};

/* =========================================================================
 * 5. AuditCard (MJCF Asset Audit + Sim2Sim Contract Audit + Copyable XML)
 * ========================================================================= */

function extractExcludeXml(data: any): string {
  const direct =
    data?.suggested_excludes_xml ||
    data?.exclude_xml ||
    data?.contact_exclude_xml ||
    data?.xml_snippet ||
    data?.suggested_xml ||
    data?.fix_xml;
  if (typeof direct === 'string' && direct.trim()) return direct.trim();

  const pairs = Array.isArray(data?.exclude_pairs)
    ? data.exclude_pairs
    : Array.isArray(data?.suggested_excludes)
      ? data.suggested_excludes
      : null;
  if (pairs && pairs.length > 0) {
    const lines = pairs
      .map((p: any) => {
        if (Array.isArray(p) && p.length >= 2) {
          return `  <exclude body1="${p[0]}" body2="${p[1]}" />`;
        }
        if (p && typeof p === 'object' && p.body1 && p.body2) {
          return `  <exclude body1="${p.body1}" body2="${p.body2}" />`;
        }
        return null;
      })
      .filter(Boolean);
    if (lines.length > 0) {
      return `<contact>\n${lines.join('\n')}\n</contact>`;
    }
  }
  return '';
}

export const AuditCard: React.FC<{
  data: any;
  cardType?: 'mjcf_audit' | 'sim2sim_audit' | string;
}> = ({ data, cardType }) => {
  const [copiedXml, setCopiedXml] = useState(false);

  const isSim2Sim = cardType === 'sim2sim_audit';
  const title = isSim2Sim ? 'Sim2Sim 契约对齐审计' : 'MJCF 模型资产审计';
  const targetId = String(data?.run_id || data?.policy_id || data?.model_id || '').trim();
  const hasScore = typeof data?.score === 'number' && Number.isFinite(data.score);
  const score = hasScore ? Math.max(0, Math.min(100, Math.round(data.score))) : null;
  const grade = data?.grade ? String(data.grade) : null;

  const rawRows: any[] = Array.isArray(data?.checks)
    ? data.checks
    : Array.isArray(data?.findings)
      ? data.findings
      : Array.isArray(data?.issues)
        ? data.issues
        : Array.isArray(data?.items)
          ? data.items
          : [];

  const xmlSnippet = extractExcludeXml(data);

  const handleCopyXml = () => {
    if (!xmlSnippet) return;
    navigator.clipboard?.writeText(xmlSnippet).then(
      () => {
        setCopiedXml(true);
        window.setTimeout(() => setCopiedXml(false), 1600);
      },
      () => {},
    );
  };

  const gStyle = grade ? gradeBadgeClasses(grade) : null;

  return (
    <div className="w-full rounded-2xl bg-white border border-slate-200/90 shadow-2xs overflow-hidden">
      <div className="px-3 py-2 bg-[#F6F8FB] border-b border-slate-200/70 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          {isSim2Sim ? (
            <ShieldAlert className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
          ) : (
            <FileCode2 className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
          )}
          <span className="text-xs font-bold text-slate-900 truncate">{title}</span>
          {targetId && (
            <span className="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-[10px] font-mono-num text-slate-500 truncate max-w-[110px]">
              {targetId}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {score !== null && (
            <span className="text-[11px] font-mono-num font-bold text-slate-800">{score}/100</span>
          )}
          {grade && gStyle && (
            <span className={`px-1.5 py-0.5 rounded-md border text-[10px] font-mono-num font-bold ${gStyle.box}`}>
              {grade}
            </span>
          )}
        </div>
      </div>

      <div className="p-3 space-y-2.5">
        {rawRows.length > 0 && (
          <div className="space-y-1.5">
            {rawRows.slice(0, 8).map((row, idx) => {
              const st = String(row.status ?? row.severity ?? 'pass').toLowerCase();
              const isPass = st === 'pass' || st === 'ok' || st === 'info';
              const isWarn = st === 'warn' || st === 'warning' || st === 'medium';
              const Icon = isPass ? CheckCircle2 : isWarn ? AlertTriangle : XCircle;
              const tone = isPass
                ? 'text-emerald-600'
                : isWarn
                  ? 'text-amber-600'
                  : 'text-rose-600';
              const name = String(row.name ?? row.title ?? row.id ?? row.code ?? `检查项 ${idx + 1}`);
              const detail = String(row.detail ?? row.message ?? row.measured_display ?? '');
              return (
                <div
                  key={idx}
                  className="px-2.5 py-1.5 rounded-xl bg-slate-50/80 border border-slate-200/70 flex items-start gap-2 text-[11px]"
                >
                  <Icon className={`w-3.5 h-3.5 mt-0.5 shrink-0 ${tone}`} />
                  <div className="min-w-0 flex-1">
                    <div className="font-semibold text-slate-800 leading-snug">{name}</div>
                    {detail && <div className="text-[10.5px] text-slate-500 leading-snug mt-0.5">{detail}</div>}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {xmlSnippet && (
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] font-semibold text-slate-600">
                建议补丁（&lt;contact&gt;&lt;exclude&gt;）
              </span>
              <button
                type="button"
                onClick={handleCopyXml}
                className="px-2 py-0.5 rounded-md bg-blue-50 hover:bg-blue-100 text-[#0071E3] text-[10px] font-semibold inline-flex items-center gap-1 transition cursor-pointer"
              >
                {copiedXml ? <ClipboardCheck className="w-3 h-3 text-emerald-600" /> : <Clipboard className="w-3 h-3" />}
                <span>{copiedXml ? '已复制 XML' : '复制 XML'}</span>
              </button>
            </div>
            <pre className="p-2.5 rounded-xl bg-slate-900 text-slate-100 text-[10px] font-mono leading-relaxed overflow-x-auto max-h-40 select-all">
              {xmlSnippet}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
};

/* =========================================================================
 * Unified RichCard Dispatcher
 * ========================================================================= */

export const CopilotRichCard: React.FC<{
  card: RichCardItem;
  callbacks?: CopilotCardCallbacks;
}> = ({ card, callbacks }) => {
  const normType = normalizeCardType(card.card_type);
  switch (normType) {
    case 'sim2real':
      return (
        <Sim2RealScorecardCard
          data={card.data}
          onOpenSim2Real={callbacks?.onOpenSim2Real}
          onSendPrompt={callbacks?.onSendPrompt}
        />
      );
    case 'dr_sweep':
      return <DRSweepHeatmapCard data={card.data} />;
    case 'filmstrip':
      return <FilmstripCard data={card.data} />;
    case 'rl_plan':
    case 'rl_compare':
      return (
        <RLPlanOrCompareCard
          data={card.data}
          cardType={normType}
          onNavigateTab={callbacks?.onNavigateTab}
        />
      );
    case 'mjcf_audit':
    case 'sim2sim_audit':
      return <AuditCard data={card.data} cardType={normType} />;
    default:
      return null;
  }
};
