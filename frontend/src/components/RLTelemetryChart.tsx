import React, { useId, useMemo, useRef, useState } from 'react';
import type { RLTelemetryPoint } from '@/types';

export interface TelemetrySeriesSpec {
  label: string;
  unit?: string;
  color: string;
  accessor: (p: RLTelemetryPoint, index: number, all: RLTelemetryPoint[]) => number | null | undefined;
  format?: (v: number) => string;
  clampZero?: boolean;
  referenceValue?: number;
  referenceLabel?: string;
}

interface RLTelemetryChartProps {
  title: string;
  unitHint?: string;
  points: RLTelemetryPoint[];
  seriesA: TelemetrySeriesSpec;
  seriesB?: TelemetrySeriesSpec;
  height?: number;
  independentY?: boolean;
  smooth?: boolean;
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

function defaultFmt(v: number): string {
  const abs = Math.abs(v);
  if (abs === 0) return '0';
  if (abs < 0.001) return v.toExponential(1);
  if (abs < 0.1) return v.toFixed(4);
  if (abs < 10) return v.toFixed(2);
  if (abs < 100) return v.toFixed(1);
  return v.toFixed(0);
}

function boundsOf(values: number[], clampZero = false, refVal?: number): [number, number] {
  const all = isNum(refVal) ? [...values, refVal] : values;
  if (!all.length) return [0, 1];
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  const pad = Math.abs(hi - lo) < 1e-9 ? Math.max(Math.abs(hi) * 0.2, 0.05) : (hi - lo) * 0.12;
  lo -= pad;
  hi += pad;
  if (clampZero || Math.min(...all) >= 0) lo = Math.max(0, lo);
  return [lo, hi];
}

function buildCurve(coords: Array<[number, number]>, smooth: boolean): string {
  if (coords.length < 2) return '';
  if (!smooth || coords.length === 2 || coords.length > 160) {
    return coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  }
  const n = coords.length;
  const dx = Array.from({ length: n - 1 }, (_, i) => Math.max(coords[i + 1][0] - coords[i][0], 1e-6));
  const sl = Array.from({ length: n - 1 }, (_, i) => (coords[i + 1][1] - coords[i][1]) / dx[i]);
  const m = new Array<number>(n);
  m[0] = sl[0];
  m[n - 1] = sl[n - 2];
  for (let i = 1; i < n - 1; i++) m[i] = sl[i - 1] * sl[i] <= 0 ? 0 : (sl[i - 1] + sl[i]) * 0.5;
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(sl[i]) < 1e-9) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const a = m[i] / sl[i];
      const b = m[i + 1] / sl[i];
      const h = Math.hypot(a, b);
      if (h > 3) {
        m[i] = (3 / h) * a * sl[i];
        m[i + 1] = (3 / h) * b * sl[i];
      }
    }
  }
  let d = `M${coords[0][0].toFixed(1)},${coords[0][1].toFixed(1)}`;
  for (let i = 0; i < n - 1; i++) {
    const s = dx[i] / 3;
    d += ` C${(coords[i][0] + s).toFixed(1)},${(coords[i][1] + m[i] * s).toFixed(1)} ${(coords[i + 1][0] - s).toFixed(1)},${(coords[i + 1][1] - m[i + 1] * s).toFixed(1)} ${coords[i + 1][0].toFixed(1)},${coords[i + 1][1].toFixed(1)}`;
  }
  return d;
}

export const RLTelemetryChart: React.FC<RLTelemetryChartProps> = ({
  title,
  unitHint,
  points,
  seriesA,
  seriesB,
  height = 150,
  independentY = true,
  smooth = true,
}) => {
  const gradId = useId().replace(/:/g, '');
  const plotRef = useRef<HTMLDivElement | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const fmtA = seriesA.format ?? defaultFmt;
  const fmtB = seriesB?.format ?? defaultFmt;

  const parsed = useMemo(() => {
    const byIter = new Map<number, RLTelemetryPoint>();
    for (const p of points) {
      if (isNum(p.iter)) byIter.set(p.iter, p);
    }
    const valid = Array.from(byIter.values()).sort((a, b) => a.iter - b.iter);
    const valsA: Array<number | undefined> = [];
    const valsB: Array<number | undefined> = [];
    const finA: number[] = [];
    const finB: number[] = [];

    for (let i = 0; i < valid.length; i++) {
      const a = seriesA.accessor(valid[i], i, valid);
      valsA.push(isNum(a) ? a : undefined);
      if (isNum(a)) finA.push(a);
      if (seriesB) {
        const b = seriesB.accessor(valid[i], i, valid);
        valsB.push(isNum(b) ? b : undefined);
        if (isNum(b)) finB.push(b);
      }
    }

    const shared =
      !independentY && seriesB
        ? boundsOf([...finA, ...finB], Boolean(seriesA.clampZero && seriesB.clampZero), seriesA.referenceValue)
        : null;
    const boundsA = shared ?? boundsOf(finA, seriesA.clampZero, seriesA.referenceValue);
    const boundsB = shared ?? (seriesB ? boundsOf(finB, seriesB.clampZero, seriesB.referenceValue) : [0, 1] as [number, number]);
    const minX = valid.length ? valid[0].iter : 0;
    const maxX = valid.length ? Math.max(valid[valid.length - 1].iter, minX + 1) : 1;

    return {
      valid,
      valsA,
      valsB,
      boundsA,
      boundsB,
      minX,
      maxX,
      hasA: finA.length >= 2,
      hasB: finB.length >= 2,
      latestA: finA.length ? finA[finA.length - 1] : undefined,
      latestB: finB.length ? finB[finB.length - 1] : undefined,
    };
  }, [points, seriesA, seriesB, independentY]);

  const { valid, valsA, valsB, boundsA, boundsB, minX, maxX, hasA, hasB, latestA, latestB } = parsed;
  const W = 400;
  const H = 140;
  const padX = 4;
  const padY = 8;

  const sx = (iter: number) => padX + ((iter - minX) / Math.max(maxX - minX, 1)) * (W - padX * 2);
  const sy = (v: number, b: [number, number]) => padY + (1 - (v - b[0]) / Math.max(b[1] - b[0], 1e-9)) * (H - padY * 2);

  const toPaths = (vals: Array<number | undefined>, b: [number, number]) => {
    const coords: Array<[number, number]> = [];
    for (let i = 0; i < valid.length; i++) {
      if (isNum(vals[i])) coords.push([sx(valid[i].iter), sy(vals[i] as number, b)]);
    }
    if (coords.length < 2) return { line: '', area: '' };
    const line = buildCurve(coords, smooth);
    const area = `${line} L${coords[coords.length - 1][0].toFixed(1)},${(H - padY).toFixed(1)} L${coords[0][0].toFixed(1)},${(H - padY).toFixed(1)} Z`;
    return { line, area };
  };

  const pathA = toPaths(valsA, boundsA);
  const pathB = seriesB && hasB ? toPaths(valsB, boundsB) : { line: '', area: '' };

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!plotRef.current || valid.length < 2) return;
    const rect = plotRef.current.getBoundingClientRect();
    const targetIter = minX + Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1))) * (maxX - minX);
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < valid.length; i++) {
      const d = Math.abs(valid[i].iter - targetIter);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    setHoverIdx(best);
  };

  const hovered = hoverIdx !== null && valid[hoverIdx] ? valid[hoverIdx] : null;
  const hoverX = hovered ? (sx(hovered.iter) / W) * 100 : 0;
  const hoverValA = hoverIdx !== null ? valsA[hoverIdx] : undefined;
  const hoverValB = hoverIdx !== null ? valsB[hoverIdx] : undefined;
  const hoverYA = isNum(hoverValA) ? (sy(hoverValA, boundsA) / H) * 100 : null;
  const hoverYB = isNum(hoverValB) ? (sy(hoverValB, boundsB) / H) * 100 : null;
  const yTicksA = [boundsA[1], (boundsA[0] + boundsA[1]) / 2, boundsA[0]];
  const yTicksB = [boundsB[1], (boundsB[0] + boundsB[1]) / 2, boundsB[0]];
  const xTicks = valid.length >= 2 ? [valid[0].iter, Math.round((minX + maxX) * 0.5), valid[valid.length - 1].iter] : [];

  return (
    <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] p-4 flex flex-col gap-3 hover:border-slate-300/80 transition-colors">
      {/* Row 1 + Row 2 Header: zero ellipsis truncation */}
      <div className="space-y-1.5">
        <div className="flex items-baseline justify-between gap-2">
          <h4 className="text-[13px] font-semibold tracking-tight text-[#1D1D1F] leading-snug">{title}</h4>
          {unitHint && <span className="text-[11px] text-slate-400 shrink-0">{unitHint}</span>}
        </div>
        <div className="flex items-center gap-x-4 gap-y-1 flex-wrap text-[11px]">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: seriesA.color }} />
            <span className="text-slate-500">{seriesA.label}</span>
            <span className="font-mono-num font-semibold text-[#1D1D1F]">
              {isNum(latestA) ? `${fmtA(latestA)}${seriesA.unit ?? ''}` : '—'}
            </span>
          </span>
          {seriesB && (hasB || isNum(latestB)) && (
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: seriesB.color }} />
              <span className="text-slate-500">{seriesB.label}</span>
              <span className="font-mono-num font-semibold text-[#1D1D1F]">
                {isNum(latestB) ? `${fmtB(latestB)}${seriesB.unit ?? ''}` : '—'}
              </span>
            </span>
          )}
        </div>
      </div>

      {!hasA && !hasB ? (
        <div
          className="rounded-xl bg-[#F5F7FA] border border-dashed border-slate-200/90 flex items-center justify-center text-xs text-slate-400 px-4"
          style={{ height }}
        >
          {valid.length === 1 ? `已记录第 ${valid[0].iter} 轮，等待下一采样点` : '暂无训练曲线数据'}
        </div>
      ) : (
        <div className="flex items-stretch gap-1.5 select-none" style={{ height }}>
          {hasA && (
            <div className="w-10 shrink-0 flex flex-col justify-between pb-4 text-right text-[10px] font-mono-num leading-none">
              {yTicksA.map((v, i) => (
                <span key={i} style={{ color: seriesA.color }} className="opacity-75">
                  {fmtA(v)}
                </span>
              ))}
            </div>
          )}

          <div className="flex-1 min-w-0 min-h-0 flex flex-col">
            <div
              ref={plotRef}
              onMouseMove={handleMove}
              onMouseLeave={() => setHoverIdx(null)}
              className="relative flex-1 min-h-0 w-full cursor-crosshair rounded-xl bg-[#FAFBFD] border border-slate-100 overflow-visible"
            >
              <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="absolute inset-0 w-full h-full block rounded-xl overflow-hidden">
                <defs>
                  <linearGradient id={`g-${gradId}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={seriesA.color} stopOpacity="0.14" />
                    <stop offset="100%" stopColor={seriesA.color} stopOpacity="0" />
                  </linearGradient>
                </defs>
                {[0, 0.5, 1].map((f) => (
                  <line
                    key={f}
                    x1={padX}
                    y1={padY + f * (H - padY * 2)}
                    x2={W - padX}
                    y2={padY + f * (H - padY * 2)}
                    stroke="#E5E9F0"
                    strokeDasharray="3 3"
                    strokeWidth="1"
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                {hasA && isNum(seriesA.referenceValue) && (
                  <line
                    x1={padX}
                    y1={sy(seriesA.referenceValue, boundsA)}
                    x2={W - padX}
                    y2={sy(seriesA.referenceValue, boundsA)}
                    stroke="#94A3B8"
                    strokeDasharray="4 3"
                    strokeWidth="1"
                    vectorEffect="non-scaling-stroke"
                  />
                )}
                {pathA.area && <path d={pathA.area} fill={`url(#g-${gradId})`} />}
                {pathB.line && (
                  <path d={pathB.line} fill="none" stroke={seriesB!.color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" strokeOpacity="0.88" vectorEffect="non-scaling-stroke" />
                )}
                {pathA.line && (
                  <path d={pathA.line} fill="none" stroke={seriesA.color} strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
                )}
              </svg>

              {hasA && isNum(seriesA.referenceValue) && seriesA.referenceLabel && (
                <div
                  className="pointer-events-none absolute right-1.5 text-[9px] font-mono-num text-slate-400 bg-white/90 px-1 rounded"
                  style={{ top: `${Math.max(4, Math.min(84, (sy(seriesA.referenceValue, boundsA) / H) * 100 - 9))}%` }}
                >
                  {seriesA.referenceLabel}
                </div>
              )}

              {hovered && (
                <>
                  <div className="pointer-events-none absolute top-0 bottom-0 border-l border-dashed border-slate-400/75" style={{ left: `${hoverX}%` }} />
                  {hasA && hoverYA !== null && (
                    <div className="pointer-events-none absolute w-2.5 h-2.5 -ml-[5px] -mt-[5px] rounded-full bg-white border-2" style={{ left: `${hoverX}%`, top: `${hoverYA}%`, borderColor: seriesA.color }} />
                  )}
                  {hoverYB !== null && seriesB && (
                    <div className="pointer-events-none absolute w-2.5 h-2.5 -ml-[5px] -mt-[5px] rounded-full bg-white border-2" style={{ left: `${hoverX}%`, top: `${hoverYB}%`, borderColor: seriesB.color }} />
                  )}
                  <div
                    className="pointer-events-none absolute top-1.5 z-20 studio-glass rounded-xl px-2.5 py-1.5 text-[10px] shadow-md min-w-[120px] font-mono-num space-y-0.5"
                    style={hoverX > 56 ? { right: `${Math.max(2, 100 - hoverX + 2)}%` } : { left: `${Math.min(70, hoverX + 2)}%` }}
                  >
                    <div className="flex justify-between gap-2 text-slate-400 border-b border-slate-200/70 pb-1 mb-1">
                      <span className="font-semibold text-[#1D1D1F]">第 {hovered.iter} 轮</span>
                      {isNum(hovered.env_steps) && <span>{(hovered.env_steps / 1e6).toFixed(1)}M</span>}
                    </div>
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-600">{seriesA.label}</span>
                      <span className="font-semibold text-[#1D1D1F]">{isNum(hoverValA) ? `${fmtA(hoverValA)}${seriesA.unit ?? ''}` : '—'}</span>
                    </div>
                    {seriesB && hasB && (
                      <div className="flex justify-between gap-3">
                        <span className="text-slate-600">{seriesB.label}</span>
                        <span className="font-semibold text-[#1D1D1F]">{isNum(hoverValB) ? `${fmtB(hoverValB)}${seriesB.unit ?? ''}` : '—'}</span>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>

            <div className="flex justify-between pt-1.5 text-[10px] font-mono-num text-slate-400 leading-none shrink-0">
              {xTicks.map((it, idx) => (
                <span key={idx}>{it}</span>
              ))}
            </div>
          </div>

          {seriesB && hasB && independentY && (
            <div className="w-10 shrink-0 flex flex-col justify-between pb-4 text-left text-[10px] font-mono-num leading-none">
              {yTicksB.map((v, i) => (
                <span key={i} style={{ color: seriesB.color }} className="opacity-75">
                  {fmtB(v)}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
