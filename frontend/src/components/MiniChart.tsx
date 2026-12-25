import React from 'react';

interface SeriesPoint {
  t: number;
  a?: number;
  b?: number;
}

interface MiniChartProps {
  title: string;
  unit?: string;
  labelA: string;
  labelB: string;
  points: SeriesPoint[];
  height?: number;
  clampZero?: boolean;
}

export const MiniChart: React.FC<MiniChartProps> = ({
  title,
  unit = '',
  labelA,
  labelB,
  points,
  height = 120,
  clampZero = false,
}) => {
  if (!points || points.length < 2) {
    return (
      <div className="rounded-xl bg-slate-50 border border-slate-200/70 p-3 text-xs text-slate-400">
        {title}: 暂无曲线数据
      </div>
    );
  }

  const W = 400;
  const H = 120;
  const padX = 6;
  const padY = 8;

  const vals: number[] = [];
  points.forEach((p) => {
    if (typeof p.a === 'number' && Number.isFinite(p.a)) vals.push(p.a);
    if (typeof p.b === 'number' && Number.isFinite(p.b)) vals.push(p.b);
  });
  const minY = vals.length ? Math.min(...vals) : 0;
  const maxY = vals.length ? Math.max(...vals) : 1;
  const spanY = Math.max(maxY - minY, 1e-4);
  const rawLo = minY - spanY * 0.12;
  const loY = clampZero || minY >= 0 ? Math.max(0, rawLo) : rawLo;
  const hiY = maxY + spanY * 0.12;

  const minT = points[0].t;
  const maxT = Math.max(points[points.length - 1].t, minT + 0.01);

  const sx = (t: number) => padX + ((t - minT) / (maxT - minT)) * (W - padX * 2);
  const sy = (v: number) => H - padY - ((v - loY) / Math.max(hiY - loY, 1e-5)) * (H - padY * 2);

  const buildPath = (key: 'a' | 'b') =>
    points
      .filter((p) => typeof p[key] === 'number' && Number.isFinite(p[key]))
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.t).toFixed(1)},${sy(p[key]!).toFixed(1)}`)
      .join(' ');

  const pathA = buildPath('a');
  const pathB = buildPath('b');

  const fmtY = (v: number) => {
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    return v.toFixed(2);
  };

  const yTicks = [hiY, (hiY + loY) / 2, loY];
  const xTicks = [0, 0.333, 0.667, 1].map((f) => minT + f * (maxT - minT));

  return (
    <div className="rounded-xl bg-white border border-slate-200/80 p-3 space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-bold text-slate-800 truncate">
          {title} {unit ? `(${unit})` : ''}
        </span>
        <div className="flex items-center gap-3 text-[10px] font-medium shrink-0">
          <span className="flex items-center gap-1 text-slate-600">
            <span className="w-2.5 h-0.5 bg-amber-500 rounded-full inline-block" />
            {labelA}
          </span>
          <span className="flex items-center gap-1 text-slate-600">
            <span className="w-2.5 h-0.5 bg-blue-600 rounded-full inline-block" />
            {labelB}
          </span>
        </div>
      </div>

      {/* Crisp non-stretched HTML Y-axis labels + strictly bounded vector SVG plot */}
      <div className="flex items-stretch gap-1.5 overflow-hidden" style={{ height }}>
        <div className="w-11 shrink-0 flex flex-col justify-between pb-4 text-right text-[10px] font-mono-num text-slate-400 leading-none">
          {yTicks.map((v, idx) => (
            <span key={idx}>
              {fmtY(v)}
              {unit && unit.length <= 2 ? unit : ''}
            </span>
          ))}
        </div>

        <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
          <div className="relative flex-1 min-h-0 w-full overflow-hidden">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              preserveAspectRatio="none"
              className="absolute inset-0 w-full h-full block"
            >
              {[0, 0.5, 1].map((frac) => {
                const y = padY + frac * (H - padY * 2);
                return (
                  <line
                    key={frac}
                    x1={padX}
                    y1={y}
                    x2={W - padX}
                    y2={y}
                    stroke="#E2E8F0"
                    strokeDasharray="3 3"
                    strokeWidth="1"
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
              {pathA && (
                <path
                  d={pathA}
                  fill="none"
                  stroke="#D97706"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {pathB && (
                <path
                  d={pathB}
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </svg>
          </div>
          <div className="flex justify-between pt-1 text-[10px] font-mono-num text-slate-400 leading-none shrink-0">
            {xTicks.map((t, idx) => (
              <span key={idx}>{t.toFixed(1)}s</span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
