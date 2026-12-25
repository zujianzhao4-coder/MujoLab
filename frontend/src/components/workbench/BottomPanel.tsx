import React, { Suspense } from 'react';
import {
  Activity,
  AlertTriangle,
  Sparkles,
  Terminal as TerminalIcon,
  Wrench,
  X,
  XCircle,
} from 'lucide-react';
import type { TerminalLaunchRequest } from '@/components/TerminalDock';
import type { BottomTabId, ProblemItem, TelemetrySample } from './types';

const TerminalDock = React.lazy(() =>
  import('@/components/TerminalDock').then((m) => ({ default: m.TerminalDock })),
);

interface BottomPanelProps {
  open: boolean;
  height: number;
  activeTab: BottomTabId;
  onSelectTab: (tab: BottomTabId) => void;
  onClose: () => void;
  onResizeStart: (e: React.PointerEvent) => void;
  dragging: boolean;
  terminalMounted: boolean;
  pendingTerminalPreset: TerminalLaunchRequest | null;
  onConsumedTerminalPreset: () => void;
  onTerminalActiveCountChange: (count: number) => void;
  onToast: (msg: string) => void;
  problems: ProblemItem[];
  telemetrySamples: TelemetrySample[];
}

const SparklineCard: React.FC<{
  title: string;
  value: string;
  unit: string;
  color: string;
  values: number[];
  minFloor?: number;
}> = ({ title, value, unit, color, values, minFloor }) => {
  const w = 220;
  const h = 48;
  const pts = values.length > 1 ? values : [0, 0];
  let lo = minFloor !== undefined ? Math.min(minFloor, ...pts) : Math.min(...pts);
  let hi = Math.max(...pts);
  if (Math.abs(hi - lo) < 1e-4) {
    hi = lo + 1;
  }
  const poly = pts
    .map((v, idx) => {
      const x = (idx / Math.max(1, pts.length - 1)) * w;
      const y = h - 4 - ((v - lo) / (hi - lo)) * (h - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] px-3 py-2 flex flex-col justify-between gap-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[10.5px] font-medium text-[var(--ide-ink-muted)]">{title}</span>
        <span className="font-mono-num text-[13px] font-semibold text-[var(--ide-ink)]">
          {value}
          <span className="text-[10px] text-[var(--ide-ink-subtle)] ml-0.5">{unit}</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-11 overflow-visible">
        <polyline
          fill="none"
          stroke={color}
          strokeWidth="1.6"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={poly}
        />
      </svg>
      <div className="flex justify-between text-[9.5px] font-mono-num text-[var(--ide-ink-subtle)]">
        <span>min {lo.toFixed(2)}</span>
        <span>max {hi.toFixed(2)}</span>
      </div>
    </div>
  );
};

export const BottomPanel: React.FC<BottomPanelProps> = ({
  open,
  height,
  activeTab,
  onSelectTab,
  onClose,
  onResizeStart,
  dragging,
  terminalMounted,
  pendingTerminalPreset,
  onConsumedTerminalPreset,
  onTerminalActiveCountChange,
  onToast,
  problems,
  telemetrySamples,
}) => {
  if (!open) return null;

  const latest = telemetrySamples[telemetrySamples.length - 1];

  return (
    <div className="flex flex-col shrink-0 bg-[var(--ide-panel)]" style={{ height: `${height}px` }}>
      {/* Top Drag Sash */}
      <div
        role="separator"
        aria-orientation="horizontal"
        aria-label="拖动调整底部面板高度"
        data-dragging={dragging}
        onPointerDown={onResizeStart}
        className="ide-sash-h"
      />

      {/* Panel Tab Strip */}
      <div className="h-[30px] px-2 bg-[var(--ide-rail)] border-b border-[var(--ide-border)] flex items-center justify-between gap-2 shrink-0 select-none">
        <div className="flex items-center gap-0.5">
          {[
            { id: 'problems' as BottomTabId, label: '问题与检查', count: problems.length, icon: AlertTriangle },
            { id: 'telemetry' as BottomTabId, label: '实时遥测波形', count: 0, icon: Activity },
            { id: 'terminal' as BottomTabId, label: '终端', count: 0, icon: TerminalIcon },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectTab(tab.id)}
                className={`h-[30px] px-2.5 text-[11px] font-medium flex items-center gap-1.5 border-b-2 transition cursor-pointer ${
                  active
                    ? 'border-[var(--ide-accent)] text-[var(--ide-ink)]'
                    : 'border-transparent text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                }`}
              >
                <Icon className="w-3 h-3" />
                <span>{tab.label}</span>
                {tab.count > 0 && (
                  <span className="px-1.5 py-0 rounded-full bg-[var(--ide-surface-active)] text-[10px] font-mono-num text-[var(--ide-ink)]">
                    {tab.count}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onClose}
          title="收起底部面板 (⌘J)"
          className="w-6 h-6 rounded hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center cursor-pointer"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Panel Body */}
      <div className="flex-1 min-h-0 overflow-hidden relative">
        {/* Terminal stays mounted so PTY sessions never die when switching to Problems/Telemetry */}
        {terminalMounted && (
          <div className={`w-full h-full ${activeTab === 'terminal' ? 'block' : 'hidden'}`}>
            <Suspense fallback={<div className="p-3 text-xs text-[var(--ide-ink-subtle)]">正在加载终端…</div>}>
              <TerminalDock
                open={open && activeTab === 'terminal'}
                embedded
                onClose={onClose}
                pendingPreset={pendingTerminalPreset}
                onConsumedPreset={onConsumedTerminalPreset}
                onToast={onToast}
                onActiveCountChange={onTerminalActiveCountChange}
              />
            </Suspense>
          </div>
        )}

        {activeTab === 'problems' && (
          <div className="w-full h-full overflow-y-auto divide-y divide-[var(--ide-border)]">
            {problems.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-[var(--ide-ink-subtle)]">
                当前工作区无未通过的检查项或物理异常。
              </div>
            ) : (
              problems.map((p) => (
                <div
                  key={p.id}
                  className="px-3 py-1.5 hover:bg-[var(--ide-surface-hover)] flex items-center justify-between gap-3 text-[11.5px]"
                >
                  <div className="flex items-center gap-2 min-w-0 flex-1">
                    {p.severity === 'error' ? (
                      <XCircle className="w-3.5 h-3.5 text-[var(--ide-danger)] shrink-0" />
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5 text-[var(--ide-warn)] shrink-0" />
                    )}
                    <span className="px-1.5 py-0.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[9.5px] font-mono-num text-[var(--ide-ink-muted)] shrink-0">
                      {p.source}
                    </span>
                    <span className="font-medium text-[var(--ide-ink)] shrink-0">{p.title}</span>
                    <span className="text-[var(--ide-ink-muted)] truncate">{p.detail}</span>
                    {p.metric && (
                      <span className="font-mono-num text-[10.5px] text-[var(--ide-ink-subtle)] shrink-0">
                        [{p.metric}]
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {p.onFix && (
                      <button
                        type="button"
                        onClick={p.onFix}
                        className="px-2 py-0.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-active)] border border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink)] inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Wrench className="w-2.5 h-2.5" />
                        {p.fixLabel || '快速处理'}
                      </button>
                    )}
                    {p.onAskAgent && (
                      <button
                        type="button"
                        onClick={p.onAskAgent}
                        className="px-2 py-0.5 rounded bg-[var(--ide-accent-soft)] hover:bg-[var(--ide-accent)] text-[var(--ide-accent)] hover:text-white text-[10.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer"
                      >
                        <Sparkles className="w-2.5 h-2.5" />
                        交给 Agent
                      </button>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        )}

        {activeTab === 'telemetry' && (
          <div className="w-full h-full overflow-y-auto p-2.5">
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
              <SparklineCard
                title="质心高度 base_z"
                value={latest ? latest.baseZ.toFixed(3) : '—'}
                unit="m"
                color="#1456D9"
                values={telemetrySamples.map((s) => s.baseZ)}
                minFloor={0}
              />
              <SparklineCard
                title="躯干倾角 tilt"
                value={latest ? latest.tiltDeg.toFixed(1) : '—'}
                unit="°"
                color="#D9481E"
                values={telemetrySamples.map((s) => s.tiltDeg)}
                minFloor={0}
              />
              <SparklineCard
                title="足底总接触力 GRF"
                value={latest ? `${Math.round(latest.leftGrf)}/${Math.round(latest.rightGrf)}` : '—'}
                unit="N"
                color="#0E8A5F"
                values={telemetrySamples.map((s) => s.grfTotal)}
                minFloor={0}
              />
              <SparklineCard
                title="峰值关节力矩"
                value={latest ? latest.torqueNm.toFixed(1) : '—'}
                unit="Nm"
                color="#6D28D9"
                values={telemetrySamples.map((s) => s.torqueNm)}
                minFloor={0}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
