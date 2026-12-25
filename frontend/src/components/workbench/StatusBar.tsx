import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Moon,
  ShieldAlert,
  Sun,
  Terminal,
  Wifi,
  WifiOff,
  Wrench,
  XCircle,
} from 'lucide-react';
import type { ControlMode, EnvStatusReport, SystemVersionInfo, UpdateCheckResult } from '@/types';

interface StatusBarProps {
  connected: boolean;
  modelId: string;
  controlMode: ControlMode;
  activeRunId: string | null;
  errorCount: number;
  warnCount: number;
  envStatus: EnvStatusReport | null;
  terminalOpen: boolean;
  terminalAliveCount: number;
  ideTheme: 'dark' | 'light';
  versionInfo: SystemVersionInfo | null;
  updateCheck: UpdateCheckResult | null;
  onOpenProblems: () => void;
  onToggleTerminal: () => void;
  onOpenEnv: () => void;
  onToggleTheme: () => void;
  onOpenUpdateModal: () => void;
}

const MODE_LABELS: Record<ControlMode, string> = {
  standing_hold: '站立保持',
  pd_servo: '真物理 PD',
  free_physics: '自由重力',
  paused: '已暂停',
};

export const StatusBar: React.FC<StatusBarProps> = ({
  connected,
  modelId,
  controlMode,
  activeRunId,
  errorCount,
  warnCount,
  envStatus,
  terminalOpen,
  terminalAliveCount,
  ideTheme,
  versionInfo,
  updateCheck,
  onOpenProblems,
  onToggleTerminal,
  onOpenEnv,
  onToggleTheme,
  onOpenUpdateModal,
}) => {
  const hasUpdate = Boolean(updateCheck?.update_available || updateCheck?.app_needs_refresh);

  return (
    <footer className="h-[24px] px-2 bg-[var(--ide-status-bg)] border-t border-[var(--ide-border)] text-[var(--ide-status-ink)] flex items-center justify-between gap-2 text-[10.5px] shrink-0 select-none z-30">
      {/* Left: Connection + Problems/Gates + Active Model/Mode/Run */}
      <div className="flex items-center gap-2 min-w-0">
        <span
          className="inline-flex items-center gap-1 font-medium whitespace-nowrap"
          style={{ color: connected ? 'var(--ide-ok)' : 'var(--ide-warn)' }}
        >
          {connected ? <Wifi className="w-3 h-3" /> : <WifiOff className="w-3 h-3" />}
          <span>{connected ? 'Live' : '重连中'}</span>
        </span>

        <span className="text-[var(--ide-border-strong)]">|</span>

        <button
          type="button"
          onClick={onOpenProblems}
          title="打开底部「问题与检查」面板"
          className="inline-flex items-center gap-1.5 hover:text-[var(--ide-ink)] transition cursor-pointer whitespace-nowrap"
        >
          <span
            className="inline-flex items-center gap-0.5 font-mono-num"
            style={errorCount > 0 ? { color: 'var(--ide-danger)' } : undefined}
          >
            <XCircle className="w-3 h-3" />
            {errorCount}
          </span>
          <span
            className="inline-flex items-center gap-0.5 font-mono-num"
            style={warnCount > 0 ? { color: 'var(--ide-warn)' } : undefined}
          >
            <AlertTriangle className="w-3 h-3" />
            {warnCount}
          </span>
        </button>

        <span className="text-[var(--ide-border-strong)] hidden sm:inline">|</span>

        <span className="hidden sm:inline font-mono-num truncate max-w-[140px]" title={modelId}>
          {modelId}
        </span>

        <span className="hidden md:inline text-[var(--ide-ink-subtle)]">
          · {MODE_LABELS[controlMode] ?? controlMode}
        </span>

        {activeRunId && (
          <span className="hidden lg:inline-flex items-center gap-1 text-[var(--ide-accent)] font-mono-num truncate max-w-[170px]">
            <Cpu className="w-3 h-3 shrink-0" />
            <span className="truncate">{activeRunId}</span>
          </span>
        )}
      </div>

      {/* Right: Terminal + Env + Theme Toggle + Version */}
      <div className="flex items-center gap-2 shrink-0">
        <button
          id="btn-terminal-dock"
          type="button"
          onClick={onToggleTerminal}
          title="切换内置终端 (⌘J / Ctrl+`)"
          className={`inline-flex items-center gap-1 px-1.5 h-4.5 rounded hover:bg-[var(--ide-surface-hover)] transition cursor-pointer whitespace-nowrap ${
            terminalOpen ? 'text-[var(--ide-ink)] bg-[var(--ide-surface)]' : ''
          }`}
        >
          <Terminal className="w-3 h-3" />
          <span>终端</span>
          {terminalAliveCount > 0 && (
            <span className="font-mono-num text-[var(--ide-ok)]">({terminalAliveCount})</span>
          )}
        </button>

        <button
          id="chip-env"
          type="button"
          onClick={onOpenEnv}
          title="打开本地环境检测与依赖部署"
          className="inline-flex items-center gap-1 px-1.5 h-4.5 rounded hover:bg-[var(--ide-surface-hover)] transition cursor-pointer whitespace-nowrap"
          style={{
            color:
              envStatus?.readiness === 'missing_required'
                ? 'var(--ide-danger)'
                : envStatus?.readiness === 'ready'
                  ? 'var(--ide-ok)'
                  : undefined,
          }}
        >
          {envStatus?.readiness === 'missing_required' ? (
            <ShieldAlert className="w-3 h-3" />
          ) : envStatus?.readiness === 'ready' ? (
            <CheckCircle2 className="w-3 h-3" />
          ) : (
            <Wrench className="w-3 h-3" />
          )}
          <span>
            {!envStatus
              ? '环境'
              : envStatus.readiness === 'missing_required'
                ? `缺依赖(${envStatus.summary.missing_required})`
                : envStatus.readiness === 'ready'
                  ? '环境就绪'
                  : `环境 ${envStatus.summary.ok}/${envStatus.summary.total}`}
          </span>
        </button>

        <button
          id="theme-toggle"
          type="button"
          onClick={onToggleTheme}
          title={ideTheme === 'dark' ? '切换明亮工业工作台 (Light Lab)' : '切换深色工程主题 (Dark IDE)'}
          className="inline-flex items-center gap-1 px-1.5 h-4.5 rounded hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)] transition cursor-pointer whitespace-nowrap"
        >
          {ideTheme === 'dark' ? (
            <>
              <Moon className="w-3 h-3 text-[var(--ide-accent)]" />
              <span className="hidden sm:inline">Dark</span>
            </>
          ) : (
            <>
              <Sun className="w-3 h-3 text-[var(--ide-warn)]" />
              <span className="hidden sm:inline">Daylight Lab</span>
            </>
          )}
        </button>

        {versionInfo?.version && (
          <button
            type="button"
            onClick={onOpenUpdateModal}
            title="版本与更新"
            className="inline-flex items-center gap-1 px-1 h-4.5 rounded hover:bg-[var(--ide-surface-hover)] font-mono-num cursor-pointer"
          >
            <span>v{versionInfo.version}</span>
            {hasUpdate && <span className="w-1.5 h-1.5 rounded-full bg-[var(--ide-accent)]" />}
          </button>
        )}
      </div>
    </footer>
  );
};
