import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  BookOpen,
  Boxes,
  ChevronDown,
  Columns2,
  Cpu,
  FlaskConical,
  Gamepad2,
  GitCompare,
  Info,
  Moon,
  MoreHorizontal,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Sun,
  Terminal,
  Video,
  Wrench,
} from 'lucide-react';
import type { EnvStatusReport, SystemVersionInfo, UpdateCheckResult } from '@/types';
import type { CenterTabId } from './types';

interface TopCommandBarProps {
  activeTab: CenterTabId;
  connected: boolean;
  errorCount: number;
  ideTheme: 'dark' | 'light';
  splitEnabled: boolean;
  bottomPanelOpen: boolean;
  terminalAliveCount: number;
  agentOpen: boolean;
  envStatus: EnvStatusReport | null;
  versionInfo: SystemVersionInfo | null;
  updateCheck: UpdateCheckResult | null;
  onSelectTab: (tab: CenterTabId) => void;
  onToggleSplit: () => void;
  onToggleTerminal: () => void;
  onOpenProblems: () => void;
  onOpenTelemetry: () => void;
  onOpenCommandPalette: () => void;
  onOpenEnv: () => void;
  onToggleTheme: () => void;
  onOpenUpdateModal: () => void;
  onOpenSettings: () => void;
  onToggleAgent: () => void;
}

const MAIN_PIPELINE: Array<{
  id: CenterTabId;
  dataTab: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'stage', dataTab: 'studio', label: '仿真', icon: Boxes },
  { id: 'assets', dataTab: 'assets', label: '资产', icon: Wrench },
  { id: 'motion', dataTab: 'motion', label: '动作', icon: Video },
  { id: 'sim2sim', dataTab: 'policy', label: '策略', icon: Activity },
  { id: 'rl_lab', dataTab: 'rl_lab', label: '训练', icon: Cpu },
  { id: 'sim2real', dataTab: 'verify', label: '部署', icon: ShieldCheck },
];

const SECONDARY_LABELS: Partial<Record<CenterTabId, string>> = {
  run_diff: '多版本对比',
  learn: '互动微课',
  playground: '物理沙盒',
  settings: '设置与接口',
};

export const TopCommandBar: React.FC<TopCommandBarProps> = ({
  activeTab,
  connected,
  errorCount,
  ideTheme,
  splitEnabled,
  bottomPanelOpen,
  terminalAliveCount,
  agentOpen,
  envStatus,
  versionInfo,
  updateCheck,
  onSelectTab,
  onToggleSplit,
  onToggleTerminal,
  onOpenProblems,
  onOpenTelemetry,
  onOpenCommandPalette,
  onOpenEnv,
  onToggleTheme,
  onOpenUpdateModal,
  onOpenSettings,
  onToggleAgent,
}) => {
  const [moreOpen, setMoreOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!moreOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMoreOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMoreOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [moreOpen]);

  const envReady = envStatus?.summary.ok ?? 0;
  const envTotal = envStatus?.summary.total ?? 0;
  const envMissing = envStatus?.summary.missing_required ?? 0;
  const isDeployActive = activeTab === 'sim2real' || activeTab === 'run_diff';
  const isMainTab =
    activeTab === 'stage' ||
    activeTab === 'assets' ||
    activeTab === 'motion' ||
    activeTab === 'sim2sim' ||
    activeTab === 'rl_lab' ||
    activeTab === 'sim2real';
  const secondaryLabel = !isMainTab ? SECONDARY_LABELS[activeTab] : null;

  return (
    <header className="h-[44px] px-3.5 bg-[var(--ide-surface)] border-b border-[var(--ide-border)] flex items-center justify-between gap-3 shrink-0 z-30 select-none">
      {/* Left: Brand + 4-Step Main Workflow */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={() => onSelectTab('stage')}
          className="flex items-center gap-2 shrink-0 cursor-pointer group"
          title="返回 3D 仿真舞台"
        >
          <div className="w-6 h-6 rounded-md bg-[var(--ide-accent)] flex items-center justify-center shadow-2xs">
            <span className="w-2 h-2 rounded-full bg-white" />
          </div>
          <span className="text-[13px] font-semibold tracking-tight text-[var(--ide-ink)]">MujoLab</span>
          <span
            className="w-1.5 h-1.5 rounded-full"
            style={{ backgroundColor: connected ? 'var(--ide-ok)' : 'var(--ide-warn)' }}
            title={connected ? '物理仿真 WebSocket 已连接' : '连接中…'}
          />
        </button>

        <span className="h-4 w-px bg-[var(--ide-border)] shrink-0" />

        {/* 4 Core Mainline Stages */}
        <nav aria-label="主线工作流" className="flex items-center gap-1">
          {MAIN_PIPELINE.map((item) => {
            const Icon = item.icon;
            const active =
              item.id === 'sim2real' ? isDeployActive : activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                data-tab={item.dataTab}
                onClick={() => onSelectTab(item.id)}
                className={`h-8 px-3 rounded-md text-[12.5px] font-medium flex items-center gap-1.5 transition cursor-pointer whitespace-nowrap ${
                  active
                    ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] font-semibold'
                    : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {secondaryLabel && (
          <span className="hidden md:inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[11px] font-medium text-[var(--ide-ink-muted)] whitespace-nowrap">
            / {secondaryLabel}
          </span>
        )}
      </div>

      {/* Right: Quiet Utilities (Terminal · More · Settings · Agent) */}
      <div className="flex items-center gap-1.5 shrink-0">
        {errorCount > 0 && (
          <button
            type="button"
            onClick={onOpenProblems}
            title={`发现 ${errorCount} 项检查或仿真异常，点击查看`}
            className="h-7 px-2 rounded-md bg-[var(--ide-danger-soft)] text-[var(--ide-danger)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
          >
            <AlertCircle className="w-3.5 h-3.5" />
            <span className="font-mono-num">{errorCount}</span>
          </button>
        )}

        <button
          id="btn-terminal-dock"
          type="button"
          onClick={onToggleTerminal}
          title="内置终端 (⌘J)"
          className={`h-7 px-2 rounded-md text-[11.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer ${
            bottomPanelOpen
              ? 'bg-[var(--ide-surface-active)] text-[var(--ide-ink)]'
              : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
          }`}
        >
          <Terminal className="w-3.5 h-3.5" />
          <span className="hidden lg:inline">终端</span>
          {terminalAliveCount > 0 && (
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--ide-ok)]" />
          )}
        </button>

        {/* Tucked Secondary Tools & System Menu */}
        <div ref={menuRef} className="relative">
          <button
            id="btn-more-menu"
            type="button"
            onClick={() => setMoreOpen((v) => !v)}
            title="扩展实验与更多工具"
            className={`h-7 px-2 rounded-md text-[11.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer ${
              moreOpen
                ? 'bg-[var(--ide-surface-active)] text-[var(--ide-ink)]'
                : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
            }`}
          >
            <MoreHorizontal className="w-4 h-4" />
            <span className="hidden lg:inline">更多</span>
            <ChevronDown className="w-3 h-3 opacity-60" />
            {(envMissing > 0 || updateCheck?.update_available) && (
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--ide-warn)]" />
            )}
          </button>

          {moreOpen && (
            <div className="absolute right-0 top-full mt-1.5 w-56 rounded-lg bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-xl py-1.5 z-50 text-[12px]">
              <div className="px-3 py-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                扩展实验与对比
              </div>
              <button
                type="button"
                data-tab="learn"
                onClick={() => {
                  setMoreOpen(false);
                  onSelectTab('learn');
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center gap-2 cursor-pointer"
              >
                <BookOpen className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                <span>互动微课 (6 Lab)</span>
              </button>
              <button
                type="button"
                data-tab="playground"
                onClick={() => {
                  setMoreOpen(false);
                  onSelectTab('playground');
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center gap-2 cursor-pointer"
              >
                <Gamepad2 className="w-3.5 h-3.5 text-[var(--ide-ok)]" />
                <span>物理沙盒与抗扰场</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setMoreOpen(false);
                  onSelectTab('run_diff');
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center gap-2 cursor-pointer"
              >
                <GitCompare className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                <span>多版本 Run 对比</span>
              </button>

              <div className="my-1 border-t border-[var(--ide-border)]" />
              <div className="px-3 py-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                调试与视图
              </div>
              <button
                type="button"
                onClick={() => {
                  setMoreOpen(false);
                  onToggleSplit();
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center justify-between gap-2 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <Columns2 className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                  <span>{splitEnabled ? '退出 3D 双栏分屏' : '开启 3D 双栏分屏'}</span>
                </span>
                <kbd className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)]">⌘\</kbd>
              </button>
              <button
                type="button"
                onClick={() => {
                  setMoreOpen(false);
                  onOpenTelemetry();
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center gap-2 cursor-pointer"
              >
                <Activity className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                <span>实时遥测波形</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setMoreOpen(false);
                  onOpenProblems();
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center justify-between gap-2 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <FlaskConical className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                  <span>问题与检查日志</span>
                </span>
                {errorCount > 0 && (
                  <span className="text-[10px] font-mono-num text-[var(--ide-danger)]">{errorCount}</span>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  setMoreOpen(false);
                  onOpenCommandPalette();
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center justify-between gap-2 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <Search className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                  <span>命令面板</span>
                </span>
                <kbd className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)]">⌘P</kbd>
              </button>

              <div className="my-1 border-t border-[var(--ide-border)]" />
              <div className="px-3 py-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                系统
              </div>
              <button
                id="chip-env"
                type="button"
                onClick={() => {
                  setMoreOpen(false);
                  onOpenEnv();
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center justify-between gap-2 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <Wrench className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                  <span>环境依赖诊断</span>
                </span>
                <span
                  className="text-[10.5px] font-mono-num"
                  style={{ color: envMissing > 0 ? 'var(--ide-danger)' : 'var(--ide-ink-subtle)' }}
                >
                  {envTotal > 0 ? `${envReady}/${envTotal}` : '检查'}
                </span>
              </button>
              <button
                id="theme-toggle"
                type="button"
                onClick={() => {
                  onToggleTheme();
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center justify-between gap-2 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  {ideTheme === 'dark' ? (
                    <Sun className="w-3.5 h-3.5 text-[var(--ide-warn)]" />
                  ) : (
                    <Moon className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                  )}
                  <span>{ideTheme === 'dark' ? '切换浅色外观' : '切换深色外观'}</span>
                </span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setMoreOpen(false);
                  onOpenUpdateModal();
                }}
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink)] flex items-center justify-between gap-2 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <Info className="w-3.5 h-3.5 text-[var(--ide-ink-muted)]" />
                  <span>版本与更新</span>
                </span>
                <span className="flex items-center gap-1.5 text-[10.5px] font-mono-num text-[var(--ide-ink-subtle)]">
                  <span>v{versionInfo?.version || '2.1.0'}</span>
                  {(updateCheck?.update_available || updateCheck?.app_needs_refresh) && (
                    <span className="w-1.5 h-1.5 rounded-full bg-[var(--ide-accent)]" />
                  )}
                </span>
              </button>
            </div>
          )}
        </div>

        <button
          id="btn-settings"
          type="button"
          data-tab="settings"
          onClick={onOpenSettings}
          title="工作台设置与 API / MCP 接口 (⌘,)"
          className={`w-7 h-7 rounded-md flex items-center justify-center transition cursor-pointer ${
            activeTab === 'settings'
              ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)]'
              : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
          }`}
        >
          <Settings className="w-4 h-4" />
        </button>

        <button
          id="btn-global-agent"
          type="button"
          onClick={onToggleAgent}
          title="展开 / 收起 Agent 助手 (⌘K)"
          className={`h-7 px-2.5 rounded-md text-[12px] font-medium inline-flex items-center gap-1.5 transition cursor-pointer ${
            agentOpen
              ? 'bg-[var(--ide-accent)] text-white shadow-2xs'
              : 'bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[var(--ide-ink)]'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>Agent</span>
        </button>
      </div>
    </header>
  );
};
