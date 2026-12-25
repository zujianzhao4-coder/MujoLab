import React from 'react';
import {
  Boxes,
  Cpu,
  FlaskConical,
  Info,
  Settings,
  ShieldCheck,
  Video,
  Wrench,
} from 'lucide-react';
import type { ActivityId } from './types';

interface ActivityBarProps {
  activeActivity: ActivityId;
  sidebarOpen: boolean;
  settingsActive?: boolean;
  problemCount: number;
  envMissingRequired: number;
  hasUpdate: boolean;
  onSelectActivity: (id: ActivityId) => void;
  onOpenSettings: () => void;
  onOpenEnv: () => void;
  onOpenUpdates: () => void;
}

const PRIMARY_ITEMS: Array<{
  id: ActivityId;
  dataTab: string;
  label: string;
  shortLabel: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'scene', dataTab: 'studio', label: '资产与仿真 (Scene & Assets)', shortLabel: '仿真', icon: Boxes },
  { id: 'motion', dataTab: 'motion', label: '轨迹与数据 (Motion & LeRobot)', shortLabel: '轨迹', icon: Video },
  { id: 'train', dataTab: 'rl_lab', label: 'RL 训练与实验 (Train & Runs)', shortLabel: '训练', icon: Cpu },
  { id: 'verify', dataTab: 'verify', label: '验证与 Sim2Real 部署 (Verify & Deploy)', shortLabel: '部署', icon: ShieldCheck },
];

export const ActivityBar: React.FC<ActivityBarProps> = ({
  activeActivity,
  sidebarOpen,
  settingsActive = false,
  problemCount,
  envMissingRequired,
  hasUpdate,
  onSelectActivity,
  onOpenSettings,
  onOpenEnv,
  onOpenUpdates,
}) => {
  return (
    <aside
      aria-label="工作流阶段导航"
      className="w-[48px] bg-[var(--ide-rail)] border-r border-[var(--ide-border)] flex flex-col items-center justify-between py-1.5 shrink-0 select-none z-20"
    >
      {/* Top: Primary Agent-to-Sim-to-Real Pipeline */}
      <nav className="w-full flex flex-col items-center gap-1">
        {PRIMARY_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeActivity === item.id;
          return (
            <button
              key={item.id}
              type="button"
              data-tab={item.dataTab}
              title={item.label}
              onClick={() => onSelectActivity(item.id)}
              className={`relative w-full h-11 flex flex-col items-center justify-center gap-0.5 transition cursor-pointer ${
                active && sidebarOpen
                  ? 'text-[var(--ide-ink)]'
                  : active
                    ? 'text-[var(--ide-accent)]'
                    : 'text-[var(--ide-ink-subtle)] hover:text-[var(--ide-ink)]'
              }`}
            >
              {active && (
                <span className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-r bg-[var(--ide-accent)]" />
              )}
              <Icon className="w-[18px] h-[18px]" />
              <span className="text-[9.5px] leading-none font-medium">{item.shortLabel}</span>
              {item.id === 'verify' && problemCount > 0 && (
                <span className="absolute top-1.5 right-1.5 min-w-[14px] h-[14px] px-1 rounded-full bg-amber-500 text-[#0F1115] text-[9px] font-mono-num font-bold flex items-center justify-center">
                  {problemCount > 9 ? '9+' : problemCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom: Secondary Labs / Sandbox + System Tools */}
      <div className="w-full flex flex-col items-center gap-1 pt-2 border-t border-[var(--ide-border)]">
        <button
          type="button"
          data-tab="learn"
          title="交互微课与物理沙盒 (Labs & Sandbox)"
          onClick={() => onSelectActivity('labs')}
          className={`relative w-full h-10 flex flex-col items-center justify-center gap-0.5 transition cursor-pointer ${
            activeActivity === 'labs'
              ? 'text-[var(--ide-ink)]'
              : 'text-[var(--ide-ink-subtle)] hover:text-[var(--ide-ink)]'
          }`}
        >
          {activeActivity === 'labs' && (
            <span className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-r bg-[var(--ide-accent)]" />
          )}
          <FlaskConical className="w-[17px] h-[17px]" />
          <span className="text-[9.5px] leading-none font-medium">沙盒</span>
        </button>

        <button
          id="btn-settings"
          type="button"
          data-tab="settings"
          title="工作台设置、定制化与 API/MCP 接口 (⌘,)"
          onClick={onOpenSettings}
          className={`relative w-full h-9 flex items-center justify-center transition cursor-pointer ${
            settingsActive
              ? 'text-[var(--ide-accent)]'
              : 'text-[var(--ide-ink-subtle)] hover:text-[var(--ide-ink)]'
          }`}
        >
          {settingsActive && (
            <span className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-r bg-[var(--ide-accent)]" />
          )}
          <Settings className="w-4 h-4" />
        </button>

        <button
          type="button"
          title="环境检测与本地依赖"
          onClick={onOpenEnv}
          className="relative w-full h-9 flex items-center justify-center text-[var(--ide-ink-subtle)] hover:text-[var(--ide-ink)] transition cursor-pointer"
        >
          <Wrench className="w-4 h-4" />
          {envMissingRequired > 0 && (
            <span className="absolute top-1.5 right-2 w-2 h-2 rounded-full bg-rose-500" />
          )}
        </button>

        <button
          type="button"
          title="版本与更新"
          onClick={onOpenUpdates}
          className="relative w-full h-9 flex items-center justify-center text-[var(--ide-ink-subtle)] hover:text-[var(--ide-ink)] transition cursor-pointer"
        >
          <Info className="w-4 h-4" />
          {hasUpdate && (
            <span className="absolute top-1.5 right-2 w-2 h-2 rounded-full bg-[var(--ide-accent)]" />
          )}
        </button>
      </div>
    </aside>
  );
};
