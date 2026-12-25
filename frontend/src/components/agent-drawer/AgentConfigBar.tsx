import React from 'react';
import { Loader2, SlidersHorizontal } from 'lucide-react';
import type { ACPSessionInfo } from '@/types';
import type { ACPConfigControl } from './types';

interface AgentConfigBarProps {
  session: ACPSessionInfo;
  controls: ACPConfigControl[];
  updatingConfigId: string | null;
  configError: string | null;
  onUpdateConfig: (configId: string, value: string | boolean) => void;
}

export const AgentConfigBar: React.FC<AgentConfigBarProps> = ({
  session,
  controls,
  updatingConfigId,
  configError,
  onUpdateConfig,
}) => (
  <div className="px-3 py-1.5 border-t border-slate-100 bg-[#F8FAFC] space-y-1 shrink-0">
    <div className="flex items-center gap-1.5 flex-wrap">
      <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-blue-700 shrink-0">
        <SlidersHorizontal className="w-3 h-3" />
        <span>ACP</span>
      </span>
      {controls.map((ctrl) => (
        <label
          key={ctrl.id}
          className="inline-flex items-center gap-1 rounded-lg bg-white border border-slate-200/80 px-1.5 py-0.5 text-[10.5px] text-slate-600 max-w-full"
        >
          <span className="text-slate-400 shrink-0">{ctrl.label}</span>
          <select
            aria-label={`ACP ${ctrl.label}`}
            value={ctrl.currentValue}
            disabled={Boolean(updatingConfigId)}
            onChange={(e) => onUpdateConfig(ctrl.id, e.target.value)}
            className="bg-transparent text-slate-800 font-medium text-[10.5px] max-w-[125px] truncate focus:outline-none cursor-pointer disabled:opacity-50"
          >
            {ctrl.options.map((o) => (
              <option key={o.value} value={o.value}>
                {o.name}
              </option>
            ))}
          </select>
        </label>
      ))}
      <button
        type="button"
        disabled={Boolean(updatingConfigId)}
        onClick={() => onUpdateConfig('auto_approve', !Boolean(session.auto_approve))}
        title="开启后本会话不再弹出工具权限确认"
        className={`px-2 py-0.5 rounded-lg border text-[10px] font-semibold transition cursor-pointer shrink-0 disabled:opacity-50 ${
          session.auto_approve
            ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
            : 'bg-white border-slate-200 text-slate-500 hover:text-slate-800'
        }`}
      >
        {session.auto_approve ? '自动允许：开' : '自动允许：关'}
      </button>
      {updatingConfigId && <Loader2 className="w-3 h-3 animate-spin text-blue-600 shrink-0" />}
    </div>
    {configError && <div className="text-[10px] text-rose-600 truncate">{configError}</div>}
  </div>
);
