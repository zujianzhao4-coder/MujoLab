import React from 'react';
import { Check, ShieldAlert, ShieldCheck, X } from 'lucide-react';
import type { ACPPermissionRequest } from '@/types';
import { pickAutoApproveOptionId } from './acpUtils';

interface PermissionCardProps {
  msgId: string;
  permission: ACPPermissionRequest;
  isResolving: boolean;
  onRespond: (
    msgId: string,
    req: ACPPermissionRequest,
    choice: { optionId: string | null; cancelled: boolean; allowSession: boolean; label: string },
  ) => void;
}

export const PermissionCard: React.FC<PermissionCardProps> = ({
  msgId,
  permission: perm,
  isResolving,
  onRespond,
}) => {
  const rawCallArgs = perm.tool_call?.rawInput ?? perm.tool_call?.args;
  const isWrappedMcp =
    perm.tool_call?.name === 'call_mcp_tool' &&
    rawCallArgs &&
    typeof rawCallArgs === 'object' &&
    typeof (rawCallArgs as Record<string, unknown>).ToolName === 'string';
  const toolTitle = isWrappedMcp
    ? `${String((rawCallArgs as Record<string, unknown>).ServerName || 'mcp')} · ${String((rawCallArgs as Record<string, unknown>).ToolName)}`
    : perm.tool_call?.title ||
      perm.tool_call?.name ||
      perm.tool_call?.kind ||
      perm.tool_call?.toolCallId ||
      '工具执行请求';
  const rawInput = isWrappedMcp
    ? ((rawCallArgs as Record<string, unknown>).Arguments as Record<string, unknown> | undefined)
    : rawCallArgs;
  const hasArgs = Boolean(rawInput && Object.keys(rawInput).length > 0);

  if (perm.resolved) {
    const isRejected =
      perm.chosen_label?.includes('拒绝') || perm.chosen_label?.includes('失败');
    return (
      <div
        className={`w-full rounded-xl border px-3 py-2 flex items-center justify-between gap-2 text-[11px] ${
          isRejected
            ? 'bg-slate-50 border-slate-200 text-slate-600'
            : 'bg-emerald-50/70 border-emerald-200/80 text-emerald-800'
        }`}
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {isRejected ? (
            <X className="w-3.5 h-3.5 text-rose-500 shrink-0" />
          ) : (
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
          )}
          <span className="font-medium truncate">{toolTitle}</span>
        </div>
        <span className="px-2 py-0.5 rounded-full bg-white/90 border border-slate-200/80 text-[10px] font-semibold shrink-0">
          {perm.chosen_label || '已处理'}
        </span>
      </div>
    );
  }

  const autoOptionId = pickAutoApproveOptionId(perm.options);
  return (
    <div className="w-full rounded-2xl bg-amber-50/85 border border-amber-300/80 p-3 shadow-2xs space-y-2">
      <div className="flex items-start gap-2">
        <div className="w-6 h-6 rounded-lg bg-amber-500/15 text-amber-700 flex items-center justify-center shrink-0 mt-0.5">
          <ShieldAlert className="w-3.5 h-3.5" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-[11px] font-bold text-amber-950 flex items-center gap-1.5 flex-wrap">
            <span>需要权限确认</span>
            {perm.tool_call?.kind && (
              <span className="px-1.5 py-0.5 rounded bg-amber-100/90 text-amber-800 text-[9.5px] font-mono-num">
                {perm.tool_call.kind}
              </span>
            )}
          </div>
          <div className="text-xs font-semibold text-slate-900 mt-0.5 break-words">
            {toolTitle}
          </div>
        </div>
      </div>

      {hasArgs && (
        <pre className="text-[10px] font-mono bg-white/90 border border-amber-200/80 rounded-xl px-2.5 py-1.5 text-slate-700 max-h-24 overflow-auto whitespace-pre-wrap break-all">
          {JSON.stringify(rawInput, null, 2)}
        </pre>
      )}

      <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
        {perm.options.map((opt) => {
          const kindL = String(opt.kind || '').toLowerCase();
          const isRejectOpt = kindL.includes('reject');
          const isAllowAlways = kindL === 'allow_always';
          return (
            <button
              key={opt.optionId}
              type="button"
              disabled={isResolving}
              onClick={() =>
                onRespond(msgId, perm, {
                  optionId: opt.optionId,
                  cancelled: false,
                  allowSession: isAllowAlways,
                  label: opt.name || opt.optionId,
                })
              }
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer disabled:opacity-50 inline-flex items-center gap-1 ${
                isRejectOpt
                  ? 'bg-white border border-rose-200 text-rose-700 hover:bg-rose-50'
                  : 'bg-[#0071E3] hover:bg-blue-700 text-white'
              }`}
            >
              {!isRejectOpt && <Check className="w-3 h-3" />}
              <span>{opt.name || opt.optionId}</span>
            </button>
          );
        })}
        <button
          type="button"
          disabled={isResolving || !autoOptionId}
          onClick={() =>
            onRespond(msgId, perm, {
              optionId: autoOptionId,
              cancelled: false,
              allowSession: true,
              label: '本会话自动允许',
            })
          }
          className="px-2.5 py-1 rounded-lg bg-blue-50 hover:bg-blue-100 border border-blue-200/80 text-blue-700 text-[11px] font-semibold transition cursor-pointer disabled:opacity-50"
        >
          本会话自动允许
        </button>
        <button
          type="button"
          disabled={isResolving}
          onClick={() =>
            onRespond(msgId, perm, {
              optionId: null,
              cancelled: true,
              allowSession: false,
              label: '已拒绝',
            })
          }
          className="px-2.5 py-1 rounded-lg bg-white hover:bg-rose-50 border border-slate-200 hover:border-rose-200 text-slate-600 hover:text-rose-700 text-[11px] font-medium transition cursor-pointer disabled:opacity-50"
        >
          拒绝
        </button>
      </div>
    </div>
  );
};
