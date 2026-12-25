import React from 'react';
import {
  AlertCircle,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Clipboard,
  ClipboardCheck,
  ListChecks,
  Loader2,
  Wrench,
  Zap,
} from 'lucide-react';
import { CopilotRichCard } from '@/components/CopilotCards';
import { MarkdownBody } from '@/components/MarkdownBody';
import { MiniChart } from '@/components/MiniChart';
import type { ACPPermissionRequest, ViewTab } from '@/types';
import { PermissionCard } from './PermissionCard';
import type { CopilotMessage } from './types';

interface MessageItemProps {
  message: CopilotMessage;
  expandedTools: Record<string, boolean>;
  resolvingPerms: Record<string, boolean>;
  copiedKey: string | null;
  onToggleToolExpand: (key: string) => void;
  onCopySnippet: (key: string, text: string) => void;
  onRespondPermission: (
    msgId: string,
    req: ACPPermissionRequest,
    choice: { optionId: string | null; cancelled: boolean; allowSession: boolean; label: string },
  ) => void;
  onNavigateTab?: (tab: ViewTab) => void;
  onOpenSim2Real?: (runId: string) => void;
  onSendPrompt: (prompt: string) => void;
}

export const MessageItem: React.FC<MessageItemProps> = ({
  message: msg,
  expandedTools,
  resolvingPerms,
  copiedKey,
  onToggleToolExpand,
  onCopySnippet,
  onRespondPermission,
  onNavigateTab,
  onOpenSim2Real,
  onSendPrompt,
}) => (
  <div className={`flex flex-col gap-2 ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
    {/* Live Thinking Status Line */}
    {msg.role === 'assistant' && msg.streaming && msg.thinkingText && (
      <div className="w-full px-2.5 py-1.5 rounded-xl bg-blue-50/70 border border-blue-100 text-[11px] text-blue-700 flex items-start gap-2">
        <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 mt-0.5" />
        <span className="line-clamp-2 break-words">{msg.thinkingText}</span>
      </div>
    )}

    {/* ACP Plan Checklist */}
    {msg.planEntries && msg.planEntries.length > 0 && (
      <div className="w-full rounded-xl bg-slate-50/90 border border-slate-200/80 px-2.5 py-2 space-y-1">
        <div className="text-[10px] font-semibold text-slate-500 flex items-center gap-1">
          <ListChecks className="w-3 h-3 text-blue-600" />
          <span>执行计划</span>
        </div>
        <div className="space-y-1">
          {msg.planEntries.map((entry, ei) => {
            const st = String(entry.status || '').toLowerCase();
            const label = entry.content || entry.title || entry.text || '';
            if (!label) return null;
            return (
              <div key={ei} className="flex items-start gap-1.5 text-[11px] text-slate-700 leading-snug">
                {st === 'completed' || st === 'done' ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0 mt-0.5" />
                ) : st === 'in_progress' || st === 'running' ? (
                  <Loader2 className="w-3.5 h-3.5 text-blue-600 animate-spin shrink-0 mt-0.5" />
                ) : (
                  <Circle className="w-3 h-3 text-slate-300 shrink-0 mt-0.5" />
                )}
                <span className={st === 'completed' || st === 'done' ? 'text-slate-500 line-through' : ''}>
                  {label}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    )}

    {/* Interactive ACP Permission Approval Cards */}
    {msg.permissionRequests && msg.permissionRequests.length > 0 && (
      <div className="w-full space-y-2">
        {msg.permissionRequests.map((perm) => (
          <PermissionCard
            key={perm.request_id}
            msgId={msg.id}
            permission={perm}
            isResolving={Boolean(resolvingPerms[perm.request_id])}
            onRespond={onRespondPermission}
          />
        ))}
      </div>
    )}

    {/* Click-to-Expand Tool Call Badges */}
    {msg.toolCalls && msg.toolCalls.length > 0 && (
      <div className="w-full space-y-1.5">
        {msg.toolCalls.map((tc, i) => {
          const tKey = `${msg.id}-${tc.id || i}`;
          const expanded = Boolean(expandedTools[tKey]);
          const hasDetails =
            (tc.arguments && Object.keys(tc.arguments).length > 0) ||
            tc.result !== undefined;
          const formattedPayload = expanded
            ? JSON.stringify(
                {
                  ...(tc.arguments && Object.keys(tc.arguments).length > 0
                    ? { arguments: tc.arguments }
                    : {}),
                  ...(tc.result !== undefined ? { result: tc.result } : {}),
                },
                null,
                2,
              )
            : '';
          return (
            <div
              key={tKey}
              className="rounded-xl bg-slate-50 border border-slate-200/80 overflow-hidden text-[11px]"
            >
              <button
                type="button"
                onClick={() => hasDetails && onToggleToolExpand(tKey)}
                className={`w-full px-2.5 py-1.5 flex items-center justify-between gap-2 text-left transition ${
                  hasDetails ? 'hover:bg-slate-100/80 cursor-pointer' : 'cursor-default'
                }`}
              >
                <div className="flex items-center gap-1.5 min-w-0">
                  {hasDetails ? (
                    expanded ? (
                      <ChevronDown className="w-3 h-3 text-slate-400 shrink-0" />
                    ) : (
                      <ChevronRight className="w-3 h-3 text-slate-400 shrink-0" />
                    )
                  ) : null}
                  {tc.status === 'running' ? (
                    <Loader2 className="w-3.5 h-3.5 text-blue-600 animate-spin shrink-0" />
                  ) : tc.status === 'error' ? (
                    <AlertCircle className="w-3.5 h-3.5 text-rose-600 shrink-0" />
                  ) : (
                    <Wrench className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                  )}
                  <span className="font-mono-num font-semibold text-slate-800 truncate">
                    {tc.name}
                  </span>
                  {tc.arguments && Object.keys(tc.arguments).length > 0 && (
                    <span className="text-slate-400 font-mono-num truncate text-[10px]">
                      {JSON.stringify(tc.arguments)}
                    </span>
                  )}
                </div>
                {tc.status === 'done' && (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                )}
              </button>

              {expanded && formattedPayload && (
                <div className="border-t border-slate-200/70 bg-slate-950 text-slate-100 p-2.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[10px] text-slate-400">
                    <span>工具调用与返回 JSON</span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onCopySnippet(tKey, formattedPayload);
                      }}
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
                    >
                      {copiedKey === tKey ? (
                        <ClipboardCheck className="w-3 h-3 text-emerald-400" />
                      ) : (
                        <Clipboard className="w-3 h-3" />
                      )}
                      <span>{copiedKey === tKey ? '已复制' : '复制'}</span>
                    </button>
                  </div>
                  <pre className="text-[10px] font-mono leading-relaxed overflow-x-auto max-h-48 whitespace-pre-wrap break-all">
                    {formattedPayload}
                  </pre>
                </div>
              )}
            </div>
          );
        })}
      </div>
    )}

    {/* Rich Interactive Research Cards */}
    {msg.richCards && msg.richCards.length > 0 && (
      <div className="w-full space-y-2">
        {msg.richCards.map((card) => (
          <CopilotRichCard
            key={card.id}
            card={card}
            callbacks={{
              onNavigateTab,
              onOpenSim2Real,
              onSendPrompt,
            }}
          />
        ))}
      </div>
    )}

    {/* Inline A/B Comparison Cards */}
    {msg.comparisonCards &&
      msg.comparisonCards.map((card, idx) => {
        const labelA = card.label_a ?? card.variant_a?.label ?? '方案 A';
        const labelB = card.label_b ?? card.variant_b?.label ?? '方案 B';
        const metricsA = card.metrics_a ?? card.variant_a?.metrics ?? {};
        const metricsB = card.metrics_b ?? card.variant_b?.metrics ?? {};
        const curvesA = card.curves_a ?? card.variant_a?.curves;
        const curvesB = card.curves_b ?? card.variant_b?.curves;
        const chartPts =
          curvesA?.t && curvesA.t.length > 2
            ? curvesA.t.map((tVal, ci) => ({
                t: tVal,
                a: curvesA.base_z?.[ci],
                b: curvesB?.base_z?.[ci],
              }))
            : [];

        return (
          <div
            key={idx}
            className="w-full rounded-2xl bg-white border border-blue-200/80 p-3 shadow-2xs space-y-2.5"
          >
            <div>
              <div className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5 text-blue-600" />
                {card.title || '真实物理对照实验结果'}
              </div>
              {(card.subtitle || card.description) && (
                <div className="text-[10px] text-slate-500 mt-0.5">
                  {card.subtitle || card.description}
                </div>
              )}
            </div>

            {card.rows && card.rows.length > 0 ? (
              <div className="rounded-xl border border-slate-200/70 overflow-hidden text-[10px]">
                <div className="grid grid-cols-3 bg-slate-50 px-2.5 py-1 font-bold text-slate-600">
                  <span>核心指标</span>
                  <span className="text-amber-700 truncate">{labelA}</span>
                  <span className="text-blue-700 truncate">{labelB}</span>
                </div>
                {card.rows.slice(0, 6).map((row) => (
                  <div
                    key={row.key}
                    className={`grid grid-cols-3 px-2.5 py-1 border-t border-slate-100 ${
                      row.primary ? 'bg-blue-50/40 font-semibold' : ''
                    }`}
                  >
                    <span className="text-slate-600 truncate">{row.label}</span>
                    <span className="font-mono-num text-slate-800">
                      {typeof row.a === 'boolean'
                        ? row.a
                          ? '✓ 稳定'
                          : '✕ 倒地'
                        : `${row.a}${row.unit ?? ''}`}
                    </span>
                    <span className="font-mono-num text-slate-800">
                      {typeof row.b === 'boolean'
                        ? row.b
                          ? '✓ 稳定'
                          : '✕ 倒地'
                        : `${row.b}${row.unit ?? ''}`}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                {[
                  { lbl: labelA, m: metricsA, tone: 'border-amber-200 bg-amber-50/40', dot: 'bg-amber-500' },
                  { lbl: labelB, m: metricsB, tone: 'border-blue-200 bg-blue-50/40', dot: 'bg-blue-600' },
                ].map(({ lbl, m, tone, dot }, vi) => (
                  <div key={vi} className={`rounded-xl border p-2 ${tone} space-y-1`}>
                    <div className="text-[11px] font-bold text-slate-800 flex items-center gap-1.5">
                      <span className={`w-2 h-2 rounded-full ${dot}`} />
                      {lbl}
                    </div>
                    {Object.entries(m)
                      .slice(0, 4)
                      .map(([k, val]) => (
                        <div key={k} className="flex justify-between text-[10px]">
                          <span className="text-slate-500">{k}</span>
                          <span className="font-mono-num font-semibold text-slate-800">
                            {typeof val === 'number' ? val.toFixed(2) : String(val)}
                          </span>
                        </div>
                      ))}
                  </div>
                ))}
              </div>
            )}

            {chartPts.length > 2 && (
              <MiniChart
                title="质心高度对比"
                unit="m"
                labelA={labelA}
                labelB={labelB}
                points={chartPts}
                height={92}
              />
            )}
            {(card.winner_note || card.engineering_takeaway || card.takeaway) && (
              <div className="text-[11px] text-slate-700 bg-slate-50 rounded-lg px-2.5 py-1.5 leading-relaxed">
                {card.winner_note || card.engineering_takeaway || card.takeaway}
              </div>
            )}
          </div>
        );
      })}

    {/* Text bubble */}
    {(msg.content || msg.streaming) && (
      <div
        className={`max-w-[94%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed ${
          msg.role === 'user'
            ? 'bg-[#0071E3] text-white rounded-br-md shadow-xs whitespace-pre-wrap'
            : 'bg-slate-100/90 text-slate-800 rounded-bl-md border border-slate-200/60'
        }`}
      >
        {msg.content ? (
          msg.role === 'assistant' ? (
            <MarkdownBody text={msg.content} />
          ) : (
            msg.content
          )
        ) : (
          <span className="inline-flex items-center gap-1.5 text-slate-500">
            <Bot className="w-3.5 h-3.5 animate-pulse" />
            {msg.thinkingText || '正在思考并调度仿真器工具…'}
          </span>
        )}
        {msg.streaming && msg.content && (
          <span className="inline-block w-1.5 h-3.5 bg-blue-600 ml-0.5 align-middle animate-pulse" />
        )}
      </div>
    )}
  </div>
);
