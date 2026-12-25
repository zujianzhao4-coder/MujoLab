import React, { useEffect, useState } from 'react';
import { GitCompare, Loader2, RefreshCw, Sparkles, Trophy } from 'lucide-react';
import { postJSON } from '@/api/client';
import type { RLRunSummary } from '@/types';

interface RunDiffTabProps {
  runs: RLRunSummary[];
  selectedRunIds: string[];
  onToggleRunId: (runId: string) => void;
  onOpenSim2Real: (runId: string) => void;
  onAskAgent: (prompt: string, extraCtx?: Record<string, unknown>) => void;
}

export const RunDiffTab: React.FC<RunDiffTabProps> = ({
  runs,
  selectedRunIds,
  onToggleRunId,
  onOpenSim2Real,
  onAskAgent,
}) => {
  const [loading, setLoading] = useState(false);
  const [diffData, setDiffData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const effectiveIds =
    selectedRunIds.length >= 2
      ? selectedRunIds
      : runs.slice(0, Math.min(3, runs.length)).map((r) => r.run_id);

  const fetchDiff = async (ids: string[]) => {
    if (ids.length < 2) {
      setDiffData(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await postJSON<any>('/api/agent/execute', {
        tool: 'compare_rl_runs',
        arguments: { run_ids: ids },
      });
      if (res?.ok === false) {
        setError(res.error || '对比失败');
      } else {
        setDiffData(res);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '对比请求失败');
    } finally {
      setLoading(false);
    }
  };

  const idsKey = effectiveIds.join(',');
  useEffect(() => {
    if (effectiveIds.length >= 2) {
      void fetchDiff(effectiveIds);
    }
  }, [idsKey]);

  const rows: any[] = Array.isArray(diffData?.runs) ? diffData.runs : [];
  const winnerId = String(diffData?.winner ?? diffData?.best_run_id ?? '');
  const rewardDiffObj: Record<string, Record<string, unknown>> =
    diffData?.reward_config_diff && typeof diffData.reward_config_diff === 'object'
      ? diffData.reward_config_diff
      : {};
  const changedWeights: Array<{ key: string; values: Record<string, unknown> }> =
    Array.isArray(diffData?.changed_weights) && diffData.changed_weights.length > 0
      ? diffData.changed_weights
      : Object.entries(rewardDiffObj).map(([key, values]) => ({ key, values }));

  return (
    <div className="h-full w-full flex flex-col bg-[var(--ide-bg)] text-[var(--ide-ink)] overflow-hidden">
      {/* Header */}
      <div className="px-4 py-2 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2">
          <GitCompare className="w-4 h-4 text-[var(--ide-accent)]" />
          <span className="text-xs font-semibold">RL 多版本实验 Diff 对比</span>
          <span className="text-[10.5px] font-mono-num text-[var(--ide-ink-subtle)]">
            ({effectiveIds.length} Runs)
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={loading || effectiveIds.length < 2}
            onClick={() => void fetchDiff(effectiveIds)}
            className="h-7 px-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
            刷新对比
          </button>
          <button
            type="button"
            disabled={effectiveIds.length < 2}
            onClick={() =>
              onAskAgent(
                `请基于 ${effectiveIds.join(' vs ')} 的实验指标与奖励权重 Diff，分析性能变化原因，并规划下一轮收敛更快、可通过 Sim2Real 部署检查的训练配置。`,
                { compare_run_ids: effectiveIds, compare_result: diffData ?? undefined },
              )
            }
            className="h-7 px-3 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <Sparkles className="w-3 h-3" />
            让 Agent 规划下一轮
          </button>
        </div>
      </div>

      {/* Run Toggle Chips */}
      <div className="px-4 py-2 bg-[var(--ide-panel)]/60 border-b border-[var(--ide-border)] flex flex-wrap items-center gap-1.5 shrink-0">
        <span className="text-[10.5px] text-[var(--ide-ink-subtle)] mr-1">对比集合:</span>
        {runs.map((r) => {
          const picked = effectiveIds.includes(r.run_id);
          return (
            <button
              key={r.run_id}
              type="button"
              onClick={() => onToggleRunId(r.run_id)}
              className={`px-2 py-0.5 rounded text-[11px] font-mono-num border transition cursor-pointer ${
                picked
                  ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/50 text-[var(--ide-ink)] font-medium'
                  : 'bg-[var(--ide-surface)] border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
              }`}
            >
              {r.run_id}
            </button>
          );
        })}
      </div>

      {/* Diff Body */}
      <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-4">
        {loading && !diffData ? (
          <div className="py-12 flex items-center justify-center gap-2 text-xs text-[var(--ide-ink-muted)]">
            <Loader2 className="w-4 h-4 animate-spin text-[var(--ide-accent)]" />
            正在读取实验指标与奖励权重差异…
          </div>
        ) : error ? (
          <div className="p-3 rounded-md bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">{error}</div>
        ) : rows.length > 0 ? (
          <>
            {/* Quantitative Comparison Table */}
            <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-[var(--ide-panel)] border-b border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink-subtle)] uppercase">
                    <th className="px-3 py-2 font-semibold">Run ID</th>
                    <th className="px-3 py-2 font-semibold text-right">Sim2Real 评分</th>
                    <th className="px-3 py-2 font-semibold text-right">存活时长</th>
                    <th className="px-3 py-2 font-semibold text-right">倾角</th>
                    <th className="px-3 py-2 font-semibold text-right">最大抗推</th>
                    <th className="px-3 py-2 font-semibold text-right">5 项压测</th>
                    <th className="px-3 py-2 font-semibold text-right">检查</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--ide-border)] font-mono-num">
                  {rows.map((row) => {
                    const rid = String(row.run_id ?? row.policy_id ?? '');
                    const isWinner = Boolean(winnerId && rid === winnerId);
                    const s2s = row.sim2sim ?? row.sim2sim_eval ?? {};
                    const st = row.stress ?? row.stress_test ?? {};
                    const s2r = row.sim2real ?? {};
                    const surv = s2s.survived_sec ?? row.survived_sec;
                    const tilt = s2s.mean_tilt_deg ?? s2s.max_tilt_deg ?? row.mean_tilt_deg;
                    const push = s2s.max_survived_push_n ?? row.max_survived_push_n;
                    return (
                      <tr key={rid} className={isWinner ? 'bg-[var(--ide-ok-soft)]' : 'hover:bg-[var(--ide-surface-hover)]'}>
                        <td className="px-3 py-2 font-semibold text-[var(--ide-ink)]">
                          <span className="inline-flex items-center gap-1.5">
                            {isWinner && <Trophy className="w-3.5 h-3.5 text-[var(--ide-ok)] shrink-0" />}
                            <span>{rid}</span>
                          </span>
                        </td>
                        <td className="px-3 py-2 text-right">
                          {typeof s2r.score === 'number' ? `${Math.round(s2r.score)} (${s2r.grade ?? ''})` : '—'}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {typeof surv === 'number' ? `${surv.toFixed(2)}s` : '—'}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {typeof tilt === 'number' ? `${tilt.toFixed(1)}°` : '—'}
                        </td>
                        <td className="px-3 py-2 text-right text-[var(--ide-accent)] font-semibold">
                          {typeof push === 'number' ? `${Math.round(push)}N` : '—'}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {typeof st.readiness_score === 'number' ? `${Math.round(st.readiness_score)}/100` : '—'}
                        </td>
                        <td className="px-3 py-2 text-right">
                          <button
                            type="button"
                            onClick={() => onOpenSim2Real(rid)}
                            className="px-2 py-0.5 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-active)] border border-[var(--ide-border)] font-sans text-[10.5px] text-[var(--ide-ink)] cursor-pointer"
                          >
                            检查
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Reward Hyperparameter Diff Table */}
            <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] overflow-x-auto">
              <div className="px-3 py-2 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] text-[11px] font-semibold text-[var(--ide-ink-muted)]">
                奖励权重与训练超参 Diff ({changedWeights.length} 项变更)
              </div>
              {changedWeights.length > 0 ? (
                <table className="w-full text-left border-collapse text-xs font-mono-num">
                  <thead>
                    <tr className="border-b border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink-subtle)]">
                      <th className="px-3 py-1.5 font-semibold">Parameter Key</th>
                      {effectiveIds.map((rid) => (
                        <th key={rid} className="px-3 py-1.5 font-semibold text-right">
                          {rid}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--ide-border)]">
                    {changedWeights.map((cw) => (
                      <tr key={cw.key} className="hover:bg-[var(--ide-surface-hover)]">
                        <td className="px-3 py-1.5 text-[var(--ide-accent)]">{cw.key}</td>
                        {effectiveIds.map((rid) => {
                          const val = cw.values?.[rid];
                          return (
                            <td key={rid} className="px-3 py-1.5 text-right text-[var(--ide-ink)]">
                              {val === undefined || val === null ? '—' : String(val)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div className="p-4 text-xs text-[var(--ide-ink-subtle)]">
                  所选 Run 的 reward_config.json 未检测到差异或缺少配置文件。
                </div>
              )}
            </div>

            {diffData?.summary && (
              <div className="p-3 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] text-xs text-[var(--ide-ink-muted)] leading-relaxed">
                {String(diffData.summary)}
              </div>
            )}
          </>
        ) : (
          <div className="py-12 text-center text-xs text-[var(--ide-ink-subtle)]">
            请至少选择 2 个 RL Run 进行量化 Diff 对比。
          </div>
        )}
      </div>
    </div>
  );
};
