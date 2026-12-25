import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Loader2,
  Package,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
  XCircle,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type {
  RLRunSummary,
  Sim2RealExportResponse,
  Sim2RealReadinessReport,
  Sim2RealTargetSdk,
} from '@/types';

interface Sim2RealWorkbenchTabProps {
  runs: RLRunSummary[];
  runId: string | null;
  report: Sim2RealReadinessReport | null;
  loading: boolean;
  defaultTargetSdk?: string;
  onSelectRun: (runId: string) => void;
  onRefresh: (runId?: string) => Promise<void>;
  onSwitchSubView?: (tab: 'sim2real' | 'sim2sim' | 'run_diff') => void;
  onAskAgent: (prompt: string, extraCtx?: Record<string, unknown>) => void;
  onToast: (msg: string) => void;
}

export const Sim2RealWorkbenchTab: React.FC<Sim2RealWorkbenchTabProps> = ({
  runs,
  runId,
  report,
  loading,
  defaultTargetSdk = 'generic_onnx',
  onSelectRun,
  onRefresh,
  onSwitchSubView,
  onAskAgent,
  onToast,
}) => {
  const [targets, setTargets] = useState<Sim2RealTargetSdk[]>([]);
  const [targetSdk, setTargetSdk] = useState(defaultTargetSdk);
  const [fixingAction, setFixingAction] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const [exportRes, setExportRes] = useState<Sim2RealExportResponse | null>(null);
  const [interopBusy, setInteropBusy] = useState<string | null>(null);
  const [interopLink, setInteropLink] = useState<{ label: string; url: string } | null>(null);

  const handleInteropExport = async (fmt: 'rerun' | 'mcap' | 'mjz') => {
    if (interopBusy) return;
    setInteropBusy(fmt);
    try {
      const res = await postJSON<{ filename: string; download_url: string; format: string }>('/api/interop/export', {
        format: fmt,
        duration_sec: 2.0,
      });
      setInteropLink({ label: `${res.filename} (${res.format})`, url: res.download_url });
      onToast(`生态导出完成：${res.filename}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '生态导出失败');
    } finally {
      setInteropBusy(null);
    }
  };

  useEffect(() => {
    if (defaultTargetSdk) setTargetSdk(defaultTargetSdk);
  }, [defaultTargetSdk]);

  useEffect(() => {
    apiFetch<{ targets?: Sim2RealTargetSdk[] }>('/api/sim2real/targets')
      .then((res) => {
        if (res.targets?.length) setTargets(res.targets);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    setExportRes(null);
  }, [runId]);

  const activeId = runId || runs[0]?.run_id || '';

  const handleQuickFix = async (action: 'run_eval' | 'run_stress') => {
    if (!activeId || fixingAction) return;
    setFixingAction(action);
    try {
      if (action === 'run_eval') {
        const isWalk = activeId.toLowerCase().includes('walk');
        await postJSON(`/api/rl/eval/${encodeURIComponent(activeId)}`, {
          vx: isWalk ? 0.5 : 0.0,
          vy: 0.0,
          yaw_rate: 0.0,
          duration_sec: 5.0,
          export_mp4: false,
        });
        onToast('Sim2Sim 评估完成，正在刷新检查结果…');
      } else {
        await postJSON('/api/policy/stress_test', { policy_id: activeId });
        onToast('5 项鲁棒性压测完成，正在刷新检查结果…');
      }
      await onRefresh(activeId);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '快速修复执行失败');
    } finally {
      setFixingAction(null);
    }
  };

  const handleExport = async () => {
    if (!activeId || exporting) return;
    setExporting(true);
    try {
      const res = await postJSON<Sim2RealExportResponse>(`/api/sim2real/export/${encodeURIComponent(activeId)}`, {
        target_sdk: targetSdk,
      });
      setExportRes(res);
      onToast(`已打包 Sim2Real 真机部署包：${res.filename}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '导出部署包失败');
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="h-full w-full flex flex-col bg-[var(--ide-bg)] text-[var(--ide-ink)] overflow-hidden">
      {/* Top Action Bar */}
      <div className="min-h-[42px] px-4 py-1.5 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2.5">
          {onSwitchSubView && (
            <div className="inline-flex items-center bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded-md p-0.5 text-[11px]">
              <span className="px-2 py-0.5 rounded bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs">
                7 项检查与打包
              </span>
              <button
                type="button"
                onClick={() => onSwitchSubView('sim2sim')}
                className="px-2 py-0.5 rounded text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
              >
                Sim2Sim 压测
              </button>
              <button
                type="button"
                onClick={() => onSwitchSubView('run_diff')}
                className="px-2 py-0.5 rounded text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
              >
                多版本对比
              </button>
            </div>
          )}
          <select
            value={activeId}
            onChange={(e) => onSelectRun(e.target.value)}
            className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
          >
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id} ({r.task})
              </option>
            ))}
          </select>
          <button
            type="button"
            disabled={loading || !activeId}
            onClick={() => void onRefresh(activeId)}
            className="h-7 px-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] flex items-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
            重检
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={targetSdk}
            onChange={(e) => setTargetSdk(e.target.value)}
            className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] text-[var(--ide-ink)] outline-none"
          >
            {targets.length > 0 ? (
              targets.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.label || t.name || t.id}
                </option>
              ))
            ) : (
              <>
                <option value="generic_onnx">Generic ONNX (50Hz)</option>
                <option value="robotera_sdk">Robotera SDK</option>
                <option value="unitree_sdk2">Unitree SDK2</option>
                <option value="ros2_control">ROS 2 Control</option>
              </>
            )}
          </select>

          <button
            type="button"
            disabled={exporting || !activeId}
            onClick={() => void handleExport()}
            className="h-7 px-3 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] disabled:opacity-50 text-white text-[11px] font-medium flex items-center gap-1.5 cursor-pointer"
          >
            {exporting ? <Loader2 className="w-3 h-3 animate-spin" /> : <Package className="w-3 h-3" />}
            打包真机部署 Zip
          </button>
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-4">
        {exportRes && (
          <div className="p-3 rounded-md bg-[var(--ide-ok-soft)] border border-[var(--ide-ok)]/30 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="space-y-0.5 min-w-0">
              <div className="font-semibold text-[var(--ide-ok)]">
                部署包已生成：{exportRes.filename}（含 sim2real_runner.py + deploy_manifest.json + joint_mapping.yaml）
              </div>
              {exportRes.sha256 && (
                <div className="text-[10.5px] font-mono-num text-[var(--ide-ink-muted)] truncate">
                  SHA-256: {exportRes.sha256}
                </div>
              )}
            </div>
            <a
              href={exportRes.download_url}
              download={exportRes.filename}
              className="px-3 py-1 rounded bg-emerald-600 hover:bg-emerald-700 text-white text-[11px] font-medium inline-flex items-center gap-1 shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              下载 .zip
            </a>
          </div>
        )}

        {loading && !report ? (
          <div className="py-12 flex items-center justify-center gap-2 text-xs text-[var(--ide-ink-muted)]">
            <Loader2 className="w-4 h-4 animate-spin text-[var(--ide-accent)]" />
            正在运行 ONNX 前向探测与 7 项物理安全检查…
          </div>
        ) : report ? (
          <>
            {/* Summary Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="p-3 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ide-ink-subtle)]">综合评分 / 等级</div>
                <div className="mt-1 flex items-baseline gap-2 font-mono-num">
                  <span className="text-2xl font-bold text-[var(--ide-ink)]">{report.score}</span>
                  <span className="text-xs text-[var(--ide-ink-subtle)]">/ 100</span>
                  <span
                    className="px-1.5 py-0.5 rounded text-xs font-bold"
                    style={{
                      backgroundColor: report.ready
                        ? 'var(--ide-ok-soft)'
                        : report.verdict === 'blocked'
                          ? 'var(--ide-danger-soft)'
                          : 'var(--ide-warn-soft)',
                      color: report.ready
                        ? 'var(--ide-ok)'
                        : report.verdict === 'blocked'
                          ? 'var(--ide-danger)'
                          : 'var(--ide-warn)',
                    }}
                  >
                    Grade {report.grade}
                  </span>
                </div>
              </div>

              <div className="p-3 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ide-ink-subtle)]">部署判定</div>
                <div className="mt-1.5 flex items-center gap-1.5 text-sm font-semibold">
                  {report.ready ? (
                    <>
                      <CheckCircle2 className="w-4 h-4 text-[var(--ide-ok)]" />
                      <span className="text-[var(--ide-ok)]">可导出真机部署</span>
                    </>
                  ) : report.verdict === 'blocked' ? (
                    <>
                      <ShieldAlert className="w-4 h-4 text-[var(--ide-danger)]" />
                      <span className="text-[var(--ide-danger)]">已拦截 (Blocked)</span>
                    </>
                  ) : (
                    <>
                      <AlertTriangle className="w-4 h-4 text-[var(--ide-warn)]" />
                      <span className="text-[var(--ide-warn)]">需补齐验证 ({report.verdict})</span>
                    </>
                  )}
                </div>
              </div>

              <div className="p-3 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ide-ink-subtle)]">策略契约</div>
                <div className="mt-1.5 text-xs font-mono-num text-[var(--ide-ink)]">
                  {String(report.contract?.obs_adapter ?? '—')} · {String(report.contract?.obs_dim ?? '—')}→
                  {String(report.contract?.action_dim ?? '—')}
                </div>
                <div className="text-[10.5px] font-mono-num text-[var(--ide-ink-subtle)]">
                  {String(report.contract?.control_hz ?? '—')}Hz · {report.model_id}
                </div>
              </div>

              <div className="p-3 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] flex flex-col justify-between">
                <div className="text-[10px] uppercase tracking-wider text-[var(--ide-ink-subtle)]">AI 联合诊断</div>
                <button
                  type="button"
                  onClick={() =>
                    onAskAgent(
                      `请分析策略 ${activeId} 的 Sim2Real 检查报告（当前 ${report.score}/100，verdict=${report.verdict}），针对未通过或警告的检查项给出具体的奖励调整或验证修复步骤。`,
                      { run_id: activeId, sim2real_report: report },
                    )
                  }
                  className="mt-1 py-1.5 px-2.5 rounded bg-[var(--ide-accent-soft)] hover:bg-[var(--ide-accent)] text-[var(--ide-accent)] hover:text-white text-[11px] font-medium inline-flex items-center justify-center gap-1 transition cursor-pointer whitespace-nowrap"
                >
                  <Sparkles className="w-3.5 h-3.5 shrink-0" />
                  <span>{report.ready ? 'Agent 联合复核' : 'Agent 诊断修复'}</span>
                </button>
              </div>
            </div>

            {/* 7-Gate Full Engineering Table */}
            {(() => {
              const gateRows = report.gates ?? report.checks ?? [];
              const showActionCol = gateRows.some((g) => Boolean(g.fix_action) || g.status !== 'pass');
              return (
            <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] overflow-hidden">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-[var(--ide-panel)] border-b border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink-subtle)] uppercase">
                    <th className="px-3 py-2 font-semibold w-12 whitespace-nowrap">状态</th>
                    <th className="px-3 py-2 font-semibold whitespace-nowrap">部署检查项</th>
                    <th className="px-3 py-2 font-semibold whitespace-nowrap">实测值</th>
                    <th className="px-3 py-2 font-semibold whitespace-nowrap">合格阈值</th>
                    {showActionCol && <th className="px-3 py-2 font-semibold text-right whitespace-nowrap">操作</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--ide-border)]">
                  {gateRows.map((g) => (
                    <tr key={g.id} className="hover:bg-[var(--ide-surface-hover)] align-top">
                      <td className="px-3 py-2.5">
                        {g.status === 'pass' ? (
                          <CheckCircle2 className="w-4 h-4 text-[var(--ide-ok)]" />
                        ) : g.status === 'fail' ? (
                          <XCircle className="w-4 h-4 text-[var(--ide-danger)]" />
                        ) : (
                          <AlertTriangle className="w-4 h-4 text-[var(--ide-warn)]" />
                        )}
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="font-medium text-[var(--ide-ink)]">{g.name}</div>
                        <div className="text-[11px] text-[var(--ide-ink-muted)] mt-0.5 leading-relaxed">{g.detail}</div>
                      </td>
                      <td className="px-3 py-2.5 font-mono-num text-[11px] text-[var(--ide-ink)] whitespace-nowrap">
                        {g.measured_display || '—'}
                      </td>
                      <td className="px-3 py-2.5 font-mono-num text-[11px] text-[var(--ide-ink-subtle)]">
                        {g.threshold_display || (typeof g.threshold === 'string' || typeof g.threshold === 'number' ? String(g.threshold) : '—')}
                      </td>
                      {showActionCol && (
                      <td className="px-3 py-2.5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          {g.fix_action === 'run_eval' && (
                            <button
                              type="button"
                              disabled={Boolean(fixingAction)}
                              onClick={() => void handleQuickFix('run_eval')}
                              className="px-2 py-1 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-active)] border border-[var(--ide-border)] text-[10.5px] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                            >
                              {fixingAction === 'run_eval' ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Wrench className="w-3 h-3" />
                              )}
                              运行评测
                            </button>
                          )}
                          {g.fix_action === 'run_stress' && (
                            <button
                              type="button"
                              disabled={Boolean(fixingAction)}
                              onClick={() => void handleQuickFix('run_stress')}
                              className="px-2 py-1 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-active)] border border-[var(--ide-border)] text-[10.5px] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                            >
                              {fixingAction === 'run_stress' ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Wrench className="w-3 h-3" />
                              )}
                              跑 5 项压测
                            </button>
                          )}
                          {g.status !== 'pass' && (
                            <button
                              type="button"
                              onClick={() =>
                                onAskAgent(
                                  `策略 ${activeId} 的 Sim2Real 检查项「${g.name}」(${g.id}) 当前为 ${g.status}：${g.detail}。请诊断原因并规划修复。`,
                                  { run_id: activeId, failed_gate: g },
                                )
                              }
                              className="px-2 py-1 rounded bg-[var(--ide-accent-soft)] hover:bg-[var(--ide-accent)] text-[var(--ide-accent)] hover:text-white text-[10.5px] font-medium cursor-pointer transition"
                            >
                              问 Agent
                            </button>
                          )}
                        </div>
                      </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
              );
            })()}

            {report.recommendations?.length > 0 && (
              <div className="p-3 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] space-y-1.5">
                <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--ide-ink-subtle)]">
                  工程修复建议
                </div>
                <ul className="space-y-1 text-xs text-[var(--ide-ink-muted)] list-disc pl-4">
                  {report.recommendations.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Ecosystem Interop Exports (Rerun / Foxglove MCAP / MuJoCo Live .mjz) */}
            <div className="p-3.5 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-xs font-semibold">开放生态互通导出</div>
                  <div className="text-[11px] text-[var(--ide-ink-muted)]">
                    将当前仿真轨迹或模型一键导出至 Rerun、Foxglove Studio 或 Google MuJoCo Live
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {(
                    [
                      { id: 'rerun', label: '导出 Rerun (.rrd / 包)' },
                      { id: 'mcap', label: '导出 Foxglove (.mcap)' },
                      { id: 'mjz', label: '导出 MuJoCo Live (.mjz)' },
                    ] as const
                  ).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      disabled={interopBusy !== null}
                      onClick={() => void handleInteropExport(item.id)}
                      className="h-7 px-2.5 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                    >
                      {interopBusy === item.id ? <Loader2 className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />}
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>
              {interopLink && (
                <div className="px-2.5 py-1.5 rounded bg-[var(--ide-accent-soft)] text-xs flex items-center justify-between gap-2">
                  <span className="font-mono-num truncate">{interopLink.label}</span>
                  <a href={interopLink.url} download className="text-[var(--ide-accent)] font-medium hover:underline shrink-0">
                    点击下载
                  </a>
                </div>
              )}
            </div>
          </>
        ) : (
          <div className="py-12 text-center text-xs text-[var(--ide-ink-subtle)]">
            请在顶部选择一个 RL Run 以执行 Sim2Real 部署检查。
          </div>
        )}
      </div>
    </div>
  );
};
