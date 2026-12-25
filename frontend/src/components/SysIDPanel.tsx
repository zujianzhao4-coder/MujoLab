import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Copy,
  Download,
  FileUp,
  Loader2,
  Play,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type { ModelSpec } from '@/types';

interface SysIDReplayJoint {
  joint: string;
  rmse_deg: number;
  max_err_deg: number;
  real_series: number[];
  sim_series: number[];
}

interface SysIDReplay {
  overall_rmse_deg: number;
  max_err_deg: number;
  estimated_lag_steps: number;
  estimated_lag_ms: number;
  timestamps: number[];
  per_joint: SysIDReplayJoint[];
}

interface SysIDCalibrationResult {
  ok: boolean;
  backend: string;
  elapsed_s: number;
  nfev: number;
  before_rmse_deg: number;
  after_rmse_deg: number;
  rmse_reduction_pct: number;
  best_delay_steps: number;
  best_delay_ms: number;
  fitted_params: Record<string, number>;
  dr_bounds_2sigma: Record<string, number[]>;
  before_replay: SysIDReplay;
  after_replay: SysIDReplay;
  calibrated_xml?: { filename: string; download_url: string } | null;
}

interface SysIDPanelProps {
  models: ModelSpec[];
  activeModelId: string;
  onToast: (msg: string) => void;
}

const DualCurveSvg: React.FC<{ real: number[]; sim: number[]; label: string }> = ({ real, sim, label }) => {
  const n = Math.min(real.length, sim.length);
  if (n < 2) return null;
  const all = [...real.slice(0, n), ...sim.slice(0, n)];
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const span = Math.max(hi - lo, 0.05);
  const w = 360;
  const h = 96;
  const toPts = (arr: number[]) =>
    arr
      .slice(0, n)
      .map((v, i) => `${((i / (n - 1)) * w).toFixed(1)},${(h - 8 - ((v - lo) / span) * (h - 16)).toFixed(1)}`)
      .join(' ');
  return (
    <div className="p-2.5 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-1">
      <div className="flex items-center justify-between text-[10.5px]">
        <span className="font-mono-num font-medium">{label}</span>
        <span className="flex items-center gap-2 text-[10px]">
          <span className="text-[var(--ide-accent)]">━ 真机实测</span>
          <span className="text-[var(--ide-ok)]">┅ 仿真预测</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-24 overflow-visible">
        <polyline fill="none" stroke="var(--ide-accent)" strokeWidth="2" points={toPts(real)} />
        <polyline fill="none" stroke="var(--ide-ok)" strokeWidth="1.8" strokeDasharray="4 3" points={toPts(sim)} />
      </svg>
    </div>
  );
};

export const SysIDPanel: React.FC<SysIDPanelProps> = ({ models, activeModelId, onToast }) => {
  const [modelId, setModelId] = useState(activeModelId || 'mujolab_sandbox_biped');
  const [logSummary, setLogSummary] = useState<any>(null);
  const [replay, setReplay] = useState<SysIDReplay | null>(null);
  const [calib, setCalib] = useState<SysIDCalibrationResult | null>(null);
  const [loadingLog, setLoadingLog] = useState(false);
  const [calibrating, setCalibrating] = useState(false);

  const [fitDamping, setFitDamping] = useState(true);
  const [fitArmature, setFitArmature] = useState(true);
  const [fitFriction, setFitFriction] = useState(true);
  const [fitDelay, setFitDelay] = useState(true);
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    apiFetch<{ active_log?: any }>('/api/sysid/status')
      .then((res) => {
        if (res.active_log) setLogSummary(res.active_log);
      })
      .catch(() => {});
  }, []);

  const handleUploadLog = async (file: File) => {
    setLoadingLog(true);
    setCalib(null);
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('model_id', modelId);
      const resp = await fetch('/api/sysid/upload_log', { method: 'POST', body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.detail || '日志加载失败');
      setLogSummary(data.log);
      setReplay(data.replay);
      onToast(`已加载真机日志 ${data.log.source_name}（校准前 RMSE ${data.replay.overall_rmse_deg}°）`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '日志解析失败');
    } finally {
      setLoadingLog(false);
    }
  };

  const handleGenerateDemo = async () => {
    setLoadingLog(true);
    setCalib(null);
    try {
      const data = await postJSON<{ log: any; replay: SysIDReplay }>('/api/sysid/demo_log', {
        model_id: modelId,
        damping_scale: 1.65,
        armature_scale: 1.8,
        frictionloss: 0.6,
        delay_steps: 1,
      });
      setLogSummary(data.log);
      setReplay(data.replay);
      onToast(`已生成含摩擦/阻尼/延迟偏差的演示真机日志（初始 RMSE ${data.replay.overall_rmse_deg}°）`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '生成演示日志失败');
    } finally {
      setLoadingLog(false);
    }
  };

  const handleCalibrate = async () => {
    if (calibrating) return;
    setCalibrating(true);
    try {
      const res = await postJSON<SysIDCalibrationResult>('/api/sysid/calibrate', {
        fit_damping: fitDamping,
        fit_armature: fitArmature,
        fit_frictionloss: fitFriction,
        fit_delay: fitDelay,
      });
      setCalib(res);
      setReplay(res.after_replay);
      onToast(`SysID 校准完成：RMSE ${res.before_rmse_deg}° → ${res.after_rmse_deg}° (-${res.rmse_reduction_pct}%)`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'SysID 校准失败');
    } finally {
      setCalibrating(false);
    }
  };

  const activeReplay = calib?.after_replay ?? replay;

  return (
    <div className="h-full w-full overflow-y-auto p-4 bg-[var(--ide-bg)] text-[var(--ide-ink)]">
      <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Log Input & Parameter Controls */}
        <div className="lg:col-span-5 studio-card rounded-lg p-4 space-y-3.5">
          <div className="text-xs font-semibold flex items-center gap-1.5">
            <SlidersHorizontal className="w-4 h-4 text-[var(--ide-accent)]" />
            Real2Sim 真机日志与动力学辨识 (SysID)
          </div>

          <label className="block space-y-1 text-xs">
            <span className="text-[11px] text-[var(--ide-ink-muted)]">目标机器人模型</span>
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="w-full h-8 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] font-mono-num text-xs outline-none"
            >
              <option value="mujolab_sandbox_biped">mujolab_sandbox_biped (内置 21-DoF 双足)</option>
              {models
                .filter((m) => m.asset_ready !== false)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.id})
                  </option>
                ))}
            </select>
          </label>

          <div className="grid grid-cols-2 gap-2">
            <input
              ref={fileRef}
              type="file"
              accept=".csv,.npz,.parquet,.mcap"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUploadLog(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              disabled={loadingLog}
              onClick={() => fileRef.current?.click()}
              className="h-8 px-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <FileUp className="w-3.5 h-3.5" />
              上传真机日志
            </button>
            <button
              type="button"
              disabled={loadingLog}
              onClick={() => void handleGenerateDemo()}
              className="h-8 px-2.5 rounded bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              {loadingLog ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              生成模拟真机日志
            </button>
          </div>
          <div className="text-[10.5px] text-[var(--ide-ink-subtle)]">
            支持 .csv / .npz / LeRobot .parquet / ROS 2 .mcap（自动重采样与延迟估计）
          </div>

          {logSummary && (
            <div className="p-2.5 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[11px] font-mono-num space-y-0.5">
              <div className="font-semibold text-[var(--ide-ink)]">{logSummary.source_name}</div>
              <div className="text-[var(--ide-ink-muted)]">
                {logSummary.frames} 帧 · {logSummary.hz} Hz · {logSummary.duration_s}s · {logSummary.n_joints} 关节
              </div>
            </div>
          )}

          <div className="space-y-1.5 pt-1 border-t border-[var(--ide-border)] text-xs">
            <div className="text-[11px] font-semibold text-[var(--ide-ink-muted)]">待辨识物理参数组</div>
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={fitDamping} onChange={(e) => setFitDamping(e.target.checked)} />
                关节阻尼 (damping)
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={fitArmature} onChange={(e) => setFitArmature(e.target.checked)} />
                转子惯量 (armature)
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={fitFriction} onChange={(e) => setFitFriction(e.target.checked)} />
                库仑干摩擦 (frictionloss)
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={fitDelay} onChange={(e) => setFitDelay(e.target.checked)} />
                执行器离散延迟 (delay)
              </label>
            </div>
          </div>

          <button
            type="button"
            disabled={!logSummary || calibrating}
            onClick={() => void handleCalibrate()}
            className="w-full h-8 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            {calibrating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {calibrating ? '正在并行拟合动力学参数…' : '一键运行 Real2Sim 动力学辨识'}
          </button>
        </div>

        {/* Right: Calibration Metrics, Fitted Params, ±2σ DR Bounds & Dual Curves */}
        <div className="lg:col-span-7 studio-card rounded-lg p-4 space-y-4">
          <div className="flex items-center justify-between">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-[var(--ide-ok)]" />
              真机 vs 仿真残差与辨识结果
            </div>
            {calib?.calibrated_xml && (
              <a
                href={calib.calibrated_xml.download_url}
                download
                className="h-7 px-2.5 rounded bg-[var(--ide-ok)] text-white text-[11px] font-medium inline-flex items-center gap-1"
              >
                <Download className="w-3 h-3" /> 下载校准 MJCF
              </a>
            )}
          </div>

          {!activeReplay ? (
            <div className="py-14 text-center text-xs text-[var(--ide-ink-subtle)] bg-[var(--ide-panel)] rounded border border-[var(--ide-border)]">
              先在左侧上传真机日志，或点击“生成模拟真机日志”立即体验动力学参数反演与 ±2σ DR 区间推导。
            </div>
          ) : (
            <>
              <div className="grid grid-cols-3 gap-2.5">
                <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)]">
                  <div className="text-[10px] text-[var(--ide-ink-subtle)]">关节追踪 RMSE</div>
                  <div className="text-lg font-bold font-mono-num text-[var(--ide-ok)] mt-0.5">
                    {calib ? `${calib.before_rmse_deg}° → ${calib.after_rmse_deg}°` : `${activeReplay.overall_rmse_deg}°`}
                  </div>
                  <div className="text-[10px] font-mono-num text-[var(--ide-ink-muted)]">
                    {calib ? `误差下降 ${calib.rmse_reduction_pct}%` : '校准前基准'}
                  </div>
                </div>
                <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)]">
                  <div className="text-[10px] text-[var(--ide-ink-subtle)]">辨识控制延迟</div>
                  <div className="text-lg font-bold font-mono-num mt-0.5">
                    {calib ? `${calib.best_delay_ms} ms` : `${activeReplay.estimated_lag_ms} ms`}
                  </div>
                  <div className="text-[10px] font-mono-num text-[var(--ide-ink-muted)]">
                    {calib ? `${calib.best_delay_steps} 控制步` : `估计滞后 ${activeReplay.estimated_lag_steps} 步`}
                  </div>
                </div>
                <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)]">
                  <div className="text-[10px] text-[var(--ide-ink-subtle)]">最大单轴偏差</div>
                  <div className="text-lg font-bold font-mono-num mt-0.5">{activeReplay.max_err_deg}°</div>
                  <div className="text-[10px] font-mono-num text-[var(--ide-ink-muted)]">
                    {calib ? `耗时 ${calib.elapsed_s}s (${calib.nfev} 次评估)` : '待优化'}
                  </div>
                </div>
              </div>

              {calib && (
                <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-2">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold">拟合参数 & 自动推导 ±2σ Domain Randomization 区间</span>
                    <button
                      type="button"
                      onClick={() => {
                        void navigator.clipboard?.writeText(JSON.stringify(calib.dr_bounds_2sigma, null, 2));
                        onToast('已复制 ±2σ DR 区间 JSON（可直接粘贴到 mjlab / MJX 配置）');
                      }}
                      className="text-[10.5px] text-[var(--ide-accent)] inline-flex items-center gap-1 cursor-pointer hover:underline"
                    >
                      <Copy className="w-3 h-3" /> 复制 DR JSON
                    </button>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono-num">
                    {Object.entries(calib.fitted_params).map(([k, v]) => (
                      <div key={k} className="p-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)]">
                        <div className="text-[10px] text-[var(--ide-ink-subtle)]">{k}</div>
                        <div className="font-bold text-[var(--ide-ink)]">{v}</div>
                        {calib.dr_bounds_2sigma[k] && (
                          <div className="text-[9.5px] text-[var(--ide-ink-muted)]">
                            DR: [{calib.dr_bounds_2sigma[k][0]}, {calib.dr_bounds_2sigma[k][1]}]
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Top 2 Joint Curves */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {activeReplay.per_joint.slice(0, 2).map((j) => (
                  <DualCurveSvg
                    key={j.joint}
                    label={`${j.joint} (RMSE ${j.rmse_deg}°)`}
                    real={j.real_series}
                    sim={j.sim_series}
                  />
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
