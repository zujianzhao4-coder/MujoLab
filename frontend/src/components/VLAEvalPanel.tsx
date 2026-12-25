import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Globe,
  Loader2,
  Play,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';

interface VLABenchmarkResult {
  ok: boolean;
  protocol: string;
  endpoint_url: string;
  model_id: string;
  prompt: string;
  cameras: string[];
  episodes: number;
  success_count: number;
  success_rate_pct: number;
  mean_latency_ms: number;
  chunk_path_3d: number[][];
  trials: Array<{
    episode: number;
    success: boolean;
    steps: number;
    min_target_dist_cm: number | null;
    failure_reason: string | null;
  }>;
}

interface VLAEvalPanelProps {
  onLoadSceneInStage: (modelId: string) => void;
  onToast: (msg: string) => void;
}

export const VLAEvalPanel: React.FC<VLAEvalPanelProps> = ({ onLoadSceneInStage, onToast }) => {
  const [protocol, setProtocol] = useState<'mock_local_chunk' | 'openpi_ws' | 'lerobot_http'>('mock_local_chunk');
  const [endpointUrl, setEndpointUrl] = useState('ws://127.0.0.1:8000');
  const [prompt, setPrompt] = useState('pick up the red cube and place it in the green bin');
  const [episodes, setEpisodes] = useState(5);
  const [horizon, setHorizon] = useState(12);
  const [randomize, setRandomize] = useState(true);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<VLABenchmarkResult | null>(null);
  const [openpiReady, setOpenpiReady] = useState(false);

  useEffect(() => {
    apiFetch<{ capabilities?: { openpi_msgpack?: boolean }; last_benchmark?: VLABenchmarkResult | null }>('/api/vla/status')
      .then((res) => {
        setOpenpiReady(Boolean(res.capabilities?.openpi_msgpack));
        if (res.last_benchmark) setResult(res.last_benchmark);
      })
      .catch(() => {});
  }, []);

  const handleLoadSO101 = async () => {
    try {
      const res = await postJSON<{ model_id: string }>('/api/scene/compose', {
        preset_id: 'so101_tabletop',
        load_into_studio: true,
      });
      onLoadSceneInStage(res.model_id);
      onToast('已载入零网格 SO-101 桌面抓取与双相机 VLA 场景');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '加载 SO-101 场景失败');
    }
  };

  const handleRunBenchmark = async () => {
    if (running) return;
    setRunning(true);
    try {
      const res = await postJSON<VLABenchmarkResult>('/api/vla/benchmark', {
        protocol,
        endpoint_url: protocol === 'mock_local_chunk' ? 'mock://local' : endpointUrl,
        prompt,
        episodes,
        action_horizon: horizon,
        randomize_objects: randomize,
      });
      setResult(res);
      onToast(`VLA 评测完成：成功率 ${res.success_rate_pct}% (${res.success_count}/${res.episodes})`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'VLA 评测失败');
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="h-full w-full overflow-y-auto p-4 bg-[var(--ide-bg)] text-[var(--ide-ink)]">
      <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Connection & Task Config */}
        <div className="lg:col-span-5 studio-card rounded-lg p-4 space-y-3.5">
          <div className="flex items-center justify-between">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Globe className="w-4 h-4 text-[var(--ide-accent)]" />
              远程 VLA Policy Server 评测配置
            </div>
            <button
              type="button"
              onClick={() => void handleLoadSO101()}
              className="text-[11px] text-[var(--ide-accent)] hover:underline cursor-pointer"
            >
              在舞台打开 SO-101 场景
            </button>
          </div>

          <div className="space-y-2.5 text-xs">
            <label className="block space-y-1">
              <span className="text-[11px] text-[var(--ide-ink-muted)]">服务协议</span>
              <select
                value={protocol}
                onChange={(e) => {
                  const v = e.target.value as any;
                  setProtocol(v);
                  if (v === 'openpi_ws') setEndpointUrl('ws://127.0.0.1:8000');
                  if (v === 'lerobot_http') setEndpointUrl('http://127.0.0.1:8000/act');
                }}
                className="w-full h-8 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] outline-none"
              >
                <option value="mock_local_chunk">内置本地 Chunk 基线（免 GPU 即时验证）</option>
                <option value="openpi_ws">OpenPi WebSocket (π0 / π0.5 msgpack-numpy{openpiReady ? '' : ' · 需 [vla]'})</option>
                <option value="lerobot_http">LeRobot / SmolVLA / GR00T HTTP JSON Server</option>
              </select>
            </label>

            {protocol !== 'mock_local_chunk' && (
              <label className="block space-y-1">
                <span className="text-[11px] text-[var(--ide-ink-muted)]">远端 Policy Server 地址</span>
                <input
                  value={endpointUrl}
                  onChange={(e) => setEndpointUrl(e.target.value)}
                  placeholder="ws://127.0.0.1:8000 或 http://gpu-host:8000/act"
                  className="w-full h-8 px-2.5 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] font-mono-num text-xs outline-none focus:border-[var(--ide-accent)]"
                />
              </label>
            )}

            <label className="block space-y-1">
              <span className="text-[11px] text-[var(--ide-ink-muted)]">自然语言任务指令 (Prompt)</span>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                rows={2}
                className="w-full p-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs outline-none focus:border-[var(--ide-accent)]"
              />
            </label>

            <div className="grid grid-cols-2 gap-2.5">
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ide-ink-muted)]">随机评测回合数</span>
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={episodes}
                  onChange={(e) => setEpisodes(Math.max(1, Math.min(30, Number(e.target.value) || 5)))}
                  className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] font-mono-num"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ide-ink-muted)]">动作块步长 (Chunk Horizon)</span>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={horizon}
                  onChange={(e) => setHorizon(Math.max(1, Math.min(50, Number(e.target.value) || 12)))}
                  className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] font-mono-num"
                />
              </label>
            </div>

            <label className="flex items-center gap-2 text-[11px] text-[var(--ide-ink-muted)] cursor-pointer">
              <input type="checkbox" checked={randomize} onChange={(e) => setRandomize(e.target.checked)} />
              每回合随机扰动桌面方块初始坐标（Domain Randomization）
            </label>

            <button
              type="button"
              disabled={running}
              onClick={() => void handleRunBenchmark()}
              className="w-full h-8 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              {running ? '正在执行多回合随机化评测…' : `开始 ${episodes} 回合 VLA 自动评测`}
            </button>
          </div>
        </div>

        {/* Right: Results, KPI Cards, Trial Table & 3D Action-Chunk Preview */}
        <div className="lg:col-span-7 studio-card rounded-lg p-4 space-y-4">
          <div className="text-xs font-semibold flex items-center justify-between">
            <span className="flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
              VLA 评测报告与预测动作块轨迹
            </span>
            {result && (
              <span className="text-[11px] font-mono-num text-[var(--ide-ink-subtle)]">
                相机: {result.cameras.join(', ') || 'default'}
              </span>
            )}
          </div>

          {!result ? (
            <div className="py-14 text-center text-xs text-[var(--ide-ink-subtle)] bg-[var(--ide-panel)] rounded border border-[var(--ide-border)]">
              点击左侧“开始 VLA 自动评测”，支持对接 OpenPi (π₀ / π₀.₅)、SmolVLA、GR00T 或内置本地基线。
            </div>
          ) : (
            <>
              <div className="grid grid-cols-3 gap-2.5">
                <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)]">
                  <div className="text-[10px] text-[var(--ide-ink-subtle)]">任务成功率</div>
                  <div className="text-xl font-bold font-mono-num text-[var(--ide-ok)] mt-0.5">
                    {result.success_rate_pct}%
                  </div>
                  <div className="text-[10px] font-mono-num text-[var(--ide-ink-muted)]">
                    {result.success_count} / {result.episodes} 回合通过
                  </div>
                </div>
                <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)]">
                  <div className="text-[10px] text-[var(--ide-ink-subtle)]">单次 Chunk 延迟</div>
                  <div className="text-xl font-bold font-mono-num text-[var(--ide-ink)] mt-0.5">
                    {result.mean_latency_ms} ms
                  </div>
                  <div className="text-[10px] font-mono-num text-[var(--ide-ink-muted)]">{result.protocol}</div>
                </div>
                <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)]">
                  <div className="text-[10px] text-[var(--ide-ink-subtle)]">预测 3D 航点数</div>
                  <div className="text-xl font-bold font-mono-num text-[var(--ide-accent)] mt-0.5">
                    {result.chunk_path_3d.length}
                  </div>
                  <div className="text-[10px] font-mono-num text-[var(--ide-ink-muted)]">FK 末端轨迹投影</div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] font-semibold text-[var(--ide-ink-muted)]">逐回合评测明细</div>
                <div className="max-h-56 overflow-y-auto divide-y divide-[var(--ide-border)] border border-[var(--ide-border)] rounded-md">
                  {result.trials.map((t) => (
                    <div key={t.episode} className="px-3 py-2 flex items-center justify-between text-xs bg-[var(--ide-surface)]">
                      <div className="flex items-center gap-2">
                        {t.success ? (
                          <CheckCircle2 className="w-3.5 h-3.5 text-[var(--ide-ok)]" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5 text-[var(--ide-danger)]" />
                        )}
                        <span className="font-mono-num font-medium">Episode #{t.episode}</span>
                        {t.failure_reason && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-[var(--ide-danger-soft)] text-[var(--ide-danger)]">
                            {t.failure_reason}
                          </span>
                        )}
                      </div>
                      <div className="font-mono-num text-[11px] text-[var(--ide-ink-muted)]">
                        最近距离: {t.min_target_dist_cm ?? '—'} cm · {t.steps} 步
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {result.chunk_path_3d.length > 0 && (
                <div className="p-2.5 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[11px] font-mono-num text-[var(--ide-ink-muted)] flex items-center justify-between">
                  <span className="flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                    末次预测末端起点 → 终点:
                  </span>
                  <span>
                    [{result.chunk_path_3d[0].map((v) => v.toFixed(2)).join(', ')}] → [
                    {result.chunk_path_3d[result.chunk_path_3d.length - 1].map((v) => v.toFixed(2)).join(', ')}]
                  </span>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
