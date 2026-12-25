import React, { useCallback, useEffect, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  Database,
  Download,
  Layers,
  Loader2,
  Plus,
  Trash2,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';

interface V3EpisodeSummary {
  episode_index: number;
  task: string;
  outcome: 'success' | 'failure' | 'recovery';
  length: number;
  duration_s: number;
  cameras: string[];
}

interface V3SessionStatus {
  dataset_name: string;
  model_id: string;
  fps: number;
  camera_names: string[];
  episode_count: number;
  total_frames: number;
  pyarrow_available: boolean;
  episodes: V3EpisodeSummary[];
}

interface ScenePresetItem {
  id: string;
  name: string;
  category: string;
  description: string;
  cameras: string[];
}

interface LeRobotV3PanelProps {
  activeModelId: string;
  onSceneLoaded: (modelId: string) => void;
  onToast: (msg: string) => void;
}

export const LeRobotV3Panel: React.FC<LeRobotV3PanelProps> = ({
  activeModelId,
  onSceneLoaded,
  onToast,
}) => {
  const [status, setStatus] = useState<V3SessionStatus | null>(null);
  const [presets, setPresets] = useState<ScenePresetItem[]>([]);
  const [datasetName, setDatasetName] = useState('mujolab_v3_tabletop');
  const [taskDesc, setTaskDesc] = useState('pick up the red cube and place it in the green bin');
  const [outcome, setOutcome] = useState<'success' | 'failure' | 'recovery'>('success');
  const [includeGroot, setIncludeGroot] = useState(true);
  const [recording, setRecording] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [composing, setComposing] = useState<string | null>(null);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('so101_tabletop');
  const [exportRes, setExportRes] = useState<{
    filename: string;
    download_url: string;
    episodes: number;
    total_frames: number;
    cameras_encoded: string[];
    data_format: string;
  } | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [st, pr] = await Promise.all([
        apiFetch<V3SessionStatus>('/api/lerobot/v3/session'),
        apiFetch<{ presets: ScenePresetItem[] }>('/api/scene/presets'),
      ]);
      setStatus(st);
      setPresets(pr.presets ?? []);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleComposeScene = async (presetId: string) => {
    setSelectedPresetId(presetId);
    setComposing(presetId);
    try {
      const res = await postJSON<{ model_id: string; name?: string; cameras: string[] }>('/api/scene/compose', {
        preset_id: presetId,
        base_model_id: activeModelId,
        load_into_studio: true,
      });
      onSceneLoaded(res.model_id);
      onToast(`已通过 MjSpec 生成场景并挂载相机 (${res.cameras.join(', ')})`);
      await refresh();
    } catch (err) {
      onToast(err instanceof Error ? err.message : '场景组合失败');
    } finally {
      setComposing(null);
    }
  };

  const handleRecordEpisode = async () => {
    setRecording(true);
    try {
      const st = await postJSON<V3SessionStatus>('/api/lerobot/v3/session/record_demo', {
        duration_sec: 1.5,
        task_description: taskDesc,
        outcome,
        render_cameras: true,
      });
      setStatus(st);
      onToast(`已录制第 #${st.episode_count} 回合（标签: ${outcome}）`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '录制回合失败');
    } finally {
      setRecording(false);
    }
  };

  const handleDeleteEp = async (idx: number) => {
    try {
      const resp = await fetch(`/api/lerobot/v3/session/episodes/${idx}`, { method: 'DELETE' });
      const data = await resp.json();
      setStatus(data);
    } catch {
      /* ignore */
    }
  };

  const handleExportV3 = async () => {
    setExporting(true);
    try {
      const res = await postJSON<any>('/api/lerobot/v3/session/export', {
        dataset_name: datasetName,
        include_groot_modality: includeGroot,
      });
      setExportRes(res);
      onToast(`已导出标准 LeRobot v3.0 数据集 (${res.episodes} 回合 · ${res.cameras_encoded.length} 路 MP4)`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '导出 LeRobot v3.0 失败');
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="h-full w-full overflow-y-auto p-4 bg-[var(--ide-bg)] text-[var(--ide-ink)]">
      <div className="max-w-5xl mx-auto space-y-4">
        {/* Step 1: MjSpec Scene & Virtual Camera Presets */}
        <div className="studio-card rounded-lg p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Layers className="w-4 h-4 text-[var(--ide-accent)]" />
              第一步：选择或通过 MjSpec 组合多相机任务场景
            </div>
            <span className="text-[11px] font-mono-num text-[var(--ide-ink-subtle)]">当前舞台: {activeModelId}</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
            {presets.map((p) => {
              const isSelected = selectedPresetId === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  disabled={composing !== null}
                  onClick={() => void handleComposeScene(p.id)}
                  className={`text-left p-3 rounded-md border transition cursor-pointer space-y-1.5 ${
                    isSelected
                      ? 'bg-[var(--ide-accent-soft)]/50 border-[var(--ide-accent)] ring-1 ring-[var(--ide-accent)]/25'
                      : 'bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border-[var(--ide-border)] hover:border-[var(--ide-accent)]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-xs font-semibold">{p.name}</span>
                    {composing === p.id ? (
                      <Loader2 className="w-3 h-3 animate-spin text-[var(--ide-accent)] shrink-0" />
                    ) : isSelected ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-[var(--ide-accent)] shrink-0" />
                    ) : null}
                  </div>
                  <p className="text-[10.5px] text-[var(--ide-ink-muted)] line-clamp-2 leading-relaxed">
                    {p.description}
                  </p>
                  <div className="text-[10px] font-mono-num text-[var(--ide-accent)] flex items-center gap-1">
                    <Camera className="w-3 h-3" /> {p.cameras.join(' · ')}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Step 2 & 3: Multi-Episode Recorder & True LeRobot v3.0 + GR00T Exporter */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-5 studio-card rounded-lg p-4 space-y-3">
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Database className="w-4 h-4 text-[var(--ide-accent)]" />
              第二步：多回合多相机采集与标签管理
            </div>

            <label className="block space-y-1 text-xs">
              <span className="text-[11px] text-[var(--ide-ink-muted)]">数据集名称</span>
              <input
                value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)}
                className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] font-mono-num text-xs outline-none focus:border-[var(--ide-accent)]"
              />
            </label>

            <label className="block space-y-1 text-xs">
              <span className="text-[11px] text-[var(--ide-ink-muted)]">任务自然语言描述 (tasks.parquet)</span>
              <input
                value={taskDesc}
                onChange={(e) => setTaskDesc(e.target.value)}
                className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs outline-none focus:border-[var(--ide-accent)]"
              />
            </label>

            <div className="space-y-1 text-xs">
              <span className="text-[11px] text-[var(--ide-ink-muted)]">回合结果标签（支持采集纠错/恢复样本）</span>
              <div className="grid grid-cols-3 gap-1.5">
                {(['success', 'recovery', 'failure'] as const).map((o) => (
                  <button
                    key={o}
                    type="button"
                    onClick={() => setOutcome(o)}
                    className={`h-7 rounded border text-[11px] font-medium cursor-pointer ${
                      outcome === o
                        ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)] text-[var(--ide-accent)]'
                        : 'bg-[var(--ide-panel)] border-[var(--ide-border)] text-[var(--ide-ink-muted)]'
                    }`}
                  >
                    {o === 'success' ? '成功样本' : o === 'recovery' ? '纠错恢复' : '失败样本'}
                  </button>
                ))}
              </div>
            </div>

            <label className="flex items-center gap-2 text-[11px] text-[var(--ide-ink-muted)] cursor-pointer">
              <input type="checkbox" checked={includeGroot} onChange={(e) => setIncludeGroot(e.target.checked)} />
              <span>
                同步生成 NVIDIA GR00T{' '}
                <code className="px-1 py-0.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] font-mono-num text-[10px]">
                  meta/modality.json
                </code>
              </span>
            </label>

            <div className="flex gap-2 pt-1">
              <button
                type="button"
                disabled={recording}
                onClick={() => void handleRecordEpisode()}
                className={`flex-1 h-8 rounded text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer transition ${
                  !status?.episode_count
                    ? 'bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white'
                    : 'bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border-strong)] text-[var(--ide-ink)]'
                }`}
              >
                {recording ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
                采集 1 个多相机回合
              </button>
              <button
                type="button"
                disabled={exporting || !status?.episode_count}
                onClick={() => void handleExportV3()}
                className={`flex-1 h-8 rounded text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer transition disabled:opacity-45 ${
                  status?.episode_count
                    ? 'bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white'
                    : 'bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[var(--ide-ink-muted)]'
                }`}
              >
                {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                导出 LeRobot v3.0
              </button>
            </div>
          </div>

          <div className="lg:col-span-7 studio-card rounded-lg p-4 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold">
                已录制回合队列 ({status?.episode_count ?? 0} 回合 · {status?.total_frames ?? 0} 帧)
              </span>
              <span
                title={
                  status?.pyarrow_available
                    ? 'PyArrow 已就绪，将输出原生 LeRobot v3.0 Parquet 文件'
                    : '当前环境未装 PyArrow，使用 JSONL 兼容格式导出（可执行 pip install pyarrow 启用原生 Parquet）'
                }
                className="text-[10.5px] font-mono-num px-2 py-0.5 rounded-full bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[var(--ide-ink-muted)]"
              >
                {status?.pyarrow_available ? 'Parquet 原生格式' : 'JSONL 兼容格式'}
              </span>
            </div>

            {exportRes && (
              <div className="p-3 rounded-md bg-[var(--ide-ok-soft)] border border-[var(--ide-ok)]/30 flex items-center justify-between gap-2 text-xs">
                <div>
                  <div className="font-semibold text-[var(--ide-ok)] flex items-center gap-1">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    LeRobot v3.0 导出就绪：{exportRes.filename}
                  </div>
                  <div className="text-[10.5px] font-mono-num text-[var(--ide-ink-muted)] mt-0.5">
                    {exportRes.episodes} 回合 · {exportRes.total_frames} 帧 · 格式 {exportRes.data_format} · 视频路:{' '}
                    {exportRes.cameras_encoded.join(', ') || '无'}
                  </div>
                </div>
                <a
                  href={exportRes.download_url}
                  download
                  className="h-7 px-3 rounded bg-[var(--ide-ok)] text-white text-[11px] font-medium inline-flex items-center gap-1 shrink-0"
                >
                  <Download className="w-3 h-3" /> 下载 Zip
                </a>
              </div>
            )}

            {!status || status.episodes.length === 0 ? (
              <div className="py-10 text-center text-xs text-[var(--ide-ink-subtle)] bg-[var(--ide-panel)] rounded border border-[var(--ide-border)]">
                点击左侧“采集 1 个多相机回合”录制同步视频与关节轨迹，支持多回合合并分片导出。
              </div>
            ) : (
              <div className="divide-y divide-[var(--ide-border)] border border-[var(--ide-border)] rounded-md max-h-64 overflow-y-auto">
                {status.episodes.map((ep) => (
                  <div
                    key={ep.episode_index}
                    className="px-3 py-2 bg-[var(--ide-surface)] flex items-center justify-between gap-2 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-mono-num font-semibold">Ep #{ep.episode_index}</span>
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${
                            ep.outcome === 'success'
                              ? 'bg-[var(--ide-ok-soft)] text-[var(--ide-ok)]'
                              : ep.outcome === 'recovery'
                                ? 'bg-[var(--ide-warn-soft)] text-[var(--ide-warn)]'
                                : 'bg-[var(--ide-danger-soft)] text-[var(--ide-danger)]'
                          }`}
                        >
                          {ep.outcome}
                        </span>
                        <span className="text-[11px] text-[var(--ide-ink-muted)] truncate">{ep.task}</span>
                      </div>
                      <div className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)] mt-0.5">
                        {ep.length} 帧 ({ep.duration_s}s) · 相机: {ep.cameras.join(', ') || '仅关节'}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleDeleteEp(ep.episode_index)}
                      className="p-1 rounded hover:bg-[var(--ide-danger-soft)] text-[var(--ide-ink-subtle)] hover:text-[var(--ide-danger)] cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
