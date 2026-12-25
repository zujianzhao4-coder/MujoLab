import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  FileArchive,
  FlipHorizontal2,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Video,
  X,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import { StageViewport } from '@/components/StageViewport';
import type {
  ControlMode,
  Frame3D,
  LeRobotExportResponse,
  ModelSpec,
  MotionItem,
  PointerMode,
  PoseTrackData,
  RenderMode,
  RLPreparedMotion,
  SimOverlays,
  SimState,
} from '@/types';

interface MotionViewProps {
  simState: SimState | null;
  latestFrame: Frame3D | null;
  models: ModelSpec[];
  motions: MotionItem[];
  renderMode: RenderMode;
  onRenderModeChange: (mode: RenderMode) => void;
  pointerMode: PointerMode;
  onPointerModeChange: (mode: PointerMode) => void;
  onSelectModel: (modelId: string) => void;
  onOpenModelDrawer: () => void;
  onControlModeChange: (mode: ControlMode) => void;
  onSpeedChange: (speed: number) => void;
  onReset: () => void;
  onStepOnce: () => void;
  onToggleOverlay: (key: keyof SimOverlays) => void;
  onCameraPreset: (preset: 'hero' | 'front' | 'side' | 'top' | 'reset') => void;
  onSendWs: (payload: Record<string, unknown>) => boolean;
  onMotionsChanged: () => void;
  onSendToShowdown: (motionId: string) => void;
  onSendToRL?: (prepared: RLPreparedMotion) => void;
  onOpenGlobalAgent?: (prefillPrompt?: string, extraContext?: Record<string, unknown>) => void;
  onToast: (msg: string) => void;
}

interface PoseBackendInfo {
  id: string;
  label: string;
  available: boolean;
}

const DEFAULT_EDGES: Array<[number, number]> = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [27, 31],
  [24, 26], [26, 28], [28, 30], [28, 32],
];

export const MotionView: React.FC<MotionViewProps> = ({
  simState,
  latestFrame,
  models,
  motions,
  renderMode,
  onRenderModeChange,
  pointerMode,
  onPointerModeChange,
  onSelectModel,
  onOpenModelDrawer,
  onControlModeChange,
  onSpeedChange,
  onReset,
  onStepOnce,
  onToggleOverlay,
  onCameraPreset,
  onSendWs,
  onMotionsChanged,
  onSendToShowdown,
  onSendToRL,
  onOpenGlobalAgent,
  onToast,
}) => {
  const [selectedMotionId, setSelectedMotionId] = useState<string>('');
  const [targetModelId, setTargetModelId] = useState<string>(() =>
    simState?.model_id && !simState.model_id.includes('hand') ? simState.model_id : 'robotera_l7',
  );
  const [preparingRl, setPreparingRl] = useState(false);
  const [lerobotVersion, setLerobotVersion] = useState<'v2.1' | 'v3.0'>('v2.1');
  const [exportingLerobot, setExportingLerobot] = useState(false);
  const [lerobotResult, setLerobotResult] = useState<LeRobotExportResponse | null>(null);
  const [poseTrack, setPoseTrack] = useState<PoseTrackData | null>(null);
  const [loadingTrack, setLoadingTrack] = useState(false);
  const [backends, setBackends] = useState<PoseBackendInfo[]>([]);
  const [backend, setBackend] = useState('mediapipe_heavy');
  const [extracting, setExtracting] = useState(false);
  const [importingNpz, setImportingNpz] = useState(false);
  const [jobNote, setJobNote] = useState('');

  // Sync Scrubber State
  const [currentTime, setCurrentTime] = useState(0);
  const [playingSync, setPlayingSync] = useState(false);
  const [scrubFrame, setScrubFrame] = useState<Frame3D | null>(null);

  // Instant Recalibration Controls
  const [heightOffsetCm, setHeightOffsetCm] = useState(0);
  const [mirror, setMirror] = useState(false);
  const [trunkPitchDeg, setTrunkPitchDeg] = useState(0);
  const [smoothStrength, setSmoothStrength] = useState(0.5);
  const [trimStart, setTrimStart] = useState(0);
  const [trimEnd, setTrimEnd] = useState(0);
  const [calibrating, setCalibrating] = useState(false);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const seekThrottleRef = useRef<number>(0);
  const currentTimeRef = useRef<number>(0);
  currentTimeRef.current = currentTime;

  useEffect(() => {
    apiFetch<{ backends: PoseBackendInfo[] }>('/api/motions/backends')
      .then((res) => setBackends(res.backends || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedMotionId && motions.length > 0) {
      // Strongly prefer real video-backed L7 motion (e.g. 闪身步_原版视频_robotera_l7) over NPZ-only clips
      const preferred =
        motions.find((m) => m.motion_id === '闪身步_原版视频_robotera_l7') ??
        motions.find((m) => Boolean(m.has_video) && m.model_id === 'robotera_l7') ??
        motions.find((m) => Boolean(m.has_video)) ??
        motions[0];
      setSelectedMotionId(preferred.motion_id);
    }
  }, [motions, selectedMotionId]);

  const loadPoseTrack = async (motionId: string) => {
    if (!motionId) return;
    setLoadingTrack(true);
    setPlayingSync(false);
    try {
      const data = await apiFetch<PoseTrackData>(
        `/api/motions/${encodeURIComponent(motionId)}/pose_track`,
      );
      setPoseTrack(data);
      setCurrentTime(0);
      setTrimStart(data.calibration?.trim_start_s ?? 0);
      setTrimEnd(data.calibration?.trim_end_s ?? Number(data.duration.toFixed(2)));
      setHeightOffsetCm(Math.round((data.calibration?.height_offset_m ?? 0) * 100));
      setMirror(Boolean(data.calibration?.mirror));
      setTrunkPitchDeg(data.calibration?.trunk_pitch_deg ?? 0);
      setSmoothStrength(data.calibration?.smooth_strength ?? 0.5);
      await seekAtTime(motionId, 0, true);
    } catch (err) {
      setPoseTrack(null);
      onToast(err instanceof Error ? err.message : '加载骨架轨迹失败');
    } finally {
      setLoadingTrack(false);
    }
  };

  useEffect(() => {
    setLerobotResult(null);
    setScrubFrame(null);
    if (selectedMotionId) void loadPoseTrack(selectedMotionId);
  }, [selectedMotionId]);

  const seekAtTime = async (motionId: string, tSec: number, force = false) => {
    const now = performance.now();
    if (!force && now - seekThrottleRef.current < 45) return;
    seekThrottleRef.current = now;
    try {
      const res = await postJSON<any>(`/api/motions/${encodeURIComponent(motionId)}/seek`, { t: tSec });
      if (res.geom_xpos_b64 && res.geom_xmat_b64) {
        setScrubFrame({
          model_id: res.model_id || simState?.model_id,
          scene_epoch: res.scene_epoch ?? simState?.scene_epoch,
          geom_xpos_b64: res.geom_xpos_b64,
          geom_xmat_b64: res.geom_xmat_b64,
          com_xyz: res.com_xyz,
          telemetry: latestFrame?.telemetry,
        });
      }
    } catch {
      /* ignore transient seek */
    }
  };

  // Draw 2D confidence-heatmap skeleton onto canvas synchronized with currentTime
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !poseTrack || !poseTrack.timestamps?.length) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Find closest frame index
    const ts = poseTrack.timestamps;
    let idx = 0;
    for (let i = 0; i < ts.length; i++) {
      if (ts[i] <= currentTime) idx = i;
      else break;
    }

    const rawPts = poseTrack.image_xy?.[idx];
    const worldPts = poseTrack.world_xyz?.[idx];
    const vis = poseTrack.visibility?.[idx];
    const fc = poseTrack.foot_contact?.[idx] ?? [0, 0];

    // Check if image_xy has non-degenerate 2D video coordinates; otherwise project world_xyz onto clean blueprint grid!
    let pts: number[][] = rawPts || [];
    const hasValid2D =
      pts.length >= 29 &&
      pts.some((p) => p && (Math.abs(p[0]) > 1e-3 || Math.abs(p[1]) > 1e-3));

    if (!hasValid2D && worldPts && worldPts.length >= 29) {
      // Project 3D world pose cleanly onto normalized [0.15..0.85] viewport coordinates
      const xs = worldPts.map((p) => p?.[0] ?? 0);
      const ys = worldPts.map((p) => p?.[1] ?? 0);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const span = Math.max(maxX - minX, maxY - minY, 0.8);
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      pts = worldPts.map((p) => [
        0.5 + ((p?.[0] ?? 0) - cx) / (span * 1.45),
        0.5 + ((p?.[1] ?? 0) - cy) / (span * 1.35),
      ]);
    }
    if (!pts || !pts.length) return;

    // When no raw MP4 video exists, paint a bright porcelain studio calibration grid behind the skeleton
    if (!poseTrack.has_video) {
      ctx.fillStyle = '#F8FAFC';
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      for (let gx = 40; gx < w; gx += 40) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }
      for (let gy = 40; gy < h; gy += 40) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }
    }

    const edges = poseTrack.edges?.length ? poseTrack.edges : DEFAULT_EDGES;

    // Draw subtle dark backing outline for legibility over bright videos
    ctx.lineCap = 'round';
    for (const [a, b] of edges) {
      if (!pts[a] || !pts[b]) continue;
      const va = vis?.[a] ?? 0.9;
      const vb = vis?.[b] ?? 0.9;
      const conf = Math.min(va, vb);
      const ax = (mirror ? 1 - pts[a][0] : pts[a][0]) * w;
      const ay = pts[a][1] * h;
      const bx = (mirror ? 1 - pts[b][0] : pts[b][0]) * w;
      const by = pts[b][1] * h;

      ctx.strokeStyle = 'rgba(255,255,255,0.85)';
      ctx.lineWidth = 4.5;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();

      ctx.strokeStyle = conf >= 0.72 ? '#059669' : conf >= 0.42 ? '#D97706' : '#E11D48';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }

    // Draw joints colored by confidence
    for (let j = 0; j < pts.length; j++) {
      const p = pts[j];
      if (!p) continue;
      const v = vis?.[j] ?? 0.9;
      if (j < 11 && j !== 0) continue; // skip noisy face sub-points except nose
      const x = (mirror ? 1 - p[0] : p[0]) * w;
      const y = p[1] * h;
      const color = v >= 0.72 ? '#059669' : v >= 0.42 ? '#D97706' : '#E11D48';
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 3.4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Foot Contact Ground Lock Anchors (Left ankle=27/heel=29, Right ankle=28/heel=30)
    const drawFootBadge = (ptIdx: number, locked: number, label: string) => {
      if (!locked || !pts[ptIdx]) return;
      const x = (mirror ? 1 - pts[ptIdx][0] : pts[ptIdx][0]) * w;
      const y = pts[ptIdx][1] * h;
      ctx.strokeStyle = '#2563EB';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(x, y, 11, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = 'rgba(37,99,235,0.92)';
      ctx.fillRect(x - 18, y + 12, 36, 14);
      ctx.fillStyle = '#FFFFFF';
      ctx.font = 'bold 9px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(label, x, y + 22);
    };
    drawFootBadge(27, fc[0], 'L-LOCK');
    drawFootBadge(28, fc[1], 'R-LOCK');
  }, [poseTrack, currentTime, mirror]);

  // Synced playback timer when user hits Play in Sync Scrubber
  useEffect(() => {
    if (!playingSync || !poseTrack) return;
    const vid = videoRef.current;
    if (vid && poseTrack.has_video) {
      vid.currentTime = currentTime;
      vid.play().catch(() => {});
    }
    const timer = window.setInterval(() => {
      const dur = Math.max(poseTrack.duration || 1, 0.2);
      const next = vid && poseTrack.has_video ? vid.currentTime : currentTimeRef.current + 0.05;
      const wrapped = next >= dur ? 0 : next;
      if (next >= dur && vid && poseTrack.has_video) {
        vid.currentTime = 0;
        vid.play().catch(() => {});
      }
      currentTimeRef.current = wrapped;
      setCurrentTime(wrapped);
      if (selectedMotionId) void seekAtTime(selectedMotionId, wrapped);
    }, 50);

    return () => {
      window.clearInterval(timer);
      if (vid) vid.pause();
    };
  }, [playingSync, poseTrack, selectedMotionId]);

  const handleScrub = (nextT: number) => {
    setPlayingSync(false);
    setCurrentTime(nextT);
    if (videoRef.current && poseTrack?.has_video) {
      videoRef.current.currentTime = nextT;
    }
    if (selectedMotionId) void seekAtTime(selectedMotionId, nextT, true);
  };

  const applyCalibration = async (reset = false) => {
    if (!selectedMotionId) return;
    setCalibrating(true);
    try {
      const payload = reset
        ? { reset: true }
        : {
            height_offset_m: heightOffsetCm / 100,
            mirror,
            trunk_pitch_deg: trunkPitchDeg,
            smooth_strength: smoothStrength,
            trim_start_s: trimStart > 0 ? trimStart : null,
            trim_end_s: trimEnd > trimStart + 0.2 ? trimEnd : null,
          };
      const res = await postJSON<any>(`/api/motions/${encodeURIComponent(selectedMotionId)}/recalibrate`, payload);
      onMotionsChanged();
      await loadPoseTrack(selectedMotionId);
      const skateVal =
        res.diagnostics?.foot_skating_mm_s ?? res.metadata?.foot_skating_mm_s ?? res.foot_skating_mm_s ?? 0;
      onToast(
        reset
          ? '已恢复原始重定向轨迹'
          : `精准校准完成 · 滑脚 ${Number(skateVal).toFixed(1)} mm/s`,
      );
    } catch (err) {
      onToast(err instanceof Error ? err.message : '校准失败');
    } finally {
      setCalibrating(false);
    }
  };

  const retargetModels = models.filter(
    (m) =>
      m.robot_type !== 'hand' &&
      m.category !== 'hand_arm' &&
      m.category !== 'quadruped_fun' &&
      !m.id.includes('hand'),
  );

  const handleUploadExtract = async (file: File) => {
    setExtracting(true);
    setJobNote('正在上传视频并执行高精度姿态重定向…');
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('model_id', targetModelId || 'robotera_l7');
      fd.append('pose_backend', backend);
      fd.append('foot_lock', 'true');
      const res = await fetch('/api/motions/extract', { method: 'POST', body: fd });
      if (!res.ok) {
        const errBody = await res.json().catch(() => null);
        throw new Error(errBody?.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      const jobId = data.job?.job_id ?? data.job_id;
      if (jobId) {
        for (let i = 0; i < 180; i++) {
          await new Promise((r) => setTimeout(r, 700));
          const st = await apiFetch<any>(`/api/motions/jobs/${encodeURIComponent(jobId)}`);
          setJobNote(st.stage || st.message || `处理中 ${Math.round((st.progress || 0) * 100)}%`);
          if (st.status === 'done') {
            onMotionsChanged();
            const newMid = st.motion_id ?? st.result?.motion_id;
            if (newMid) setSelectedMotionId(newMid);
            onToast('视频重定向完成！已载入同步校对器');
            break;
          }
          if (st.status === 'failed' || st.status === 'error') throw new Error(st.error || '提取失败');
        }
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : '视频提取失败');
    } finally {
      setExtracting(false);
      setJobNote('');
    }
  };

  const handleImportNpz = async (file: File) => {
    setImportingNpz(true);
    setJobNote('正在解析 GVHMR / SMPL-X .npz 并求解全身微分 IK…');
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('model_id', targetModelId || 'robotera_l7');
      const res = await fetch('/api/motions/import_npz', { method: 'POST', body: fd });
      if (!res.ok) {
        const errBody = await res.json().catch(() => null);
        throw new Error(errBody?.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      onMotionsChanged();
      if (data.motion_id) setSelectedMotionId(data.motion_id);
      const errCm = typeof data.mean_joint_err === 'number' ? (data.mean_joint_err * 100).toFixed(1) : '0.0';
      onToast(`已导入 .npz 轨迹：${data.name || data.motion_id}（${data.frames ?? 0} 帧 · 误差 ${errCm} cm）`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'SMPL-X .npz 导入失败');
    } finally {
      setImportingNpz(false);
      setJobNote('');
    }
  };

  const activeMotion = motions.find((m) => m.motion_id === selectedMotionId) ?? null;
  const isL7Motion = !activeMotion || activeMotion.model_id === 'robotera_l7';
  const duration = Math.max(poseTrack?.duration ?? activeMotion?.duration ?? 1, 0.1);
  const frameIdx = poseTrack?.timestamps?.length
    ? Math.max(0, poseTrack.timestamps.findIndex((t) => t >= currentTime))
    : 0;
  const curErrCm = poseTrack?.frame_err_m?.[frameIdx]
    ? (poseTrack.frame_err_m[frameIdx] * 100).toFixed(1)
    : null;

  const handleExportLeRobot = async () => {
    if (!activeMotion || exportingLerobot) return;
    setExportingLerobot(true);
    try {
      const res = await postJSON<LeRobotExportResponse>('/api/dataset/lerobot/export', {
        motion_id: activeMotion.motion_id,
        format_version: lerobotVersion,
      });
      setLerobotResult(res);
      onToast(`已导出 LeRobot ${res.format_version || lerobotVersion} 数据集：${res.filename}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '导出 LeRobot 数据集失败');
    } finally {
      setExportingLerobot(false);
    }
  };

  const handleAskStudioAgent = () => {
    const mName = activeMotion?.name || activeMotion?.motion_id || '当前动作';
    const skate = Number(activeMotion?.foot_skating_mm_s ?? 0).toFixed(1);
    const errCm = ((activeMotion?.mean_joint_err ?? 0) * 100).toFixed(1);
    const selfCol = ((activeMotion?.self_collision_rate ?? 0) * 100).toFixed(1);
    const prompt = activeMotion
      ? `请帮我分析视频重定向动作「${mName}」（机型 ${activeMotion.model_id}，时长 ${duration.toFixed(2)}s）的质量指标：滑脚率 ${skate} mm/s，均值关节误差 ${errCm} cm，自碰撞率 ${selfCol}%。当前校对时间点 t=${currentTime.toFixed(2)}s，请给出精准校准参数（地面高度、躯干前倾、平滑强度）和送入真物理对照 / RL 模仿训练的建议。`
      : '请介绍如何导入视频或 GVHMR / SMPL-X .npz 轨迹并进行无滑脚全身动作重定向。';
    const ctx = {
      view: 'motion',
      motion_id: activeMotion?.motion_id,
      model_id: activeMotion?.model_id || targetModelId,
      diagnostics: activeMotion
        ? {
            foot_skating_mm_s: activeMotion.foot_skating_mm_s ?? 0,
            mean_joint_err_cm: Number(errCm),
            self_collision_rate: activeMotion.self_collision_rate ?? 0,
            limit_hit_rate: activeMotion.limit_hit_rate ?? 0,
            duration_s: duration,
            current_time_s: currentTime,
          }
        : undefined,
      calibration: {
        height_offset_cm: heightOffsetCm,
        trunk_pitch_deg: trunkPitchDeg,
        smooth_strength: smoothStrength,
        mirror,
      },
    };
    if (onOpenGlobalAgent) {
      onOpenGlobalAgent(prompt, ctx);
    } else {
      onToast('请在顶栏打开 MujoLab Agent 面板查看诊断');
    }
  };

  return (
    <section id="view-motion" className="h-full flex flex-col gap-2.5 p-3 overflow-y-auto">
      {/* TOP BAR: Motion Picker + Target Robot + Video / NPZ Import + Accuracy Metrics */}
      <div className="studio-card rounded-2xl p-2.5 flex flex-wrap items-center justify-between gap-2.5 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-slate-900">
            <Video className="w-4 h-4 text-blue-600" />
            动作迁移与逐帧校对室
          </div>
          <select
            value={selectedMotionId}
            onChange={(e) => setSelectedMotionId(e.target.value)}
            aria-label="选择已迁移的动作"
            className="h-7.5 rounded-lg border border-slate-200 bg-slate-50 px-2 text-xs font-medium text-slate-800 outline-none focus:border-blue-400 max-w-[240px]"
          >
            {motions.map((m) => (
              <option key={m.motion_id} value={m.motion_id}>
                {m.name || m.motion_id} ({m.model_id})
              </option>
            ))}
            {motions.length === 0 && <option value="">暂无已迁移视频动作</option>}
          </select>

          <select
            id="motion-target-model"
            value={targetModelId}
            onChange={(e) => setTargetModelId(e.target.value)}
            title="选择视频提取或 .npz 导入的目标机器人"
            aria-label="目标机器人"
            className="h-7.5 rounded-lg border border-slate-200 bg-white px-2 text-xs text-slate-700 outline-none focus:border-blue-400"
          >
            {retargetModels.length > 0 ? (
              retargetModels.map((m) => (
                <option key={m.id} value={m.id}>
                  目标：{m.name.replace(/\s*[（(][^）)]*[）)]\s*/g, '').trim() || m.id}
                </option>
              ))
            ) : (
              <>
                <option value="robotera_l7">目标：Robotera L7</option>
                <option value="robotera_star1">目标：Robotera Star1</option>
                <option value="unitree_g1">目标：Unitree G1</option>
                <option value="unitree_h1_2">目标：Unitree H1-2</option>
                <option value="robotera_xbot_l">目标：Robotera XBot-L</option>
              </>
            )}
          </select>

          <select
            id="motion-backend"
            value={backend}
            onChange={(e) => setBackend(e.target.value)}
            className="h-7.5 rounded-lg border border-slate-200 bg-white px-2 text-xs text-slate-700 outline-none max-w-[165px]"
          >
            {backends.length > 0 ? (
              backends.map((b) => (
                <option key={b.id} value={b.id} disabled={!b.available}>
                  {b.label} {b.available ? '' : '(未装)'}
                </option>
              ))
            ) : (
              <>
                <option value="mediapipe_heavy">MediaPipe Heavy</option>
                <option value="rtmw3d">RTMW3D WholeBody</option>
                <option value="mediapipe_fast">MediaPipe Fast</option>
              </>
            )}
          </select>

          <label className="h-7.5 px-2.5 rounded-lg bg-white hover:bg-slate-50 border border-slate-200 text-slate-700 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer transition whitespace-nowrap">
            {extracting ? <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-600" /> : <Upload className="w-3.5 h-3.5 text-blue-600" />}
            <span>{extracting ? '提取中…' : '上传视频'}</span>
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/*"
              className="hidden"
              disabled={extracting || importingNpz}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUploadExtract(f);
                e.target.value = '';
              }}
            />
          </label>

          <label
            title="导入 GVHMR 或 SMPL-X 导出的 .npz 人体运动文件"
            className="h-7.5 px-2.5 rounded-lg bg-white hover:bg-slate-50 border border-slate-200 text-slate-700 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer transition whitespace-nowrap"
          >
            {importingNpz ? <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-600" /> : <FileArchive className="w-3.5 h-3.5 text-slate-500" />}
            <span>{importingNpz ? '导入中…' : '导入 .npz'}</span>
            <input
              type="file"
              accept=".npz"
              className="hidden"
              disabled={extracting || importingNpz}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleImportNpz(f);
                e.target.value = '';
              }}
            />
          </label>
          {jobNote && <span className="text-[11px] text-blue-600 font-medium">{jobNote}</span>}
        </div>

        {/* Row 2: Compact Metrics on Left + Calm Secondary Actions + Single Primary CTA on Right */}
        {activeMotion && (
          <div className="w-full pt-2 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex flex-wrap items-center gap-1.5 font-mono-num">
              <span className="px-2 py-0.5 rounded-md bg-emerald-50 border border-emerald-200/80 text-emerald-800 font-medium">
                滑脚 {Number(activeMotion.foot_skating_mm_s ?? 0).toFixed(1)} mm/s
              </span>
              <span className="px-2 py-0.5 rounded-md bg-slate-100 border border-slate-200/80 text-slate-700 font-medium">
                误差 {((activeMotion.mean_joint_err ?? 0) * 100).toFixed(1)} cm
              </span>
              <span className="px-2 py-0.5 rounded-md bg-slate-100 border border-slate-200/80 text-slate-700 font-medium">
                自碰 {((activeMotion.self_collision_rate ?? 0) * 100).toFixed(1)}%
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={handleAskStudioAgent}
                className="h-7 px-2.5 rounded-lg bg-white hover:bg-slate-50 border border-slate-200 text-slate-700 text-[11.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer whitespace-nowrap"
              >
                <span>✦ 诊断轨迹</span>
              </button>
              <button
                type="button"
                onClick={() => onSendToShowdown(activeMotion.motion_id)}
                className="h-7 px-2.5 rounded-lg bg-white hover:bg-slate-50 border border-slate-200 text-slate-700 text-[11.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer whitespace-nowrap"
              >
                <Sparkles className="w-3 h-3 text-slate-500" />
                <span>真物理对照</span>
              </button>
              <div className="inline-flex items-center rounded-lg border border-slate-200 bg-white overflow-hidden">
                <select
                  aria-label="LeRobot 数据集格式版本"
                  value={lerobotVersion}
                  disabled={exportingLerobot}
                  onChange={(e) => setLerobotVersion(e.target.value as 'v2.1' | 'v3.0')}
                  className="h-7 pl-2 pr-1 bg-slate-50 text-[11px] font-mono-num font-medium text-slate-700 outline-none border-r border-slate-200 cursor-pointer"
                >
                  <option value="v2.1">v2.1</option>
                  <option value="v3.0">v3.0</option>
                </select>
                <button
                  id="btn-export-lerobot"
                  type="button"
                  disabled={exportingLerobot}
                  onClick={() => void handleExportLeRobot()}
                  title={`将当前动作导出为 LeRobot ${lerobotVersion} 标准数据集 (.zip)`}
                  className="h-7 px-2.5 hover:bg-slate-50 disabled:opacity-50 text-slate-700 text-[11.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer whitespace-nowrap"
                >
                  {exportingLerobot ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Database className="w-3 h-3 text-emerald-600" />
                  )}
                  <span>{exportingLerobot ? '导出中…' : '导出 LeRobot'}</span>
                </button>
              </div>
              {onSendToRL && (
                <button
                  type="button"
                  disabled={preparingRl}
                  title={
                    isL7Motion
                      ? '将当前 L7 动作编译为 50Hz 参考轨迹并送入 RL 训练台'
                      : '当前内置 MJX 模仿训练默认适配 L7 29-DoF'
                  }
                  onClick={async () => {
                    if (!isL7Motion) {
                      onToast(
                        `当前内置 MJX 模仿训练默认适配 L7 29-DoF（当前动作为 ${activeMotion.model_id}），请先选择 L7 动作或以 Robotera L7 重新提取。`,
                      );
                      return;
                    }
                    setPreparingRl(true);
                    try {
                      const prep = await postJSON<RLPreparedMotion>('/api/rl/prepare_motion', {
                        motion_id: activeMotion.motion_id,
                      });
                      onToast(`已编译参考轨迹（${prep.frames} 帧 · ${prep.duration_s}s），已送入 RL 训练台`);
                      onSendToRL(prep);
                    } catch (err) {
                      onToast(err instanceof Error ? err.message : '编译参考轨迹失败');
                    } finally {
                      setPreparingRl(false);
                    }
                  }}
                  className={`h-7 px-3 rounded-lg text-[11.5px] font-semibold inline-flex items-center gap-1 transition cursor-pointer whitespace-nowrap ${
                    isL7Motion
                      ? 'bg-[#1456D9] hover:bg-[#1047B8] disabled:bg-slate-300 text-white'
                      : 'bg-amber-50 hover:bg-amber-100 border border-amber-200 text-amber-800'
                  }`}
                >
                  {preparingRl ? <Loader2 className="w-3 h-3 animate-spin" /> : <Cpu className="w-3 h-3" />}
                  <span>送入 RL 训练</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              )}
            </div>
          </div>
        )}

        {/* Compact LeRobot Dataset Export & Quality Check Strip */}
        {lerobotResult && (() => {
          const q = lerobotResult.quality ?? lerobotResult.quality_report ?? {};
          const rawScore = q.score ?? q.quality_score ?? lerobotResult.score;
          const scoreNum = typeof rawScore === 'number' && Number.isFinite(rawScore) ? Math.round(rawScore) : null;
          const gradeStr = String(
            q.grade ??
              lerobotResult.grade ??
              (scoreNum !== null ? (scoreNum >= 85 ? 'A' : scoreNum >= 70 ? 'B' : scoreNum >= 55 ? 'C' : 'D') : 'A'),
          );
          const smoothRaw = q.smoothness_score ?? q.smoothness;
          const smoothText =
            typeof smoothRaw === 'number' && Number.isFinite(smoothRaw)
              ? smoothRaw <= 1.0 && smoothRaw >= 0
                ? `${Math.round(smoothRaw * 100)}%`
                : smoothRaw.toFixed(1)
              : null;
          const limitRaw =
            q.limit_saturation_pct ??
            q.joint_limit_saturation_pct ??
            (typeof activeMotion?.limit_hit_rate === 'number' ? activeMotion.limit_hit_rate * 100 : undefined);
          const limitText =
            typeof limitRaw === 'number' && Number.isFinite(limitRaw) ? `${limitRaw.toFixed(1)}%` : null;
          const gradeBadge =
            gradeStr === 'A'
              ? 'bg-emerald-100 text-emerald-800 border-emerald-200'
              : gradeStr === 'B'
                ? 'bg-blue-100 text-blue-800 border-blue-200'
                : 'bg-amber-100 text-amber-800 border-amber-200';
          return (
            <div
              id="lerobot-export-result"
              className="w-full pt-2 mt-0.5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px]"
            >
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <span className="inline-flex items-center gap-1 font-semibold text-emerald-800">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                  <span>LeRobot {lerobotResult.format_version || lerobotVersion}</span>
                </span>
                <span className={`px-2 py-0.5 rounded-full border font-mono-num font-semibold ${gradeBadge}`}>
                  {scoreNum !== null ? `质量评分 ${scoreNum}/100 · 等级 ${gradeStr}` : `质量等级 ${gradeStr}`}
                </span>
                <span className="text-slate-600 font-mono-num">
                  {smoothText !== null ? `平滑度 ${smoothText}` : '平滑度正常'}
                  {' / '}
                  {limitText !== null ? `限位饱和 ${limitText}` : '限位正常'}
                </span>
                <span className="text-slate-400 font-mono-num truncate max-w-[240px]" title={lerobotResult.filename}>
                  {lerobotResult.filename}
                </span>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <a
                  href={lerobotResult.download_url}
                  download={lerobotResult.filename}
                  className="h-7 px-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-[11px] font-semibold inline-flex items-center gap-1 transition"
                >
                  <Download className="w-3 h-3" />
                  <span>下载 .zip</span>
                </a>
                <button
                  type="button"
                  onClick={() => setLerobotResult(null)}
                  aria-label="收起导出结果"
                  className="w-7 h-7 rounded-lg hover:bg-slate-100 text-slate-400 hover:text-slate-600 inline-flex items-center justify-center cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          );
        })()}
      </div>

      {/* MAIN SIDE-BY-SIDE SYNC SCRUBBER */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 flex-1 min-h-[300px]">
        {/* LEFT: Original Video + Confidence-Heatmap Skeleton Overlay */}
        <div className="studio-card rounded-2xl p-2.5 flex flex-col gap-2 min-h-[290px]">
          <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-xs">
            <span className="font-bold text-slate-900 whitespace-nowrap">原视频 + 关键点置信度热力</span>
            <div className="flex items-center gap-2 text-[10px] font-medium shrink-0">
              <span className="flex items-center gap-1 text-emerald-700 whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-emerald-600 shrink-0" />高置信
              </span>
              <span className="flex items-center gap-1 text-amber-700 whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-amber-500 shrink-0" />插值修补
              </span>
              <span className="flex items-center gap-1 text-rose-700 whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-rose-600 shrink-0" />低置信点
              </span>
            </div>
          </div>

          <div className="relative flex-1 rounded-xl overflow-hidden bg-slate-100 border border-slate-200/80 flex items-center justify-center">
            {loadingTrack ? (
              <div className="text-xs text-slate-500 flex items-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-blue-600" />
                正在载入逐帧骨架与源视频…
              </div>
            ) : (
              <>
                {poseTrack?.has_video && poseTrack.video_url && (
                  <video
                    ref={videoRef}
                    src={poseTrack.video_url}
                    muted
                    playsInline
                    className={`w-full h-full object-contain ${mirror ? '-scale-x-100' : ''}`}
                  />
                )}
                <canvas
                  ref={canvasRef}
                  width={640}
                  height={480}
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                />
                {!poseTrack?.has_video && (
                  <div className="absolute top-2.5 left-2.5 studio-glass px-2.5 py-1 rounded-lg text-[10px] font-semibold text-slate-600">
                    3D 骨架正交定位视图（NPZ 轨迹）
                  </div>
                )}
              </>
            )}
            {curErrCm && (
              <div className="absolute top-2.5 right-2.5 studio-glass px-2.5 py-1 rounded-lg text-[10px] font-mono-num font-bold text-slate-800">
                当前帧误差 {curErrCm} cm
              </div>
            )}
          </div>
        </div>

        {/* RIGHT: Synchronized Three.js 3D Robot */}
        <div className="studio-card rounded-2xl p-2.5 flex flex-col gap-2 min-h-[290px]">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-slate-900">Three.js 3D 机器人逐帧同步联动</span>
            <span className="text-[11px] font-mono-num text-slate-500">
              t = {currentTime.toFixed(2)}s / {duration.toFixed(2)}s
            </span>
          </div>
          <div className="flex-1 min-h-0">
            <StageViewport
              simState={simState}
              latestFrame={renderMode === 'webgl' ? (scrubFrame ?? latestFrame) : latestFrame}
              renderMode={renderMode}
              onRenderModeChange={onRenderModeChange}
              pointerMode={pointerMode}
              onPointerModeChange={onPointerModeChange}
              models={models}
              onSelectModel={onSelectModel}
              onOpenModelDrawer={onOpenModelDrawer}
              onControlModeChange={onControlModeChange}
              onSpeedChange={onSpeedChange}
              onReset={onReset}
              onStepOnce={onStepOnce}
              onToggleOverlay={onToggleOverlay}
              onCameraPreset={onCameraPreset}
              onSendWs={onSendWs}
              compact
              hideSimControls={true}
            />
          </div>
        </div>
      </div>

      {/* BOTTOM: Sync Scrubber Bar + 5-Way Instant Calibration Controls */}
      <div className="studio-card rounded-2xl p-3 space-y-2.5 shrink-0">
        {/* Timeline Scrubber */}
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setPlayingSync((p) => !p)}
            className="w-9 h-9 rounded-xl bg-blue-600 hover:bg-blue-700 text-white flex items-center justify-center shrink-0 transition cursor-pointer"
          >
            {playingSync ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          </button>
          <div className="flex-1 space-y-1">
            <input
              type="range"
              min={0}
              max={duration}
              step={0.02}
              value={Math.min(currentTime, duration)}
              onChange={(e) => handleScrub(parseFloat(e.target.value))}
              className="w-full studio-slider"
            />
            <div className="flex justify-between text-[10px] font-mono-num text-slate-400">
              <span>0.00s</span>
              <span>拖动时间轴即可逐帧校对左图骨架锚点与右侧 3D 机器人姿态</span>
              <span>{duration.toFixed(2)}s</span>
            </div>
          </div>
        </div>

        {/* Instant 5-Way Precision Recalibration Strip */}
        <div className="pt-2 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-3 gap-x-3 gap-y-2.5 items-end">
          <div className="space-y-1 min-w-0">
            <div className="flex items-center justify-between gap-1 text-[11px]">
              <span className="text-slate-600 flex items-center gap-1 whitespace-nowrap">
                <SlidersHorizontal className="w-3 h-3 text-blue-600 shrink-0" />
                地面高度校准
              </span>
              <span className="font-mono-num font-bold text-slate-800 whitespace-nowrap">{heightOffsetCm} cm</span>
            </div>
            <input
              type="range"
              min={-15}
              max={15}
              step={1}
              value={heightOffsetCm}
              onChange={(e) => setHeightOffsetCm(parseInt(e.target.value, 10))}
              className="w-full studio-slider"
            />
          </div>

          <div className="space-y-1 min-w-0">
            <div className="flex items-center justify-between gap-1 text-[11px]">
              <span className="text-slate-600 whitespace-nowrap">躯干前倾修正</span>
              <span className="font-mono-num font-bold text-slate-800 whitespace-nowrap">{trunkPitchDeg}°</span>
            </div>
            <input
              type="range"
              min={-15}
              max={15}
              step={1}
              value={trunkPitchDeg}
              onChange={(e) => setTrunkPitchDeg(parseInt(e.target.value, 10))}
              className="w-full studio-slider"
            />
          </div>

          <div className="space-y-1 min-w-0">
            <div className="flex items-center justify-between gap-1 text-[11px]">
              <span className="text-slate-600 flex items-center gap-1 whitespace-nowrap">
                <Activity className="w-3 h-3 text-blue-600 shrink-0" />
                零相位平滑强度
              </span>
              <span className="font-mono-num font-bold text-slate-800 whitespace-nowrap">{smoothStrength.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={smoothStrength}
              onChange={(e) => setSmoothStrength(parseFloat(e.target.value))}
              className="w-full studio-slider"
            />
          </div>

          <div className="flex items-center gap-1.5 min-w-0 h-8">
            <span className="text-[11px] text-slate-600 whitespace-nowrap shrink-0">裁剪(s)</span>
            <input
              type="number"
              step={0.1}
              min={0}
              max={duration}
              value={trimStart}
              onChange={(e) => setTrimStart(parseFloat(e.target.value) || 0)}
              className="flex-1 min-w-0 h-8 rounded-lg border border-slate-200 bg-slate-50 px-2 text-[11px] font-mono-num"
            />
            <span className="text-slate-400">-</span>
            <input
              type="number"
              step={0.1}
              min={0}
              max={duration}
              value={trimEnd}
              onChange={(e) => setTrimEnd(parseFloat(e.target.value) || duration)}
              className="flex-1 min-w-0 h-8 rounded-lg border border-slate-200 bg-slate-50 px-2 text-[11px] font-mono-num"
            />
          </div>

          <button
            type="button"
            onClick={() => setMirror((m) => !m)}
            className={`h-8 px-2.5 rounded-xl border text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer whitespace-nowrap ${
              mirror
                ? 'bg-blue-50 border-blue-400 text-blue-700'
                : 'bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100'
            }`}
          >
            <FlipHorizontal2 className="w-3.5 h-3.5 shrink-0" />
            镜像翻转：{mirror ? '开' : '关'}
          </button>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={calibrating || !selectedMotionId}
              onClick={() => void applyCalibration(false)}
              className="flex-1 h-8 px-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold transition cursor-pointer disabled:opacity-50 whitespace-nowrap"
            >
              {calibrating ? '校准中…' : '应用微调'}
            </button>
            <button
              type="button"
              disabled={calibrating || !selectedMotionId}
              onClick={() => void applyCalibration(true)}
              title="还原原始轨迹"
              className="w-8 h-8 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-600 flex items-center justify-center transition cursor-pointer shrink-0"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>
    </section>
  );
};
