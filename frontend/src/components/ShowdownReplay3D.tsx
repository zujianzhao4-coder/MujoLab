import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Eye, EyeOff, Layers, Loader2, Pause, Play, RotateCcw } from 'lucide-react';
import { apiFetch, fetchBinary, postJSON } from '@/api/client';
import { MuJoCoViewport } from '@/three/MuJoCoViewport';
import type { Frame3D, SceneManifest, ShowdownResult, SurfacePreset } from '@/types';

type ShowdownTimelinePoint = ShowdownResult['timeline'][number];
type CameraPresetId = 'hero' | 'front' | 'side';

// Module-level scene/mesh cache keyed by model_id for <5ms controller card switching
const SHOWDOWN_SCENE_CACHE = new Map<string, { manifest: SceneManifest; buffer: ArrayBuffer }>();

const CAMERA_PRESETS: Array<{ id: CameraPresetId; label: string }> = [
  { id: 'hero', label: '斜侧' },
  { id: 'front', label: '正面' },
  { id: 'side', label: '侧面' },
];

const PLAYBACK_SPEEDS: Array<{ value: 0.5 | 1; label: string }> = [
  { value: 0.5, label: '0.5×' },
  { value: 1, label: '1×' },
];

export interface ShowdownReplay3DProps {
  result: ShowdownResult;
  activeModelId?: string;
  surfacePreset?: SurfacePreset;
}

function sanitizeReplayManifest(manifest: SceneManifest): SceneManifest {
  return {
    ...manifest,
    geoms: manifest.geoms.filter((g) => g.role !== 'prop'),
  };
}

function formatControllerLabel(controller: string): string {
  if (controller === 'rl_policy') return 'System-0 RL';
  if (controller === 'pd_wbc') return 'PD + WBC';
  return '纯开环 PD';
}

function controllerAccentDot(controller: string): string {
  if (controller === 'rl_policy') return 'bg-emerald-500';
  if (controller === 'pd_wbc') return 'bg-[#0071E3]';
  return 'bg-slate-500';
}

function findFrameIndexAtTime(frames: ShowdownTimelinePoint[], t: number): number {
  const n = frames.length;
  if (n <= 1 || t <= frames[0].t) return 0;
  if (t >= frames[n - 1].t) return n - 1;
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= t) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

export const ShowdownReplay3D: React.FC<ShowdownReplay3DProps> = ({
  result,
  activeModelId,
  surfacePreset = 'asphalt',
}) => {
  const frames = useMemo(
    () => (result.timeline ?? []).filter((pt) => Boolean(pt.geom_xpos_b64 && pt.geom_xmat_b64)),
    [result],
  );
  const hasFrames = frames.length > 0;
  const hasGhostFrames = useMemo(
    () => frames.some((pt) => Boolean(pt.ghost_geom_xpos_b64 && pt.ghost_geom_xmat_b64)),
    [frames],
  );

  const targetModelId = result.scene_model_id || result.model_id || activeModelId || 'robotera_l7';

  const durationS = useMemo(() => {
    const lastT = frames.length > 0 ? frames[frames.length - 1].t : 0;
    const rawDuration = (result as { duration_s?: unknown }).duration_s;
    const declared = typeof rawDuration === 'number' && Number.isFinite(rawDuration) ? rawDuration : 0;
    return Math.max(lastT, declared, 0);
  }, [frames, result]);

  const fallMarkerFrac = useMemo(() => {
    if (result.fall_time_s === null || result.fall_time_s === undefined || frames.length < 2) {
      return null;
    }
    const ft = result.fall_time_s;
    const maxIdx = frames.length - 1;
    if (ft <= frames[0].t) return 0;
    if (ft >= frames[maxIdx].t) return 1;
    for (let i = 0; i < maxIdx; i++) {
      const tA = frames[i].t;
      const tB = frames[i + 1].t;
      if (ft >= tA && ft <= tB) {
        const seg = tB > tA ? (ft - tA) / (tB - tA) : 0;
        return Math.max(0, Math.min(1, (i + seg) / maxIdx));
      }
    }
    return Math.max(0, Math.min(1, ft / Math.max(durationS, 0.001)));
  }, [result.fall_time_s, frames, durationS]);

  const [showGhost, setShowGhost] = useState(true);
  const [speed, setSpeed] = useState<0.5 | 1>(1);
  const [camPreset, setCamPreset] = useState<CameraPresetId>('hero');
  const [isPlaying, setIsPlaying] = useState(true);
  const [frameIdx, setFrameIdx] = useState(0);
  const [sceneReady, setSceneReady] = useState(false);
  const [sceneError, setSceneError] = useState<string | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [viewportMountSeq, setViewportMountSeq] = useState(0);

  const mountRef = useRef<HTMLDivElement | null>(null);
  const vpRef = useRef<MuJoCoViewport | null>(null);
  const loadedModelIdRef = useRef<string>('');
  const sceneLoadSeqRef = useRef<number>(0);

  const framesRef = useRef(frames);
  framesRef.current = frames;
  const targetModelIdRef = useRef(targetModelId);
  targetModelIdRef.current = targetModelId;
  const activeModelIdRef = useRef(activeModelId);
  activeModelIdRef.current = activeModelId;
  const showGhostRef = useRef(showGhost);
  showGhostRef.current = showGhost;
  const speedRef = useRef(speed);
  speedRef.current = speed;
  const surfacePresetRef = useRef<SurfacePreset>(surfacePreset);
  surfacePresetRef.current = surfacePreset;

  const frameIdxRef = useRef(0);
  const simTimeRef = useRef(frames[0]?.t ?? 0);

  const applyFrameAtIndex = useCallback((idx: number) => {
    const vp = vpRef.current;
    const list = framesRef.current;
    if (!vp || list.length === 0) return;
    const safeIdx = Math.max(0, Math.min(idx, list.length - 1));
    const pt = list[safeIdx];
    const frame3d: Frame3D = {
      model_id: targetModelIdRef.current,
      geom_xpos_b64: pt.geom_xpos_b64,
      geom_xmat_b64: pt.geom_xmat_b64,
      ghost_geom_xpos_b64: pt.ghost_geom_xpos_b64,
      ghost_geom_xmat_b64: pt.ghost_geom_xmat_b64,
    };
    vp.applyFrame(frame3d);
  }, []);

  // Mount & cleanly dispose MuJoCoViewport
  useEffect(() => {
    if (!hasFrames || webglError) return;
    const container = mountRef.current;
    if (!container) return;

    let vp: MuJoCoViewport;
    try {
      vp = new MuJoCoViewport(container, {
        onWebGLError: (reason) => setWebglError(reason || 'WebGL 不可用'),
      });
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : 'WebGL 初始化失败');
      return;
    }

    vp.setPointerMode('orbit');
    vp.setOverlays({
      com: false,
      contact_forces: false,
      contact_points: false,
      joint_axes: false,
      collision_hulls: false,
      trail: false,
    });
    vp.setGhostVisible(showGhostRef.current);
    vp.setFollowCom(false);
    vp.setSurfaceStyle(surfacePresetRef.current);

    vpRef.current = vp;
    loadedModelIdRef.current = '';
    setSceneReady(false);
    setViewportMountSeq((n) => n + 1);

    return () => {
      vp.dispose();
      if (vpRef.current === vp) vpRef.current = null;
      loadedModelIdRef.current = '';
      setSceneReady(false);
    };
  }, [hasFrames, webglError]);

  // Reset to t=0 and replay whenever result changes (e.g., switching controller cards)
  useEffect(() => {
    const startT = frames[0]?.t ?? 0;
    simTimeRef.current = startT;
    frameIdxRef.current = 0;
    setFrameIdx(0);
    setIsPlaying(true);
    if (vpRef.current && loadedModelIdRef.current === targetModelId && frames.length > 0) {
      applyFrameAtIndex(0);
    }
  }, [result, frames, targetModelId, applyFrameAtIndex]);

  // Load & cache SceneManifest + binary mesh buffer keyed by model_id
  useEffect(() => {
    if (!hasFrames || webglError || !vpRef.current) return;

    const mountScene = (manifest: SceneManifest, buffer: ArrayBuffer) => {
      const vp = vpRef.current;
      if (!vp) return;
      vp.loadScene(manifest, buffer);
      vp.setSurfaceStyle(surfacePresetRef.current);
      vp.setOverlays({
        com: false,
        contact_forces: false,
        contact_points: false,
        joint_axes: false,
        collision_hulls: false,
        trail: false,
      });
      vp.setGhostVisible(showGhostRef.current);
      vp.setFollowCom(false);
      loadedModelIdRef.current = targetModelId;
      setCamPreset('hero');
      applyFrameAtIndex(frameIdxRef.current);
      setSceneError(null);
      setSceneReady(true);
    };

    if (loadedModelIdRef.current === targetModelId) {
      applyFrameAtIndex(frameIdxRef.current);
      setSceneReady(true);
      setSceneError(null);
      return;
    }

    const cached = SHOWDOWN_SCENE_CACHE.get(targetModelId);
    if (cached) {
      mountScene(cached.manifest, cached.buffer);
      return;
    }

    const reqId = ++sceneLoadSeqRef.current;
    setSceneReady(false);
    setSceneError(null);

    void (async () => {
      try {
        if (activeModelIdRef.current && activeModelIdRef.current !== targetModelId) {
          await postJSON('/api/sim/load', { model_id: targetModelId });
        }
        let manifest = await apiFetch<SceneManifest>('/api/sim/scene');
        if (reqId !== sceneLoadSeqRef.current || !vpRef.current) return;

        if (manifest.model_id !== targetModelId) {
          await postJSON('/api/sim/load', { model_id: targetModelId });
          manifest = await apiFetch<SceneManifest>('/api/sim/scene');
          if (reqId !== sceneLoadSeqRef.current || !vpRef.current) return;
        }

        const binUrl = manifest.mesh_buffer?.url || `/api/sim/meshes/${encodeURIComponent(targetModelId)}.bin`;
        const buffer = await fetchBinary(binUrl);
        if (reqId !== sceneLoadSeqRef.current || !vpRef.current) return;

        const cleanManifest = sanitizeReplayManifest(manifest);
        SHOWDOWN_SCENE_CACHE.set(targetModelId, { manifest: cleanManifest, buffer });
        while (SHOWDOWN_SCENE_CACHE.size > 12) {
          const oldest = SHOWDOWN_SCENE_CACHE.keys().next().value;
          if (!oldest) break;
          SHOWDOWN_SCENE_CACHE.delete(oldest);
        }

        mountScene(cleanManifest, buffer);
      } catch (err) {
        if (reqId === sceneLoadSeqRef.current) {
          setSceneError(err instanceof Error ? err.message : '3D 场景加载失败');
        }
      }
    })();
  }, [hasFrames, targetModelId, webglError, viewportMountSeq, applyFrameAtIndex]);

  // Sync ghost toggle & surface preset live
  useEffect(() => {
    vpRef.current?.setGhostVisible(showGhost);
  }, [showGhost]);

  useEffect(() => {
    if (vpRef.current && sceneReady) {
      vpRef.current.setSurfaceStyle(surfacePreset);
    }
  }, [surfacePreset, sceneReady]);

  // Timestamp-driven requestAnimationFrame playback loop
  useEffect(() => {
    if (!isPlaying || !sceneReady || frames.length <= 1) return;

    const tStart = frames[0].t;
    const tEnd = frames[frames.length - 1].t;
    const avgStep = frames.length > 1 ? Math.max((tEnd - tStart) / (frames.length - 1), 0.016) : 0.05;
    const loopSpan = Math.max(tEnd - tStart + avgStep, 0.05);

    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dt = Math.min(Math.max((now - lastTs) / 1000, 0), 0.1);
      lastTs = now;

      let nextT = simTimeRef.current + dt * speedRef.current;
      if (nextT >= tStart + loopSpan) {
        nextT = tStart + ((nextT - tStart) % loopSpan);
      }
      simTimeRef.current = nextT;

      const nextIdx = findFrameIndexAtTime(frames, nextT);
      if (nextIdx !== frameIdxRef.current) {
        frameIdxRef.current = nextIdx;
        applyFrameAtIndex(nextIdx);
        setFrameIdx(nextIdx);
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, sceneReady, frames, applyFrameAtIndex]);

  const handleTogglePlay = () => {
    setIsPlaying((prev) => !prev);
  };

  const handleReplayFromZero = () => {
    if (frames.length === 0) return;
    simTimeRef.current = frames[0].t;
    frameIdxRef.current = 0;
    applyFrameAtIndex(0);
    setFrameIdx(0);
    setIsPlaying(true);
  };

  const handleScrub = (e: React.ChangeEvent<HTMLInputElement>) => {
    const idx = parseInt(e.target.value, 10);
    if (!Number.isFinite(idx) || frames.length === 0) return;
    const clamped = Math.max(0, Math.min(idx, frames.length - 1));
    frameIdxRef.current = clamped;
    simTimeRef.current = frames[clamped].t;
    applyFrameAtIndex(clamped);
    setFrameIdx(clamped);
  };

  const handleCameraPreset = (preset: CameraPresetId) => {
    setCamPreset(preset);
    vpRef.current?.setCameraPreset(preset);
  };

  if (!hasFrames) return null;

  const clampedIdx = Math.max(0, Math.min(frameIdx, frames.length - 1));
  const currentFrame = frames[clampedIdx];
  const controllerLabel = formatControllerLabel(result.controller);
  const tiltClass =
    currentFrame.fell || currentFrame.tilt_deg >= 30
      ? 'text-rose-600'
      : currentFrame.tilt_deg >= 15
        ? 'text-amber-600'
        : 'text-slate-900';

  return (
    <div className="studio-card rounded-2xl overflow-hidden">
      {/* Compact Header Row */}
      <div className="px-3.5 py-2 border-b border-slate-100 bg-white flex flex-wrap items-center justify-between gap-2 min-w-0">
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 min-w-0">
          <h3 className="text-xs font-bold text-slate-900 flex items-center gap-1.5 whitespace-nowrap">
            <Layers className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />
            <span>3D 真物理 vs 运动学残影回放</span>
          </h3>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-slate-100/90 border border-slate-200/70 text-slate-700 font-medium whitespace-nowrap">
              <span className="w-2 h-2 rounded-full bg-slate-700 shrink-0" />
              实体 = 真物理
            </span>
            {hasGhostFrames && (
              <span
                className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border font-medium whitespace-nowrap transition ${
                  showGhost
                    ? 'bg-[#0071E3]/[0.07] border-[#0071E3]/25 text-[#0071E3]'
                    : 'bg-slate-50 border-slate-200/70 text-slate-400'
                }`}
              >
                <span className="w-2 h-2 rounded-full bg-[#0071E3]/45 ring-1 ring-[#0071E3]/70 shrink-0" />
                残影 = 运动学参考
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          {hasGhostFrames && (
            <button
              type="button"
              onClick={() => setShowGhost((v) => !v)}
              className={`px-2 py-1 rounded-lg border text-[11px] font-semibold inline-flex items-center gap-1 transition cursor-pointer whitespace-nowrap ${
                showGhost
                  ? 'bg-[#0071E3]/10 border-[#0071E3]/30 text-[#0071E3]'
                  : 'bg-slate-50 border-slate-200/80 text-slate-500 hover:bg-slate-100'
              }`}
              title="切换运动学参考残影显示"
            >
              {showGhost ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
              残影
            </button>
          )}

          {/* Speed Toggle (0.5x / 1x) */}
          <div className="inline-flex items-center rounded-lg bg-slate-100/90 border border-slate-200/70 p-0.5">
            {PLAYBACK_SPEEDS.map((opt) => {
              const active = speed === opt.value;
              return (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => setSpeed(opt.value)}
                  className={`px-2 py-0.5 rounded-md text-[11px] font-mono-num font-semibold transition cursor-pointer whitespace-nowrap ${
                    active ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          {/* Camera Presets */}
          <div className="inline-flex items-center rounded-lg bg-slate-100/90 border border-slate-200/70 p-0.5">
            {CAMERA_PRESETS.map((p) => {
              const active = camPreset === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => handleCameraPreset(p.id)}
                  className={`px-2 py-0.5 rounded-md text-[11px] font-semibold transition cursor-pointer whitespace-nowrap ${
                    active ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* 3D WebGL Viewport */}
      <div className="h-[270px] sm:h-[310px] w-full relative studio-cyclorama select-none overflow-hidden">
        <div ref={mountRef} className="w-full h-full" />

        {/* Loading Overlay */}
        {!sceneReady && !webglError && !sceneError && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-50/55 backdrop-blur-[2px] z-20 pointer-events-none">
            <div className="studio-glass rounded-full px-3.5 py-1.5 text-xs font-medium text-slate-700 inline-flex items-center gap-2">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[#0071E3]" />
              正在加载 3D 回放模型…
            </div>
          </div>
        )}

        {/* Fallback Error Overlay */}
        {(webglError || sceneError) && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-50/85 z-20 p-4 text-center">
            <div className="text-xs text-slate-600 max-w-xs">
              3D 回放暂不可用：{webglError || sceneError}
            </div>
          </div>
        )}

        {/* Top-Left Floating HUD Pills */}
        <div className="absolute top-2.5 left-2.5 right-2.5 flex flex-wrap items-center gap-1.5 pointer-events-none z-10">
          <span className="inline-flex items-center gap-1.5 bg-white/88 backdrop-blur-md border border-slate-200/80 rounded-full px-2.5 py-0.5 text-[11px] font-semibold text-slate-800 shadow-2xs whitespace-nowrap">
            <span className={`w-1.5 h-1.5 rounded-full ${controllerAccentDot(result.controller)}`} />
            {controllerLabel}
          </span>
          <span className="bg-white/88 backdrop-blur-md border border-slate-200/80 rounded-full px-2.5 py-0.5 text-[11px] font-mono-num font-semibold text-slate-700 shadow-2xs whitespace-nowrap">
            {currentFrame.t.toFixed(2)}s / {durationS.toFixed(2)}s
          </span>
          {currentFrame.fell && (
            <span className="inline-flex items-center gap-1 bg-rose-600/95 text-white border border-rose-500/80 rounded-full px-2.5 py-0.5 text-[11px] font-bold shadow-xs whitespace-nowrap">
              <span className="w-1.5 h-1.5 rounded-full bg-white animate-pulse" />
              已倒地
            </span>
          )}
        </div>

        {/* Bottom-Left Live Telemetry HUD Pill */}
        <div className="absolute bottom-2.5 left-2.5 right-2.5 flex items-end justify-between gap-2 pointer-events-none z-10">
          <div className="bg-white/88 backdrop-blur-md border border-slate-200/80 rounded-xl px-2.5 py-1 text-[11px] shadow-2xs flex flex-wrap items-center gap-x-3 gap-y-0.5">
            <span className="whitespace-nowrap">
              <span className="text-slate-400 mr-1">倾角</span>
              <span className={`font-mono-num font-semibold ${tiltClass}`}>
                {currentFrame.tilt_deg.toFixed(1)}°
              </span>
            </span>
            <span className="whitespace-nowrap">
              <span className="text-slate-400 mr-1">RMSE</span>
              <span className="font-mono-num font-semibold text-slate-900">
                {currentFrame.joint_rmse_deg.toFixed(1)}°
              </span>
            </span>
            <span className="whitespace-nowrap">
              <span className="text-slate-400 mr-1">地反力 GRF</span>
              <span className="font-mono-num font-semibold text-slate-900">
                {Math.round(currentFrame.grf_n)} N
              </span>
            </span>
          </div>

          <span className="hidden sm:inline-block bg-white/70 backdrop-blur-xs border border-slate-200/60 rounded-full px-2 py-0.5 text-[10px] text-slate-500 whitespace-nowrap">
            拖拽旋转 · 滚轮缩放
          </span>
        </div>
      </div>

      {/* Playback Scrubber Bar */}
      <div className="px-3.5 py-2 border-t border-slate-100 bg-slate-50/75 flex items-center gap-2">
        <button
          type="button"
          onClick={handleTogglePlay}
          title={isPlaying ? '暂停回放' : '继续回放'}
          aria-label={isPlaying ? '暂停回放' : '继续回放'}
          className="w-7 h-7 rounded-lg bg-[#0071E3] hover:bg-blue-700 text-white flex items-center justify-center shadow-2xs transition cursor-pointer shrink-0"
        >
          {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
        </button>

        <button
          type="button"
          onClick={handleReplayFromZero}
          title="从 0.0s 重新播放"
          aria-label="从 0.0s 重新播放"
          className="w-7 h-7 rounded-lg bg-white hover:bg-slate-100 border border-slate-200/80 text-slate-700 flex items-center justify-center transition cursor-pointer shrink-0"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>

        <div className="relative flex-1 flex items-center h-6 min-w-0">
          <input
            type="range"
            min={0}
            max={Math.max(frames.length - 1, 0)}
            step={1}
            value={clampedIdx}
            onChange={handleScrub}
            aria-label="3D 回放进度"
            className="w-full studio-slider cursor-pointer relative z-10"
          />
          {fallMarkerFrac !== null && (
            <div
              className="pointer-events-none absolute top-1/2 -translate-y-1/2 -translate-x-1/2 z-20 flex items-center justify-center"
              style={{ left: `calc(7.5px + (100% - 15px) * ${fallMarkerFrac})` }}
            >
              <span className="w-[3px] h-3.5 rounded-full bg-rose-500 ring-1 ring-white shadow-xs" />
            </div>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0 font-mono-num text-[11px] text-slate-600">
          {result.fall_time_s !== null && result.fall_time_s !== undefined && (
            <span
              className="hidden sm:inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-rose-50 border border-rose-200/80 text-rose-600 text-[10px] font-semibold whitespace-nowrap"
              title={`失衡倒地时刻 ${result.fall_time_s.toFixed(2)}s`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-rose-500" />
              倒地 {result.fall_time_s.toFixed(2)}s
            </span>
          )}
          <span className="tabular-nums text-right min-w-[84px] whitespace-nowrap">
            {currentFrame.t.toFixed(2)}s / {durationS.toFixed(2)}s
          </span>
        </div>
      </div>
    </div>
  );
};
