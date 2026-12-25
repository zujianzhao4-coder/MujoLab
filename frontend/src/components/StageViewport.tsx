import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Axis3D,
  Box,
  Camera,
  ChevronDown,
  CircleDot,
  Compass,
  Crosshair,
  Download,
  Eye,
  Film,
  Footprints,
  Hand,
  Layers,
  Loader2,
  Moon,
  Move,
  PanelLeft,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SkipForward,
  Sparkles,
  Sun,
  Target,
  Video,
  X,
} from 'lucide-react';
import { apiFetch, fetchBinary, postJSON } from '@/api/client';
import { MuJoCoViewport } from '@/three/MuJoCoViewport';

// Module-level scene/mesh cache so switching tabs renders the 3D robot instantaneously (<5ms)
const SCENE_CACHE = new Map<string, { manifest: SceneManifest; buffer: ArrayBuffer }>();

const BUILTIN_SANDBOX_ID = 'mujolab_sandbox_biped';
const BUILTIN_SANDBOX_LABEL = '内置零网格演示人形';

function shortModelName(name: string): string {
  return name.replace(/\s*[（(][^）)]*[）)]\s*/g, '').trim() || name;
}

function formatModelOptionLabel(m: { id: string; name: string; asset_ready?: boolean }): string {
  if (m.id === BUILTIN_SANDBOX_ID) return BUILTIN_SANDBOX_LABEL;
  const base = shortModelName(m.name);
  return m.asset_ready === false ? `${base} (待下载)` : base;
}
import type {
  ControlMode,
  Frame3D,
  ModelSpec,
  PickedBodyInfo,
  PointerMode,
  RenderMode,
  SceneManifest,
  SimOverlays,
  SimState,
  SurfacePreset,
} from '@/types';

interface StageViewportProps {
  simState: SimState | null;
  latestFrame: Frame3D | null;
  renderMode: RenderMode;
  onRenderModeChange: (mode: RenderMode) => void;
  pointerMode: PointerMode;
  onPointerModeChange: (mode: PointerMode) => void;
  models: ModelSpec[];
  onSelectModel: (modelId: string) => void;
  onOpenModelDrawer: () => void;
  onControlModeChange: (mode: ControlMode) => void;
  onSpeedChange: (speed: number) => void;
  onReset: () => void;
  onStepOnce: () => void;
  onToggleOverlay: (key: keyof SimOverlays) => void;
  onCameraPreset: (preset: 'hero' | 'front' | 'side' | 'top' | 'reset') => void;
  onSendWs: (payload: Record<string, unknown>) => boolean;
  onAskDeepSeekAboutBody?: (info: PickedBodyInfo) => void;
  onCiteBodyToAgent?: (info: PickedBodyInfo) => void;
  onExportMp4?: () => void;
  exportingMp4?: boolean;
  compact?: boolean;
  hideSimControls?: boolean;
  allowThrowMode?: boolean;
  onThrowClick?: (azimuthDeg: number, targetHeightM: number) => void;
  externalViewportRef?: React.MutableRefObject<MuJoCoViewport | null>;
  stageTheme?: 'dark' | 'light';
  onStageThemeChange?: (theme: 'dark' | 'light') => void;
  frameless?: boolean;
  inspectorOpen?: boolean;
  onToggleInspector?: () => void;
}

const CONTROL_MODES: Array<{ id: ControlMode; label: string }> = [
  { id: 'standing_hold', label: '站立' },
  { id: 'pd_servo', label: '真物理' },
  { id: 'free_physics', label: '自由' },
  { id: 'paused', label: '暂停' },
];

const SPEEDS = [0.25, 0.5, 1.0, 2.0];

const OVERLAY_ITEMS: Array<{
  key: keyof SimOverlays;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { key: 'com', label: '质心 CoM', icon: CircleDot },
  { key: 'contact_forces', label: '足底接触力', icon: Footprints },
  { key: 'trail', label: '末端轨迹', icon: Activity },
  { key: 'joint_axes', label: '关节坐标轴', icon: Axis3D },
  { key: 'collision_hulls', label: '碰撞包络体', icon: Box },
];

const CAMERA_PRESETS: Array<{ id: 'hero' | 'front' | 'side' | 'top' | 'reset'; label: string }> = [
  { id: 'hero', label: '3/4 主视角' },
  { id: 'front', label: '正面视角' },
  { id: 'side', label: '侧面视角' },
  { id: 'top', label: '俯视视角' },
  { id: 'reset', label: '重置视角' },
];

export const StageViewport: React.FC<StageViewportProps> = ({
  simState,
  latestFrame,
  renderMode,
  onRenderModeChange,
  pointerMode,
  onPointerModeChange,
  models,
  onSelectModel,
  onOpenModelDrawer,
  onControlModeChange,
  onSpeedChange,
  onReset,
  onStepOnce,
  onToggleOverlay,
  onCameraPreset,
  onSendWs,
  onAskDeepSeekAboutBody,
  onCiteBodyToAgent,
  onExportMp4,
  exportingMp4 = false,
  compact = false,
  hideSimControls = false,
  allowThrowMode = false,
  onThrowClick,
  externalViewportRef,
  stageTheme = 'light',
  onStageThemeChange,
  frameless = false,
  inspectorOpen = true,
  onToggleInspector,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const vpRef = useRef<MuJoCoViewport | null>(null);
  const dockRef = useRef<HTMLDivElement | null>(null);
  const loadedKeyRef = useRef<string>('');
  const loadSeqRef = useRef<number>(0);
  const pointerModeRef = useRef<PointerMode>(pointerMode);
  pointerModeRef.current = pointerMode;
  const stageThemeRef = useRef<'dark' | 'light'>(stageTheme);
  stageThemeRef.current = stageTheme;
  const lastServerSelBodyRef = useRef<string>('');
  const lastServerCamRef = useRef<string>('');
  const mjDragRef = useRef<{ active: boolean; lastX: number; lastY: number; lastSent: number }>({
    active: false,
    lastX: 0,
    lastY: 0,
    lastSent: 0,
  });

  const [fps, setFps] = useState(0);
  const [sceneStatus, setSceneStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [webglBroken, setWebglBroken] = useState(false);
  const [picked, setPicked] = useState<PickedBodyInfo | null>(null);
  const [openPopover, setOpenPopover] = useState<null | 'overlays' | 'speed' | 'camera'>(null);
  const [pendingFetchModel, setPendingFetchModel] = useState<{ id: string; name: string } | null>(null);
  const [fetchingModel, setFetchingModel] = useState(false);
  const [fetchError, setFetchError] = useState<string | null>(null);

  useEffect(() => {
    if (!openPopover) return;
    const onDocDown = (e: MouseEvent) => {
      if (dockRef.current && !dockRef.current.contains(e.target as Node)) {
        setOpenPopover(null);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenPopover(null);
    };
    document.addEventListener('mousedown', onDocDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [openPopover]);

  const callbacksRef = useRef({ onSendWs, onThrowClick });
  callbacksRef.current = { onSendWs, onThrowClick };

  // Mount Three.js viewport once when in WebGL mode
  useEffect(() => {
    if (renderMode !== 'webgl' || webglBroken || !mountRef.current) return;
    let vp: MuJoCoViewport;
    try {
      vp = new MuJoCoViewport(mountRef.current, {
        onPickBody: (info) => setPicked(info),
        onPerturbDrag: (dx, dy, bodyName, clear) => {
          const payload = clear
            ? { kind: 'perturb', clear: true }
            : { kind: 'perturb', dx, dy, strength: 170, body_name: bodyName };
          if (!callbacksRef.current.onSendWs(payload)) {
            postJSON('/api/sim/perturb', payload).catch(() => {});
          }
        },
        onIkDrag: (bodyName, targetPos) => {
          const payload = { kind: 'ik_drag', body_name: bodyName, target_pos: targetPos };
          if (!callbacksRef.current.onSendWs(payload)) {
            postJSON('/api/sim/ik_drag', payload).catch(() => {});
          }
        },
        onThrowClick: (azimuthDeg, targetHeightM) => {
          callbacksRef.current.onThrowClick?.(azimuthDeg, targetHeightM);
        },
        onFps: (val) => setFps(val),
        onWebGLError: () => {
          setWebglBroken(true);
          onRenderModeChange('mujoco');
        },
      });
    } catch {
      setWebglBroken(true);
      onRenderModeChange('mujoco');
      return;
    }

    vpRef.current = vp;
    vp.setPointerMode(pointerModeRef.current);
    vp.setStageTheme(stageThemeRef.current);
    if (externalViewportRef) externalViewportRef.current = vp;
    loadedKeyRef.current = '';

    return () => {
      vp.dispose();
      vpRef.current = null;
      if (externalViewportRef) externalViewportRef.current = null;
    };
  }, [renderMode, webglBroken]);

  // Sync pointer mode & overlays & surface style into Three.js
  useEffect(() => {
    vpRef.current?.setPointerMode(pointerMode);
  }, [pointerMode]);

  useEffect(() => {
    if (simState?.overlays) {
      vpRef.current?.setOverlays(simState.overlays);
    }
  }, [simState?.overlays]);

  const surfacePreset: SurfacePreset =
    latestFrame?.environment?.surface_preset ??
    simState?.environment?.surface_preset ??
    'asphalt';

  useEffect(() => {
    vpRef.current?.setStageTheme(stageTheme);
  }, [stageTheme]);

  useEffect(() => {
    vpRef.current?.setSurfaceStyle(surfacePreset);
  }, [surfacePreset]);

  // Load 3D Scene Manifest + Binary Mesh Buffer whenever model_id or scene_epoch changes
  const activeModelId = latestFrame?.model_id ?? simState?.model_id ?? 'robotera_l7';
  const sceneEpoch = latestFrame?.scene_epoch ?? simState?.scene_epoch ?? 0;

  // Listen for 409 missing-asset events emitted by App.tsx when loading an un-downloaded model
  useEffect(() => {
    const onMissing = (ev: Event) => {
      const detail = (ev as CustomEvent<{ model_id?: string; model_name?: string }>).detail;
      if (!detail?.model_id) return;
      const spec = models.find((m) => m.id === detail.model_id);
      const displayName = detail.model_name
        ? shortModelName(detail.model_name)
        : spec
          ? shortModelName(spec.name)
          : detail.model_id;
      setFetchError(null);
      setPendingFetchModel({ id: detail.model_id, name: displayName });
    };
    window.addEventListener('mujolab:model-missing', onMissing as EventListener);
    return () => window.removeEventListener('mujolab:model-missing', onMissing as EventListener);
  }, [models]);

  // Auto-clear pending fetch bar once the model becomes ready or active
  useEffect(() => {
    if (!pendingFetchModel || fetchingModel) return;
    const spec = models.find((m) => m.id === pendingFetchModel.id);
    if (spec?.asset_ready === true || activeModelId === pendingFetchModel.id) {
      setPendingFetchModel(null);
      setFetchError(null);
    }
  }, [models, activeModelId, pendingFetchModel, fetchingModel]);

  const handleModelDropdownChange = (nextId: string) => {
    setFetchError(null);
    const chosen = models.find((m) => m.id === nextId);
    if (chosen && chosen.asset_ready === false) {
      setPendingFetchModel({ id: chosen.id, name: shortModelName(chosen.name) });
      return;
    }
    setPendingFetchModel(null);
    onSelectModel(nextId);
  };

  const handleFetchPendingModel = async () => {
    if (!pendingFetchModel || fetchingModel) return;
    const target = pendingFetchModel;
    setFetchingModel(true);
    setFetchError(null);
    try {
      const res = await fetch(`/api/models/${encodeURIComponent(target.id)}/fetch`, {
        method: 'POST',
        cache: 'no-store',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const msg =
          (typeof data?.detail === 'string' && data.detail) ||
          (typeof data?.detail === 'object' && data.detail?.message) ||
          `拉取失败 (HTTP ${res.status})`;
        throw new Error(msg);
      }
      window.dispatchEvent(new CustomEvent('mujolab:models-changed'));
      if (data?.asset_ready === false) {
        setFetchError('下载完成但资产仍未就绪');
        return;
      }
      setPendingFetchModel(null);
      onSelectModel(target.id);
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : '拉取模型网格失败');
    } finally {
      setFetchingModel(false);
    }
  };

  useEffect(() => {
    if (renderMode !== 'webgl' || webglBroken || !vpRef.current) return;
    const key = `${activeModelId}::${sceneEpoch}`;
    if (loadedKeyRef.current === key) return;

    const cached = SCENE_CACHE.get(key);
    if (cached && vpRef.current) {
      vpRef.current.loadScene(cached.manifest, cached.buffer);
      if (simState?.overlays) vpRef.current.setOverlays(simState.overlays);
      vpRef.current.setSurfaceStyle(surfacePreset);
      if (latestFrame) vpRef.current.applyFrame(latestFrame);
      loadedKeyRef.current = key;
      setSceneStatus('ready');
      return;
    }

    const reqId = ++loadSeqRef.current;
    setSceneStatus('loading');

    (async () => {
      try {
        const manifest = await apiFetch<SceneManifest>('/api/sim/scene');
        const resolvedKey = `${manifest.model_id}::${manifest.scene_epoch ?? sceneEpoch}`;
        let buf = SCENE_CACHE.get(resolvedKey)?.buffer;
        if (!buf) {
          const binUrl = `/api/sim/meshes/${encodeURIComponent(manifest.model_id)}.bin?e=${manifest.scene_epoch ?? 0}`;
          buf = await fetchBinary(binUrl);
          SCENE_CACHE.set(resolvedKey, { manifest, buffer: buf });
          if (SCENE_CACHE.size > 16) {
            const oldest = SCENE_CACHE.keys().next().value;
            if (oldest) SCENE_CACHE.delete(oldest);
          }
        }
        if (reqId !== loadSeqRef.current || !vpRef.current) return;
        vpRef.current.loadScene(manifest, buf);
        if (simState?.overlays) vpRef.current.setOverlays(simState.overlays);
        vpRef.current.setSurfaceStyle(surfacePreset);
        if (latestFrame) vpRef.current.applyFrame(latestFrame);
        loadedKeyRef.current = resolvedKey;
        setSceneStatus('ready');
      } catch (err) {
        console.error('[StageViewport] Failed to load 3D scene:', err);
        if (reqId === loadSeqRef.current) setSceneStatus('error');
      }
    })();
  }, [activeModelId, sceneEpoch, renderMode, webglBroken]);

  // Push live 60fps pose frame into Three.js
  useEffect(() => {
    if (!latestFrame || renderMode !== 'webgl' || !vpRef.current) return;
    vpRef.current.applyFrame(latestFrame);

    // Sync backend/agent body focus & camera changes without fighting local orbit drags
    const sb = latestFrame.selected_body;
    const sbSig =
      sb && typeof sb.body_id === 'number' && sb.body_id > 0
        ? `${sb.body_id}:${(sb.pos || []).map((v) => Number(v).toFixed(2)).join(',')}`
        : '';
    let focusedBodyNow = false;
    if (sbSig !== lastServerSelBodyRef.current) {
      const hadPrev = lastServerSelBodyRef.current !== '' || Boolean(sbSig);
      lastServerSelBodyRef.current = sbSig;
      if (hadPrev && sb && typeof sb.body_id === 'number' && sb.body_id > 0) {
        vpRef.current.highlightBody(sb.body_id);
        if (Array.isArray(sb.pos) && sb.pos.length === 3) {
          vpRef.current.focusOnPointMuJoCo(sb.pos, 0.35);
          focusedBodyNow = true;
        }
      }
    }

    const cam = latestFrame.camera;
    if (cam) {
      const camSig = `${Number(cam.azimuth ?? 0).toFixed(1)}:${Number(cam.elevation ?? 0).toFixed(1)}:${Number(cam.distance_scale ?? 0).toFixed(2)}:${(cam.pan || []).map((v) => Number(v).toFixed(2)).join(',')}`;
      if (!lastServerCamRef.current) {
        lastServerCamRef.current = camSig;
      } else if (camSig !== lastServerCamRef.current) {
        lastServerCamRef.current = camSig;
        if (!focusedBodyNow) {
          vpRef.current.syncServerCamera(cam);
        }
      }
    }

    // Keep picked joint info live
    if (picked && latestFrame.joint_states) {
      const liveJ = latestFrame.joint_states.find((j) => j.body_id === picked.body_id);
      if (liveJ) {
        setPicked((prev) =>
          prev && prev.body_id === liveJ.body_id
            ? { ...prev, joint_name: liveJ.name, q: liveJ.q, lo: liveJ.lo, hi: liveJ.hi, torque: liveJ.torque }
            : prev,
        );
      }
    }
  }, [latestFrame, renderMode]);

  const telemetry = latestFrame?.telemetry ?? simState?.telemetry ?? simState?.metrics;
  const fell = Boolean(telemetry?.fell);
  const tiltDeg = Number(telemetry?.tilt_deg ?? 0);
  const leftGrf = Number(telemetry?.left_grf_n ?? 0);
  const rightGrf = Number(telemetry?.right_grf_n ?? 0);
  const peakTorque = Number(telemetry?.peak_torque_nm ?? 0);
  const selfCol = Number(telemetry?.self_collision_count ?? 0);
  const activeMode = (latestFrame?.control_mode ?? simState?.control_mode ?? 'standing_hold') as ControlMode;
  const activeSpeed = simState?.params?.speed ?? 1.0;
  const overlays = simState?.overlays ?? {
    contact_points: false,
    contact_forces: true,
    com: true,
    joint_axes: false,
    collision_hulls: false,
    trail: true,
  };
  const activeOverlayCount = OVERLAY_ITEMS.reduce((acc, item) => acc + (overlays[item.key] ? 1 : 0), 0);

  const quickModels = models.length
    ? models.slice(0, 6)
    : [
        { id: 'robotera_l7', name: 'Robotera L7', category: 'robotera' },
        { id: 'robotera_star1', name: 'Robotera STAR1', category: 'robotera' },
        { id: 'unitree_g1', name: 'Unitree G1', category: 'humanoid' },
      ];

  const handleCam = (preset: 'hero' | 'front' | 'side' | 'top' | 'reset') => {
    vpRef.current?.setCameraPreset(preset);
    onCameraPreset(preset);
  };

  const degPct =
    picked && picked.q !== undefined && picked.lo !== undefined && picked.hi !== undefined && picked.hi > picked.lo
      ? Math.max(0, Math.min(100, ((picked.q - picked.lo) / (picked.hi - picked.lo)) * 100))
      : 50;

  return (
    <div
      className={`relative w-full h-full ${
        compact ? 'min-h-[188px]' : 'min-h-[300px]'
      } flex flex-col overflow-hidden select-none ${
        frameless
          ? 'bg-[var(--ide-bg)]'
          : 'rounded-lg border border-[var(--ide-border)] bg-[var(--ide-bg)]'
      }`}
    >
      {/* EMBEDDED COMPACT TOOLBAR (only for subviews like Motion / Learn / Playground; main frameless 3D Stage uses calm floating capsule) */}
      {!frameless && (
      <div
        ref={dockRef}
        className={`${
          compact ? 'min-h-[34px] py-1 px-1.5 flex-wrap' : 'h-[34px] px-2'
        } bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex items-center justify-between gap-1 shrink-0 z-20 overflow-visible`}
      >
        {/* Left: Compact Model + Mode + Transport */}
        <div className="flex items-center gap-1 min-w-0">
          <div className="flex items-center gap-1 bg-[var(--ide-surface)] border border-[var(--ide-border)] rounded px-1 h-6 shrink-0">
            <select
              aria-label="选择机器人模型"
              value={activeModelId}
              onChange={(e) => handleModelDropdownChange(e.target.value)}
              className={`bg-transparent text-[11px] font-medium text-[var(--ide-ink)] outline-none cursor-pointer ${
                compact ? 'max-w-[66px]' : 'max-w-[104px]'
              }`}
            >
              {activeModelId === BUILTIN_SANDBOX_ID &&
                !(models.length > 0 ? models : quickModels).some((m) => m.id === BUILTIN_SANDBOX_ID) && (
                  <option value={BUILTIN_SANDBOX_ID}>{BUILTIN_SANDBOX_LABEL}</option>
                )}
              {(models.length > 0 ? models : quickModels).map((m) => (
                <option key={m.id} value={m.id}>
                  {formatModelOptionLabel(m)}
                </option>
              ))}
            </select>
            {!compact && (
              <button
                type="button"
                onClick={onOpenModelDrawer}
                title="浏览全部模型库"
                className="px-1 h-4.5 rounded bg-[var(--ide-surface-hover)] hover:bg-[var(--ide-surface-active)] text-[9.5px] font-mono-num text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] transition flex items-center gap-0.5 cursor-pointer shrink-0"
              >
                <Layers className="w-2.5 h-2.5 text-[var(--ide-accent)]" />
                {models.length || 21}
              </button>
            )}
          </div>

          {!hideSimControls && (
            <>
              {/* Control Mode: Segmented bar on wide stage, compact select in embedded narrow panes */}
              {compact ? (
                <select
                  aria-label="仿真模式"
                  value={activeMode}
                  onChange={(e) => onControlModeChange(e.target.value as ControlMode)}
                  className="h-6 px-1.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[10.5px] font-medium text-[var(--ide-ink)] outline-none cursor-pointer shrink-0"
                >
                  {CONTROL_MODES.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              ) : (
                <div className="flex items-center bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded p-0.5 gap-0.5 shrink-0">
                  {CONTROL_MODES.map((m) => {
                    const active = activeMode === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => onControlModeChange(m.id)}
                        className={`px-1.5 h-5 rounded-[3px] text-[10.5px] font-medium transition cursor-pointer whitespace-nowrap ${
                          active
                            ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] shadow-2xs'
                            : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                        }`}
                      >
                        {m.label}
                      </button>
                    );
                  })}
                </div>
              )}

              {/* Transport: Play/Pause, Step, Reset, Speed */}
              <div className="flex items-center gap-0.5 border-l border-[var(--ide-border)] pl-1 shrink-0">
                <button
                  type="button"
                  title={activeMode === 'paused' ? '继续仿真' : '暂停仿真'}
                  onClick={() => onControlModeChange(activeMode === 'paused' ? 'pd_servo' : 'paused')}
                  className="w-6 h-6 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white flex items-center justify-center transition shrink-0 cursor-pointer"
                >
                  {activeMode === 'paused' ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
                </button>
                {!compact && (
                  <button
                    type="button"
                    title="单步步进 (+5 物理步)"
                    onClick={onStepOnce}
                    className="w-6 h-6 rounded hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition shrink-0 cursor-pointer"
                  >
                    <SkipForward className="w-3 h-3" />
                  </button>
                )}
                <button
                  type="button"
                  title="重置机器人姿态"
                  onClick={() => {
                    vpRef.current?.clearTrail();
                    onReset();
                  }}
                  className="w-6 h-6 rounded hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition shrink-0 cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>

                {!compact && (
                  <div className="relative shrink-0">
                  <button
                    type="button"
                    title="仿真倍速"
                    onClick={() => setOpenPopover((cur) => (cur === 'speed' ? null : 'speed'))}
                    className={`h-6 px-1 rounded text-[10.5px] font-mono-num font-medium inline-flex items-center gap-0.5 transition cursor-pointer ${
                      openPopover === 'speed'
                        ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)]'
                        : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
                    }`}
                  >
                    <span>{activeSpeed}x</span>
                    <ChevronDown className="w-2.5 h-2.5 opacity-60" />
                  </button>
                  {openPopover === 'speed' && (
                    <div className="absolute top-full left-0 mt-1 w-22 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-lg p-1 space-y-0.5 z-30">
                      {SPEEDS.map((sp) => {
                        const active = Math.abs(activeSpeed - sp) < 0.05;
                        return (
                          <button
                            key={sp}
                            type="button"
                            onClick={() => {
                              onSpeedChange(sp);
                              setOpenPopover(null);
                            }}
                            className={`w-full h-6 px-2 rounded text-[11px] font-mono-num font-medium flex items-center justify-between transition cursor-pointer ${
                              active
                                ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)]'
                                : 'text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)]'
                            }`}
                          >
                            <span>{sp}x</span>
                            {active && <span className="w-1.5 h-1.5 rounded-full bg-[var(--ide-accent)]" />}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
                )}
              </div>
            </>
          )}
        </div>

        {/* Right: Pointer Modes + Overlays + Camera + Render Engine + Stage Lighting + Export */}
        <div className="flex items-center gap-1 shrink-0">
          <div
            id="sim-pointer-mode"
            className="flex items-center bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded p-0.5 shrink-0"
          >
            {[
              { id: 'orbit' as PointerMode, label: '轨道', icon: Compass },
              { id: 'perturb' as PointerMode, label: '推拉', icon: Hand },
              { id: 'ik' as PointerMode, label: 'IK', icon: Move },
              ...(allowThrowMode ? [{ id: 'throw' as PointerMode, label: '扔球', icon: Target }] : []),
            ].map((pm) => {
              const Icon = pm.icon;
              const active = pointerMode === pm.id;
              return (
                <button
                  key={pm.id}
                  type="button"
                  title={`指针模式：${pm.label}`}
                  onClick={() => onPointerModeChange(pm.id)}
                  className={`h-5 ${compact ? 'px-1' : 'px-1.5'} rounded-[3px] text-[10.5px] font-medium flex items-center gap-1 transition cursor-pointer ${
                    active
                      ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] shadow-2xs'
                      : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                  }`}
                >
                  <Icon className="w-3 h-3" />
                  <span className="hidden 2xl:inline">{pm.label}</span>
                </button>
              );
            })}
          </div>

          <div id="sim-overlay-pills" className="relative shrink-0">
            <button
              type="button"
              title={`3D 物理显示层 (${activeOverlayCount}/5)`}
              onClick={() => setOpenPopover((cur) => (cur === 'overlays' ? null : 'overlays'))}
              className={`h-6 px-1.5 rounded text-[10.5px] font-medium inline-flex items-center gap-1 border transition cursor-pointer ${
                openPopover === 'overlays'
                  ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] border-[var(--ide-accent)]/40'
                  : 'bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] border-[var(--ide-border)]'
              }`}
            >
              <Layers className="w-3 h-3 text-[var(--ide-accent)]" />
              <span className="font-mono-num text-[10px]">{activeOverlayCount}/5</span>
            </button>
            {openPopover === 'overlays' && (
              <div className="absolute top-full right-0 mt-1 w-48 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-lg p-1.5 space-y-0.5 z-30">
                <div className="px-2 py-0.5 text-[10px] font-semibold text-[var(--ide-ink-subtle)] uppercase tracking-wider">
                  Physics Overlays
                </div>
                {OVERLAY_ITEMS.map((ov) => {
                  const Icon = ov.icon;
                  const active = Boolean(overlays[ov.key]);
                  return (
                    <button
                      key={ov.key}
                      type="button"
                      onClick={() => onToggleOverlay(ov.key)}
                      className={`w-full h-7 px-2 rounded text-[11px] font-medium flex items-center justify-between gap-2 transition cursor-pointer ${
                        active
                          ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-ink)]'
                          : 'text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)]'
                      }`}
                    >
                      <span className="inline-flex items-center gap-1.5 min-w-0">
                        <Icon className={`w-3 h-3 shrink-0 ${active ? 'text-[var(--ide-accent)]' : 'text-[var(--ide-ink-subtle)]'}`} />
                        <span className="truncate">{ov.label}</span>
                      </span>
                      <span
                        className={`w-6 h-3.5 rounded-full p-0.5 flex items-center transition-colors shrink-0 ${
                          active ? 'bg-[var(--ide-accent)] justify-end' : 'bg-[var(--ide-border-strong)] justify-start'
                        }`}
                      >
                        <span className="w-2.5 h-2.5 rounded-full bg-white" />
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="relative shrink-0">
            <button
              type="button"
              title="切换预设相机视角"
              onClick={() => setOpenPopover((cur) => (cur === 'camera' ? null : 'camera'))}
              className={`w-6 h-6 rounded flex items-center justify-center border transition cursor-pointer ${
                openPopover === 'camera'
                  ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] border-[var(--ide-accent)]/40'
                  : 'bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] border-[var(--ide-border)]'
              }`}
            >
              <Eye className="w-3 h-3" />
            </button>
            {openPopover === 'camera' && (
              <div className="absolute top-full right-0 mt-1 w-28 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-lg p-1 space-y-0.5 z-30">
                {CAMERA_PRESETS.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => {
                      handleCam(c.id);
                      setOpenPopover(null);
                    }}
                    className="w-full h-6 px-2 rounded text-[11px] font-medium text-left text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)] transition cursor-pointer"
                  >
                    {c.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            title={renderMode === 'webgl' ? '当前 Three.js 3D，点击切至 MuJoCo 离屏渲染' : '当前 MuJoCo 离屏，点击切至 Three.js 3D'}
            onClick={() => onRenderModeChange(renderMode === 'webgl' ? 'mujoco' : 'webgl')}
            className="w-6 h-6 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center shrink-0 transition cursor-pointer"
          >
            {renderMode === 'webgl' ? (
              <Camera className="w-3 h-3 text-[var(--ide-accent)]" />
            ) : (
              <Video className="w-3 h-3 text-[var(--ide-ok)]" />
            )}
          </button>

          {onStageThemeChange && renderMode === 'webgl' && (
            <button
              type="button"
              title={stageTheme === 'dark' ? '切换 3D 视口至白棚背景' : '切换 3D 视口至工程暗棚'}
              onClick={() => onStageThemeChange(stageTheme === 'dark' ? 'light' : 'dark')}
              className="w-6 h-6 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center shrink-0 transition cursor-pointer"
            >
              {stageTheme === 'dark' ? (
                <Sun className="w-3 h-3 text-[var(--ide-warn)]" />
              ) : (
                <Moon className="w-3 h-3 text-[var(--ide-ink-muted)]" />
              )}
            </button>
          )}

          {onExportMp4 && (
            <button
              type="button"
              disabled={exportingMp4}
              onClick={onExportMp4}
              title="导出高清 MP4 仿真视频"
              className="w-6 h-6 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-accent)] flex items-center justify-center shrink-0 transition disabled:opacity-50 cursor-pointer"
            >
              <Film className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>
      )}

      {/* Missing-Asset On-Demand Fetch Strip */}
      {pendingFetchModel && (
        <div
          data-testid="model-fetch-bar"
          className="px-3 py-1.5 flex items-center justify-between gap-2 border-b border-[var(--ide-warn)]/30 bg-[var(--ide-warn-soft)] text-[11px] text-[var(--ide-warn)] shrink-0 z-10"
        >
          <span className="font-medium truncate">
            {pendingFetchModel.name} · 网格资产尚未下载
          </span>
          <div className="flex items-center gap-1.5 shrink-0">
            {fetchError && (
              <span className="text-[10.5px] text-[var(--ide-danger)] max-w-[180px] truncate" title={fetchError}>
                {fetchError}
              </span>
            )}
            <button
              type="button"
              disabled={fetchingModel}
              onClick={() => void handleFetchPendingModel()}
              className="px-2 py-0.5 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] disabled:opacity-60 text-white font-medium flex items-center gap-1 transition cursor-pointer whitespace-nowrap"
            >
              {fetchingModel ? <Loader2 className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />}
              <span>{fetchingModel ? '拉取中…' : '按需下载'}</span>
            </button>
            {!fetchingModel && (
              <button
                type="button"
                aria-label="关闭模型拉取提示"
                onClick={() => {
                  setPendingFetchModel(null);
                  setFetchError(null);
                }}
                className="text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] p-0.5 cursor-pointer"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* UNOBSTRUCTED 3D CANVAS AREA */}
      <div
        className={`relative flex-1 min-h-0 w-full overflow-hidden ${
          stageTheme === 'dark' ? 'studio-cyclorama-dark' : 'studio-cyclorama'
        }`}
      >
        {renderMode === 'webgl' && !webglBroken ? (
          <div ref={mountRef} className="w-full h-full" data-testid="threejs-stage" />
        ) : (
          <div
            className="w-full h-full flex items-center justify-center bg-[#12151C] cursor-grab active:cursor-grabbing"
            onPointerDown={(ev) => {
              if (ev.button !== 0) return;
              mjDragRef.current = { active: true, lastX: ev.clientX, lastY: ev.clientY, lastSent: 0 };
              (ev.currentTarget as HTMLDivElement).setPointerCapture?.(ev.pointerId);
            }}
            onPointerMove={(ev) => {
              if (!mjDragRef.current.active) return;
              const now = performance.now();
              if (now - mjDragRef.current.lastSent < 40) return;
              const dx = ev.clientX - mjDragRef.current.lastX;
              const dy = ev.clientY - mjDragRef.current.lastY;
              mjDragRef.current.lastX = ev.clientX;
              mjDragRef.current.lastY = ev.clientY;
              mjDragRef.current.lastSent = now;
              const payload = { kind: 'camera', d_azimuth: -dx * 0.45, d_elevation: -dy * 0.35 };
              if (!onSendWs(payload)) {
                postJSON('/api/sim/camera', payload).catch(() => {});
              }
            }}
            onPointerUp={() => {
              mjDragRef.current.active = false;
            }}
            onPointerCancel={() => {
              mjDragRef.current.active = false;
            }}
            onWheel={(ev) => {
              const payload = { kind: 'camera', d_zoom: ev.deltaY > 0 ? 1.08 : 0.92 };
              if (!onSendWs(payload)) {
                postJSON('/api/sim/camera', payload).catch(() => {});
              }
            }}
          >
            {latestFrame?.frame_jpeg ? (
              <img
                src={`data:image/jpeg;base64,${latestFrame.frame_jpeg}`}
                alt="MuJoCo Offscreen Render"
                draggable={false}
                className="w-full h-full object-contain pointer-events-none"
              />
            ) : (
              <div className="text-xs text-[var(--ide-ink-subtle)]">正在同步 MuJoCo 离屏渲染…</div>
            )}
          </div>
        )}

        {/* Loading shimmer badge */}
        {renderMode === 'webgl' && sceneStatus === 'loading' && (
          <div className="absolute inset-0 pointer-events-none flex items-center justify-center bg-black/20 backdrop-blur-[1px]">
            <div className="studio-glass px-3 py-1.5 rounded-md flex items-center gap-2 text-[11px] font-medium text-[var(--ide-ink)]">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--ide-accent)]" />
              载入网格 ({activeModelId === BUILTIN_SANDBOX_ID ? BUILTIN_SANDBOX_LABEL : activeModelId})…
            </div>
          </div>
        )}

        {/* Main Frameless Stage: Top-Left Inspector Toggle + Calm Telemetry Pill */}
        {frameless && !compact && (
          <div className="absolute top-3 left-3 z-20 flex items-center gap-2">
            {onToggleInspector && (
              <button
                type="button"
                onClick={onToggleInspector}
                title={inspectorOpen ? '收起左侧控制栏 (⌘B)' : '展开左侧控制栏 (⌘B)'}
                className={`w-7 h-7 rounded-md backdrop-blur-md border flex items-center justify-center transition cursor-pointer ${
                  stageTheme === 'dark'
                    ? 'bg-black/45 border-white/15 text-slate-200 hover:bg-black/65'
                    : 'bg-white/90 border-[#D6DCE5] text-[#4B5565] hover:text-[#14181F] shadow-2xs'
                }`}
              >
                <PanelLeft className="w-3.5 h-3.5" />
              </button>
            )}
            <div
              className={`pointer-events-none px-2.5 py-1 rounded-md backdrop-blur-md border flex items-center gap-2 text-[11px] font-mono-num ${
                stageTheme === 'dark'
                  ? 'bg-black/45 border-white/15 text-slate-200'
                  : 'bg-white/90 border-[#D6DCE5] text-[#14181F] shadow-2xs'
              }`}
            >
              <span className="inline-flex items-center gap-1 font-sans font-medium">
                {fell ? (
                  <ShieldAlert className="w-3 h-3 text-[var(--ide-danger)]" />
                ) : (
                  <ShieldCheck className="w-3 h-3 text-[var(--ide-ok)]" />
                )}
                <span
                  style={{
                    color: fell
                      ? 'var(--ide-danger)'
                      : tiltDeg > 14
                        ? 'var(--ide-warn)'
                        : 'var(--ide-ok)',
                  }}
                >
                  {fell ? '失衡' : tiltDeg > 14 ? '倾斜' : '稳定'}
                </span>
              </span>
              <span className="opacity-25">·</span>
              <span>{tiltDeg.toFixed(1)}°</span>
              <span className="hidden xl:inline opacity-70">
                GRF {Math.round(leftGrf)}/{Math.round(rightGrf)}N
              </span>
              {selfCol > 0 && <span className="text-[var(--ide-danger)]">自碰 {selfCol}</span>}
              <span className="opacity-25">·</span>
              <span className="opacity-65">{renderMode === 'webgl' ? `${fps || 60}Hz` : 'MJ'}</span>
            </div>
          </div>
        )}

        {/* Main Frameless Stage: Airy Bottom-Center Floating Control Capsule */}
        {frameless && (
          <div
            ref={dockRef}
            className={`absolute bottom-3.5 left-1/2 -translate-x-1/2 z-20 px-2 py-1 rounded-full backdrop-blur-md border shadow-md flex items-center gap-1 whitespace-nowrap ${
              stageTheme === 'dark'
                ? 'bg-[#171A21]/90 border-white/15 text-slate-200'
                : 'bg-white/94 border-[#D6DCE5] text-[#14181F]'
            }`}
          >
            {/* Transport */}
            <button
              type="button"
              title={activeMode === 'paused' ? '继续仿真' : '暂停仿真'}
              onClick={() => onControlModeChange(activeMode === 'paused' ? 'pd_servo' : 'paused')}
              className="w-6.5 h-6.5 rounded-full bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white flex items-center justify-center transition cursor-pointer"
            >
              {activeMode === 'paused' ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
            </button>
            <button
              type="button"
              title="单步步进 (+5 物理步)"
              onClick={onStepOnce}
              className="w-6.5 h-6.5 rounded-full hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
            >
              <SkipForward className="w-3 h-3" />
            </button>
            <button
              type="button"
              title="重置机器人姿态"
              onClick={() => {
                vpRef.current?.clearTrail();
                onReset();
              }}
              className="w-6.5 h-6.5 rounded-full hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
            </button>

            <div className="relative">
              <button
                type="button"
                title="仿真倍速"
                onClick={() => setOpenPopover((cur) => (cur === 'speed' ? null : 'speed'))}
                className="h-6.5 px-1.5 rounded-full text-[11px] font-mono-num font-medium text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)] inline-flex items-center gap-0.5 cursor-pointer"
              >
                <span>{activeSpeed}x</span>
                <ChevronDown className="w-2.5 h-2.5 opacity-60" />
              </button>
              {openPopover === 'speed' && (
                <div className="absolute bottom-full left-0 mb-2 w-20 rounded-lg bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-xl p-1 space-y-0.5 z-30">
                  {SPEEDS.map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      onClick={() => {
                        onSpeedChange(sp);
                        setOpenPopover(null);
                      }}
                      className={`w-full h-6 px-2 rounded text-[11px] font-mono-num flex items-center justify-between cursor-pointer ${
                        Math.abs(activeSpeed - sp) < 0.05
                          ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] font-semibold'
                          : 'text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)]'
                      }`}
                    >
                      <span>{sp}x</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <span className="w-px h-4 bg-[var(--ide-border)] mx-0.5" />

            {/* Pointer Mode */}
            <div id="sim-pointer-mode" className="flex items-center gap-0.5 shrink-0">
              {[
                { id: 'orbit' as PointerMode, label: '轨道', icon: Compass },
                { id: 'perturb' as PointerMode, label: '推拉', icon: Hand },
                { id: 'ik' as PointerMode, label: 'IK', icon: Move },
              ].map((pm) => {
                const Icon = pm.icon;
                const active = pointerMode === pm.id;
                return (
                  <button
                    key={pm.id}
                    type="button"
                    title={`指针模式：${pm.label}`}
                    onClick={() => onPointerModeChange(pm.id)}
                    className={`h-6.5 px-2 rounded-full text-[11px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition cursor-pointer ${
                      active
                        ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)]'
                        : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
                    }`}
                  >
                    <Icon className="w-3 h-3 shrink-0" />
                    <span className="hidden xl:inline">{pm.label}</span>
                  </button>
                );
              })}
            </div>

            <span className="w-px h-4 bg-[var(--ide-border)] mx-0.5" />

            {/* Overlays (opens upward) */}
            <div id="sim-overlay-pills" className="relative">
              <button
                type="button"
                title={`3D 物理显示层 (${activeOverlayCount}/5)`}
                onClick={() => setOpenPopover((cur) => (cur === 'overlays' ? null : 'overlays'))}
                className={`h-6.5 px-2 rounded-full text-[11px] font-mono-num inline-flex items-center gap-1 transition cursor-pointer ${
                  openPopover === 'overlays'
                    ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)]'
                    : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
                }`}
              >
                <Layers className="w-3 h-3 text-[var(--ide-accent)]" />
                <span>{activeOverlayCount}/5</span>
              </button>
              {openPopover === 'overlays' && (
                <div className="absolute bottom-full right-0 mb-2 w-48 rounded-lg bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-xl p-1.5 space-y-0.5 z-30">
                  {OVERLAY_ITEMS.map((ov) => {
                    const Icon = ov.icon;
                    const active = Boolean(overlays[ov.key]);
                    return (
                      <button
                        key={ov.key}
                        type="button"
                        onClick={() => onToggleOverlay(ov.key)}
                        className={`w-full h-7 px-2 rounded text-[11px] font-medium flex items-center justify-between gap-2 cursor-pointer ${
                          active
                            ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-ink)]'
                            : 'text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)]'
                        }`}
                      >
                        <span className="inline-flex items-center gap-1.5">
                          <Icon className={`w-3 h-3 ${active ? 'text-[var(--ide-accent)]' : ''}`} />
                          <span>{ov.label}</span>
                        </span>
                        <span
                          className={`w-6 h-3.5 rounded-full p-0.5 flex items-center ${
                            active ? 'bg-[var(--ide-accent)] justify-end' : 'bg-[var(--ide-border-strong)] justify-start'
                          }`}
                        >
                          <span className="w-2.5 h-2.5 rounded-full bg-white" />
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Camera Presets (opens upward) */}
            <div className="relative">
              <button
                type="button"
                title="预设视角"
                onClick={() => setOpenPopover((cur) => (cur === 'camera' ? null : 'camera'))}
                className="w-6.5 h-6.5 rounded-full hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
              >
                <Eye className="w-3.5 h-3.5" />
              </button>
              {openPopover === 'camera' && (
                <div className="absolute bottom-full right-0 mb-2 w-28 rounded-lg bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-xl p-1 space-y-0.5 z-30">
                  {CAMERA_PRESETS.map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => {
                        handleCam(c.id);
                        setOpenPopover(null);
                      }}
                      className="w-full h-6 px-2 rounded text-[11px] text-left text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)] cursor-pointer"
                    >
                      {c.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="button"
              title={renderMode === 'webgl' ? '切换至 MuJoCo 离屏渲染' : '切换至 Three.js 3D'}
              onClick={() => onRenderModeChange(renderMode === 'webgl' ? 'mujoco' : 'webgl')}
              className="w-6.5 h-6.5 rounded-full hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
            >
              {renderMode === 'webgl' ? (
                <Camera className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
              ) : (
                <Video className="w-3.5 h-3.5 text-[var(--ide-ok)]" />
              )}
            </button>

            {onStageThemeChange && renderMode === 'webgl' && (
              <button
                type="button"
                title={stageTheme === 'dark' ? '切换 3D 舞台至浅色白棚' : '切换 3D 舞台至深色暗棚'}
                onClick={() => onStageThemeChange(stageTheme === 'dark' ? 'light' : 'dark')}
                className="w-6.5 h-6.5 rounded-full hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
              >
                {stageTheme === 'dark' ? (
                  <Sun className="w-3.5 h-3.5 text-[var(--ide-warn)]" />
                ) : (
                  <Moon className="w-3.5 h-3.5" />
                )}
              </button>
            )}

            {onExportMp4 && (
              <button
                type="button"
                disabled={exportingMp4}
                onClick={onExportMp4}
                title="录制高清 MP4"
                className="w-6.5 h-6.5 rounded-full hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-accent)] flex items-center justify-center transition disabled:opacity-50 cursor-pointer"
              >
                <Film className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        )}

        {/* Embedded non-frameless corner telemetry */}
        {!frameless && !compact && (
          <div
            className={`absolute right-2.5 bottom-2 z-10 pointer-events-none px-2.5 py-1 rounded backdrop-blur-sm border flex items-center gap-2 text-[10.5px] font-mono-num ${
              stageTheme === 'dark'
                ? 'bg-black/50 border-white/10 text-slate-200'
                : 'bg-white/88 border-[#D6DCE5] text-[#14181F] shadow-2xs'
            }`}
          >
            <span className="inline-flex items-center gap-1 font-sans font-medium">
              {fell ? (
                <ShieldAlert className="w-3 h-3 text-[var(--ide-danger)]" />
              ) : (
                <ShieldCheck className="w-3 h-3 text-[var(--ide-ok)]" />
              )}
              <span
                style={{
                  color: fell
                    ? 'var(--ide-danger)'
                    : tiltDeg > 14
                      ? 'var(--ide-warn)'
                      : 'var(--ide-ok)',
                }}
              >
                {fell ? '失衡' : tiltDeg > 14 ? '倾斜' : '稳定'}
              </span>
            </span>
            <span className="opacity-25">|</span>
            <span>{tiltDeg.toFixed(1)}°</span>
            <span className="opacity-25">|</span>
            <span className="opacity-65">{renderMode === 'webgl' ? `${fps || 60}Hz` : 'MJ'}</span>
          </div>
        )}

        {/* Compact Picked Joint / Link Inspector (only shown when clicking a limb in 3D) */}
        {picked && (
          <div className="absolute left-2.5 bottom-2.5 z-20 w-60 rounded-md bg-[var(--ide-panel)]/95 backdrop-blur-md border border-[var(--ide-border-strong)] shadow-xl p-2.5 space-y-2">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[9.5px] uppercase tracking-wider font-semibold text-[var(--ide-accent)]">
                  Selected Link
                </div>
                <div className="text-xs font-semibold text-[var(--ide-ink)] truncate" title={picked.body_name}>
                  {picked.body_name}
                </div>
                {picked.joint_name && (
                  <div className="text-[10.5px] font-mono-num text-[var(--ide-ink-muted)] truncate">
                    {picked.joint_name}
                  </div>
                )}
              </div>
              <button
                type="button"
                onClick={() => {
                  setPicked(null);
                  vpRef.current?.highlightBody(null);
                }}
                className="text-[var(--ide-ink-subtle)] hover:text-[var(--ide-ink)] text-xs p-0.5 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>

            {picked.q !== undefined && (
              <div className="space-y-1">
                <div className="flex justify-between text-[10.5px]">
                  <span className="text-[var(--ide-ink-muted)]">角度 / 限位</span>
                  <span className="font-mono-num font-medium text-[var(--ide-ink)]">
                    {((picked.q * 180) / Math.PI).toFixed(1)}°
                    {picked.lo !== undefined && picked.hi !== undefined
                      ? ` [${((picked.lo * 180) / Math.PI).toFixed(0)}°, ${((picked.hi * 180) / Math.PI).toFixed(0)}°]`
                      : ''}
                  </span>
                </div>
                <div className="h-1 rounded-full bg-[var(--ide-border-strong)] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all ${
                      degPct < 8 || degPct > 92 ? 'bg-amber-500' : 'bg-[var(--ide-accent)]'
                    }`}
                    style={{ width: `${degPct}%` }}
                  />
                </div>
                {picked.torque !== undefined && (
                  <div className="flex justify-between text-[10.5px]">
                    <span className="text-[var(--ide-ink-muted)]">力矩</span>
                    <span className="font-mono-num text-[var(--ide-ink)]">{picked.torque.toFixed(2)} N·m</span>
                  </div>
                )}
              </div>
            )}

            <div className="flex items-center gap-1 pt-0.5">
              {picked.point_mujoco && (
                <button
                  type="button"
                  onClick={() => vpRef.current?.focusOnPointMuJoCo(picked.point_mujoco!, 0.45)}
                  className="px-2 py-1 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] font-medium text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] transition flex items-center gap-1 cursor-pointer"
                >
                  <Crosshair className="w-3 h-3" />
                  聚焦
                </button>
              )}
              {onCiteBodyToAgent && (
                <button
                  type="button"
                  onClick={() => onCiteBodyToAgent(picked)}
                  className="px-2 py-1 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] font-medium text-[var(--ide-accent)] transition cursor-pointer"
                  title="作为 @ 上下文引用添加到右侧 Agent"
                >
                  @ 引用
                </button>
              )}
              {onAskDeepSeekAboutBody && (
                <button
                  type="button"
                  onClick={() => onAskDeepSeekAboutBody(picked)}
                  className="flex-1 py-1 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-[10.5px] font-medium text-white transition flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Sparkles className="w-3 h-3" />
                  问 Agent
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
