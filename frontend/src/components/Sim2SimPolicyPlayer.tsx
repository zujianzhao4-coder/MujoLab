import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Code2,
  Download,
  Film,
  Keyboard,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import { apiFetch, fetchBinary, postJSON, wsUrl } from '@/api/client';
import { PolicyUploadModal, RLContractModal } from '@/components/PolicyModals';
import { GamepadBadge, PolicyContractAndRewindPanel, useGamepadPoller } from '@/components/PolicyDebugPanels';
import { PolicyEnvPanel, PolicySparklines, PolicyStressPanel, VirtualJoystickPad } from '@/components/Sim2SimSubPanels';
import { MuJoCoViewport } from '@/three/MuJoCoViewport';
import { pickLatestPolicyId } from '@/views/rlLabHelpers';
import type {
  Frame3D,
  PolicyEnvironment,
  PolicyRunnerState,
  PolicyStressReport,
  PolicyWsFrame,
  RLPolicySummary,
  SceneManifest,
  SurfacePreset,
} from '@/types';

const POLICY_SCENE_CACHE = new Map<string, { manifest: SceneManifest; buffer: ArrayBuffer }>();

interface Sim2SimPolicyPlayerProps {
  externalPolicies?: RLPolicySummary[];
  preferredPolicyId?: string | null;
  previewRequest?: { policyId: string; nonce: number } | null;
  refreshSignal?: number;
  defaultControlTab?: 'push' | 'vel' | 'env' | 'qa' | 'debug';
  onPoliciesChanged?: () => void;
  onRequestSim2RealExport?: (policyId: string) => void;
  onOptimizeFromStress?: (report: PolicyStressReport) => void;
  onToast: (msg: string) => void;
}

const PUSH_DIRS = [
  { label: '前 0°', deg: 0 },
  { label: '斜 45°', deg: 45 },
  { label: '侧 90°', deg: 90 },
  { label: '背 180°', deg: 180 },
];

const CMD_PRESETS = [
  { label: '站立', vx: 0.0, vy: 0.0, yaw: 0.0 },
  { label: '前走', vx: 0.5, vy: 0.0, yaw: 0.0 },
  { label: '侧移', vx: 0.0, vy: 0.35, yaw: 0.0 },
  { label: '转向', vx: 0.0, vy: 0.0, yaw: 0.6 },
];

const CAMERA_PRESETS = [
  { id: 'front', label: '正面' },
  { id: 'side', label: '侧面' },
  { id: 'reset', label: '复位' },
] as const;

const DEFAULT_ENV: PolicyEnvironment = {
  gravity_preset: 'earth',
  gravity_z: -9.81,
  surface_preset: 'asphalt',
  friction_mu: 0.9,
  payload_kg: 0,
  wind_n: 0,
  wind_dir_deg: 90,
  kp_scale: 1.0,
  action_delay_steps: 0,
  obs_noise_scale: 0,
};

function policyLabel(p: RLPolicySummary): string {
  const id = (p.policy_id || '').toLowerCase();
  const ver = id.match(/[_-]v(\d+)$/)?.[1];
  const suffix = ver && ver !== '1' ? ` v${ver}` : '';
  if (id.includes('kungfu') || id.includes('kick')) return `功夫双踢腿 · 29轴${suffix}`;
  if (id.includes('jump') || id.includes('squat')) return `深蹲纵跳 · 29轴${suffix}`;
  if (id.includes('shanshenbu') || id.includes('mimic')) return `闪身步 · 29轴${suffix}`;
  if (id.startsWith('l7_walk')) return `全向行走${suffix}`;
  if (id.startsWith('l7_stand')) return `抗推站立${suffix}`;
  if (id.startsWith('xbot_l')) return `XBot-L 行走${suffix}`;
  return p.name || p.policy_id;
}

const rad2deg = (r?: number) => (typeof r === 'number' && Number.isFinite(r) ? (r * 180) / Math.PI : 0);

export const Sim2SimPolicyPlayer: React.FC<Sim2SimPolicyPlayerProps> = ({
  externalPolicies,
  preferredPolicyId,
  previewRequest,
  refreshSignal = 0,
  defaultControlTab = 'push',
  onPoliciesChanged,
  onRequestSim2RealExport,
  onOptimizeFromStress,
  onToast,
}) => {
  const [policies, setPolicies] = useState<RLPolicySummary[]>([]);
  const [uploadedPolicies, setUploadedPolicies] = useState<RLPolicySummary[]>([]);
  const [selectedPolicyId, setSelectedPolicyId] = useState('');
  const [policyState, setPolicyState] = useState<PolicyRunnerState | null>(null);
  const [renderMode, setRenderMode] = useState<'webgl' | 'mjpeg'>('webgl');
  const [webglBroken, setWebglBroken] = useState(false);
  const [sceneTarget, setSceneTarget] = useState<{ modelId: string; epoch: number } | null>(null);
  const [sceneReady, setSceneReady] = useState(false);
  const [sceneLoading, setSceneLoading] = useState(false);
  const [viewportMountSeq, setViewportMountSeq] = useState(0);
  const [showGhost, setShowGhost] = useState(true);
  const [hasGhost, setHasGhost] = useState(false);
  const [showForces, setShowForces] = useState(true);
  const [followCam] = useState(true);
  const [webglCamPreset, setWebglCamPreset] = useState<'hero' | 'front' | 'side' | 'reset'>('hero');
  const [frameJpeg, setFrameJpeg] = useState('');

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [exportingMp4, setExportingMp4] = useState(false);
  const [controlTab, setControlTab] = useState<'push' | 'vel' | 'env' | 'qa' | 'debug'>(defaultControlTab);
  const [showWaveforms, setShowWaveforms] = useState(false);
  const [pushDirDeg, setPushDirDeg] = useState(0);
  const [pushPulse, setPushPulse] = useState<{ forceN: number; ts: number } | null>(null);
  const [cmdVx, setCmdVx] = useState(0);
  const [cmdVy, setCmdVy] = useState(0);
  const [cmdYaw, setCmdYaw] = useState(0);
  const [kbActive, setKbActive] = useState(false);
  const [pressedKeys, setPressedKeys] = useState<Record<string, boolean>>({});
  const [stressRunning, setStressRunning] = useState(false);
  const [stressReports, setStressReports] = useState<Record<string, PolicyStressReport>>({});
  const [draggingCam, setDraggingCam] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [contractOpen, setContractOpen] = useState(false);
  const [confirmDeletePid, setConfirmDeletePid] = useState<string | null>(null);
  const [deletingPid, setDeletingPid] = useState<string | null>(null);

  const cmdTimerRef = useRef<number | null>(null);
  const envTimerRef = useRef<number | null>(null);
  const pendingEnvPatchRef = useRef<Record<string, unknown>>({});
  const lastPreferredRef = useRef<string | null>(null);
  const policyStateRef = useRef<PolicyRunnerState | null>(null);
  policyStateRef.current = policyState;
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const webglContainerRef = useRef<HTMLDivElement | null>(null);
  const vpRef = useRef<MuJoCoViewport | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const renderModeRef = useRef<'webgl' | 'mjpeg'>('webgl');
  const loadedSceneKeyRef = useRef('');
  const sceneLoadSeqRef = useRef(0);
  const latestWebglFrameRef = useRef<Frame3D | null>(null);
  const lastStateCommitRef = useRef(0);
  const showGhostRef = useRef(showGhost);
  showGhostRef.current = showGhost;
  const showForcesRef = useRef(showForces);
  showForcesRef.current = showForces;
  const followCamRef = useRef(followCam);
  followCamRef.current = followCam;
  const envSurfaceRef = useRef<string>(DEFAULT_ENV.surface_preset);
  envSurfaceRef.current = policyState?.environment?.surface_preset ?? DEFAULT_ENV.surface_preset;
  const cmdYawRef = useRef(cmdYaw);
  cmdYawRef.current = cmdYaw;
  const draggingCmdRef = useRef(false);
  const lastPreviewNonceRef = useRef(0);
  const camDragRef = useRef<{ active: boolean; lastX: number; lastY: number; lastSent: number }>({
    active: false,
    lastX: 0,
    lastY: 0,
    lastSent: 0,
  });
  const pressedKeysRef = useRef<Set<string>>(new Set());

  const mergedPolicies = useMemo(() => {
    const map = new Map<string, RLPolicySummary>();
    for (const p of externalPolicies ?? []) map.set(p.policy_id, p);
    for (const p of policies) map.set(p.policy_id, p);
    for (const p of uploadedPolicies) if (!map.has(p.policy_id)) map.set(p.policy_id, p);
    return Array.from(map.values());
  }, [externalPolicies, policies, uploadedPolicies]);

  const fetchState = useCallback(async () => {
    try {
      const [listRes, stRes] = await Promise.all([
        apiFetch<{ policies?: RLPolicySummary[] }>('/api/policy/list').catch(() => null),
        apiFetch<PolicyRunnerState>('/api/policy/state').catch(() => null),
      ]);
      if (listRes?.policies) setPolicies(listRes.policies);
      if (stRes) {
        setPolicyState(stRes);
        if (stRes.policy_id) setSelectedPolicyId((cur) => cur || stRes.policy_id || '');
        if (stRes.cmd_vel && !draggingCmdRef.current) {
          setCmdVx(stRes.cmd_vel.vx ?? 0);
          setCmdVy(stRes.cmd_vel.vy ?? 0);
          setCmdYaw(stRes.cmd_vel.yaw_rate ?? 0);
        }
      }
    } catch {
      /* ignore transient fetch */
    }
  }, []);

  useEffect(() => {
    void fetchState();
  }, [fetchState, refreshSignal]);

  useEffect(() => {
    if (
      preferredPolicyId &&
      preferredPolicyId !== lastPreferredRef.current &&
      mergedPolicies.some((p) => p.policy_id === preferredPolicyId)
    ) {
      lastPreferredRef.current = preferredPolicyId;
      setSelectedPolicyId(preferredPolicyId);
      return;
    }
    if (!selectedPolicyId && mergedPolicies.length > 0) {
      const ids = mergedPolicies.map((p) => p.policy_id);
      const bestId =
        pickLatestPolicyId(ids, 'l7_shanshenbu') ||
        pickLatestPolicyId(ids, 'l7_stand') ||
        mergedPolicies[0].policy_id;
      setSelectedPolicyId(bestId);
    }
  }, [mergedPolicies, preferredPolicyId, selectedPolicyId]);

  const handleSwitchRenderMode = useCallback(
    (nextMode: 'webgl' | 'mjpeg') => {
      if (nextMode === 'webgl' && webglBroken) {
        onToast('当前环境不支持 WebGL，已保持光追渲染模式');
        return;
      }
      renderModeRef.current = nextMode;
      setRenderMode(nextMode);
      const sock = wsRef.current;
      if (sock && sock.readyState === WebSocket.OPEN) {
        try {
          sock.send(JSON.stringify({ kind: 'mode', render_mode: nextMode }));
        } catch {
          /* ignore */
        }
      }
    },
    [webglBroken, onToast],
  );

  useEffect(() => {
    let closed = false;
    let ws: WebSocket | null = null;
    let timer: number | null = null;
    const commitPolicyState = (next: PolicyRunnerState) => {
      const prev = policyStateRef.current;
      const now = performance.now();
      const urgent =
        !prev ||
        prev.running !== next.running ||
        prev.paused !== next.paused ||
        prev.fell !== next.fell ||
        prev.policy_id !== next.policy_id ||
        prev.model_id !== next.model_id ||
        prev.environment?.surface_preset !== next.environment?.surface_preset ||
        prev.last_push?.t !== next.last_push?.t;
      if (urgent || now - lastStateCommitRef.current >= 70) {
        lastStateCommitRef.current = now;
        setPolicyState(next);
      }
    };
    const connect = () => {
      if (closed) return;
      try {
        ws = new WebSocket(wsUrl(`/ws/policy?mode=${renderModeRef.current}`));
      } catch {
        return;
      }
      wsRef.current = ws;
      ws.onopen = () => {
        if (closed || !ws) return;
        try {
          ws.send(JSON.stringify({ kind: 'mode', render_mode: renderModeRef.current }));
        } catch {
          /* ignore */
        }
      };
      ws.onmessage = (ev) => {
        if (closed) return;
        try {
          const msg = JSON.parse(ev.data) as PolicyWsFrame;
          if (msg.type === 'policy_frame') {
            if (msg.frame_jpeg) setFrameJpeg(msg.frame_jpeg);
            if (msg.state) {
              lastStateCommitRef.current = performance.now();
              setPolicyState(msg.state);
            }
          } else if (msg.type === 'policy_webgl_frame') {
            if (msg.state) commitPolicyState(msg.state);
            if (msg.geom_xpos_b64 && msg.geom_xmat_b64) {
              const ghostPresent = Boolean(msg.ghost_geom_xpos_b64 && msg.ghost_geom_xmat_b64);
              setHasGhost((prev) => (prev === ghostPresent ? prev : ghostPresent));
              const mId = msg.model_id || msg.state?.model_id || '';
              const ep = msg.scene_epoch ?? 0;
              if (mId && ep > 0) {
                setSceneTarget((prev) =>
                  prev && prev.modelId === mId && prev.epoch === ep ? prev : { modelId: mId, epoch: ep },
                );
              }
              const frame3d: Frame3D = {
                type: msg.type,
                model_id: msg.model_id,
                scene_epoch: msg.scene_epoch,
                geom_xpos_b64: msg.geom_xpos_b64,
                geom_xmat_b64: msg.geom_xmat_b64,
                ghost_geom_xpos_b64: msg.ghost_geom_xpos_b64,
                ghost_geom_xmat_b64: msg.ghost_geom_xmat_b64,
                com_xyz: msg.com_xyz ?? undefined,
                com_vel_xyz: msg.com_vel_xyz ?? undefined,
                cop_xyz: msg.cop_xyz ?? undefined,
                contacts: msg.contacts,
                joint_states: msg.joint_states,
                perturb: msg.perturb,
                telemetry: msg.telemetry as Frame3D['telemetry'],
              };
              latestWebglFrameRef.current = frame3d;
              if (vpRef.current && loadedSceneKeyRef.current) {
                vpRef.current.applyFrame(frame3d);
              }
            } else {
              setHasGhost((prev) => (prev ? false : prev));
            }
          }
        } catch {
          /* ignore malformed packet */
        }
      };
      ws.onclose = () => {
        if (wsRef.current === ws) wsRef.current = null;
        if (!closed) timer = window.setTimeout(connect, 1500);
      };
      ws.onerror = () => ws?.close();
    };
    connect();
    return () => {
      closed = true;
      if (timer !== null) window.clearTimeout(timer);
      if (cmdTimerRef.current !== null) window.clearTimeout(cmdTimerRef.current);
      if (envTimerRef.current !== null) window.clearTimeout(envTimerRef.current);
      try {
        ws?.close();
      } catch {
        /* ignore */
      }
      wsRef.current = null;
    };
  }, []);

  // Mount & dispose 60 FPS Three.js WebGL viewport when in WebGL mode
  useEffect(() => {
    if (renderMode !== 'webgl' || webglBroken) return;
    const container = webglContainerRef.current;
    if (!container) return;

    let vp: MuJoCoViewport;
    try {
      vp = new MuJoCoViewport(container, {
        onWebGLError: () => {
          setWebglBroken(true);
          renderModeRef.current = 'mjpeg';
          setRenderMode('mjpeg');
          const sock = wsRef.current;
          if (sock && sock.readyState === WebSocket.OPEN) {
            try {
              sock.send(JSON.stringify({ kind: 'mode', render_mode: 'mjpeg' }));
            } catch {
              /* ignore */
            }
          }
        },
      });
    } catch {
      setWebglBroken(true);
      renderModeRef.current = 'mjpeg';
      setRenderMode('mjpeg');
      return;
    }

    vp.setPointerMode('orbit');
    vp.setOverlays({
      com: true,
      contact_forces: showForcesRef.current,
      contact_points: false,
      joint_axes: false,
      collision_hulls: false,
      trail: false,
    });
    vp.setGhostVisible(showGhostRef.current);
    vp.setFollowCom(followCamRef.current);
    vp.setSurfaceStyle((envSurfaceRef.current || 'asphalt') as SurfacePreset);
    vpRef.current = vp;
    loadedSceneKeyRef.current = '';
    setSceneReady(false);
    setViewportMountSeq((n) => n + 1);

    return () => {
      vp.dispose();
      if (vpRef.current === vp) vpRef.current = null;
      loadedSceneKeyRef.current = '';
      setSceneReady(false);
    };
  }, [renderMode, webglBroken]);

  // Fetch & load /api/policy/scene + meshes.bin whenever model_id or scene_epoch changes
  useEffect(() => {
    if (renderMode !== 'webgl' || webglBroken || !vpRef.current || !sceneTarget) return;
    const key = `${sceneTarget.modelId}:${sceneTarget.epoch}`;
    if (loadedSceneKeyRef.current === key) return;

    const applyLoadedScene = (manifest: SceneManifest, buffer: ArrayBuffer, resolvedKey: string) => {
      const vp = vpRef.current;
      if (!vp) return;
      vp.loadScene(manifest, buffer);
      vp.setSurfaceStyle((envSurfaceRef.current || 'asphalt') as SurfacePreset);
      vp.setOverlays({
        com: true,
        contact_forces: showForcesRef.current,
        contact_points: false,
        joint_axes: false,
        collision_hulls: false,
        trail: false,
      });
      vp.setGhostVisible(showGhostRef.current);
      vp.setFollowCom(followCamRef.current);
      if (latestWebglFrameRef.current) {
        vp.applyFrame(latestWebglFrameRef.current);
      }
      loadedSceneKeyRef.current = resolvedKey;
      setWebglCamPreset('hero');
      setSceneReady(true);
      setSceneLoading(false);
    };

    const cached = POLICY_SCENE_CACHE.get(key);
    if (cached) {
      applyLoadedScene(cached.manifest, cached.buffer, key);
      return;
    }

    const reqId = ++sceneLoadSeqRef.current;
    setSceneLoading(true);
    void (async () => {
      try {
        const manifest = await apiFetch<SceneManifest>('/api/policy/scene');
        if (reqId !== sceneLoadSeqRef.current || !vpRef.current) return;
        const resolvedEpoch = manifest.scene_epoch ?? sceneTarget.epoch;
        const resolvedKey = `${manifest.model_id}:${resolvedEpoch}`;
        const existing = POLICY_SCENE_CACHE.get(resolvedKey);
        const binUrl = manifest.mesh_buffer?.url || `/api/policy/meshes.bin?e=${resolvedEpoch}`;
        const buf = existing ? existing.buffer : await fetchBinary(binUrl);
        if (reqId !== sceneLoadSeqRef.current || !vpRef.current) return;
        const entry = { manifest, buffer: buf };
        POLICY_SCENE_CACHE.set(resolvedKey, entry);
        POLICY_SCENE_CACHE.set(key, entry);
        while (POLICY_SCENE_CACHE.size > 12) {
          const oldest = POLICY_SCENE_CACHE.keys().next().value;
          if (!oldest) break;
          POLICY_SCENE_CACHE.delete(oldest);
        }
        applyLoadedScene(manifest, buf, key);
      } catch {
        if (reqId === sceneLoadSeqRef.current) {
          setSceneLoading(false);
        }
      }
    })();
  }, [renderMode, webglBroken, viewportMountSeq, sceneTarget]);

  // Sync surface preset, overlays, ghost visibility & CoM tracking into mounted WebGL viewport
  const activeSurfacePreset = policyState?.environment?.surface_preset ?? DEFAULT_ENV.surface_preset;
  useEffect(() => {
    if (renderMode === 'webgl' && vpRef.current) {
      vpRef.current.setSurfaceStyle((activeSurfacePreset || 'asphalt') as SurfacePreset);
    }
  }, [activeSurfacePreset, renderMode, sceneReady]);

  useEffect(() => {
    if (renderMode === 'webgl' && vpRef.current) {
      vpRef.current.setOverlays({ com: true, contact_forces: showForces, trail: false });
    }
  }, [showForces, renderMode]);

  useEffect(() => {
    if (renderMode === 'webgl' && vpRef.current) {
      vpRef.current.setGhostVisible(showGhost);
    }
  }, [showGhost, renderMode]);

  useEffect(() => {
    if (renderMode === 'webgl' && vpRef.current) {
      vpRef.current.setFollowCom(followCam);
    }
  }, [followCam, renderMode]);

  const handleLoadAndStart = useCallback(
    async (overrideId?: string) => {
      const pid = overrideId || selectedPolicyId;
      if (!pid) return onToast('请先选择一个策略');
      setBusyAction('start');
      try {
        if (!policyState?.policy_id || policyState.policy_id !== pid) {
          const loaded = await postJSON<PolicyRunnerState>('/api/policy/load', { policy_id: pid });
          setPolicyState(loaded);
          if (loaded.cmd_vel) {
            setCmdVx(loaded.cmd_vel.vx ?? 0);
            setCmdVy(loaded.cmd_vel.vy ?? 0);
            setCmdYaw(loaded.cmd_vel.yaw_rate ?? 0);
          }
        }
        setPolicyState(await postJSON<PolicyRunnerState>('/api/policy/start'));
      } catch (err) {
        onToast(err instanceof Error ? err.message : '启动策略失败');
      } finally {
        setBusyAction(null);
      }
    },
    [selectedPolicyId, policyState?.policy_id, onToast],
  );

  useEffect(() => {
    if (!previewRequest || previewRequest.nonce === lastPreviewNonceRef.current) return;
    lastPreviewNonceRef.current = previewRequest.nonce;
    setSelectedPolicyId(previewRequest.policyId);
    void handleLoadAndStart(previewRequest.policyId);
  }, [previewRequest, handleLoadAndStart]);

  const dispatchCmd = useCallback((vx: number, vy: number, yaw: number, immediate = false) => {
    if (cmdTimerRef.current !== null) window.clearTimeout(cmdTimerRef.current);
    const send = () => {
      postJSON<PolicyRunnerState>('/api/policy/command', { vx, vy, yaw_rate: yaw })
        .then((st) => {
          setPolicyState(st);
          draggingCmdRef.current = false;
        })
        .catch(() => {
          draggingCmdRef.current = false;
        });
    };
    if (immediate) send();
    else cmdTimerRef.current = window.setTimeout(send, 75);
  }, []);

  const handleJoystickChange = useCallback(
    (vx: number, vy: number, immediate = true) => {
      draggingCmdRef.current = vx !== 0 || vy !== 0;
      setCmdVx(vx);
      setCmdVy(vy);
      dispatchCmd(vx, vy, cmdYawRef.current, immediate);
    },
    [dispatchCmd],
  );

  // WASD / QE keyboard teleoperation loop when enabled
  useEffect(() => {
    if (!kbActive) {
      pressedKeysRef.current.clear();
      setPressedKeys({});
      return;
    }
    const isTypingTarget = (el: EventTarget | null) => {
      if (!(el instanceof HTMLElement)) return false;
      const tag = el.tagName.toLowerCase();
      return tag === 'input' || tag === 'textarea' || tag === 'select' || el.isContentEditable;
    };
    const syncKeys = () => {
      const ks = pressedKeysRef.current;
      const vx = (ks.has('w') ? 0.6 : 0) - (ks.has('s') ? 0.4 : 0);
      const vy = (ks.has('a') ? 0.35 : 0) - (ks.has('d') ? 0.35 : 0);
      const yaw = (ks.has('q') ? 0.7 : 0) - (ks.has('e') ? 0.7 : 0);
      setCmdVx(vx);
      setCmdVy(vy);
      setCmdYaw(yaw);
      dispatchCmd(vx, vy, yaw, true);
      setPressedKeys({
        w: ks.has('w'),
        a: ks.has('a'),
        s: ks.has('s'),
        d: ks.has('d'),
        q: ks.has('q'),
        e: ks.has('e'),
      });
    };
    const onDown = (ev: KeyboardEvent) => {
      if (isTypingTarget(ev.target)) return;
      const k = ev.key.toLowerCase();
      if (k === ' ') {
        ev.preventDefault();
        const endpoint = policyStateRef.current?.paused ? '/api/policy/start' : '/api/policy/pause';
        void postJSON<PolicyRunnerState>(endpoint).then(setPolicyState).catch(() => {});
        return;
      }
      if (k === 'r') {
        ev.preventDefault();
        void postJSON<PolicyRunnerState>('/api/policy/reset').then(setPolicyState).catch(() => {});
        return;
      }
      if (!['w', 'a', 's', 'd', 'q', 'e'].includes(k)) return;
      ev.preventDefault();
      if (!pressedKeysRef.current.has(k)) {
        pressedKeysRef.current.add(k);
        syncKeys();
      }
    };
    const onUp = (ev: KeyboardEvent) => {
      const k = ev.key.toLowerCase();
      if (!pressedKeysRef.current.has(k)) return;
      pressedKeysRef.current.delete(k);
      syncKeys();
    };
    const onBlur = () => {
      if (pressedKeysRef.current.size > 0) {
        pressedKeysRef.current.clear();
        syncKeys();
      }
    };
    window.addEventListener('keydown', onDown);
    window.addEventListener('keyup', onUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onDown);
      window.removeEventListener('keyup', onUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [kbActive, dispatchCmd]);

  const runAction = async (key: string, path: string, errMsg: string) => {
    setBusyAction(key);
    try {
      const next = await postJSON<PolicyRunnerState>(path);
      setPolicyState(next);
      if (key === 'reset') {
        vpRef.current?.clearTrail();
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : errMsg);
    } finally {
      setBusyAction(null);
    }
  };

  const handlePush = async (forceN: number) => {
    try {
      setPolicyState(
        await postJSON<PolicyRunnerState>('/api/policy/push', {
          force_n: forceN,
          direction_deg: pushDirDeg,
          duration_s: 0.16,
        }),
      );
      const ts = Date.now();
      setPushPulse({ forceN, ts });
      window.setTimeout(() => setPushPulse((cur) => (cur && cur.ts === ts ? null : cur)), 1400);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '推力施加失败，请先启动预览');
    }
  };

  const handleGamepadCommand = useCallback(
    (vx: number, vy: number, yaw: number) => {
      setCmdVx(vx);
      setCmdVy(vy);
      setCmdYaw(yaw);
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ kind: 'command', vx, vy, yaw_rate: yaw }));
      } else {
        dispatchCmd(vx, vy, yaw);
      }
    },
    [dispatchCmd],
  );

  const gamepadInfo = useGamepadPoller(
    Boolean(policyState?.policy_id),
    handleGamepadCommand,
    () => {
      void handlePush(80);
    },
  );

  const handleEnvPatch = useCallback((patch: Record<string, unknown>) => {
    setPolicyState((prev) =>
      prev
        ? {
            ...prev,
            environment: {
              ...(prev.environment ?? DEFAULT_ENV),
              ...(patch.reset_defaults ? DEFAULT_ENV : (patch as Partial<PolicyEnvironment>)),
            },
          }
        : prev,
    );
    if (patch.reset_defaults) {
      pendingEnvPatchRef.current = { reset_defaults: true };
    } else {
      pendingEnvPatchRef.current = { ...pendingEnvPatchRef.current, ...patch };
    }
    if (envTimerRef.current !== null) window.clearTimeout(envTimerRef.current);
    const send = () => {
      envTimerRef.current = null;
      const merged = pendingEnvPatchRef.current;
      pendingEnvPatchRef.current = {};
      if (Object.keys(merged).length === 0) return;
      postJSON<PolicyRunnerState>('/api/policy/environment', merged)
        .then(setPolicyState)
        .catch((err) => {
          onToast(err instanceof Error ? err.message : '策略环境参数更新失败');
        });
    };
    if ('surface_preset' in patch || 'gravity_preset' in patch || 'action_delay_steps' in patch || 'reset_defaults' in patch) {
      send();
    } else {
      envTimerRef.current = window.setTimeout(send, 80);
    }
  }, [onToast]);

  const sendCamera = useCallback((payload: Record<string, unknown>) => {
    postJSON<PolicyRunnerState>('/api/policy/camera', payload)
      .then(setPolicyState)
      .catch(() => {});
  }, []);

  // Native non-passive wheel listener for MJPEG server-camera zoom (WebGL uses OrbitControls natively)
  useEffect(() => {
    const el = viewportRef.current;
    if (!el || renderMode !== 'mjpeg') return;
    let lastWheel = 0;
    const onWheel = (ev: WheelEvent) => {
      if (!frameJpeg) return;
      ev.preventDefault();
      const now = performance.now();
      if (now - lastWheel < 45) return;
      lastWheel = now;
      sendCamera({ d_zoom: ev.deltaY > 0 ? 1.07 : 0.93 });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [renderMode, frameJpeg, sendCamera]);

  const activePolicyMeta = useMemo(
    () => mergedPolicies.find((p) => p.policy_id === (policyState?.policy_id || selectedPolicyId)) ?? null,
    [mergedPolicies, policyState?.policy_id, selectedPolicyId],
  );
  const selectedPolicyMeta = useMemo(
    () => mergedPolicies.find((p) => p.policy_id === (selectedPolicyId || policyState?.policy_id)) ?? null,
    [mergedPolicies, selectedPolicyId, policyState?.policy_id],
  );
  const isMimicPolicy = Boolean(
    activePolicyMeta &&
      (activePolicyMeta.action_dim === 29 ||
        activePolicyMeta.policy_id.toLowerCase().includes('shanshenbu') ||
        activePolicyMeta.policy_id.toLowerCase().includes('mimic')),
  );

  const handleExportMp4 = async () => {
    setExportingMp4(true);
    try {
      const res = await postJSON<{ filename?: string; path?: string }>('/api/policy/export_mp4', {
        duration_sec: isMimicPolicy ? 7.2 : 5.0,
        fps: 24.0,
        aspect_ratio: '16:9',
      });
      onToast(`已导出视频：${res.filename || res.path || 'policy.mp4'}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '导出失败，请先启动策略');
    } finally {
      setExportingMp4(false);
    }
  };

  const handleRunStress = async () => {
    const pid = selectedPolicyId || policyState?.policy_id || '';
    if (!pid) return onToast('请先选择待测试的策略');
    setStressRunning(true);
    try {
      const rep = await postJSON<PolicyStressReport>('/api/policy/stress_test', { policy_id: pid });
      setStressReports((prev) => ({ ...prev, [pid]: rep }));
      onPoliciesChanged?.();
      onToast(`鲁棒性测试完成：${rep.readiness_score.toFixed(1)}/100（${rep.passed_count}/${rep.total_count} 通过）`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '鲁棒性测试执行失败');
    } finally {
      setStressRunning(false);
    }
  };

  const handleDownloadDeployBundle = () => {
    const pid = selectedPolicyId || policyState?.policy_id || '';
    if (!pid) return;
    if (onRequestSim2RealExport) {
      onRequestSim2RealExport(pid);
      return;
    }
    window.open(`/api/rl/export/${encodeURIComponent(pid)}`, '_blank', 'noopener');
    onToast(`正在导出部署包：${pid}_deploy_bundle.zip`);
  };

  const isRunning = Boolean(policyState?.running);
  const isPaused = Boolean(policyState?.paused);
  const isFell = Boolean(policyState?.fell);
  const loadedId = policyState?.policy_id || null;
  const loadedDiffers = Boolean(selectedPolicyId && loadedId && loadedId !== selectedPolicyId);
  const showHud = Boolean(loadedId || isRunning);
  const tiltDeg = Math.hypot(rad2deg(policyState?.base_rpy?.[0]), rad2deg(policyState?.base_rpy?.[1]));
  const leftContact = Boolean(policyState?.foot_contacts?.[0]);
  const rightContact = Boolean(policyState?.foot_contacts?.[1]);
  const env = policyState?.environment ?? DEFAULT_ENV;
  const activeStressPolicyId = selectedPolicyId || loadedId || '';
  const activeStressReport = activeStressPolicyId ? stressReports[activeStressPolicyId] ?? null : null;

  const nonNominalBadges: string[] = [];
  if (Math.abs(env.friction_mu - 0.9) > 0.04) nonNominalBadges.push(`μ=${env.friction_mu.toFixed(2)}`);
  if (env.payload_kg > 0.4) nonNominalBadges.push(`+${env.payload_kg.toFixed(0)}kg`);
  if (env.wind_n > 1) nonNominalBadges.push(`风 ${env.wind_n.toFixed(0)}N`);
  if (env.action_delay_steps > 0) nonNominalBadges.push(`+${env.action_delay_steps * 20}ms`);
  if (env.gravity_preset !== 'earth') nonNominalBadges.push(`${env.gravity_z.toFixed(1)}g`);

  const handleDeleteSelectedPolicy = async () => {
    const pid = selectedPolicyId;
    if (!pid) return;
    if (confirmDeletePid !== pid) {
      setConfirmDeletePid(pid);
      window.setTimeout(() => {
        setConfirmDeletePid((cur) => (cur === pid ? null : cur));
      }, 4500);
      return;
    }
    setDeletingPid(pid);
    setConfirmDeletePid(null);
    try {
      const res = await apiFetch<{ freed_mb?: number; policies?: RLPolicySummary[] }>(
        `/api/policy/${encodeURIComponent(pid)}?include_training_output=true`,
        { method: 'DELETE' },
      );
      const nextList = Array.isArray(res.policies) ? res.policies : [];
      setPolicies(nextList);
      setUploadedPolicies((prev) => prev.filter((p) => p.policy_id !== pid));
      setSelectedPolicyId(nextList[0]?.policy_id ?? '');
      if (policyState?.policy_id === pid) {
        setPolicyState(null);
        setSceneReady(false);
        setSceneTarget(null);
        setFrameJpeg('');
      }
      onToast(`已删除策略 ${pid}${typeof res.freed_mb === 'number' ? `（释放 ${res.freed_mb.toFixed(1)} MB）` : ''}`);
      onPoliciesChanged?.();
    } catch (err) {
      onToast(err instanceof Error ? err.message : '删除策略失败');
    } finally {
      setDeletingPid(null);
    }
  };

  return (
    <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] overflow-hidden flex flex-col">
      {/* Header Row */}
      <div className="px-4 py-3 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2 min-w-0">
        <div className="flex items-center gap-2 shrink-0">
          <span className={`w-2 h-2 rounded-full ${isRunning && !isPaused ? 'bg-emerald-500 animate-pulse' : 'bg-slate-300'}`} />
          <h3 className="text-[14px] font-semibold tracking-tight text-[#1D1D1F] whitespace-nowrap">真重力验证</h3>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 flex-1 justify-end min-w-0">
          <select
            value={selectedPolicyId}
            onChange={(e) => setSelectedPolicyId(e.target.value)}
            aria-label="选择策略"
            className="grow shrink basis-[130px] min-w-[110px] max-w-[190px] h-8 px-2.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 text-xs font-medium text-[#1D1D1F] truncate focus:outline-none focus:ring-2 focus:ring-[#0071E3]/20 focus:border-[#0071E3]"
          >
            {mergedPolicies.length === 0 && <option value="">暂无可用策略</option>}
            {mergedPolicies.map((p) => (
              <option key={p.policy_id} value={p.policy_id}>
                {policyLabel(p)}
              </option>
            ))}
          </select>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => void handleDeleteSelectedPolicy()}
              disabled={!selectedPolicyId || deletingPid !== null}
              title={confirmDeletePid === selectedPolicyId ? '再次点击确认彻底删除该本地策略' : '删除当前选中的本地策略'}
              className={`h-8 px-2 rounded-xl text-xs font-medium inline-flex items-center gap-1 transition cursor-pointer shrink-0 whitespace-nowrap disabled:opacity-40 ${
                confirmDeletePid === selectedPolicyId
                  ? 'bg-rose-600 text-white hover:bg-rose-700'
                  : 'bg-[#F5F7FA] hover:bg-rose-50 text-slate-500 hover:text-rose-600'
              }`}
            >
              {deletingPid === selectedPolicyId ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
              ) : (
                <Trash2 className="w-3.5 h-3.5 shrink-0" />
              )}
              {confirmDeletePid === selectedPolicyId && <span>确认删除</span>}
            </button>

            <button
              type="button"
              onClick={() => setUploadOpen(true)}
              title="导入外部 ONNX 策略"
              className="h-8 px-2.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium inline-flex items-center gap-1 transition cursor-pointer shrink-0 whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5 text-slate-500 shrink-0" />
              <span>导入</span>
            </button>

            <button
              type="button"
              onClick={() => setContractOpen(true)}
              title="查看策略接入接口规范"
              className="h-8 px-2.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium inline-flex items-center gap-1 transition cursor-pointer shrink-0 whitespace-nowrap"
            >
              <Code2 className="w-3.5 h-3.5 text-slate-500 shrink-0" />
              <span>接口</span>
            </button>
            <GamepadBadge pad={gamepadInfo} />
          </div>
        </div>
      </div>

      {/* Viewport + Transport + Controls */}
      <div className="p-4 space-y-3">
        <div
          ref={viewportRef}
          className={`relative w-full aspect-video max-h-[380px] rounded-xl overflow-hidden border border-slate-200/80 studio-cyclorama select-none ${
            renderMode === 'mjpeg' && frameJpeg ? (draggingCam ? 'cursor-grabbing' : 'cursor-grab') : ''
          }`}
          onPointerDown={(e) => {
            if (renderMode !== 'mjpeg' || !frameJpeg || (e.target as HTMLElement).closest('button')) return;
            camDragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY, lastSent: 0 };
            setDraggingCam(true);
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (renderMode !== 'mjpeg' || !camDragRef.current.active) return;
            const now = performance.now();
            const dx = e.clientX - camDragRef.current.lastX;
            const dy = e.clientY - camDragRef.current.lastY;
            if (now - camDragRef.current.lastSent < 55 && Math.hypot(dx, dy) < 12) return;
            camDragRef.current.lastX = e.clientX;
            camDragRef.current.lastY = e.clientY;
            camDragRef.current.lastSent = now;
            sendCamera({ d_azimuth: -dx * 0.45, d_elevation: -dy * 0.3 });
          }}
          onPointerUp={() => {
            if (!camDragRef.current.active) return;
            camDragRef.current.active = false;
            setDraggingCam(false);
          }}
          onPointerCancel={() => {
            camDragRef.current.active = false;
            setDraggingCam(false);
          }}
        >
          {renderMode === 'webgl' && !webglBroken ? (
            <>
              <div ref={webglContainerRef} className="w-full h-full" />
              {sceneLoading && !sceneReady && (
                <div className="absolute inset-0 bg-[#F5F7FB]/70 backdrop-blur-[1px] flex items-center justify-center pointer-events-none">
                  <div className="studio-glass px-3 py-1.5 rounded-full text-xs text-slate-600 inline-flex items-center gap-2">
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[#0071E3]" />
                    <span>加载 3D 场景…</span>
                  </div>
                </div>
              )}
              {!sceneReady && !sceneLoading && (
                <div className="absolute inset-0 bg-[#F5F7FB]/85 flex flex-col items-center justify-center px-5 pb-4 pt-11 text-center gap-2.5">
                  <p className="text-[11.5px] text-slate-500 max-w-[235px] leading-relaxed">
                    在真实重力物理环境下 60FPS 3D 在线预览平衡、步态与抗推表现（支持鼠标拖拽旋转与滚轮缩放）
                  </p>
                  <button
                    type="button"
                    disabled={!selectedPolicyId || busyAction !== null}
                    onClick={() => void handleLoadAndStart()}
                    className="h-9 px-4 rounded-full bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-medium inline-flex items-center gap-1.5 shadow-xs transition cursor-pointer"
                  >
                    {busyAction === 'start' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                    <span>启动真重力预览</span>
                  </button>
                </div>
              )}
              {sceneReady && !isRunning && (
                <div className="absolute inset-0 bg-slate-900/12 backdrop-blur-[1px] flex items-center justify-center">
                  <button
                    type="button"
                    disabled={!selectedPolicyId || busyAction !== null}
                    onClick={() => void handleLoadAndStart()}
                    className="h-9 px-4 rounded-full bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-medium inline-flex items-center gap-1.5 shadow-md transition cursor-pointer"
                  >
                    {busyAction === 'start' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                    <span>{loadedDiffers ? '切换并启动预览' : '启动真重力预览'}</span>
                  </button>
                </div>
              )}
            </>
          ) : frameJpeg ? (
            <>
              <img
                src={`data:image/jpeg;base64,${frameJpeg}`}
                alt="真重力实时预览"
                draggable={false}
                className="w-full h-full object-cover block pointer-events-none"
              />
              {!isRunning && (
                <div className="absolute inset-0 bg-slate-900/15 backdrop-blur-[1px] flex items-center justify-center">
                  <button
                    type="button"
                    disabled={!selectedPolicyId || busyAction !== null}
                    onClick={() => void handleLoadAndStart()}
                    className="h-9 px-4 rounded-full bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-medium inline-flex items-center gap-1.5 shadow-md transition cursor-pointer"
                  >
                    {busyAction === 'start' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                    <span>{loadedDiffers ? '切换并启动预览' : '启动真重力预览'}</span>
                  </button>
                </div>
              )}
            </>
          ) : (
            <div className="absolute inset-0 flex flex-col items-center justify-center px-5 pb-4 pt-11 text-center gap-2.5">
              <p className="text-[11.5px] text-slate-500 max-w-[235px] leading-relaxed">
                在真实重力物理环境下在线预览平衡、步态与抗推表现（支持鼠标拖拽旋转视角）
              </p>
              <button
                type="button"
                disabled={!selectedPolicyId || busyAction !== null}
                onClick={() => void handleLoadAndStart()}
                className="h-9 px-4 rounded-full bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-medium inline-flex items-center gap-1.5 shadow-xs transition cursor-pointer"
              >
                {busyAction === 'start' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                <span>启动真重力预览</span>
              </button>
            </div>
          )}

          {/* Top-right: GRF readout + 3D/光追 render mode switch */}
          <div className="absolute top-2.5 right-2.5 flex items-center gap-1.5 z-10">
            {showHud && (
              <div className="studio-glass px-2.5 py-1 rounded-full text-[10px] font-mono-num font-medium text-slate-700 flex items-center gap-2 pointer-events-none">
                <span className="inline-flex items-center gap-1">
                  <span className={`w-1.5 h-1.5 rounded-full ${leftContact ? 'bg-emerald-500' : 'bg-slate-300'}`} />
                  L {Math.round(policyState?.left_grf_n ?? 0)}N
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className={`w-1.5 h-1.5 rounded-full ${rightContact ? 'bg-emerald-500' : 'bg-slate-300'}`} />
                  R {Math.round(policyState?.right_grf_n ?? 0)}N
                </span>
              </div>
            )}

            <div className="studio-glass p-0.5 rounded-full inline-flex items-center gap-0.5">
              <button
                type="button"
                disabled={webglBroken}
                onClick={() => handleSwitchRenderMode('webgl')}
                title="60FPS Three.js WebGL 实时 3D"
                className={`px-2 py-0.5 rounded-full text-[10px] font-medium transition cursor-pointer disabled:opacity-40 ${
                  renderMode === 'webgl' && !webglBroken
                    ? 'bg-[#1456D9] text-white'
                    : 'text-slate-600 hover:text-[#1D1D1F]'
                }`}
              >
                3D
              </button>
              <button
                type="button"
                onClick={() => handleSwitchRenderMode('mjpeg')}
                title="MuJoCo 原生渲染流"
                className={`px-2 py-0.5 rounded-full text-[10px] font-medium transition cursor-pointer ${
                  renderMode === 'mjpeg' || webglBroken
                    ? 'bg-[#1456D9] text-white'
                    : 'text-slate-600 hover:text-[#1D1D1F]'
                }`}
              >
                光追
              </button>
            </div>
          </div>

          {showHud && (
            <>
              <div className="absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 max-w-[52%] pointer-events-none z-10">
                {policyState && (
                  <span className="studio-glass px-2.5 py-1 rounded-full text-[11px] font-mono-num font-medium text-[#1D1D1F]">
                    {policyState.sim_time.toFixed(1)}s
                  </span>
                )}
                {isFell && <span className="px-2.5 py-1 rounded-full bg-rose-500/90 text-white text-[11px] font-medium">已倒地</span>}
                {pushPulse && (
                  <span className="px-2.5 py-1 rounded-full bg-amber-500/95 text-white text-[11px] font-mono-num font-medium">
                    {pushPulse.forceN}N
                  </span>
                )}
                {nonNominalBadges.map((b) => (
                  <span
                    key={b}
                    className="px-2 py-0.5 rounded-full bg-slate-900/75 text-white text-[10px] font-mono-num font-medium"
                  >
                    {b}
                  </span>
                ))}
              </div>

              {policyState && (
                <div className="absolute bottom-3 left-2.5 studio-glass px-2.5 py-1 rounded-full text-[10.5px] font-mono-num text-[#1D1D1F] flex items-center gap-1.5 pointer-events-none z-10">
                  <span>
                    <span className="text-slate-400 mr-0.5">高</span>
                    {policyState.base_z.toFixed(2)}m
                  </span>
                  <span className="text-slate-300">·</span>
                  <span className={tiltDeg > 20 ? 'text-rose-600 font-semibold' : ''}>{tiltDeg.toFixed(1)}°</span>
                  <span className="text-slate-300">·</span>
                  <span>{(policyState.torque_rms_nm ?? 0).toFixed(0)}Nm</span>
                  {typeof policyState.slip_mm_s === 'number' && (
                    <>
                      <span className="text-slate-300 hidden xl:inline">·</span>
                      <span className={`hidden xl:inline ${policyState.slip_mm_s > 150 ? 'text-amber-600 font-semibold' : ''}`}>
                        滑{Math.round(policyState.slip_mm_s)}
                      </span>
                    </>
                  )}
                </div>
              )}

              {/* Compact Layer & Camera Preset Pill */}
              {(renderMode === 'webgl' ? sceneReady : Boolean(frameJpeg)) && (
                <div className="absolute bottom-3 right-2.5 studio-glass p-0.5 rounded-full flex items-center gap-0.5 z-10">
                  {renderMode === 'webgl' && !webglBroken && (
                    <>
                      {hasGhost && (
                        <button
                          type="button"
                          onClick={() => setShowGhost((v) => !v)}
                          title="显示/隐藏参考轨迹半透明残影"
                          className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium transition cursor-pointer ${
                            showGhost
                              ? 'bg-[#0071E3] text-white'
                              : 'text-slate-600 hover:text-[#1D1D1F] hover:bg-white/80'
                          }`}
                        >
                          残影
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setShowForces((v) => !v)}
                        title="显示/隐藏足底反力矢量"
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium transition cursor-pointer ${
                          showForces
                            ? 'bg-[#0071E3] text-white'
                            : 'text-slate-600 hover:text-[#1D1D1F] hover:bg-white/80'
                        }`}
                      >
                        反力
                      </button>
                      <span className="w-px h-3 bg-slate-300/80 mx-0.5" />
                    </>
                  )}
                  {CAMERA_PRESETS.map((cp) => {
                    const active =
                      renderMode === 'webgl' && !webglBroken
                        ? webglCamPreset === cp.id
                        : (policyState?.camera?.preset ?? policyState?.camera?.mode) === cp.id;
                    return (
                      <button
                        key={cp.id}
                        type="button"
                        onClick={() => {
                          if (renderMode === 'webgl' && !webglBroken) {
                            setWebglCamPreset(cp.id);
                            vpRef.current?.setCameraPreset(cp.id);
                          } else {
                            sendCamera({ preset: cp.id });
                          }
                        }}
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium transition cursor-pointer ${
                          active
                            ? 'bg-[#1D1D1F] text-white'
                            : 'text-slate-600 hover:text-[#1D1D1F] hover:bg-white/80'
                        }`}
                      >
                        {cp.label}
                      </button>
                    );
                  })}
                </div>
              )}

              {/* Mimic Reference Phase Progress Bar (inset rounded pill inside viewport) */}
              {typeof policyState?.phase_pct === 'number' && (
                <div className="absolute bottom-1 inset-x-3 h-[2.5px] rounded-full bg-slate-900/10 overflow-hidden pointer-events-none z-10">
                  <div
                    className="h-full rounded-full bg-[#0071E3] transition-[width] duration-75"
                    style={{ width: `${Math.max(0, Math.min(100, policyState.phase_pct))}%` }}
                  />
                </div>
              )}
            </>
          )}
        </div>

        {/* Responsive Transport Bar (omits redundant ▶ button while idle — single CTA lives inside viewport) */}
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          {isRunning ? (
            loadedDiffers ? (
              <button
                type="button"
                disabled={!selectedPolicyId || busyAction !== null}
                onClick={() => void handleLoadAndStart()}
                className="flex-1 min-w-[104px] h-8.5 px-3 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-medium inline-flex items-center justify-center gap-1.5 transition cursor-pointer whitespace-nowrap"
              >
                {busyAction === 'start' ? <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" /> : <Play className="w-3.5 h-3.5 fill-current shrink-0" />}
                <span>切换启动</span>
              </button>
            ) : (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() =>
                  void runAction(
                    isPaused ? 'start' : 'pause',
                    isPaused ? '/api/policy/start' : '/api/policy/pause',
                    isPaused ? '继续仿真失败' : '暂停失败',
                  )
                }
                className="flex-1 min-w-[100px] h-8.5 px-3 rounded-xl bg-[#1D1D1F] hover:bg-slate-800 text-white text-xs font-medium inline-flex items-center justify-center gap-1.5 transition cursor-pointer whitespace-nowrap"
              >
                {isPaused ? <Play className="w-3.5 h-3.5 fill-current shrink-0" /> : <Pause className="w-3.5 h-3.5 shrink-0" />}
                <span>{isPaused ? '继续' : '暂停'}</span>
              </button>
            )
          ) : (
            <span className="text-[11px] text-slate-400 px-1 truncate">
              {selectedPolicyMeta ? `${policyLabel(selectedPolicyMeta)} · 50Hz ONNX 就绪` : '选择策略后在上方启动预览'}
            </span>
          )}

          <div className="flex items-center gap-1.5 shrink-0">
            {isRunning && (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void runAction('stop', '/api/policy/stop', '停止失败')}
                title="停止"
                className="h-8.5 w-8.5 rounded-xl bg-[#F5F7FA] hover:bg-rose-50 hover:text-rose-600 text-slate-600 inline-flex items-center justify-center transition cursor-pointer shrink-0"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
              </button>
            )}

            {loadedId && (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void runAction('reset', '/api/policy/reset', '重置失败')}
                title="重置物理姿态"
                className="h-8.5 px-2.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 disabled:opacity-40 text-slate-700 text-xs font-medium inline-flex items-center justify-center gap-1 transition cursor-pointer shrink-0 whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                <span>重置</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => setShowWaveforms((v) => !v)}
              title="展开/收起实时遥测波形"
              className={`h-8.5 px-2.5 rounded-xl text-xs font-medium inline-flex items-center justify-center gap-1 transition cursor-pointer shrink-0 whitespace-nowrap ${
                showWaveforms
                  ? 'bg-blue-50 text-[#0071E3] border border-blue-200/80'
                  : 'bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700'
              }`}
            >
              <Activity className="w-3.5 h-3.5 shrink-0" />
              <span>波形</span>
            </button>

            {loadedId && (
              <button
                type="button"
                disabled={exportingMp4}
                onClick={() => void handleExportMp4()}
                title="录制 16:9 仿真演示视频"
                className="h-8.5 px-2.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 disabled:opacity-40 text-slate-700 text-xs font-medium inline-flex items-center justify-center gap-1 transition cursor-pointer shrink-0 whitespace-nowrap"
              >
                {exportingMp4 ? <Loader2 className="w-3.5 h-3.5 animate-spin text-[#0071E3] shrink-0" /> : <Film className="w-3.5 h-3.5 text-slate-500 shrink-0" />}
                <span>MP4</span>
              </button>
            )}

            <button
              type="button"
              disabled={!activeStressPolicyId}
              onClick={handleDownloadDeployBundle}
              title="打开 Sim2Real 部署检查与导出 (.zip)"
              className="h-8.5 px-2.5 rounded-xl bg-[#F5F7FA] hover:bg-emerald-50 hover:text-emerald-700 disabled:opacity-40 text-slate-700 text-xs font-medium inline-flex items-center justify-center gap-1 transition cursor-pointer shrink-0 whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5 text-slate-500 shrink-0" />
              <span>部署包</span>
            </button>
          </div>
        </div>

        {/* Collapsible Live Waveform Strip */}
        {showWaveforms && <PolicySparklines history={policyState?.history} />}

        {/* 5-Tab Business Control Deck */}
        <div className="rounded-xl bg-[#F5F7FA] p-2.5 space-y-2.5">
          <div className="grid grid-cols-5 bg-slate-200/65 p-0.5 rounded-lg gap-0.5">
            {([
              { id: 'push', label: '推力抗扰' },
              { id: 'vel', label: '速度手柄' },
              { id: 'env', label: '物理环境' },
              { id: 'qa', label: '鲁棒测试' },
              { id: 'debug', label: '契约&回放' },
            ] as const).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setControlTab(t.id)}
                className={`px-1 py-1 rounded-md text-[10.5px] font-medium whitespace-nowrap text-center transition cursor-pointer ${
                  controlTab === t.id ? 'bg-white text-[#1456D9] shadow-2xs' : 'text-slate-500 hover:text-[#1D1D1F]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {controlTab === 'push' && (
            <div className="space-y-2.5">
              <div className="flex items-center gap-1.5 flex-wrap">
                {PUSH_DIRS.map((d) => (
                  <button
                    key={d.deg}
                    type="button"
                    onClick={() => setPushDirDeg(d.deg)}
                    className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
                      pushDirDeg === d.deg ? 'bg-[#1456D9] text-white' : 'bg-white text-slate-600 hover:text-[#1D1D1F] border border-slate-200/70'
                    }`}
                  >
                    {d.label}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-3 gap-2">
                {[
                  { n: 60, cls: 'bg-white hover:bg-slate-50 text-[#1D1D1F] border-slate-200/80' },
                  { n: 100, cls: 'bg-amber-50 hover:bg-amber-100/80 text-amber-800 border-amber-200/80' },
                  { n: 150, cls: 'bg-rose-50 hover:bg-rose-100/80 text-rose-700 border-rose-200/80' },
                ].map((b) => (
                  <button
                    key={b.n}
                    type="button"
                    onClick={() => void handlePush(b.n)}
                    className={`h-8.5 rounded-xl border text-xs font-mono-num font-semibold transition cursor-pointer ${b.cls}`}
                  >
                    {b.n}N
                  </button>
                ))}
              </div>
            </div>
          )}

          {controlTab === 'vel' && (
            <div className="space-y-2.5">
              {isMimicPolicy && (
                <div className="rounded-lg bg-white/90 border border-slate-200/70 px-2.5 py-1.5 text-[11px] text-slate-500">
                  当前为 29 轴参考轨迹模仿策略，动作由 50Hz 参考节拍驱动；建议切至「推力抗扰」或「物理环境」测试鲁棒性。
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-[120px_minmax(0,1fr)] gap-3 items-center">
                <VirtualJoystickPad
                  vx={cmdVx}
                  vy={cmdVy}
                  disabled={!loadedId}
                  onChange={handleJoystickChange}
                />

                <div className="space-y-2.5 min-w-0">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1 flex-wrap">
                      {CMD_PRESETS.map((pr) => (
                        <button
                          key={pr.label}
                          type="button"
                          onClick={() => {
                            setCmdVx(pr.vx);
                            setCmdVy(pr.vy);
                            setCmdYaw(pr.yaw);
                            dispatchCmd(pr.vx, pr.vy, pr.yaw, true);
                          }}
                          className="px-2 py-1 rounded-lg bg-white hover:bg-blue-50 hover:text-[#0071E3] border border-slate-200/70 text-[11px] font-medium text-slate-600 transition cursor-pointer"
                        >
                          {pr.label}
                        </button>
                      ))}
                    </div>

                    <button
                      type="button"
                      onClick={() => setKbActive((v) => !v)}
                      className={`h-7 px-2 rounded-lg border text-[11px] font-medium inline-flex items-center gap-1 transition cursor-pointer shrink-0 ${
                        kbActive
                          ? 'bg-[#0071E3] text-white border-[#0071E3]'
                          : 'bg-white text-slate-600 border-slate-200/80 hover:text-[#1D1D1F]'
                      }`}
                    >
                      <Keyboard className="w-3.5 h-3.5" />
                      <span>{kbActive ? 'WASD 已开' : '键盘'}</span>
                    </button>
                  </div>

                  {kbActive && (
                    <div className="rounded-lg bg-white border border-blue-200/80 px-2 py-1.5 flex flex-wrap items-center justify-between gap-1.5 text-[10px] text-slate-500">
                      <div className="flex items-center gap-1 font-mono-num">
                        {(['q', 'w', 'e', 'a', 's', 'd'] as const).map((k) => (
                          <span
                            key={k}
                            className={`w-5 h-5 rounded border inline-flex items-center justify-center uppercase font-semibold transition ${
                              pressedKeys[k]
                                ? 'bg-[#0071E3] text-white border-[#0071E3]'
                                : 'bg-[#F5F7FA] text-slate-600 border-slate-200'
                            }`}
                          >
                            {k}
                          </span>
                        ))}
                      </div>
                      <span className="text-slate-400">WASD 移动 · QE 转向</span>
                    </div>
                  )}

                  <div className="space-y-1.5">
                    {[
                      { label: '前进 vx', val: cmdVx, min: -0.5, max: 1.0, set: (v: number) => { setCmdVx(v); dispatchCmd(v, cmdVy, cmdYaw); } },
                      { label: '横移 vy', val: cmdVy, min: -0.45, max: 0.45, set: (v: number) => { setCmdVy(v); dispatchCmd(cmdVx, v, cmdYaw); } },
                      { label: '转向', val: cmdYaw, min: -1.0, max: 1.0, set: (v: number) => { setCmdYaw(v); dispatchCmd(cmdVx, cmdVy, v); } },
                    ].map((s) => (
                      <label key={s.label} className="block space-y-0.5">
                        <div className="flex justify-between text-[10.5px]">
                          <span className="text-slate-500">{s.label}</span>
                          <span className="font-mono-num font-medium text-[#1D1D1F]">{s.val.toFixed(2)}</span>
                        </div>
                        <input
                          type="range"
                          min={s.min}
                          max={s.max}
                          step={0.05}
                          value={s.val}
                          onChange={(e) => {
                            draggingCmdRef.current = true;
                            s.set(parseFloat(e.target.value));
                          }}
                          className="studio-slider w-full"
                        />
                      </label>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {controlTab === 'env' && (
            <PolicyEnvPanel env={env} disabled={!loadedId} onPatch={handleEnvPatch} />
          )}

          {controlTab === 'qa' && (
            <PolicyStressPanel
              policyId={activeStressPolicyId}
              running={stressRunning}
              report={activeStressReport}
              onRun={() => void handleRunStress()}
              onOptimizeBottlenecks={onOptimizeFromStress}
            />
          )}

          {controlTab === 'debug' && (
            <PolicyContractAndRewindPanel
              policyLoaded={Boolean(loadedId)}
              onContractApplied={() => void fetchState()}
              onToast={onToast}
            />
          )}
        </div>
      </div>

      <PolicyUploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onToast={onToast}
        onUploaded={async (st, pid) => {
          setPolicyState(st);
          setUploadedPolicies((prev) => [
            ...prev.filter((p) => p.policy_id !== pid),
            { policy_id: pid, name: `自定义 · ${pid}`, model_id: st.model_id || 'robotera_l7', obs_dim: 0, action_dim: 0, control_hz: 50 },
          ]);
          setSelectedPolicyId(pid);
          await fetchState();
          onPoliciesChanged?.();
        }}
      />

      <RLContractModal open={contractOpen} onClose={() => setContractOpen(false)} onToast={onToast} />
    </div>
  );
};
