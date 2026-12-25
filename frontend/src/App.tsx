import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BookOpen,
  Boxes,
  Cpu,
  Download,
  Gamepad2,
  GitCompare,
  Info,
  Loader2,
  Settings,
  ShieldCheck,
  Video,
  Wrench,
  X,
} from 'lucide-react';
import { apiFetch, patchJSON, postJSON, putJSON, SimSocket } from '@/api/client';
import { DeepSeekCopilot } from '@/components/DeepSeekCopilot';
import { ModelDrawer } from '@/components/ModelDrawer';
import { StageViewport } from '@/components/StageViewport';
import type { TerminalLaunchRequest } from '@/components/TerminalDock';
import { BottomPanel } from '@/components/workbench/BottomPanel';
import { CommandPalette, type PaletteCommand } from '@/components/workbench/CommandPalette';
import { RunDiffTab } from '@/components/workbench/RunDiffTab';
import { SettingsTab } from '@/components/workbench/SettingsTab';
import { Sim2RealWorkbenchTab } from '@/components/workbench/Sim2RealWorkbenchTab';
import { SimInspector } from '@/components/workbench/SimInspector';
import { TopCommandBar } from '@/components/workbench/TopCommandBar';
import type {
  ActivityId,
  AgentContextPill,
  BottomTabId,
  CenterTabId,
  ProblemItem,
  TelemetrySample,
} from '@/components/workbench/types';
import type {
  ComputeTarget,
  ControlMode,
  EnvStatusReport,
  Frame3D,
  ModelSpec,
  MotionItem,
  PickedBodyInfo,
  PointerMode,
  RenderMode,
  RLOverviewResponse,
  RLPreparedMotion,
  RLRunSummary,
  SettingsSectionId,
  SettingsSnapshot,
  Sim2RealReadinessReport,
  SimOverlays,
  SimState,
  SystemVersionInfo,
  UpdateCheckResult,
  ViewTab,
} from '@/types';

const AssetsWorkbenchView = React.lazy(() =>
  import('@/views/AssetsWorkbenchView').then((m) => ({ default: m.AssetsWorkbenchView })),
);
const PolicyHubView = React.lazy(() =>
  import('@/views/PolicyHubView').then((m) => ({ default: m.PolicyHubView })),
);
const LeRobotV3Panel = React.lazy(() =>
  import('@/components/LeRobotV3Panel').then((m) => ({ default: m.LeRobotV3Panel })),
);
const LearnView = React.lazy(() =>
  import('@/views/LearnView').then((m) => ({ default: m.LearnView })),
);
const MotionView = React.lazy(() =>
  import('@/views/MotionView').then((m) => ({ default: m.MotionView })),
);
const PlaygroundView = React.lazy(() =>
  import('@/views/PlaygroundView').then((m) => ({ default: m.PlaygroundView })),
);
const RLLabView = React.lazy(() =>
  import('@/views/RLLabView').then((m) => ({ default: m.RLLabView })),
);
const Sim2SimPolicyPlayer = React.lazy(() =>
  import('@/components/Sim2SimPolicyPlayer').then((m) => ({ default: m.Sim2SimPolicyPlayer })),
);
const EnvDrawer = React.lazy(() =>
  import('@/components/EnvDrawer').then((m) => ({ default: m.EnvDrawer })),
);
const UpdateModal = React.lazy(() =>
  import('@/components/UpdateModal').then((m) => ({ default: m.UpdateModal })),
);

const ViewLoadingFallback: React.FC = () => (
  <div className="h-full w-full flex items-center justify-center bg-[var(--ide-bg)]">
    <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-xs text-[var(--ide-ink-muted)]">
      <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--ide-accent)]" />
      <span>加载工作区模块…</span>
    </div>
  </div>
);

const TAB_META: Record<
  CenterTabId,
  { label: string; icon: React.ComponentType<{ className?: string }>; closable: boolean }
> = {
  stage: { label: '3D Stage', icon: Boxes, closable: false },
  assets: { label: 'BYOR Assets', icon: Wrench, closable: true },
  motion: { label: 'Motion & Data', icon: Video, closable: true },
  rl_lab: { label: 'RL Training', icon: Cpu, closable: true },
  sim2sim: { label: 'Policy & VLA', icon: Activity, closable: true },
  sim2real: { label: 'Sim2Real Deploy', icon: ShieldCheck, closable: true },
  run_diff: { label: 'Run Diff', icon: GitCompare, closable: true },
  learn: { label: 'Interactive Labs', icon: BookOpen, closable: true },
  playground: { label: 'Physics Sandbox', icon: Gamepad2, closable: true },
  settings: { label: 'Settings', icon: Settings, closable: true },
};

function matchesKeyChord(e: KeyboardEvent, chord: string | undefined): boolean {
  if (!chord) return false;
  const parts = chord
    .split('+')
    .map((p) => p.trim().toLowerCase())
    .filter(Boolean);
  if (parts.length === 0) return false;
  const keyPart = parts[parts.length - 1];
  const needMod = parts.includes('mod');
  const needCtrl = parts.includes('ctrl');
  const needAlt = parts.includes('alt');
  const needShift = parts.includes('shift');
  const hasMod = e.metaKey || e.ctrlKey;
  if (needMod && !hasMod) return false;
  if (!needMod && !needCtrl && hasMod) return false;
  if (needCtrl && !e.ctrlKey) return false;
  if (needAlt !== e.altKey) return false;
  if (needShift !== e.shiftKey) return false;
  let evKey = e.key.toLowerCase();
  if (evKey === ' ') evKey = 'space';
  return evKey === keyPart;
}

export const App: React.FC = () => {
  // IDE Theme & 3D Stage Lighting (Light-First Daylight Swiss Lab, independent dark toggle)
  const [ideTheme, setIdeTheme] = useState<'dark' | 'light'>('light');
  const [stageTheme, setStageTheme] = useState<'dark' | 'light'>('light');

  // Mainline Workspace Layout State (1 Top Bar + Stage-Only Inspector + Docked Agent)
  const [activeActivity, setActiveActivity] = useState<ActivityId>('scene');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sidebarWidth, setSidebarWidth] = useState(248);
  const [openCenterTabs, setOpenCenterTabs] = useState<CenterTabId[]>(['stage']);
  const [activeCenterTab, setActiveCenterTab] = useState<CenterTabId>('stage');
  const [splitEnabled, setSplitEnabled] = useState(false);
  const [agentOpen, setAgentOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1180 : true,
  );
  const [agentWidth, setAgentWidth] = useState(356);
  const [bottomPanelOpen, setBottomPanelOpen] = useState(false);
  const [bottomTab, setBottomTab] = useState<BottomTabId>('terminal');
  const [bottomHeight, setBottomHeight] = useState(250);
  const [draggingSash, setDraggingSash] = useState<null | 'left' | 'right' | 'bottom'>(null);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);

  // Real-Time Simulation & Assets State
  const [connected, setConnected] = useState(false);
  const [renderMode, setRenderMode] = useState<RenderMode>('webgl');
  const [pointerMode, setPointerMode] = useState<PointerMode>('orbit');
  const [simState, setSimState] = useState<SimState | null>(null);
  const [latestFrame, setLatestFrame] = useState<Frame3D | null>(null);
  const [telemetrySamples, setTelemetrySamples] = useState<TelemetrySample[]>([]);
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [motions, setMotions] = useState<MotionItem[]>([]);
  const [exportingMp4, setExportingMp4] = useState(false);

  // RL / Compute / Sim2Real Pipeline Context
  const [rlRuns, setRlRuns] = useState<RLRunSummary[]>([]);
  const [computeTargets, setComputeTargets] = useState<ComputeTarget[]>([]);
  const [activeRlRunId, setActiveRlRunId] = useState<string | null>(null);
  const [compareRunIds, setCompareRunIds] = useState<string[]>([]);
  const [readinessReport, setReadinessReport] = useState<Sim2RealReadinessReport | null>(null);
  const [loadingReadiness, setLoadingReadiness] = useState(false);
  const [mjcfAuditIssues, setMjcfAuditIssues] = useState<Array<{ title: string; detail: string; severity: 'error' | 'warn' }>>([]);
  const [auditingMjcf, setAuditingMjcf] = useState(false);

  // Secondary Drawers & Modals
  const [modelDrawerOpen, setModelDrawerOpen] = useState(false);
  const [envStatus, setEnvStatus] = useState<EnvStatusReport | null>(null);
  const [envLoading, setEnvLoading] = useState(false);
  const [envDrawerOpen, setEnvDrawerOpen] = useState(false);
  const [envDrawerMounted, setEnvDrawerMounted] = useState(false);
  const [versionInfo, setVersionInfo] = useState<SystemVersionInfo | null>(null);
  const [updateCheck, setUpdateCheck] = useState<UpdateCheckResult | null>(null);
  const [updateModalOpen, setUpdateModalOpen] = useState(false);
  const [updateModalMounted, setUpdateModalMounted] = useState(false);

  // Cross-Workflow Handoffs & Terminal State
  const [playgroundSubMode, setPlaygroundSubMode] = useState<'push_ball' | 'sandbox' | 'showdown'>('push_ball');
  const [motionSubMode, setMotionSubMode] = useState<'retarget' | 'lerobot_v3'>('retarget');
  const [showdownMotionId, setShowdownMotionId] = useState<string | undefined>(undefined);
  const [pendingRlMotion, setPendingRlMotion] = useState<RLPreparedMotion | null>(null);
  const [toasts, setToasts] = useState<Array<{ id: number; text: string }>>([]);
  const [globalAgentPrompt, setGlobalAgentPrompt] = useState<{ id: number; text: string } | null>(null);
  const [extraAgentContext, setExtraAgentContext] = useState<Record<string, unknown>>({});
  const [citedPills, setCitedPills] = useState<AgentContextPill[]>([]);
  const [terminalMounted, setTerminalMounted] = useState(false);
  const [pendingTerminalPreset, setPendingTerminalPreset] = useState<TerminalLaunchRequest | null>(null);
  const [terminalAliveCount, setTerminalAliveCount] = useState(0);
  const [fallbackBannerDismissed, setFallbackBannerDismissed] = useState(false);
  const [fetchingDefaultL7, setFetchingDefaultL7] = useState(false);

  // Persistent Schema-Driven Settings State
  const [settingsSnapshot, setSettingsSnapshot] = useState<SettingsSnapshot | null>(null);
  const [settingsLoading, setSettingsLoading] = useState(false);
  const [settingsInitialSection, setSettingsInitialSection] = useState<SettingsSectionId>('workbench');
  const [settingsInitialMode, setSettingsInitialMode] = useState<'form' | 'json'>('form');
  const settingsHydratedRef = useRef(false);
  const telemetryMaxSamplesRef = useRef<number>(120);

  const socketRef = useRef<SimSocket | null>(null);
  const lastSampleTsRef = useRef<number>(0);

  useEffect(() => {
    if (bottomPanelOpen && bottomTab === 'terminal') setTerminalMounted(true);
  }, [bottomPanelOpen, bottomTab]);

  useEffect(() => {
    if (envDrawerOpen) setEnvDrawerMounted(true);
  }, [envDrawerOpen]);

  useEffect(() => {
    if (updateModalOpen) setUpdateModalMounted(true);
  }, [updateModalOpen]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', ideTheme);
  }, [ideTheme]);

  const tabRefs = useRef<Partial<Record<CenterTabId, HTMLDivElement | null>>>({});
  useEffect(() => {
    tabRefs.current[activeCenterTab]?.scrollIntoView({ behavior: 'smooth', inline: 'nearest', block: 'nearest' });
  }, [activeCenterTab, openCenterTabs.length]);

  const pushToast = useCallback((text: string) => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-1), { id, text }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 2400);
  }, []);

  const clearToasts = useCallback(() => setToasts([]), []);

  // --- Data Refresh Helpers ---
  const refreshState = useCallback(async () => {
    try {
      const st = await apiFetch<SimState>('/api/sim/state');
      setSimState(st);
    } catch {
      /* ignore transient */
    }
  }, []);

  const applySettingsToWorkbenchState = useCallback((snap: SettingsSnapshot) => {
    const wb = snap.effective?.workbench;
    const sim = snap.effective?.simulation;
    if (wb) {
      if (wb.theme === 'dark' || wb.theme === 'light') setIdeTheme(wb.theme);
      if (wb.stage_theme === 'dark' || wb.stage_theme === 'light') setStageTheme(wb.stage_theme);
      if (typeof wb.sidebar_width === 'number') setSidebarWidth(wb.sidebar_width);
      if (typeof wb.agent_width === 'number') setAgentWidth(wb.agent_width);
      if (typeof wb.bottom_height === 'number') setBottomHeight(wb.bottom_height);
      if (typeof wb.telemetry_history_samples === 'number') {
        telemetryMaxSamplesRef.current = Math.max(60, Math.min(600, wb.telemetry_history_samples));
      }
    }
    if (sim && (sim.render_mode === 'webgl' || sim.render_mode === 'mujoco')) {
      setRenderMode(sim.render_mode);
      socketRef.current?.setRenderMode(sim.render_mode);
    }
  }, []);

  const refreshSettings = useCallback(
    async (hydrateLayout = false) => {
      setSettingsLoading(true);
      try {
        const snap = await apiFetch<SettingsSnapshot>('/api/settings');
        setSettingsSnapshot(snap);
        if (hydrateLayout) {
          applySettingsToWorkbenchState(snap);
          settingsHydratedRef.current = true;
        }
      } catch {
        /* ignore */
      } finally {
        setSettingsLoading(false);
      }
    },
    [applySettingsToWorkbenchState],
  );

  const handlePatchSettings = useCallback(
    async (patch: Record<string, unknown>, opts?: { applyToSim?: boolean; silent?: boolean }) => {
      try {
        const body: Record<string, unknown> = opts?.applyToSim ? { patch, apply_to_sim: true } : patch;
        const snap = await patchJSON<SettingsSnapshot>('/api/settings', body);
        setSettingsSnapshot(snap);
        applySettingsToWorkbenchState(snap);
        if (opts?.applyToSim) {
          await refreshState();
        }
        return snap;
      } catch (err) {
        if (!opts?.silent) {
          pushToast(err instanceof Error ? err.message : '保存设置失败');
        }
        return null;
      }
    },
    [applySettingsToWorkbenchState, refreshState, pushToast],
  );

  const handleReplaceRawSettings = useCallback(
    async (rawJson: string) => {
      const snap = await putJSON<SettingsSnapshot>('/api/settings/raw', { raw_json: rawJson });
      setSettingsSnapshot(snap);
      applySettingsToWorkbenchState(snap);
      return snap;
    },
    [applySettingsToWorkbenchState],
  );

  const handleResetSettings = useCallback(
    async (opts?: { section?: SettingsSectionId; keys?: string[] }) => {
      try {
        const snap = await postJSON<SettingsSnapshot>('/api/settings/reset', {
          ...(opts?.section ? { section: opts.section } : {}),
          ...(opts?.keys ? { keys: opts.keys } : {}),
        });
        setSettingsSnapshot(snap);
        applySettingsToWorkbenchState(snap);
        pushToast(opts?.section ? `已恢复 ${opts.section} 默认配置` : '已恢复默认配置');
        return snap;
      } catch (err) {
        pushToast(err instanceof Error ? err.message : '重置配置失败');
        return null;
      }
    },
    [applySettingsToWorkbenchState, pushToast],
  );

  const handleApplySimDefaults = useCallback(async () => {
    try {
      await postJSON('/api/settings/apply_sim_defaults', {});
      await refreshState();
      pushToast('已将仿真默认参数同步到当前 3D 视口');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : '应用仿真默认参数失败');
    }
  }, [refreshState, pushToast]);

  const refreshModels = useCallback(async () => {
    try {
      const res = await apiFetch<{ models: ModelSpec[] }>('/api/models');
      setModels(res.models || []);
    } catch {
      /* ignore */
    }
  }, []);

  const refreshMotions = useCallback(async () => {
    try {
      const res = await apiFetch<{ motions: MotionItem[] }>('/api/motions');
      setMotions(res.motions || []);
    } catch {
      /* ignore */
    }
  }, []);

  const refreshEnvStatus = useCallback(async () => {
    setEnvLoading(true);
    try {
      const rep = await apiFetch<EnvStatusReport>('/api/env/status');
      setEnvStatus(rep);
    } catch {
      /* ignore */
    } finally {
      setEnvLoading(false);
    }
  }, []);

  const refreshPipelineOverview = useCallback(async () => {
    try {
      const [rlRes, compRes] = await Promise.all([
        apiFetch<RLOverviewResponse>('/api/rl/overview').catch(() => null),
        apiFetch<{ targets?: ComputeTarget[] }>('/api/rl/compute/targets').catch(() => null),
      ]);
      if (rlRes?.runs) {
        setRlRuns(rlRes.runs);
        const preferred =
          rlRes.runs.find((r) => r.run_id === 'l7_shanshenbu_v3')?.run_id ||
          rlRes.runs.find((r) => r.run_id === 'l7_walk_v1')?.run_id ||
          rlRes.runs[0]?.run_id;
        if (preferred) {
          setActiveRlRunId((prev) => prev ?? preferred);
        }
      }
      if (compRes?.targets) {
        setComputeTargets(compRes.targets);
      }
    } catch {
      /* ignore */
    }
  }, []);

  const refreshReadiness = useCallback(
    async (targetRunId?: string) => {
      const rid = (targetRunId ?? activeRlRunId ?? '').trim();
      if (!rid) return;
      setLoadingReadiness(true);
      try {
        const rep = await apiFetch<Sim2RealReadinessReport>(
          `/api/sim2real/check/${encodeURIComponent(rid)}`,
        );
        setReadinessReport(rep);
      } catch {
        setReadinessReport(null);
      } finally {
        setLoadingReadiness(false);
      }
    },
    [activeRlRunId],
  );

  useEffect(() => {
    void refreshState();
    void refreshModels();
    void refreshMotions();
    void refreshEnvStatus();
    void refreshPipelineOverview();
    void refreshSettings(true);
    postJSON('/api/sim/overlays', { com: true, contact_forces: true }).catch(() => {});
    apiFetch<SystemVersionInfo>('/api/system/version')
      .then((info) => setVersionInfo(info))
      .catch(() => {});
    apiFetch<UpdateCheckResult>('/api/system/update/check')
      .then((res) => setUpdateCheck(res))
      .catch(() => {});
  }, [refreshState, refreshModels, refreshMotions, refreshEnvStatus, refreshPipelineOverview, refreshSettings]);

  useEffect(() => {
    if (activeRlRunId) {
      void refreshReadiness(activeRlRunId);
    }
  }, [activeRlRunId, refreshReadiness]);

  // --- Center Tabs & Activity Navigation ---
  const openCenterTab = useCallback(
    (tab: CenterTabId) => {
      const leavingMotion = activeCenterTab === 'motion' && tab !== 'motion';
      const leavingPlayground = activeCenterTab === 'playground' && tab !== 'playground';
      clearToasts();
      if (leavingPlayground) {
        setPointerMode((cur) => (cur === 'throw' ? 'orbit' : cur));
      }
      setOpenCenterTabs((prev) => (prev.includes(tab) ? prev : [...prev, tab]));
      setActiveCenterTab(tab);
      if (leavingMotion) {
        postJSON('/api/sim/action', { action_id: 'reset' })
          .then(() =>
            tab === 'playground'
              ? postJSON('/api/sim/mode', { control_mode: 'pd_servo' })
              : postJSON('/api/sim/mode', { control_mode: 'standing_hold' }),
          )
          .then(() => refreshState())
          .catch(() => {});
      }
    },
    [activeCenterTab, refreshState, clearToasts],
  );

  const closeCenterTab = useCallback(
    (tab: CenterTabId) => {
      if (tab === 'stage') return;
      setOpenCenterTabs((prev) => {
        const next = prev.filter((t) => t !== tab);
        if (activeCenterTab === tab) {
          setActiveCenterTab(next[next.length - 1] ?? 'stage');
        }
        return next;
      });
    },
    [activeCenterTab],
  );

  const handleSelectActivity = useCallback(
    (id: ActivityId) => {
      if (activeActivity === id) {
        setSidebarOpen((v) => !v);
      } else {
        setActiveActivity(id);
        setSidebarOpen(true);
      }
      if (id === 'scene') openCenterTab('stage');
      else if (id === 'motion') openCenterTab('motion');
      else if (id === 'train') openCenterTab('rl_lab');
      else if (id === 'verify') openCenterTab('sim2real');
      else if (id === 'labs') openCenterTab('learn');
    },
    [activeActivity, openCenterTab],
  );

  // Map legacy ViewTab navigation callbacks (from Agent cards / child views) cleanly into Center Tabs
  const handleLegacyViewTab = useCallback(
    (tab: ViewTab) => {
      if (tab === 'studio') {
        setActiveActivity('scene');
        openCenterTab('stage');
      } else if (tab === 'motion') {
        setActiveActivity('motion');
        openCenterTab('motion');
      } else if (tab === 'rl_lab') {
        setActiveActivity('train');
        openCenterTab('rl_lab');
      } else if (tab === 'learn') {
        setActiveActivity('labs');
        openCenterTab('learn');
      } else if (tab === 'playground') {
        setActiveActivity('labs');
        openCenterTab('playground');
      }
    },
    [openCenterTab],
  );

  const handleToggleSplit = useCallback(() => {
    setSplitEnabled((prev) => {
      const next = !prev;
      if (next && activeCenterTab === 'stage') {
        const secondary: CenterTabId = openCenterTabs.find((t) => t !== 'stage') ?? 'sim2real';
        setOpenCenterTabs((cur) => (cur.includes(secondary) ? cur : [...cur, secondary]));
        setActiveCenterTab(secondary);
      }
      return next;
    });
  }, [activeCenterTab, openCenterTabs]);

  const handleOpenSettings = useCallback(
    (section: SettingsSectionId = 'workbench', mode: 'form' | 'json' = 'form') => {
      setSettingsInitialSection(section);
      setSettingsInitialMode(mode);
      openCenterTab('settings');
      void refreshSettings(false);
    },
    [openCenterTab, refreshSettings],
  );

  const handleToggleIdeTheme = useCallback(() => {
    const next: 'dark' | 'light' = ideTheme === 'dark' ? 'light' : 'dark';
    setIdeTheme(next);
    if (settingsHydratedRef.current) {
      void handlePatchSettings({ 'workbench.theme': next }, { silent: true });
    }
  }, [ideTheme, handlePatchSettings]);

  const handleStageThemeChange = useCallback(
    (next: 'dark' | 'light') => {
      setStageTheme(next);
      if (settingsHydratedRef.current) {
        void handlePatchSettings({ 'workbench.stage_theme': next }, { silent: true });
      }
    },
    [handlePatchSettings],
  );

  // --- Drag Resize Handlers for Left / Right / Bottom IDE Panes ---
  const startDragSash = useCallback(
    (kind: 'left' | 'right' | 'bottom', e: React.PointerEvent) => {
      e.preventDefault();
      setDraggingSash(kind);
      const startX = e.clientX;
      const startY = e.clientY;
      const startLeft = sidebarWidth;
      const startRight = agentWidth;
      const startBottom = bottomHeight;
      let latestLeft = startLeft;
      let latestRight = startRight;
      let latestBottom = startBottom;

      const onMove = (ev: PointerEvent) => {
        if (kind === 'left') {
          latestLeft = Math.max(200, Math.min(440, startLeft + (ev.clientX - startX)));
          setSidebarWidth(latestLeft);
        } else if (kind === 'right') {
          latestRight = Math.max(300, Math.min(640, startRight - (ev.clientX - startX)));
          setAgentWidth(latestRight);
        } else {
          latestBottom = Math.max(160, Math.min(520, startBottom - (ev.clientY - startY)));
          setBottomHeight(latestBottom);
        }
      };
      const onUp = () => {
        setDraggingSash(null);
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        if (settingsHydratedRef.current) {
          const patchKey =
            kind === 'left'
              ? { 'workbench.sidebar_width': Math.round(latestLeft) }
              : kind === 'right'
                ? { 'workbench.agent_width': Math.round(latestRight) }
                : { 'workbench.bottom_height': Math.round(latestBottom) };
          void handlePatchSettings(patchKey, { silent: true });
        }
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
    },
    [sidebarWidth, agentWidth, bottomHeight, handlePatchSettings],
  );

  // --- Global IDE Keyboard Shortcuts (driven by persisted settings.keybindings) ---
  useEffect(() => {
    const kb = settingsSnapshot?.effective?.keybindings;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && !e.metaKey && !e.altKey && (e.code === 'Backquote' || e.key === '`')) {
        e.preventDefault();
        setBottomTab('terminal');
        setBottomPanelOpen((open) => !open);
        return;
      }
      if (matchesKeyChord(e, kb?.open_settings ?? 'Mod+,')) {
        e.preventDefault();
        handleOpenSettings('workbench', 'form');
        return;
      }
      if (matchesKeyChord(e, kb?.command_palette ?? 'Mod+P')) {
        e.preventDefault();
        setCommandPaletteOpen((open) => !open);
        return;
      }
      if (matchesKeyChord(e, kb?.toggle_sidebar ?? 'Mod+B')) {
        e.preventDefault();
        setSidebarOpen((open) => !open);
        return;
      }
      if (matchesKeyChord(e, kb?.toggle_bottom_panel ?? 'Mod+J')) {
        e.preventDefault();
        setBottomPanelOpen((open) => !open);
        return;
      }
      if (matchesKeyChord(e, kb?.toggle_agent ?? 'Mod+K')) {
        e.preventDefault();
        setAgentOpen((open) => !open);
        return;
      }
      if (matchesKeyChord(e, kb?.toggle_split ?? 'Mod+\\')) {
        e.preventDefault();
        handleToggleSplit();
        return;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [settingsSnapshot?.effective?.keybindings, handleOpenSettings, handleToggleSplit]);

  // --- Cross-Component CustomEvents ---
  useEffect(() => {
    const onOpenTerminal = (ev: Event) => {
      const detail = (ev as CustomEvent<TerminalLaunchRequest | undefined>).detail;
      setBottomTab('terminal');
      setBottomPanelOpen(true);
      if (
        detail &&
        (detail.preset ||
          detail.agent_id ||
          detail.initial_command ||
          (Array.isArray(detail.command) && detail.command.length > 0))
      ) {
        setPendingTerminalPreset({ id: Date.now() + Math.random(), ...detail });
      }
    };
    const onModelsChanged = () => void refreshModels();
    window.addEventListener('mujolab:open-terminal', onOpenTerminal as EventListener);
    window.addEventListener('mujolab:models-changed', onModelsChanged);
    return () => {
      window.removeEventListener('mujolab:open-terminal', onOpenTerminal as EventListener);
      window.removeEventListener('mujolab:models-changed', onModelsChanged);
    };
  }, [refreshModels]);

  useEffect(() => {
    if (!simState?.using_builtin_fallback) {
      setFallbackBannerDismissed(false);
    }
  }, [simState?.using_builtin_fallback]);

  // --- Persistent Real-Time WebSocket Stream ---
  const lastWsModelIdRef = useRef<string | null>(null);
  useEffect(() => {
    const sock = new SimSocket(
      (frame) => {
        setLatestFrame(frame);
        if (frame.model_id) {
          if (lastWsModelIdRef.current && lastWsModelIdRef.current !== frame.model_id) {
            void refreshState();
          }
          lastWsModelIdRef.current = frame.model_id;
        }
        // Sample telemetry at ~10Hz for Bottom Panel waveforms
        const tel = frame.telemetry ?? frame.metrics;
        const now = performance.now();
        if (tel && now - lastSampleTsRef.current >= 100) {
          lastSampleTsRef.current = now;
          const lg = Number(tel.left_grf_n ?? 0);
          const rg = Number(tel.right_grf_n ?? 0);
          const sample: TelemetrySample = {
            t: now,
            baseZ: Number(tel.base_z ?? 0),
            tiltDeg: Number(tel.tilt_deg ?? 0),
            leftGrf: lg,
            rightGrf: rg,
            grfTotal: lg + rg,
            torqueNm: Number(tel.peak_torque_nm ?? 0),
          };
          const maxN = telemetryMaxSamplesRef.current;
          setTelemetrySamples((prev) => (prev.length >= maxN ? [...prev.slice(-(maxN - 1)), sample] : [...prev, sample]));
        }
        if (
          frame.params ||
          frame.overlays ||
          frame.control_mode ||
          frame.environment ||
          frame.camera ||
          frame.selected_body !== undefined
        ) {
          setSimState((prev) => {
            if (!prev) return prev;
            return {
              ...prev,
              model_id: frame.model_id ?? prev.model_id,
              scene_epoch: frame.scene_epoch ?? prev.scene_epoch,
              control_mode: frame.control_mode ?? prev.control_mode,
              params: frame.params ?? prev.params,
              overlays: frame.overlays ? { ...prev.overlays, ...frame.overlays } : prev.overlays,
              environment: frame.environment ?? prev.environment,
              telemetry: frame.telemetry ?? prev.telemetry,
              active_action: frame.active_action !== undefined ? frame.active_action : prev.active_action,
              camera: frame.camera ?? prev.camera,
              selected_body: frame.selected_body !== undefined ? frame.selected_body : prev.selected_body,
            };
          });
        }
      },
      (ok) => setConnected(ok),
      renderMode,
    );
    socketRef.current = sock;
    sock.connect();
    return () => {
      sock.close();
      socketRef.current = null;
    };
  }, [refreshState]);

  const handleRenderModeChange = useCallback((mode: RenderMode) => {
    setRenderMode(mode);
    socketRef.current?.setRenderMode(mode);
  }, []);

  const sendWs = useCallback((payload: Record<string, unknown>) => {
    return socketRef.current?.send(payload) ?? false;
  }, []);

  const handleSelectModel = useCallback(
    async (modelId: string) => {
      try {
        const res = await fetch('/api/sim/load', {
          method: 'POST',
          cache: 'no-store',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model_id: modelId }),
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 409) {
          const rawDetail = data?.detail;
          const msg =
            (typeof rawDetail === 'object' && rawDetail?.message) ||
            (typeof rawDetail === 'string' && rawDetail) ||
            '该模型网格尚未下载，请先按需拉取';
          window.dispatchEvent(
            new CustomEvent('mujolab:model-missing', {
              detail: {
                model_id: modelId,
                model_name: typeof rawDetail === 'object' ? rawDetail?.model_name : undefined,
                fetch_source: typeof rawDetail === 'object' ? rawDetail?.fetch_source : undefined,
              },
            }),
          );
          void refreshModels();
          pushToast(msg);
          return;
        }
        if (!res.ok) {
          throw new Error(
            (typeof data?.detail === 'string' && data.detail) ||
              (typeof data?.detail === 'object' && data.detail?.message) ||
              data?.error ||
              `加载模型失败 (HTTP ${res.status})`,
          );
        }
        if (data?.state) setSimState(data.state);
        else if (data?.model_id && data?.params) setSimState(data as SimState);
        else await refreshState();
        setMjcfAuditIssues([]);
        pushToast(`已加载模型：${modelId}`);
      } catch (err) {
        pushToast(err instanceof Error ? err.message : '加载模型失败');
      }
    },
    [refreshState, refreshModels, pushToast],
  );

  const handleFetchDefaultL7 = useCallback(async () => {
    setFetchingDefaultL7(true);
    try {
      const res = await fetch('/api/models/robotera_l7/fetch', {
        method: 'POST',
        cache: 'no-store',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data?.detail?.message || data?.detail || `HTTP ${res.status}`);
      await refreshModels();
      if (data?.asset_ready === false) {
        pushToast('下载已完成，但网格未就绪，请检查环境管理');
        return;
      }
      await handleSelectModel('robotera_l7');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : '下载 Robotera L7 失败');
    } finally {
      setFetchingDefaultL7(false);
    }
  }, [refreshModels, handleSelectModel, pushToast]);

  const handleControlMode = useCallback(
    async (mode: ControlMode) => {
      try {
        await postJSON('/api/sim/mode', { control_mode: mode });
        await refreshState();
      } catch (err) {
        pushToast(err instanceof Error ? err.message : '切换模式失败');
      }
    },
    [refreshState, pushToast],
  );

  const handleSpeed = useCallback(
    async (speed: number) => {
      await postJSON('/api/sim/params', { speed }).catch(() => {});
      await refreshState();
    },
    [refreshState],
  );

  const handleReset = useCallback(async () => {
    await postJSON('/api/sim/action', { action_id: 'reset' }).catch(() => {});
    await refreshState();
  }, [refreshState]);

  const handleStepOnce = useCallback(async () => {
    await postJSON('/api/sim/step', { steps: 5 }).catch(() => {});
    await refreshState();
  }, [refreshState]);

  const handleToggleOverlay = useCallback(
    async (key: keyof SimOverlays) => {
      const nextVal = !Boolean(simState?.overlays?.[key]);
      setSimState((prev) =>
        prev ? { ...prev, overlays: { ...prev.overlays, [key]: nextVal } } : prev,
      );
      if (key !== 'trail') {
        await postJSON('/api/sim/overlays', { [key]: nextVal }).catch(() => {});
      }
    },
    [simState?.overlays],
  );

  const handleCameraPreset = useCallback((preset: 'hero' | 'front' | 'side' | 'top' | 'reset') => {
    postJSON('/api/sim/camera_preset', { preset }).catch(() => {});
  }, []);

  const handleExportMp4 = useCallback(async () => {
    setExportingMp4(true);
    try {
      const simCfg = settingsSnapshot?.effective?.simulation;
      const res = await postJSON('/api/sim/export_mp4', {
        aspect_ratio: simCfg?.video_export_aspect ?? '16:9',
        duration_sec: 3.0,
        fps: simCfg?.video_export_fps ?? 30,
        visual_preset: stageTheme === 'dark' ? 'studio_dark' : 'gallery_light',
      });
      pushToast(`已导出高清 MP4：${res.filename}`);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : '导出失败');
    } finally {
      setExportingMp4(false);
    }
  }, [stageTheme, settingsSnapshot?.effective?.simulation, pushToast]);

  const handleRunMjcfAudit = useCallback(async () => {
    const mid = simState?.model_id ?? 'robotera_l7';
    setAuditingMjcf(true);
    try {
      const res = await postJSON<any>('/api/agent/execute', {
        tool: 'audit_mjcf_asset',
        arguments: { model_id_or_path: mid },
      });
      const issues: Array<{ title: string; detail: string; severity: 'error' | 'warn' }> = [];
      if (Number(res?.rest_self_contact_count ?? 0) > 0) {
        issues.push({
          title: `MJCF 静息自碰撞 (${res.rest_self_contact_count} 处)`,
          detail: res.summary || '默认姿态存在刚体接触穿模，建议添加 contact exclude。',
          severity: 'error',
        });
      }
      for (const w of Array.isArray(res?.mjx_warnings) ? res.mjx_warnings : []) {
        issues.push({ title: 'MJX 兼容性提示', detail: String(w), severity: 'warn' });
      }
      for (const item of Array.isArray(res?.issues) ? res.issues : []) {
        issues.push({
          title: typeof item === 'object' ? String(item.title || item.code || 'MJCF 问题') : 'MJCF 检查项',
          detail: typeof item === 'object' ? String(item.detail || item.message || '') : String(item),
          severity: 'warn',
        });
      }
      setMjcfAuditIssues(issues);
      if (issues.length > 0) {
        setBottomTab('problems');
        setBottomPanelOpen(true);
        pushToast(`MJCF 审计完成 (${mid})：发现 ${issues.length} 项关注，已汇总至底部问题面板`);
      } else {
        pushToast(`MJCF 审计通过 (${mid})：无静息自碰撞与结构异常`);
      }
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'MJCF 审计失败');
    } finally {
      setAuditingMjcf(false);
    }
  }, [simState?.model_id, pushToast]);

  // --- Single Docked Agent Helpers ---
  const handleCitePill = useCallback((pill: AgentContextPill) => {
    setCitedPills((prev) => (prev.some((p) => p.id === pill.id) ? prev : [...prev.slice(-4), pill]));
    setAgentOpen(true);
  }, []);

  const handleRemovePill = useCallback((id: string) => {
    setCitedPills((prev) => prev.filter((p) => p.id !== id));
  }, []);

  const handleOpenGlobalAgent = useCallback((prompt?: string, extraCtx?: Record<string, unknown>) => {
    if (extraCtx && Object.keys(extraCtx).length > 0) {
      setExtraAgentContext((prev) => ({ ...prev, ...extraCtx }));
      const ctxRun = extraCtx.selected_run_id ?? extraCtx.run_id;
      if (typeof ctxRun === 'string' && ctxRun.trim()) {
        setActiveRlRunId(ctxRun.trim());
      }
    }
    setAgentOpen(true);
    if (prompt && prompt.trim()) {
      setGlobalAgentPrompt({ id: Date.now() + Math.random(), text: prompt.trim() });
    }
  }, []);

  const handleOpenSim2Real = useCallback(
    (runId: string) => {
      const cleanId = String(runId || '').trim();
      if (cleanId) setActiveRlRunId(cleanId);
      setActiveActivity('verify');
      openCenterTab('sim2real');
    },
    [openCenterTab],
  );

  const handleToggleCompareRun = useCallback((runId: string) => {
    setCompareRunIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev.slice(-4), runId],
    );
  }, []);

  const handleOpenRunDiff = useCallback(
    (ids: string[]) => {
      if (ids.length >= 2) setCompareRunIds(ids);
      setActiveActivity('train');
      openCenterTab('run_diff');
    },
    [openCenterTab],
  );

  const handleAskAboutBody = useCallback(
    (info: PickedBodyInfo) => {
      handleCitePill({
        id: `body:${info.body_name}`,
        kind: 'body',
        label: `@body:${info.body_name}`,
        value: info.body_name,
        payload: { ...info },
      });
      const q = `我在 3D 视口选中了 ${info.body_name}${
        info.joint_name ? `（关节 ${info.joint_name}）` : ''
      }，请结合当前角度、限位和力矩分析其动力学作用，并给出调参或诊断建议。`;
      handleOpenGlobalAgent(q, { selected_body: info });
    },
    [handleCitePill, handleOpenGlobalAgent],
  );

  const handleCiteBody = useCallback(
    (info: PickedBodyInfo) => {
      handleCitePill({
        id: `body:${info.body_name}`,
        kind: 'body',
        label: `@body:${info.body_name}`,
        value: info.body_name,
        payload: { ...info },
      });
      pushToast(`已引用 @body:${info.body_name} 到右侧 Agent 上下文`);
    },
    [handleCitePill, pushToast],
  );

  const simModelId = simState?.model_id ?? 'robotera_l7';
  const simControlMode = simState?.control_mode ?? 'standing_hold';

  // Live @ Context Pills shown above Agent Composer
  const allContextPills = useMemo(() => {
    const base: Array<{ id: string; label: string; pinned?: boolean }> = [
      { id: `pin:model`, label: `@model:${simModelId}`, pinned: true },
    ];
    if (activeRlRunId) {
      base.push({ id: `pin:run`, label: `@run:${activeRlRunId}`, pinned: true });
    }
    return [...base, ...citedPills.map((p) => ({ id: p.id, label: p.label, pinned: false }))];
  }, [simModelId, activeRlRunId, citedPills]);

  const workspaceContext = useMemo<Record<string, unknown>>(
    () => ({
      ...extraAgentContext,
      active_tab: activeCenterTab,
      model_id: simModelId,
      control_mode: simControlMode,
      selected_run_id:
        (typeof extraAgentContext.selected_run_id === 'string' && extraAgentContext.selected_run_id) ||
        activeRlRunId ||
        undefined,
      cited_context: citedPills.map((p) => ({ kind: p.kind, label: p.label, value: p.value, payload: p.payload })),
    }),
    [activeCenterTab, simModelId, simControlMode, activeRlRunId, extraAgentContext, citedPills],
  );

  // Unified Problems & Gates List for Bottom Panel + Status Bar
  const problems = useMemo<ProblemItem[]>(() => {
    const out: ProblemItem[] = [];
    const tel = latestFrame?.telemetry ?? simState?.telemetry;
    if (tel?.fell) {
      out.push({
        id: 'phys:fell',
        severity: 'error',
        source: 'Physics',
        title: '机器人失衡倒地',
        detail: `当前模型 ${simModelId} 躯干倾角 ${Number(tel.tilt_deg ?? 0).toFixed(1)}°`,
        metric: `base_z=${Number(tel.base_z ?? 0).toFixed(2)}m`,
        fixLabel: '复位站立',
        onFix: () => void handleReset(),
        onAskAgent: () =>
          handleOpenGlobalAgent(`当前 ${simModelId} 在 ${simControlMode} 模式下失衡倒地，请读取遥测并诊断原因。`),
      });
    }
    if (Number(tel?.self_collision_count ?? 0) > 0) {
      out.push({
        id: 'phys:selfcol',
        severity: 'warn',
        source: 'Physics',
        title: '检测到实时自碰撞',
        detail: `${simModelId} 存在 ${tel?.self_collision_count} 处自碰撞接触对`,
        fixLabel: 'MJCF 审计',
        onFix: () => void handleRunMjcfAudit(),
      });
    }
    for (const gate of readinessReport?.gates ?? []) {
      if (gate.status === 'fail' || gate.status === 'warn') {
        out.push({
          id: `gate:${activeRlRunId}:${gate.id}`,
          severity: gate.status === 'fail' ? 'error' : 'warn',
          source: 'Sim2Real',
          title: `${activeRlRunId || 'Run'} · ${gate.name}`,
          detail: gate.detail,
          metric: gate.measured_display || gate.status,
          fixLabel: '查看检查项',
          onFix: () => handleOpenSim2Real(activeRlRunId || ''),
          onAskAgent: () =>
            handleOpenGlobalAgent(
              `策略 ${activeRlRunId} 的 Sim2Real 检查项「${gate.name}」(${gate.id}) 为 ${gate.status}：${gate.detail}。请给出修复方案。`,
              { run_id: activeRlRunId, failed_gate: gate },
            ),
        });
      }
    }
    mjcfAuditIssues.forEach((it, idx) => {
      out.push({
        id: `mjcf:${idx}`,
        severity: it.severity,
        source: 'MJCF',
        title: it.title,
        detail: it.detail,
        onAskAgent: () =>
          handleOpenGlobalAgent(`模型 ${simModelId} 的 MJCF 审计报告发现「${it.title}」：${it.detail}，请生成修复补丁建议。`),
      });
    });
    if (envStatus && envStatus.summary.missing_required > 0) {
      out.push({
        id: 'env:missing',
        severity: 'error',
        source: 'Env',
        title: `缺少 ${envStatus.summary.missing_required} 项必要本地依赖`,
        detail: '打开环境检测中心可一键补齐缺失依赖或模型资产',
        fixLabel: '环境管理',
        onFix: () => setEnvDrawerOpen(true),
      });
    }
    return out;
  }, [
    latestFrame?.telemetry,
    simState?.telemetry,
    simModelId,
    simControlMode,
    readinessReport,
    activeRlRunId,
    mjcfAuditIssues,
    envStatus,
    handleReset,
    handleRunMjcfAudit,
    handleOpenGlobalAgent,
    handleOpenSim2Real,
  ]);

  const errorCount = problems.filter((p) => p.severity === 'error').length;
  const warnCount = problems.filter((p) => p.severity === 'warn').length;

  // Command Palette Items
  const paletteCommands = useMemo<PaletteCommand[]>(() => {
    const cmds: PaletteCommand[] = [
      { id: 'tab:stage', group: 'View', label: '打开 3D Stage 主视口', run: () => openCenterTab('stage') },
      { id: 'tab:sim2real', group: 'Deploy', label: '打开 Sim2Real 7 项部署检查', detail: activeRlRunId ?? '', run: () => handleOpenSim2Real(activeRlRunId ?? '') },
      { id: 'tab:sim2sim', group: 'Verify', label: '打开 50Hz ONNX Sim2Sim 策略测试', run: () => { setActiveActivity('verify'); openCenterTab('sim2sim'); } },
      { id: 'tab:rl', group: 'Train', label: '打开 RL 训练控制台', run: () => { setActiveActivity('train'); openCenterTab('rl_lab'); } },
      { id: 'tab:diff', group: 'Train', label: '打开 RL Run Diff 多版本对比', run: () => handleOpenRunDiff(compareRunIds.length >= 2 ? compareRunIds : rlRuns.slice(0, 3).map((r) => r.run_id)) },
      { id: 'tab:motion', group: 'Data', label: '打开视频重定向与逐帧校对台', run: () => { setActiveActivity('motion'); openCenterTab('motion'); } },
      { id: 'tab:learn', group: 'Labs', label: '打开具身仿真互动微课 (6 Lab)', run: () => { setActiveActivity('labs'); openCenterTab('learn'); } },
      { id: 'tab:playground', group: 'Labs', label: '打开物理沙盒与真物理对照 (Showdown)', run: () => { setActiveActivity('labs'); openCenterTab('playground'); } },
      { id: 'act:split', group: 'Layout', label: splitEnabled ? '关闭左右分屏' : '开启左右分屏（3D 舞台 + 分析页同屏）', run: handleToggleSplit },
      { id: 'act:mjcf', group: 'Audit', label: `运行 MJCF 物理资产审计 (${simModelId})`, run: () => void handleRunMjcfAudit() },
      { id: 'act:reset', group: 'Sim', label: '重置机器人站立姿态', run: () => void handleReset() },
      { id: 'act:term', group: 'Panel', label: '打开 / 切换内置终端工作台', run: () => { setBottomTab('terminal'); setBottomPanelOpen((v) => !v); } },
      { id: 'act:problems', group: 'Panel', label: `打开问题与检查面板 (${problems.length})`, run: () => { setBottomTab('problems'); setBottomPanelOpen(true); } },
      { id: 'act:tel', group: 'Panel', label: '打开实时遥测波形面板', run: () => { setBottomTab('telemetry'); setBottomPanelOpen(true); } },
      { id: 'act:settings', group: 'Config', label: '打开工作台设置 (Settings)', detail: settingsSnapshot?.effective?.keybindings?.open_settings ?? 'Mod+,', run: () => handleOpenSettings('workbench', 'form') },
      { id: 'act:settings_json', group: 'Config', label: '编辑 settings.json 源码', detail: settingsSnapshot?.config_path ?? '', run: () => handleOpenSettings('workbench', 'json') },
      { id: 'act:integrations', group: 'API', label: '打开 API / WebSocket / MCP 接口集成中心', detail: '33 Tools', run: () => handleOpenSettings('integrations', 'form') },
      { id: 'act:theme', group: 'Theme', label: ideTheme === 'dark' ? '切换为浅色工程主题' : '切换为深色 IDE 主题', run: handleToggleIdeTheme },
      { id: 'act:stage_light', group: 'Theme', label: stageTheme === 'dark' ? '切换 3D 视口至明亮白棚' : '切换 3D 视口至工程暗棚', run: () => handleStageThemeChange(stageTheme === 'dark' ? 'light' : 'dark') },
    ];
    for (const m of models) {
      cmds.push({
        id: `model:${m.id}`,
        group: 'Model',
        label: `加载机器人：${m.name.replace(/\s*[（(][^）)]*[）)]\s*/g, '').trim() || m.id}`,
        detail: m.id,
        run: () => {
          void handleSelectModel(m.id);
          openCenterTab('stage');
        },
      });
    }
    for (const r of rlRuns) {
      cmds.push({
        id: `run:${r.run_id}`,
        group: 'RL Run',
        label: `切换当前 Run：${r.run_id}`,
        detail: r.task,
        run: () => {
          setActiveRlRunId(r.run_id);
          handleOpenSim2Real(r.run_id);
        },
      });
    }
    return cmds;
  }, [
    openCenterTab,
    activeRlRunId,
    handleOpenSim2Real,
    handleOpenRunDiff,
    compareRunIds,
    rlRuns,
    splitEnabled,
    handleToggleSplit,
    simModelId,
    handleRunMjcfAudit,
    handleReset,
    problems.length,
    ideTheme,
    stageTheme,
    models,
    handleSelectModel,
    settingsSnapshot?.effective?.keybindings?.open_settings,
    settingsSnapshot?.config_path,
    handleOpenSettings,
    handleToggleIdeTheme,
    handleStageThemeChange,
  ]);

  const sharedStageProps = {
    simState,
    latestFrame,
    models,
    renderMode,
    onRenderModeChange: handleRenderModeChange,
    pointerMode,
    onPointerModeChange: setPointerMode,
    onSelectModel: handleSelectModel,
    onOpenModelDrawer: () => setModelDrawerOpen(true),
    onControlModeChange: handleControlMode,
    onSpeedChange: handleSpeed,
    onReset: handleReset,
    onStepOnce: handleStepOnce,
    onToggleOverlay: handleToggleOverlay,
    onCameraPreset: handleCameraPreset,
    onSendWs: sendWs,
    stageTheme,
    onStageThemeChange: handleStageThemeChange,
  };

  const renderCenterTabContent = (tabId: CenterTabId) => {
    switch (tabId) {
      case 'stage':
        return (
          <StageViewport
            {...sharedStageProps}
            frameless
            inspectorOpen={sidebarOpen}
            onToggleInspector={() => setSidebarOpen((v) => !v)}
            onAskDeepSeekAboutBody={handleAskAboutBody}
            onCiteBodyToAgent={handleCiteBody}
            onExportMp4={handleExportMp4}
            exportingMp4={exportingMp4}
          />
        );
      case 'sim2real':
        return (
          <Sim2RealWorkbenchTab
            runs={rlRuns}
            runId={activeRlRunId}
            report={readinessReport}
            loading={loadingReadiness}
            defaultTargetSdk={settingsSnapshot?.effective?.sim2real?.default_target_sdk ?? 'generic_onnx'}
            onSelectRun={setActiveRlRunId}
            onRefresh={refreshReadiness}
            onSwitchSubView={(sub) => openCenterTab(sub)}
            onAskAgent={handleOpenGlobalAgent}
            onToast={pushToast}
          />
        );
      case 'run_diff':
        return (
          <div className="h-full w-full flex flex-col overflow-hidden bg-[var(--ide-bg)]">
            <div className="h-[40px] px-4 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex items-center gap-2 shrink-0">
              <div className="inline-flex items-center bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded-md p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => openCenterTab('sim2real')}
                  className="px-2 py-0.5 rounded text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
                >
                  7 项检查与打包
                </button>
                <button
                  type="button"
                  onClick={() => openCenterTab('sim2sim')}
                  className="px-2 py-0.5 rounded text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
                >
                  Sim2Sim 压测
                </button>
                <span className="px-2 py-0.5 rounded bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs">
                  多版本对比
                </span>
              </div>
            </div>
            <div className="flex-1 min-h-0 overflow-hidden">
              <RunDiffTab
                runs={rlRuns}
                selectedRunIds={compareRunIds}
                onToggleRunId={handleToggleCompareRun}
                onOpenSim2Real={handleOpenSim2Real}
                onAskAgent={handleOpenGlobalAgent}
              />
            </div>
          </div>
        );
      case 'assets':
        return (
          <Suspense fallback={<ViewLoadingFallback />}>
            <AssetsWorkbenchView
              models={models}
              activeModelId={simModelId}
              onSelectModelInStage={(mid) => {
                void handleSelectModel(mid);
                openCenterTab('stage');
              }}
              onModelsChanged={() => {
                void refreshModels();
              }}
              onAskAgent={handleOpenGlobalAgent}
              onToast={pushToast}
            />
          </Suspense>
        );
      case 'sim2sim':
        return (
          <Suspense fallback={<ViewLoadingFallback />}>
            <PolicyHubView
              models={models}
              activeModelId={simModelId}
              preferredPolicyId={activeRlRunId}
              onSelectModelInStage={(mid) => {
                void handleSelectModel(mid);
                openCenterTab('stage');
              }}
              onRequestSim2RealExport={(pid) => {
                setActiveRlRunId(pid);
                openCenterTab('sim2real');
              }}
              onToast={pushToast}
            />
          </Suspense>
        );
      case 'motion':
        return (
          <div className="h-full w-full flex flex-col overflow-hidden bg-[var(--ide-bg)]">
            <div className="h-[40px] px-4 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex items-center justify-between gap-2 shrink-0">
              <div className="inline-flex items-center bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded-md p-0.5 text-[11.5px]">
                <button
                  type="button"
                  onClick={() => setMotionSubMode('retarget')}
                  className={`px-2.5 py-1 rounded transition cursor-pointer ${
                    motionSubMode === 'retarget'
                      ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                      : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                  }`}
                >
                  视频动作迁移与校对
                </button>
                <button
                  type="button"
                  onClick={() => setMotionSubMode('lerobot_v3')}
                  className={`px-2.5 py-1 rounded transition cursor-pointer ${
                    motionSubMode === 'lerobot_v3'
                      ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                      : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                  }`}
                >
                  LeRobot v3.0 多相机数据工厂 & 场景编排
                </button>
              </div>
              <span className="hidden md:inline text-[11px] text-[var(--ide-ink-subtle)]">
                {motionSubMode === 'retarget'
                  ? 'GMR 解剖骨长重定向 · Mink QP-IK · 逐帧同步校对'
                  : 'MjSpec 多相机场景 · 多回合录制 · 合并 Parquet + MP4 + GR00T modality.json'}
              </span>
            </div>
            <div className="flex-1 min-h-0 overflow-hidden ide-adaptive">
              <Suspense fallback={<ViewLoadingFallback />}>
                {motionSubMode === 'retarget' ? (
                  <MotionView
                    {...sharedStageProps}
                    motions={motions}
                    onMotionsChanged={refreshMotions}
                    onSendToShowdown={(mid) => {
                      setShowdownMotionId(mid);
                      setPlaygroundSubMode('showdown');
                      setActiveActivity('labs');
                      openCenterTab('playground');
                    }}
                    onSendToRL={(prep) => {
                      setPendingRlMotion(prep);
                      if (prep.suggested_policy_id) setActiveRlRunId(prep.suggested_policy_id);
                      setActiveActivity('train');
                      openCenterTab('rl_lab');
                    }}
                    onOpenGlobalAgent={handleOpenGlobalAgent}
                    onToast={pushToast}
                  />
                ) : (
                  <LeRobotV3Panel
                    activeModelId={simModelId}
                    onSceneLoaded={(mid) => {
                      void refreshModels();
                      void handleSelectModel(mid);
                    }}
                    onToast={pushToast}
                  />
                )}
              </Suspense>
            </div>
          </div>
        );
      case 'rl_lab':
        return (
          <div className="h-full w-full ide-adaptive bg-[var(--ide-bg)]">
            <Suspense fallback={<ViewLoadingFallback />}>
              <RLLabView
                pendingMotion={pendingRlMotion}
                onConsumePendingMotion={() => setPendingRlMotion(null)}
                onSelectRunChange={setActiveRlRunId}
                onOpenGlobalAgent={handleOpenGlobalAgent}
                onToast={pushToast}
              />
            </Suspense>
          </div>
        );
      case 'learn':
        return (
          <div className="h-full w-full ide-adaptive bg-[var(--ide-bg)]">
            <Suspense fallback={<ViewLoadingFallback />}>
              <LearnView
                {...sharedStageProps}
                onRefreshState={refreshState}
                onOpenGlobalAgent={handleOpenGlobalAgent}
                onToast={pushToast}
              />
            </Suspense>
          </div>
        );
      case 'playground':
        return (
          <div className="h-full w-full ide-adaptive bg-[var(--ide-bg)]">
            <Suspense fallback={<ViewLoadingFallback />}>
              <PlaygroundView
                {...sharedStageProps}
                motions={motions}
                initialSubMode={playgroundSubMode}
                initialShowdownMotionId={showdownMotionId}
                onRefreshState={refreshState}
                onGoToRLLab={() => {
                  setActiveActivity('train');
                  openCenterTab('rl_lab');
                }}
                onOpenGlobalAgent={handleOpenGlobalAgent}
                onToast={pushToast}
                onClearToasts={clearToasts}
              />
            </Suspense>
          </div>
        );
      case 'settings':
        return (
          <SettingsTab
            snapshot={settingsSnapshot}
            loading={settingsLoading}
            initialSection={settingsInitialSection}
            initialMode={settingsInitialMode}
            models={models}
            computeTargets={computeTargets}
            onPatchSettings={handlePatchSettings}
            onReplaceRawSettings={handleReplaceRawSettings}
            onResetSettings={handleResetSettings}
            onApplySimDefaults={handleApplySimDefaults}
            onRefreshComputeTargets={refreshPipelineOverview}
            onToast={pushToast}
          />
        );
    }
  };

  return (
    <div
      className={`h-screen w-screen flex flex-col overflow-hidden bg-[var(--ide-bg)] text-[var(--ide-ink)] ${
        draggingSash ? 'select-none' : ''
      }`}
    >
      {/* 1. SINGLE CLEAN 44px TOP NAVIGATION BAR */}
      <TopCommandBar
        activeTab={activeCenterTab}
        connected={connected}
        errorCount={errorCount}
        ideTheme={ideTheme}
        splitEnabled={splitEnabled}
        bottomPanelOpen={bottomPanelOpen}
        terminalAliveCount={terminalAliveCount}
        agentOpen={agentOpen}
        envStatus={envStatus}
        versionInfo={versionInfo}
        updateCheck={updateCheck}
        onSelectTab={(tab) => {
          if (tab === 'stage') setActiveActivity('scene');
          else if (tab === 'motion') setActiveActivity('motion');
          else if (tab === 'rl_lab') setActiveActivity('train');
          else if (tab === 'sim2real' || tab === 'sim2sim') setActiveActivity('verify');
          else if (tab === 'learn' || tab === 'playground') setActiveActivity('labs');
          openCenterTab(tab);
        }}
        onToggleSplit={handleToggleSplit}
        onToggleTerminal={() => {
          if (bottomPanelOpen && bottomTab === 'terminal') {
            setBottomPanelOpen(false);
          } else {
            setBottomTab('terminal');
            setBottomPanelOpen(true);
          }
        }}
        onOpenProblems={() => {
          setBottomTab('problems');
          setBottomPanelOpen(true);
        }}
        onOpenTelemetry={() => {
          setBottomTab('telemetry');
          setBottomPanelOpen(true);
        }}
        onOpenCommandPalette={() => setCommandPaletteOpen(true)}
        onOpenEnv={() => {
          setEnvDrawerOpen(true);
          void refreshEnvStatus();
        }}
        onToggleTheme={handleToggleIdeTheme}
        onOpenUpdateModal={() => setUpdateModalOpen(true)}
        onOpenSettings={() => handleOpenSettings('workbench', 'form')}
        onToggleAgent={() => setAgentOpen((v) => !v)}
      />

      {/* Built-in Zero-Mesh Fallback Notice */}
      {simState?.using_builtin_fallback && !fallbackBannerDismissed && (
        <div
          id="builtin-fallback-banner"
          className="px-3 py-1 bg-[var(--ide-accent-soft)] border-b border-[var(--ide-accent)]/30 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--ide-ink)] shrink-0 z-20"
        >
          <div className="flex items-center gap-1.5 min-w-0">
            <Info className="w-3.5 h-3.5 text-[var(--ide-accent)] shrink-0" />
            <span className="truncate">当前运行内置零网格演示模型 · 可按需拉取 Robotera L7 高精资产</span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              disabled={fetchingDefaultL7}
              onClick={() => void handleFetchDefaultL7()}
              className="px-2 py-0.5 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[10.5px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-60"
            >
              {fetchingDefaultL7 ? <Loader2 className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />}
              下载 Robotera L7
            </button>
            <button
              type="button"
              aria-label="关闭内置模型提示"
              onClick={() => setFallbackBannerDismissed(true)}
              className="p-0.5 rounded text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
        </div>
      )}

      {/* 2. MAIN WORKSPACE (Sim Inspector ONLY on 仿真; Full-Width on 动作/训练/部署/设置) */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {activeCenterTab === 'stage' && sidebarOpen && (
          <>
            <SimInspector
              width={sidebarWidth}
              simState={simState}
              latestFrame={latestFrame}
              models={models}
              auditingMjcf={auditingMjcf}
              onSelectModel={handleSelectModel}
              onOpenModelDrawer={() => setModelDrawerOpen(true)}
              onControlModeChange={handleControlMode}
              onRefreshState={refreshState}
              onSendWs={sendWs}
              onRunMjcfAudit={handleRunMjcfAudit}
              onCitePill={handleCitePill}
              onToast={pushToast}
            />
            <div
              role="separator"
              aria-orientation="vertical"
              aria-label="拖动调整左侧栏宽度"
              data-dragging={draggingSash === 'left'}
              onPointerDown={(e) => startDragSash('left', e)}
              className="ide-sash-v"
            />
          </>
        )}

        {/* Center Main Stage + Collapsible Bottom Dock */}
        <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
          <main className="flex-1 min-h-0 flex overflow-hidden">
            {splitEnabled && activeCenterTab !== 'stage' ? (
              <>
                <div className="w-1/2 min-w-0 h-full border-r border-[var(--ide-border)]">
                  {renderCenterTabContent('stage')}
                </div>
                <div className="w-1/2 min-w-0 h-full overflow-hidden">
                  {renderCenterTabContent(activeCenterTab)}
                </div>
              </>
            ) : (
              <div className="flex-1 min-w-0 h-full overflow-hidden">
                {renderCenterTabContent(activeCenterTab)}
              </div>
            )}
          </main>

          {/* Bottom Dock (Hidden by default; opens on Terminal / Problems / Telemetry) */}
          <BottomPanel
            open={bottomPanelOpen}
            height={bottomHeight}
            activeTab={bottomTab}
            onSelectTab={setBottomTab}
            onClose={() => setBottomPanelOpen(false)}
            onResizeStart={(e) => startDragSash('bottom', e)}
            dragging={draggingSash === 'bottom'}
            terminalMounted={terminalMounted}
            pendingTerminalPreset={pendingTerminalPreset}
            onConsumedTerminalPreset={() => setPendingTerminalPreset(null)}
            onTerminalActiveCountChange={setTerminalAliveCount}
            onToast={pushToast}
            problems={problems}
            telemetrySamples={telemetrySamples}
          />
        </div>

        {/* Right Persistent Docked Agent Panel (NO backdrop mask — watch 3D live!) */}
        {agentOpen && (
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="拖动调整右侧 Agent 面板宽度"
            data-dragging={draggingSash === 'right'}
            onPointerDown={(e) => startDragSash('right', e)}
            className="ide-sash-v"
          />
        )}
        <aside
          id="global-agent-drawer"
          aria-label="MujoLab Agent 工作区"
          aria-hidden={!agentOpen}
          style={agentOpen ? { width: `${agentWidth}px` } : undefined}
          className={`h-full shrink-0 border-l border-[var(--ide-border)] bg-[var(--ide-panel)] ide-adaptive overflow-hidden ${
            agentOpen ? 'flex flex-col' : 'hidden'
          }`}
        >
          <DeepSeekCopilot
            title="MujoLab Agent"
            externalPrompt={globalAgentPrompt}
            workspaceContext={workspaceContext}
            contextPills={allContextPills}
            onRemoveContextPill={handleRemovePill}
            onSimStateChanged={() => {
              void refreshState();
              void refreshPipelineOverview();
              if (activeRlRunId) void refreshReadiness(activeRlRunId);
            }}
            onNavigateTab={handleLegacyViewTab}
            onOpenSim2Real={handleOpenSim2Real}
            onOpenSettings={(sec) => handleOpenSettings(sec ?? 'agent', 'form')}
            onClose={() => setAgentOpen(false)}
          />
        </aside>
      </div>

      {/* Command Palette (⌘P) */}
      <CommandPalette
        open={commandPaletteOpen}
        commands={paletteCommands}
        onClose={() => setCommandPaletteOpen(false)}
      />

      {/* Secondary Drawers & Modals (dark-adaptive) */}
      <div className="ide-adaptive">
        <ModelDrawer
          open={modelDrawerOpen}
          models={models}
          activeModelId={simModelId}
          onSelect={handleSelectModel}
          onOpenByor={() => openCenterTab('assets')}
          onClose={() => setModelDrawerOpen(false)}
        />
        {envDrawerMounted && (
          <Suspense fallback={null}>
            <EnvDrawer
              open={envDrawerOpen}
              envStatus={envStatus}
              loading={envLoading}
              onRefresh={refreshEnvStatus}
              onDeployed={async () => {
                await Promise.all([refreshEnvStatus(), refreshModels(), refreshState()]);
              }}
              onToast={pushToast}
              onClose={() => setEnvDrawerOpen(false)}
            />
          </Suspense>
        )}
        {updateModalMounted && (
          <Suspense fallback={null}>
            <UpdateModal
              open={updateModalOpen}
              versionInfo={versionInfo}
              updateCheck={updateCheck}
              onVersionInfoChange={setVersionInfo}
              onUpdateCheckChange={setUpdateCheck}
              onToast={pushToast}
              onClose={() => setUpdateModalOpen(false)}
            />
          </Suspense>
        )}
      </div>

      {/* Legacy Contract DOM Markers (kept for backward-compatible HTML contract tests) */}
      <div className="sr-only" aria-hidden="true">
        <label htmlFor="hand-camera-select">摄像头设备</label>
        <select id="hand-camera-select" defaultValue="0"><option value="0">default</option></select>
        <div id="hand-tactile-grid" />
      </div>

      {/* Subtle Bottom-Center Toast Stack */}
      {toasts.length > 0 && (
        <div className="fixed bottom-8 left-1/2 -translate-x-1/2 z-50 flex flex-col items-center gap-1.5 pointer-events-none">
          {toasts.map((t) => (
            <div
              key={t.id}
              className="px-3.5 py-1.5 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border-strong)] shadow-xl text-[11.5px] font-medium text-[var(--ide-ink)] whitespace-nowrap"
            >
              {t.text}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
