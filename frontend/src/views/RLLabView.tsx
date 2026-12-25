import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Copy,
  Download,
  Loader2,
  Play,
  Power,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import { ComputeBackendModal } from '@/components/ComputeBackendModal';
import { RLTelemetryChart } from '@/components/RLTelemetryChart';
import { ComputeStatusPill, RLPlanCard, type NormalizedGpuStats } from '@/components/RLTopPopovers';
import { Sim2RealExportModal } from '@/components/Sim2RealExportModal';
import { Sim2SimPolicyPlayer } from '@/components/Sim2SimPolicyPlayer';
import type {
  CLIAgentProviderInfo,
  CLIAgentProvidersResponse,
  ComputeProbeResult,
  ComputeTarget,
  ComputeTargetsResponse,
  PolicyStressReport,
  RLAblationRow,
  RLActiveJob,
  RLFrameworkInfo,
  RLFrameworksResponse,
  RLMotionFidelity,
  RLNLPlanResponse,
  RLOverviewResponse,
  RLPreparedMotion,
  RLRunDetailResponse,
  RLRunSummary,
  RLTelemetryPoint,
} from '@/types';
import {
  buildRewardItems,
  computeSteadyKPIs,
  FALLBACK_RL_FRAMEWORKS,
  formatDuration,
  formatSci,
  friendlyRunLabel,
  friendlyTaskName,
  isFiniteNum,
  isWarmupEpLenPoint,
  LEARN_CARDS,
  pickLatestPolicyId,
  QUICK_CHIPS,
  RAD_TO_DEG,
  synthesizeHistoryLogs,
} from './rlLabHelpers';

interface RLLabViewProps {
  pendingMotion?: RLPreparedMotion | null;
  onConsumePendingMotion?: () => void;
  onOpenGlobalAgent?: (prefillPrompt?: string, extraContext?: Record<string, unknown>) => void;
  onSelectRunChange?: (runId: string) => void;
  onToast: (msg: string) => void;
}

const LIVE_RUN_KEY = '__live__';

function adaptChipPrompt(prompt: string, targetKind: string, targetName: string): string {
  if (targetKind === 'local') {
    return prompt.replace(/[，,]?\s*L4\s*GPU\s*/gi, '，本机算力 ');
  }
  if (targetKind === 'ssh') {
    return prompt.replace(/[，,]?\s*L4\s*GPU\s*/gi, `，远程节点 ${targetName} `);
  }
  return prompt;
}

export const RLLabView: React.FC<RLLabViewProps> = ({
  pendingMotion,
  onConsumePendingMotion,
  onOpenGlobalAgent,
  onSelectRunChange,
  onToast,
}) => {
  const [overview, setOverview] = useState<RLOverviewResponse | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const [selectedRunKey, setSelectedRunKey] = useState('');
  const [runDetailsCache, setRunDetailsCache] = useState<Record<string, RLRunDetailResponse>>({});
  const [loadingRunDetail, setLoadingRunDetail] = useState(false);

  const [instruction, setInstruction] = useState('');
  const [boundRefMotion, setBoundRefMotion] = useState<RLPreparedMotion | null>(null);
  const [planning, setPlanning] = useState(false);
  const [nlPlan, setNlPlan] = useState<RLNLPlanResponse | null>(null);
  const [planTask, setPlanTask] = useState<'stand' | 'walk' | 'shanshenbu'>('stand');
  const [planGpu, setPlanGpu] = useState('L4');
  const [planIterations, setPlanIterations] = useState(120);
  const [planNumEnvs, setPlanNumEnvs] = useState(2048);
  const [planPolicyId, setPlanPolicyId] = useState('');
  const [planOverrides, setPlanOverrides] = useState<Record<string, number>>({});
  const [keepSession, setKeepSession] = useState(false);

  const [startingTrain, setStartingTrain] = useState(false);
  const [stoppingTrain, setStoppingTrain] = useState(false);
  const [confirmStopSession, setConfirmStopSession] = useState<string | null>(null);
  const [stoppingSessionName, setStoppingSessionName] = useState<string | null>(null);
  const [installingRunId, setInstallingRunId] = useState<string | null>(null);
  const [evaluatingRunId, setEvaluatingRunId] = useState<string | null>(null);
  const [confirmDeleteRunId, setConfirmDeleteRunId] = useState<string | null>(null);
  const [deletingRunId, setDeletingRunId] = useState<string | null>(null);
  const [pruneDrawerOpen, setPruneDrawerOpen] = useState(false);
  const [pruningLegacy, setPruningLegacy] = useState(false);

  const [analysisTab, setAnalysisTab] = useState<'charts' | 'rewards' | 'logs' | 'learn'>('charts');
  const [chartFocus, setChartFocus] = useState<'all' | 'ep' | 'stab' | 'track' | 'ppo' | 'foot'>('all');
  const [showRewardConfig, setShowRewardConfig] = useState(false);
  const [autoScrollLogs, setAutoScrollLogs] = useState(true);

  const [preferredPlayerPolicy, setPreferredPlayerPolicy] = useState<string | null>(null);
  const [previewRequest, setPreviewRequest] = useState<{ policyId: string; nonce: number } | null>(null);
  const [playerRefreshSignal, setPlayerRefreshSignal] = useState(0);

  const [computeTargets, setComputeTargets] = useState<ComputeTarget[]>([]);
  const [selectedComputeTargetId, setSelectedComputeTargetId] = useState<string>('local');
  const [computeProbes, setComputeProbes] = useState<Record<string, ComputeProbeResult>>({});
  const [loadingComputeTargets, setLoadingComputeTargets] = useState(false);
  const [computeModalOpen, setComputeModalOpen] = useState(false);
  const [frameworks, setFrameworks] = useState<RLFrameworkInfo[]>(FALLBACK_RL_FRAMEWORKS);
  const [selectedFramework, setSelectedFramework] = useState<string>('mjx');
  const [sim2realRunId, setSim2realRunId] = useState<string | null>(null);
  const [cliProviders, setCliProviders] = useState<CLIAgentProviderInfo[]>([]);
  const [plannerEngine, setPlannerEngine] = useState<string>('auto');

  const logBoxRef = useRef<HTMLDivElement | null>(null);
  const confirmTimerRef = useRef<number | null>(null);
  const prevActiveJobIdRef = useRef<string | null>(null);
  const prevActiveJobRunIdRef = useRef<string | null>(null);
  const userPickedComputeRef = useRef(false);

  const fetchOverview = useCallback(async (silent = false, forceColab = false) => {
    if (!silent) setLoadingOverview(true);
    try {
      const data = await apiFetch<RLOverviewResponse>(forceColab ? '/api/rl/overview?force=true' : '/api/rl/overview');
      setOverview(data);
      setOverviewError(null);

      const aj = data.active_job && data.active_job.status !== 'idle' ? data.active_job : null;
      const ajLive = Boolean(aj && (aj.status === 'starting' || aj.status === 'running'));
      const ajKey = aj ? aj.job_id || aj.run_id || aj.policy_id || LIVE_RUN_KEY : null;
      const ajRunId = aj ? aj.run_id || aj.policy_id || null : null;

      let finishedRunId: string | null = null;
      if (ajLive) {
        if (prevActiveJobIdRef.current !== ajKey) {
          prevActiveJobIdRef.current = ajKey;
          setSelectedRunKey(LIVE_RUN_KEY);
        }
        if (ajRunId) {
          prevActiveJobRunIdRef.current = ajRunId;
        }
      } else {
        if (prevActiveJobIdRef.current !== null) {
          finishedRunId = prevActiveJobRunIdRef.current || ajRunId;
        }
        prevActiveJobIdRef.current = null;
        prevActiveJobRunIdRef.current = null;
      }

      let resolvedFinishedRunKey: string | null = null;
      if (finishedRunId) {
        const completedRun = data.runs.find((r) => r.run_id === finishedRunId || r.policy_id === finishedRunId);
        const targetPolicyId = completedRun?.policy_id || finishedRunId;
        if (completedRun) {
          resolvedFinishedRunKey = completedRun.run_id;
          setRunDetailsCache((prev) => {
            if (!(completedRun.run_id in prev)) return prev;
            const next = { ...prev };
            delete next[completedRun.run_id];
            return next;
          });
        }
        setPreferredPlayerPolicy(targetPolicyId);
        setPlayerRefreshSignal((n) => n + 1);
      }

      setSelectedRunKey((cur) => {
        if (cur === LIVE_RUN_KEY && ajLive) return cur;
        if (resolvedFinishedRunKey) return resolvedFinishedRunKey;
        if (cur && cur !== LIVE_RUN_KEY && data.runs.some((r) => r.run_id === cur)) return cur;
        if (ajLive) return LIVE_RUN_KEY;
        const runIds = data.runs.map((r) => r.run_id);
        const bestShanId = pickLatestPolicyId(runIds, 'l7_shanshenbu');
        const bestStandId = pickLatestPolicyId(runIds, 'l7_stand');
        const pref =
          (bestShanId ? data.runs.find((r) => r.run_id === bestShanId) : undefined) ||
          (bestStandId ? data.runs.find((r) => r.run_id === bestStandId) : undefined) ||
          data.runs.find((r) => r.has_onnx) ||
          data.runs[0];
        return pref?.run_id || '';
      });
    } catch (err) {
      setOverviewError(err instanceof Error ? err.message : '无法连接 RL 后端服务');
    } finally {
      setLoadingOverview(false);
    }
  }, []);

  const fetchRunDetail = useCallback(
    async (runId: string, force = false) => {
      if (!runId || runId === LIVE_RUN_KEY) return;
      if (!force && runDetailsCache[runId]) return;
      setLoadingRunDetail(true);
      try {
        const detail = await apiFetch<RLRunDetailResponse>(`/api/rl/runs/${encodeURIComponent(runId)}`);
        setRunDetailsCache((prev) => ({ ...prev, [runId]: detail }));
      } catch {
        /* fallback to summary */
      } finally {
        setLoadingRunDetail(false);
      }
    },
    [runDetailsCache],
  );

  const fetchComputeTargets = useCallback(async () => {
    setLoadingComputeTargets(true);
    try {
      const res = await apiFetch<ComputeTargetsResponse>('/api/rl/compute/targets');
      const list = Array.isArray(res.targets) ? res.targets : [];
      setComputeTargets(list);
      setSelectedComputeTargetId((cur) => {
        if (!userPickedComputeRef.current && res.default_target_id) {
          return res.default_target_id;
        }
        if (list.length > 0 && !list.some((t) => t.id === cur)) {
          return res.default_target_id || list[0].id;
        }
        return cur || res.default_target_id || 'local';
      });
    } catch {
      /* ignore if backend route unavailable */
    } finally {
      setLoadingComputeTargets(false);
    }
  }, []);

  const fetchFrameworks = useCallback(async () => {
    try {
      const res = await apiFetch<RLFrameworksResponse | RLFrameworkInfo[]>('/api/rl/frameworks');
      const list = Array.isArray(res) ? res : Array.isArray(res?.frameworks) ? res.frameworks : [];
      if (list.length > 0) {
        setFrameworks(list);
      }
    } catch {
      /* keep safe fallback [mjx, pytorch_mjlab] */
    }
  }, []);

  const fetchCliProviders = useCallback(async () => {
    try {
      const res = await apiFetch<CLIAgentProvidersResponse>('/api/agent/cli/providers');
      if (Array.isArray(res?.providers)) {
        setCliProviders(res.providers);
      }
    } catch {
      /* optional local ACP/CLI planner discovery */
    }
  }, []);

  useEffect(() => {
    void fetchOverview(false);
    void fetchComputeTargets();
    void fetchFrameworks();
    void fetchCliProviders();
  }, [fetchOverview, fetchComputeTargets, fetchFrameworks, fetchCliProviders]);

  useEffect(() => {
    if (!pendingMotion) return;
    setBoundRefMotion(pendingMotion);
    setInstruction(pendingMotion.suggested_prompt);
    setPlanTask('shanshenbu');
    if (pendingMotion.suggested_policy_id) {
      setPlanPolicyId(pendingMotion.suggested_policy_id);
    }
    onConsumePendingMotion?.();
  }, [pendingMotion, onConsumePendingMotion]);

  const rawActiveJob = overview?.active_job ?? null;
  const activeJob: RLActiveJob | null =
    rawActiveJob && rawActiveJob.status && rawActiveJob.status !== 'idle' ? rawActiveJob : null;
  const isJobLive = activeJob?.status === 'starting' || activeJob?.status === 'running';

  useEffect(() => {
    const timer = window.setInterval(() => void fetchOverview(true), isJobLive ? 2500 : 12000);
    return () => window.clearInterval(timer);
  }, [isJobLive, fetchOverview]);

  useEffect(() => {
    if (!overview || isJobLive) return;
    const cb = overview.colab;
    if ((cb?.installed || cb?.available) && cb.balance === null && !cb.error) {
      const t = window.setTimeout(() => void fetchOverview(true), 2200);
      return () => window.clearTimeout(t);
    }
  }, [overview, isJobLive, fetchOverview]);

  useEffect(() => {
    if (selectedRunKey && selectedRunKey !== LIVE_RUN_KEY) void fetchRunDetail(selectedRunKey);
  }, [selectedRunKey, fetchRunDetail]);

  useEffect(() => {
    return () => {
      if (confirmTimerRef.current !== null) window.clearTimeout(confirmTimerRef.current);
    };
  }, []);

  const runs = overview?.runs ?? [];
  const ablationRows = overview?.ablation_rows ?? [];
  const colab = overview?.colab ?? { installed: false, available: false, balance: null, usage_rate: null, sessions: [] };
  const colabReady = Boolean(colab.installed ?? colab.available ?? colab.cli_path);

  const selectedComputeTarget = useMemo(
    () => computeTargets.find((t) => t.id === selectedComputeTargetId) ?? null,
    [computeTargets, selectedComputeTargetId],
  );
  const selectedComputeTargetName =
    selectedComputeTarget?.name ||
    (selectedComputeTargetId === 'colab'
      ? 'Google Colab'
      : selectedComputeTargetId === 'local'
        ? '本机算力'
        : selectedComputeTargetId);
  const selectedComputeKind =
    selectedComputeTarget?.kind ||
    (selectedComputeTargetId === 'colab'
      ? 'colab'
      : selectedComputeTargetId === 'local'
        ? 'local'
        : 'ssh');
  const selectedComputeProbe = computeProbes[selectedComputeTargetId] ?? null;

  // Sync left selected run -> right Sim2Sim policy player + notify parent workspace context
  useEffect(() => {
    if (!selectedRunKey || selectedRunKey === LIVE_RUN_KEY) return;
    onSelectRunChange?.(selectedRunKey);
    const run = runs.find((r) => r.run_id === selectedRunKey);
    if (!run) return;
    const installedPolicies = overview?.policies ?? [];
    const matched = installedPolicies.find(
      (p) => p.policy_id === run.policy_id || p.policy_id === run.run_id,
    );
    if (matched) {
      setPreferredPlayerPolicy(matched.policy_id);
    } else if (run.installed_in_studio && run.policy_id) {
      setPreferredPlayerPolicy(run.policy_id);
    }
  }, [selectedRunKey, runs, overview?.policies, onSelectRunChange]);
  const sim2realRunSummary = useMemo(
    () => (sim2realRunId ? runs.find((r) => r.run_id === sim2realRunId) ?? null : null),
    [sim2realRunId, runs],
  );

  const handleSelectComputeTarget = useCallback((targetId: string) => {
    userPickedComputeRef.current = true;
    setSelectedComputeTargetId(targetId);
  }, []);

  const handleComputeProbesUpdated = useCallback((results: ComputeProbeResult[]) => {
    setComputeProbes((prev) => {
      const next = { ...prev };
      for (const item of results) {
        if (item?.target_id) next[item.target_id] = item;
      }
      return next;
    });
  }, []);

  // Deduplicate run pills against live active_job so a running run never appears twice
  const dedupedRuns = useMemo(() => {
    const liveIds = new Set<string>();
    if (isJobLive && activeJob) {
      if (activeJob.run_id) liveIds.add(activeJob.run_id);
      if (activeJob.policy_id) liveIds.add(activeJob.policy_id);
    }
    const seen = new Set<string>();
    return runs.filter((r) => {
      if (seen.has(r.run_id)) return false;
      seen.add(r.run_id);
      return !liveIds.has(r.run_id) && !liveIds.has(r.policy_id);
    });
  }, [runs, isJobLive, activeJob]);

  const viewingLive = selectedRunKey === LIVE_RUN_KEY && isJobLive && Boolean(activeJob);
  const selectedRunSummary: RLRunSummary | null = useMemo(
    () => (viewingLive ? null : runs.find((r) => r.run_id === selectedRunKey) ?? null),
    [viewingLive, runs, selectedRunKey],
  );
  const selectedRunDetail = !viewingLive && selectedRunKey ? runDetailsCache[selectedRunKey] ?? null : null;

  const activeHistory: RLTelemetryPoint[] = useMemo(() => {
    if (viewingLive && activeJob) return activeJob.history ?? [];
    const h = selectedRunDetail?.metrics_history?.history;
    if (h?.length) return h;
    return selectedRunSummary?.final_metrics ? [selectedRunSummary.final_metrics] : [];
  }, [viewingLive, activeJob, selectedRunDetail, selectedRunSummary]);

  const activeRewardConfig = useMemo(
    () =>
      viewingLive
        ? activeJob?.reward_overrides ?? {}
        : selectedRunDetail?.metrics_history?.reward_config || selectedRunSummary?.reward_config || {},
    [viewingLive, activeJob?.reward_overrides, selectedRunDetail, selectedRunSummary],
  );
  const activeSim2SimEval = useMemo(
    () => (viewingLive ? null : selectedRunDetail?.sim2sim_eval ?? selectedRunSummary?.sim2sim_eval ?? null),
    [viewingLive, selectedRunDetail, selectedRunSummary],
  );
  const latestMetrics = useMemo(() => {
    if (viewingLive && activeJob?.latest_metrics) return activeJob.latest_metrics;
    return activeHistory.length ? activeHistory[activeHistory.length - 1] : selectedRunSummary?.final_metrics ?? null;
  }, [viewingLive, activeJob, activeHistory, selectedRunSummary]);

  const currentTask = (viewingLive ? activeJob?.task : selectedRunSummary?.task) || '';
  const isMimicTask = useMemo(() => {
    const t = currentTask.toLowerCase();
    if (t.includes('shan') || t.includes('mimic')) return true;
    if (t.includes('walk') || t.includes('stand') || t.includes('pd') || t.includes('baseline')) return false;
    return isFiniteNum(latestMetrics?.r_q_lower) || isFiniteNum(latestMetrics?.reward_terms?.q_lower);
  }, [currentTask, latestMetrics]);

  const hasMimicFootTelemetry = useMemo(
    () =>
      isMimicTask &&
      activeHistory.some(
        (p) => isFiniteNum(p.feet_err_m) || isFiniteNum(p.rfoot_z_max_cm) || isFiniteNum(p.rfoot_z_max),
      ),
    [isMimicTask, activeHistory],
  );

  useEffect(() => {
    if (chartFocus === 'foot' && !hasMimicFootTelemetry) {
      setChartFocus('all');
    }
  }, [chartFocus, hasMimicFootTelemetry]);

  const kpi = useMemo(
    () => computeSteadyKPIs(activeHistory, latestMetrics, activeSim2SimEval, isMimicTask),
    [activeHistory, latestMetrics, activeSim2SimEval, isMimicTask],
  );
  const rewardItems = useMemo(
    () => buildRewardItems(latestMetrics, activeRewardConfig, isMimicTask),
    [latestMetrics, activeRewardConfig, isMimicTask],
  );
  const maxRewardAbs = useMemo(() => Math.max(0.5, ...rewardItems.map((i) => Math.abs(i.value))), [rewardItems]);

  const displayedLogs = useMemo(() => {
    if (viewingLive && activeJob?.logs?.length) return activeJob.logs;
    return synthesizeHistoryLogs(selectedRunSummary?.run_id || selectedRunKey, activeHistory, selectedRunSummary?.elapsed_sec);
  }, [viewingLive, activeJob, activeHistory, selectedRunSummary, selectedRunKey]);

  useEffect(() => {
    if (analysisTab === 'logs' && autoScrollLogs && logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [displayedLogs, autoScrollLogs, analysisTab]);

  const gpuStats: NormalizedGpuStats | null = useMemo(() => {
    const raw = activeJob?.gpu_stats;
    if (!raw) return null;
    const util = raw.util_pct ?? raw.gpu_util ?? raw.gpu_util_pct ?? raw.util_gpu_pct;
    const memUsed = raw.mem_used_mb ?? raw.memory_used_mb ?? raw.vram_used_mb;
    const memTotal = raw.mem_total_mb ?? raw.memory_total_mb ?? raw.vram_total_mb;
    const temp = raw.temp_c ?? raw.temperature_c;
    if (!isFiniteNum(util) && !isFiniteNum(memTotal) && !isFiniteNum(temp)) return null;
    return {
      name: raw.name || raw.gpu_name || activeJob?.gpu || 'GPU',
      util: isFiniteNum(util) ? Math.round(util) : undefined,
      memUsed: isFiniteNum(memUsed) ? Math.round(memUsed) : undefined,
      memTotal: isFiniteNum(memTotal) ? Math.round(memTotal) : undefined,
      temp: isFiniteNum(temp) ? Math.round(temp) : undefined,
    };
  }, [activeJob?.gpu_stats, activeJob?.gpu]);

  const liveFps = activeJob?.latest_metrics?.fps ?? (viewingLive ? latestMetrics?.fps : undefined);
  const activeJobIter =
    activeJob?.iter ?? activeJob?.latest_metrics?.iter ?? activeJob?.history?.[activeJob.history.length - 1]?.iter ?? 0;
  const activeJobMaxIter = activeJob?.max_iterations ?? activeJob?.iterations ?? 0;
  const activeProgressPct =
    activeJobMaxIter > 0 ? Math.min(100, Math.round((activeJobIter / activeJobMaxIter) * 100)) : Math.round(activeJob?.progress_pct ?? 0);

  const bestMetrics = useMemo(
    () => ({
      minTilt: Math.min(...ablationRows.map((r) => (isFiniteNum(r.mean_tilt_deg) ? r.mean_tilt_deg : Infinity))),
      maxPush: Math.max(-1, ...ablationRows.map((r) => r.max_survived_push_n ?? -1)),
    }),
    [ablationRows],
  );

  const installedPlannerAgents = useMemo(
    () => cliProviders.filter((p) => p.installed),
    [cliProviders],
  );

  const activePlannerLabel = useMemo(() => {
    if (plannerEngine === 'auto') return '自动引擎';
    if (plannerEngine === 'http') return 'HTTP LLM / 规则引擎';
    const hit = installedPlannerAgents.find((p) => p.id === plannerEngine);
    if (!hit) return plannerEngine;
    return hit.acp_supported ? `ACP · ${hit.name}` : `CLI · ${hit.name}`;
  }, [plannerEngine, installedPlannerAgents]);

  const handlePlanNL = async (customPrompt?: string, overrideRunId?: string) => {
    const text = (customPrompt ?? instruction).trim();
    if (!text) return onToast('请先描述你的训练或优化目标');
    if (customPrompt) setInstruction(customPrompt);
    setPlanning(true);
    try {
      const ctxRunId = overrideRunId ?? (!viewingLive && selectedRunKey ? selectedRunKey : undefined);
      const plan = await postJSON<RLNLPlanResponse>('/api/rl/nl_plan', {
        instruction: text,
        ...(ctxRunId ? { run_id: ctxRunId } : {}),
        ...(plannerEngine ? { planner_agent_id: plannerEngine } : {}),
      });
      const tc = plan.train_config || {};
      const task = (plan.task || tc.task || 'stand') as 'stand' | 'walk' | 'shanshenbu';
      setNlPlan(plan);
      setPlanTask(task);
      setPlanGpu(plan.gpu || tc.gpu || 'L4');
      setPlanIterations(plan.iterations ?? tc.iterations ?? (task === 'stand' ? 120 : 240));
      setPlanNumEnvs(plan.num_envs ?? tc.num_envs ?? 2048);
      setPlanPolicyId(plan.policy_id || tc.policy_id || `l7_${task}_v2`);
      setPlanOverrides({ ...(plan.reward_overrides || tc.reward_overrides || {}) });
      if (typeof tc.keep_session === 'boolean') setKeepSession(tc.keep_session);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '生成方案失败');
    } finally {
      setPlanning(false);
    }
  };

  const handleStartTraining = async () => {
    if (!planPolicyId.trim()) return onToast('请填写策略名');
    setStartingTrain(true);
    try {
      const isColabTarget = (selectedComputeTarget?.kind || selectedComputeTargetId) === 'colab';
      const activeFwName = frameworks.find((f) => f.id === selectedFramework)?.name || selectedFramework;
      await postJSON('/api/rl/train/start', {
        task: planTask,
        framework: selectedFramework,
        gpu: planGpu,
        iterations: Number(planIterations) || 120,
        num_envs: Number(planNumEnvs) || 2048,
        policy_id: planPolicyId.trim(),
        policy_name: (nlPlan?.policy_name || planPolicyId).trim(),
        reward_overrides: planOverrides,
        compute_target: selectedComputeTargetId,
        keep_session: isColabTarget ? keepSession : false,
        ...(isColabTarget && colab.sessions[0]?.name ? { session: colab.sessions[0].name } : {}),
        ...(planTask === 'shanshenbu' && boundRefMotion?.ref_npz ? { ref_npz: boundRefMotion.ref_npz } : {}),
      });
      setNlPlan(null);
      setSelectedRunKey(LIVE_RUN_KEY);
      onToast(`已提交训练（${selectedComputeTargetName} · ${activeFwName}）：${planPolicyId.trim()}`);
      await fetchOverview(true);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '提交训练失败');
    } finally {
      setStartingTrain(false);
    }
  };

  const handleStopTraining = async (stopSession: boolean) => {
    setStoppingTrain(true);
    try {
      await postJSON('/api/rl/train/stop', { stop_session: stopSession });
      onToast(stopSession ? '已停止训练并释放 GPU' : '已发送停止指令');
      await fetchOverview(true);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '停止训练失败');
    } finally {
      setStoppingTrain(false);
    }
  };

  const handleStopColabSession = async (sessionName: string) => {
    if (confirmStopSession !== sessionName) {
      setConfirmStopSession(sessionName);
      if (confirmTimerRef.current !== null) window.clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = window.setTimeout(() => setConfirmStopSession(null), 3500);
      return;
    }
    setConfirmStopSession(null);
    setStoppingSessionName(sessionName);
    try {
      await postJSON('/api/rl/colab/stop_session', { session: sessionName });
      onToast(`已释放 GPU 会话：${sessionName}`);
      await fetchOverview(true);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '释放会话失败');
    } finally {
      setStoppingSessionName(null);
    }
  };

  const handleInstallAndPreview = async (runId: string, policyId: string, installed: boolean) => {
    setInstallingRunId(runId);
    try {
      let targetPid = policyId;
      if (!installed) {
        const res = await postJSON<{ policy_id?: string }>(`/api/rl/install/${encodeURIComponent(runId)}`, {});
        targetPid = res.policy_id || policyId;
        setPlayerRefreshSignal((n) => n + 1);
        await fetchOverview(true);
      }
      setPreferredPlayerPolicy(targetPid);
      setPreviewRequest({ policyId: targetPid, nonce: Date.now() });
    } catch (err) {
      onToast(err instanceof Error ? err.message : '加载策略预览失败');
    } finally {
      setInstallingRunId(null);
    }
  };

  const handleEvalRow = async (row: RLAblationRow) => {
    const runId = row.run_id || runs.find((r) => r.policy_id === row.policy_id)?.run_id || row.policy_id;
    setEvaluatingRunId(runId);
    try {
      await postJSON(`/api/rl/eval/${encodeURIComponent(runId)}`, {
        vx: row.task.toLowerCase().includes('walk') ? 0.5 : 0.0,
        vy: 0.0,
        yaw_rate: 0.0,
        duration_sec: 5.0,
        export_mp4: false,
      });
      onToast(`评测完成：${friendlyRunLabel(runId, row.task, row.label)}`);
      await Promise.all([fetchOverview(true), fetchRunDetail(runId, true)]);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '评测失败');
    } finally {
      setEvaluatingRunId(null);
    }
  };

  const handleDeleteRun = async (runId: string) => {
    if (confirmDeleteRunId !== runId) {
      setConfirmDeleteRunId(runId);
      window.setTimeout(() => {
        setConfirmDeleteRunId((cur) => (cur === runId ? null : cur));
      }, 4500);
      return;
    }
    setDeletingRunId(runId);
    setConfirmDeleteRunId(null);
    try {
      const res = await apiFetch<{ freed_mb?: number }>(
        `/api/rl/runs/${encodeURIComponent(runId)}?delete_installed_policy=true`,
        { method: 'DELETE' },
      );
      onToast(`已清除 ${runId}${typeof res.freed_mb === 'number' ? `（释放 ${res.freed_mb.toFixed(1)} MB）` : ''}`);
      if (selectedRunKey === runId) setSelectedRunKey('');
      setPlayerRefreshSignal((n) => n + 1);
      await fetchOverview(true);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '删除失败');
    } finally {
      setDeletingRunId(null);
    }
  };

  const handlePruneLegacy = async () => {
    setPruningLegacy(true);
    try {
      const res = await postJSON<{ removed_count?: number; freed_mb?: number }>('/api/policy/prune', {
        dry_run: false,
        include_training_output: true,
        keep_per_family: 1,
      });
      setPruneDrawerOpen(false);
      onToast(`已清理 ${res.removed_count ?? 0} 个旧版策略（释放 ${(res.freed_mb ?? 0).toFixed(1)} MB）`);
      setPlayerRefreshSignal((n) => n + 1);
      await fetchOverview(true);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '清理旧版失败');
    } finally {
      setPruningLegacy(false);
    }
  };

  const handleCopyLogs = async () => {
    try {
      await navigator.clipboard.writeText(displayedLogs.join('\n'));
      onToast('已复制日志');
    } catch {
      onToast('复制失败');
    }
  };

  const handleOptimizeFromStress = (report: PolicyStressReport) => {
    const matchedRun = runs.find((r) => r.run_id === report.policy_id || r.policy_id === report.policy_id);
    const targetRunId = matchedRun?.run_id || report.policy_id;
    setSelectedRunKey(targetRunId);
    const failedLines = report.scenarios
      .filter((s) => !s.passed)
      .map(
        (s) =>
          `${s.label}（存活 ${s.survived_s.toFixed(1)}s，倾角 ${s.max_tilt_deg.toFixed(1)}°，滑移 ${Math.round(s.mean_slip_mm_s)}mm/s）`,
      );
    const shortBoard = [...failedLines, ...report.bottlenecks.slice(0, 3)].join('；');
    const prompt = shortBoard
      ? `针对策略 ${report.policy_id} 的鲁棒性压力测试结果（${report.readiness_score.toFixed(1)}/100，${report.passed_count}/${report.total_count} 通过），重点解决以下短板：${shortBoard}。请结合 stress_test.json 诊断根因并生成下一代抗扰强化训练方案。`
      : `针对策略 ${report.policy_id} 的鲁棒性压力测试结果（${report.readiness_score.toFixed(1)}/100，${report.passed_count}/${report.total_count} 通过），结合 stress_test.json 诊断短板并生成下一代优化训练方案。`;
    document.getElementById('view-rl-lab')?.scrollTo({ top: 0, behavior: 'smooth' });
    void handlePlanNL(prompt, targetRunId);
  };

  const [scaffoldOpen, setScaffoldOpen] = useState(false);
  const [scaffoldModelId, setScaffoldModelId] = useState('unitree_g1');
  const [scaffoldTask, setScaffoldTask] = useState<'velocity_flat' | 'velocity_rough' | 'motion_tracking'>('velocity_flat');
  const [scaffolding, setScaffolding] = useState(false);
  const [scaffoldRes, setScaffoldRes] = useState<{ task_id: string; filename: string; download_url: string; joint_count: number } | null>(null);

  const handleGenerateMjlabScaffold = async () => {
    if (scaffolding) return;
    setScaffolding(true);
    try {
      const res = await postJSON<{ task_id: string; filename: string; download_url: string; joint_count: number }>(
        '/api/rl/scaffold_mjlab',
        { model_id: scaffoldModelId, task_type: scaffoldTask, num_envs: 4096 },
      );
      setScaffoldRes(res);
      onToast(`已生成跨机型 mjlab 任务包：${res.task_id} (${res.joint_count} 关节)`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '生成 mjlab 任务包失败');
    } finally {
      setScaffolding(false);
    }
  };

  const handleAskStudioAgent = () => {
    const activeRunId = viewingLive ? activeJob?.run_id || activeJob?.policy_id || '' : selectedRunKey;
    const activeRunLabel = viewingLive
      ? friendlyRunLabel(activeJob?.policy_id || activeJob?.run_id || '', activeJob?.task)
      : selectedRunSummary
        ? friendlyRunLabel(selectedRunSummary.run_id, selectedRunSummary.task, selectedRunSummary.name)
        : '当前 RL 训练台';
    const metricBits: string[] = [];
    if (kpi.latestEpSec !== null) metricBits.push(`存活 ${kpi.latestEpSec.toFixed(1)}s`);
    if (kpi.tiltVal !== null) metricBits.push(`倾角 ${kpi.tiltVal.toFixed(1)}°`);
    if (kpi.trackVal !== null) {
      metricBits.push(isMimicTask ? `关节误差 ${kpi.trackVal.toFixed(1)}°` : `速度误差 ${kpi.trackVal.toFixed(2)}m/s`);
    }
    if (kpi.tauVal !== null) metricBits.push(`力矩 ${kpi.tauVal.toFixed(1)}Nm`);
    const prompt = activeRunId
      ? `请结合当前 RL 策略「${activeRunLabel}」(${activeRunId}) 的实测指标（${metricBits.join('，') || '待评测'}），帮我诊断瓶颈并给出下一轮奖励调参或 Sim2Real 部署检查建议。`
      : '请结合当前 RL 训练台的算力节点与已有策略，帮我规划下一步 L7 强化学习训练与 Sim2Real 验证方案。';
    const ctx = {
      view: 'rl_lab',
      run_id: activeRunId || undefined,
      policy_id: selectedRunSummary?.policy_id || activeJob?.policy_id || undefined,
      task: currentTask || undefined,
      compute_target: selectedComputeTargetId,
      kpi,
      sim2sim_eval: activeSim2SimEval ?? undefined,
    };
    if (onOpenGlobalAgent) {
      onOpenGlobalAgent(prompt, ctx);
    } else {
      setInstruction(prompt);
      onToast('已填入分析提示词，点击「生成方案」即可开始规划');
    }
  };

  return (
    <section id="view-rl-lab" className="h-full w-full overflow-y-auto overflow-x-hidden bg-[#F5F7FA] px-4 py-4 lg:px-6 lg:py-5">
      <div className="max-w-[1600px] w-full min-w-0 mx-auto space-y-4 pb-8">
        {/* 1. Slim Spotlight Command Bar + Compute Status Pill */}
        <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] p-3.5 space-y-2.5">
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void handlePlanNL();
              }}
              className="flex-1 min-w-[340px] max-w-full flex flex-wrap items-center gap-2"
            >
              <div className="flex-1 min-w-[240px] flex items-center gap-2.5 h-10 px-3.5 rounded-xl bg-[#F5F7FA] border border-slate-200/80 focus-within:bg-white focus-within:border-[#0071E3] focus-within:ring-2 focus-within:ring-[#0071E3]/15 transition">
                <Sparkles className="w-4 h-4 text-[#0071E3] shrink-0" />
                <input
                  type="text"
                  value={instruction}
                  onChange={(e) => setInstruction(e.target.value)}
                  placeholder="描述你的训练目标，例如“训练 L7 抗推站立”或“优化闪身步”..."
                  className="w-full min-w-0 pr-2 bg-transparent text-[13px] text-[#1D1D1F] placeholder:text-slate-400 focus:outline-none"
                />
                {instruction && (
                  <button type="button" onClick={() => setInstruction('')} className="text-slate-400 hover:text-slate-600 cursor-pointer shrink-0">
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
              <select
                aria-label="方案规划引擎"
                title="选择 RL 方案规划引擎（支持本机 ACP / CLI 免 API Key）"
                value={plannerEngine}
                disabled={planning}
                onChange={(e) => setPlannerEngine(e.target.value)}
                className="h-10 max-w-[172px] xl:max-w-[196px] rounded-xl bg-[#F5F7FA] hover:bg-slate-100 border border-slate-200/80 focus:bg-white focus:border-[#0071E3] focus:outline-none px-2.5 text-xs font-medium text-slate-700 transition cursor-pointer shrink-0 truncate disabled:opacity-60"
              >
                <option value="auto">自动 (默认)</option>
                {installedPlannerAgents.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.acp_supported ? `ACP · ${p.name}` : `CLI · ${p.name}`}
                  </option>
                ))}
                <option value="http">HTTP LLM / 规则引擎</option>
              </select>
              <button
                type="submit"
                disabled={planning || !instruction.trim()}
                className="h-10 px-4 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-200 disabled:text-slate-400 text-white text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer shrink-0 whitespace-nowrap"
              >
                {planning && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                <span>生成方案</span>
              </button>
            </form>

            <ComputeStatusPill
              colab={colab}
              colabReady={colabReady}
              isJobLive={isJobLive}
              gpuStats={gpuStats}
              liveFps={liveFps}
              loading={loadingOverview}
              confirmStopSession={confirmStopSession}
              stoppingSessionName={stoppingSessionName}
              activeTargetId={selectedComputeTargetId}
              activeTargetName={selectedComputeTargetName}
              activeTargetKind={selectedComputeKind}
              activeProbe={selectedComputeProbe}
              computeTargets={computeTargets}
              onSelectComputeTarget={handleSelectComputeTarget}
              onRefresh={() => void fetchOverview(false, true)}
              onStopSession={(name) => void handleStopColabSession(name)}
              onOpenComputeManager={() => setComputeModalOpen(true)}
            />

            <button
              type="button"
              onClick={() => setScaffoldOpen((v) => !v)}
              title="为任意内置或 BYOR 机器人一键生成 mjlab (MuJoCo Warp) 训练脚手架"
              className="h-10 px-3 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 border border-slate-200/80 text-slate-700 text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer shrink-0 whitespace-nowrap"
            >
              <span>mjlab 脚手架</span>
            </button>

            <button
              type="button"
              onClick={handleAskStudioAgent}
              className="h-10 px-3.5 rounded-xl bg-blue-50/80 hover:bg-blue-100/80 border border-blue-200/80 text-[#0071E3] text-xs font-semibold inline-flex items-center gap-1.5 transition cursor-pointer shrink-0 whitespace-nowrap"
            >
              <span>✦ 问 MujoLab Agent</span>
            </button>
          </div>

          {scaffoldOpen && (
            <div className="p-3 rounded-xl bg-[#F5F7FA] border border-slate-200/80 flex flex-wrap items-center justify-between gap-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-slate-800">跨机型 mjlab (MuJoCo Warp) 任务包生成</span>
                <select
                  value={scaffoldModelId}
                  onChange={(e) => setScaffoldModelId(e.target.value)}
                  className="h-7 px-2 rounded-lg bg-white border border-slate-200 text-xs font-mono-num"
                >
                  <option value="mujolab_sandbox_biped">mujolab_sandbox_biped (内置双足)</option>
                  <option value="robotera_l7">robotera_l7 (星动纪元 L7)</option>
                  <option value="unitree_g1">unitree_g1 (宇树 G1)</option>
                  <option value="unitree_h1">unitree_h1 (宇树 H1)</option>
                  <option value="booster_t1">booster_t1 (Booster T1)</option>
                  <option value="unitree_go2">unitree_go2 (宇树 Go2)</option>
                </select>
                <select
                  value={scaffoldTask}
                  onChange={(e) => setScaffoldTask(e.target.value as any)}
                  className="h-7 px-2 rounded-lg bg-white border border-slate-200 text-xs"
                >
                  <option value="velocity_flat">平地速度追踪 (velocity_flat)</option>
                  <option value="velocity_rough">崎岖地形追踪 (velocity_rough)</option>
                  <option value="motion_tracking">全身动作模仿 (motion_tracking)</option>
                </select>
                <button
                  type="button"
                  disabled={scaffolding}
                  onClick={() => void handleGenerateMjlabScaffold()}
                  className="h-7 px-3 rounded-lg bg-[#0071E3] hover:bg-[#0062C4] text-white text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                >
                  {scaffolding && <Loader2 className="w-3 h-3 animate-spin" />}
                  一键生成 .zip
                </button>
              </div>
              {scaffoldRes && (
                <a
                  href={scaffoldRes.download_url}
                  download
                  className="h-7 px-3 rounded-lg bg-emerald-600 text-white text-xs font-medium inline-flex items-center gap-1"
                >
                  下载 {scaffoldRes.task_id} ({scaffoldRes.joint_count} 关节)
                </a>
              )}
            </div>
          )}

          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-1.5 flex-wrap">
              {boundRefMotion && (
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-blue-50 border border-blue-200/80 text-[#0071E3] text-[11px] font-medium">
                  <span>
                    参考轨迹：{boundRefMotion.motion_name} · {boundRefMotion.duration_s.toFixed(1)}s · {boundRefMotion.frames}帧
                  </span>
                  <button
                    type="button"
                    onClick={() => setBoundRefMotion(null)}
                    title="解除绑定参考轨迹"
                    className="hover:text-blue-900 cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </span>
              )}
              {QUICK_CHIPS.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  disabled={planning}
                  onClick={() => void handlePlanNL(adaptChipPrompt(chip.prompt, selectedComputeKind, selectedComputeTargetName))}
                  className="px-2.5 py-1 rounded-full bg-[#F5F7FA] hover:bg-blue-50 hover:text-[#0071E3] text-slate-500 text-[11px] font-medium transition cursor-pointer"
                >
                  {chip.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <span className="text-[11px] font-medium text-slate-400">训练框架</span>
              <div
                id="rl-framework-toggle"
                role="radiogroup"
                aria-label="训练框架"
                className="inline-flex items-center bg-slate-200/65 p-0.5 rounded-xl gap-0.5"
              >
                {frameworks.map((fw) => {
                  const selected = fw.id === selectedFramework;
                  const tip = fw.installed
                    ? fw.description
                    : `本机未安装${fw.install_hint ? ` · 安装命令：${fw.install_hint}` : ''}`;
                  return (
                    <button
                      key={fw.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      title={tip}
                      onClick={() => setSelectedFramework(fw.id)}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-medium inline-flex items-center gap-1.5 transition cursor-pointer whitespace-nowrap ${
                        selected
                          ? 'bg-white text-[#1D1D1F] shadow-2xs'
                          : 'text-slate-600 hover:text-[#1D1D1F]'
                      }`}
                    >
                      <span
                        className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                          fw.installed ? 'bg-emerald-500' : 'bg-amber-400'
                        }`}
                      />
                      <span>{fw.name}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {overviewError && (
          <div className="rounded-2xl bg-amber-50/90 border border-amber-200/80 px-4 py-2.5 flex items-center justify-between gap-3 text-xs text-amber-900">
            <span className="inline-flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
              <span>{overviewError}</span>
            </span>
            <button type="button" onClick={() => void fetchOverview(false)} className="px-3 py-1 rounded-lg bg-white border border-amber-200 text-amber-800 font-medium cursor-pointer">
              重试
            </button>
          </div>
        )}

        {/* 2A. Conditional Active Training Progress Strip */}
        {isJobLive && activeJob && (
          <div className="rounded-2xl bg-white/95 border border-blue-200/75 shadow-xs px-4 py-2.5 flex flex-wrap items-center gap-3 min-w-0">
            <div className="flex items-center gap-2 text-xs text-[#1D1D1F] min-w-0 flex-wrap">
              <span className="w-2 h-2 rounded-full bg-[#0071E3] animate-pulse shrink-0" />
              <span className="font-semibold shrink-0">正在训练</span>
              <span className="text-slate-300 shrink-0">·</span>
              <span className="shrink-0">{friendlyTaskName(activeJob.task)}</span>
              <span className="font-mono-num text-slate-500 shrink-0">
                {activeJobIter}/{activeJobMaxIter || '—'} ({activeProgressPct}%)
              </span>
              {activeJob.stage && (
                <>
                  <span className="text-slate-300 shrink-0">·</span>
                  <span title={activeJob.stage} className="text-slate-500 truncate max-w-[220px]">
                    {activeJob.stage}
                  </span>
                </>
              )}
              <span className="font-mono-num text-slate-400 shrink-0">{formatDuration(activeJob.elapsed_sec)}</span>
            </div>
            <div className="flex-1 min-w-[120px] h-1.5 rounded-full bg-slate-100 overflow-hidden">
              <div className="h-full rounded-full bg-[#0071E3] transition-all duration-500" style={{ width: `${Math.max(4, activeProgressPct)}%` }} />
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                disabled={stoppingTrain}
                onClick={() => void handleStopTraining(false)}
                className="h-7.5 px-2.5 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                <Square className="w-3 h-3 fill-current" />
                <span>停止</span>
              </button>
              <button
                type="button"
                disabled={stoppingTrain}
                onClick={() => void handleStopTraining(true)}
                className="h-7.5 px-2.5 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-600 text-xs font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                <Power className="w-3 h-3" />
                <span>释放 GPU</span>
              </button>
            </div>
          </div>
        )}

        {/* 3. Balanced 2-Column Main Stage */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 xl:gap-5 items-start">
          {/* LEFT 7 COLS: 训练分析 */}
          <div className="lg:col-span-7 space-y-4 min-w-0">
            {/* AI Thinking Card while waiting for planner */}
            {planning && (
              <div className="rounded-2xl bg-white border border-blue-200/70 shadow-xs px-4 py-3.5 flex items-center gap-3">
                <Loader2 className="w-4 h-4 animate-spin text-[#0071E3] shrink-0" />
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[#1D1D1F]">
                    正在通过 {activePlannerLabel} 分析实测指标并生成训练方案…
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5">
                    读取动作跟踪指标、逐关节摆幅与训练遥测曲线，通常需 10–20 秒
                  </div>
                </div>
              </div>
            )}

            {/* Conditional NL Plan Confirmation Card (scoped to left column so right 3D preview stays pinned) */}
            {!planning && nlPlan && (
              <RLPlanCard
                plan={nlPlan}
                task={planTask}
                gpu={planGpu}
                iterations={planIterations}
                numEnvs={planNumEnvs}
                policyId={planPolicyId}
                overrides={planOverrides}
                keepSession={keepSession}
                submitting={startingTrain}
                disabled={isJobLive}
                computeTargetLabel={selectedComputeTargetName}
                computeTargetKind={
                  selectedComputeTarget?.kind ||
                  (selectedComputeTargetId === 'colab'
                    ? 'colab'
                    : selectedComputeTargetId === 'local'
                      ? 'local'
                      : undefined)
                }
                frameworks={frameworks}
                selectedFramework={selectedFramework}
                onFrameworkChange={setSelectedFramework}
                onOpenComputeManager={() => setComputeModalOpen(true)}
                onTaskChange={setPlanTask}
                onGpuChange={(g) => {
                  setPlanGpu(g);
                  setPlanNumEnvs(g === 'A100' || g === 'H100' ? 4096 : 2048);
                }}
                onIterationsChange={setPlanIterations}
                onPolicyIdChange={setPlanPolicyId}
                onOverridesChange={setPlanOverrides}
                onKeepSessionChange={setKeepSession}
                onSubmit={() => void handleStartTraining()}
                onClose={() => setNlPlan(null)}
                onToast={onToast}
              />
            )}

            {/* Deduplicated macOS Segmented Run Switcher */}
            {(isJobLive || dedupedRuns.length > 0) && (
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div className="inline-flex items-center bg-slate-200/65 p-1 rounded-xl gap-0.5 flex-wrap">
                  {isJobLive && activeJob && (
                    <button
                      type="button"
                      onClick={() => setSelectedRunKey(LIVE_RUN_KEY)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer ${
                        viewingLive ? 'bg-white text-[#1D1D1F] shadow-2xs' : 'text-slate-600 hover:text-[#1D1D1F]'
                      }`}
                    >
                      <span className="w-1.5 h-1.5 rounded-full bg-[#0071E3] animate-pulse" />
                      <span>实时 · {friendlyRunLabel(activeJob.policy_id || activeJob.run_id || '', activeJob.task)}</span>
                    </button>
                  )}
                  {dedupedRuns.map((run) => (
                    <button
                      key={run.run_id}
                      type="button"
                      onClick={() => setSelectedRunKey(run.run_id)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
                        !viewingLive && selectedRunKey === run.run_id
                          ? 'bg-white text-[#1D1D1F] shadow-2xs'
                          : 'text-slate-600 hover:text-[#1D1D1F]'
                      }`}
                    >
                      {friendlyRunLabel(run.run_id, run.task, run.name)}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  {selectedRunSummary?.has_onnx && !selectedRunSummary.installed_in_studio && (
                    <button
                      type="button"
                      disabled={installingRunId === selectedRunSummary.run_id}
                      onClick={() => void handleInstallAndPreview(selectedRunSummary.run_id, selectedRunSummary.policy_id, false)}
                      className="h-8 px-3 rounded-xl bg-white hover:bg-blue-50 border border-slate-200/80 text-[#0071E3] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    >
                      {installingRunId === selectedRunSummary.run_id && <Loader2 className="w-3 h-3 animate-spin" />}
                      <span>安装到右侧预览</span>
                    </button>
                  )}

                  {selectedRunSummary && (
                    <button
                      id="btn-sim2real-export"
                      type="button"
                      onClick={() => setSim2realRunId(selectedRunSummary.run_id)}
                      className="h-8 px-3 rounded-xl bg-white hover:bg-emerald-50 border border-slate-200/80 hover:border-emerald-300 text-[#1D1D1F] hover:text-emerald-700 text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer"
                    >
                      <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                      <span>Sim2Real 导出</span>
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* 4 Serene KPI Cards */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <KPICard
                label="存活时长"
                value={kpi.latestEpSec !== null ? kpi.latestEpSec.toFixed(1) : '—'}
                unit={kpi.latestEpSec !== null ? 's' : undefined}
                delta={kpi.epDeltaSec}
                deltaUnit="s"
                higherIsBetter
                hint={kpi.epFromEval ? '真重力实测' : '回合上限 10.0s'}
              />
              <KPICard
                label="机身倾角"
                value={kpi.tiltVal !== null ? kpi.tiltVal.toFixed(1) : '—'}
                unit={kpi.tiltVal !== null ? '°' : undefined}
                delta={kpi.tiltDelta}
                deltaUnit="°"
                higherIsBetter={false}
                hint="越小越平稳"
              />
              <KPICard
                label="跟踪误差"
                value={kpi.trackVal !== null ? (isMimicTask ? kpi.trackVal.toFixed(1) : kpi.trackVal.toFixed(2)) : '—'}
                unit={kpi.trackVal !== null ? (isMimicTask ? '°' : 'm/s') : undefined}
                delta={kpi.trackDelta}
                deltaUnit={isMimicTask ? '°' : ' m/s'}
                deltaPrecision={isMimicTask ? 1 : 2}
                higherIsBetter={false}
                hint={isMimicTask ? '关节角度误差' : '目标速度偏差'}
              />
              <KPICard
                label="电机力矩"
                value={kpi.tauVal !== null ? kpi.tauVal.toFixed(1) : '—'}
                unit={kpi.tauVal !== null ? 'Nm' : undefined}
                delta={kpi.tauDelta}
                deltaUnit=" Nm"
                higherIsBetter={false}
                hint="均方根输出"
              />
            </div>

            {activeSim2SimEval?.motion_fidelity && (
              <MotionFidelityCard
                fidelity={activeSim2SimEval.motion_fidelity}
                planning={planning}
                onOptimize={() =>
                  void handlePlanNL(
                    '基于逐关节动作跟踪指标，诊断闪身步动作幅度不足的原因并给出下一轮 BeyondMimic 优化方案',
                  )
                }
              />
            )}

            {/* Segmented Panel Switcher */}
            <div className="flex items-center justify-between gap-2 flex-wrap pt-0.5">
              <div className="inline-flex items-center bg-slate-200/65 p-0.5 rounded-xl">
                {([
                  { id: 'charts', label: '训练曲线' },
                  { id: 'rewards', label: '奖励构成' },
                  { id: 'logs', label: '运行日志' },
                  { id: 'learn', label: '学习速览' },
                ] as const).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setAnalysisTab(t.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
                      analysisTab === t.id ? 'bg-white text-[#1D1D1F] shadow-2xs' : 'text-slate-600 hover:text-[#1D1D1F]'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {analysisTab === 'charts' && (
                <div className="flex items-center gap-1 flex-wrap">
                  {loadingRunDetail && <Loader2 className="w-3.5 h-3.5 animate-spin text-[#0071E3] mr-1" />}
                  {([
                    { id: 'all', label: '全部' },
                    { id: 'ep', label: '存活' },
                    { id: 'stab', label: '姿态' },
                    { id: 'track', label: '误差' },
                    { id: 'ppo', label: '收敛' },
                    ...(hasMimicFootTelemetry ? ([{ id: 'foot', label: '足端' }] as const) : []),
                  ] as const).map((f) => (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => setChartFocus(f.id)}
                      className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer whitespace-nowrap ${
                        chartFocus === f.id
                          ? 'bg-white text-[#1D1D1F] shadow-2xs border border-slate-200/80'
                          : 'text-slate-500 hover:text-[#1D1D1F]'
                      }`}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Tab 1: 2x2 Telemetry Charts */}
            {analysisTab === 'charts' && (
              <div className={chartFocus === 'all' ? 'grid grid-cols-1 md:grid-cols-2 gap-3.5' : 'grid grid-cols-1 gap-3.5'}>
                {(chartFocus === 'all' || chartFocus === 'ep') && (
                  <RLTelemetryChart
                    title="存活与收益"
                    points={activeHistory}
                    height={chartFocus === 'all' ? 148 : 240}
                    seriesA={{
                      label: '存活',
                      unit: 's',
                      color: '#0071E3',
                      accessor: (p, i, all) => (isWarmupEpLenPoint(p, i, all) ? undefined : (p.ep_len as number) / 50),
                      clampZero: true,
                      format: (v) => v.toFixed(1),
                    }}
                    seriesB={{ label: '收益', color: '#059669', accessor: (p) => p.step_reward, format: (v) => v.toFixed(1) }}
                  />
                )}
                {(chartFocus === 'all' || chartFocus === 'stab') && (
                  <RLTelemetryChart
                    title="姿态稳定"
                    points={activeHistory}
                    height={chartFocus === 'all' ? 148 : 240}
                    seriesA={{ label: '倾角', unit: '°', color: '#D97706', accessor: (p) => p.tilt_deg, clampZero: true, format: (v) => v.toFixed(1) }}
                    seriesB={{ label: '骨盆高度', unit: 'm', color: '#0071E3', accessor: (p) => p.pelvis_z, format: (v) => v.toFixed(2) }}
                  />
                )}
                {(chartFocus === 'all' || chartFocus === 'track') && (
                  <RLTelemetryChart
                    title="跟踪与滑移"
                    points={activeHistory}
                    height={chartFocus === 'all' ? 148 : 240}
                    seriesA={{
                      label: isMimicTask ? '关节误差' : '速度误差',
                      unit: isMimicTask ? '°' : ' m/s',
                      color: '#E11D48',
                      accessor: (p) => {
                        const raw = isMimicTask ? (p.joint_err_rad ?? p.joint_err) : p.vel_err;
                        return isFiniteNum(raw) ? (isMimicTask ? raw * RAD_TO_DEG : raw) : undefined;
                      },
                      clampZero: true,
                      format: (v) => (isMimicTask ? v.toFixed(1) : v.toFixed(2)),
                    }}
                    seriesB={{ label: '足底滑移', unit: ' m/s', color: '#D97706', accessor: (p) => p.slip_mps, clampZero: true, format: (v) => v.toFixed(2) }}
                  />
                )}
                {(chartFocus === 'all' || chartFocus === 'ppo') && (
                  <RLTelemetryChart
                    title="策略收敛"
                    points={activeHistory}
                    height={chartFocus === 'all' ? 148 : 240}
                    seriesA={{
                      label: 'KL 散度',
                      color: '#0071E3',
                      accessor: (p) => p.approx_kl,
                      clampZero: true,
                      format: (v) => v.toFixed(4),
                      referenceValue: 0.01,
                      referenceLabel: '目标 0.01',
                    }}
                    seriesB={{ label: '学习率', color: '#059669', accessor: (p) => p.lr, clampZero: true, format: formatSci }}
                  />
                )}
                {hasMimicFootTelemetry && (chartFocus === 'all' || chartFocus === 'foot') && (
                  <div className={chartFocus === 'all' ? 'md:col-span-2' : ''}>
                    <RLTelemetryChart
                      title="足端轨迹与抬高"
                      unitHint="cm"
                      points={activeHistory}
                      height={chartFocus === 'all' ? 148 : 240}
                      seriesA={{
                        label: '足端误差',
                        unit: ' cm',
                        color: '#E11D48',
                        accessor: (p) => (isFiniteNum(p.feet_err_m) ? p.feet_err_m * 100 : undefined),
                        clampZero: true,
                        format: (v) => v.toFixed(1),
                      }}
                      seriesB={{
                        label: '右脚抬高',
                        unit: ' cm',
                        color: '#0D9488',
                        accessor: (p) =>
                          isFiniteNum(p.rfoot_z_max_cm)
                            ? p.rfoot_z_max_cm
                            : isFiniteNum(p.rfoot_z_max)
                              ? p.rfoot_z_max * 100
                              : undefined,
                        clampZero: true,
                        format: (v) => v.toFixed(1),
                      }}
                    />
                  </div>
                )}
              </div>
            )}

            {/* Tab 2: Reward Breakdown */}
            {analysisTab === 'rewards' && (
              <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] p-4 space-y-4">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="text-[13px] font-semibold text-[#1D1D1F]">奖励构成</div>
                  <div className="flex items-center gap-2">
                    {isFiniteNum(latestMetrics?.step_reward) && (
                      <span className="text-xs font-mono-num font-semibold text-emerald-700 bg-emerald-50 px-2.5 py-1 rounded-lg">
                        单步总收益 {latestMetrics.step_reward >= 0 ? '+' : ''}
                        {latestMetrics.step_reward.toFixed(2)}
                      </span>
                    )}
                    {Object.keys(activeRewardConfig).length > 0 && (
                      <button
                        type="button"
                        onClick={() => setShowRewardConfig((v) => !v)}
                        className="px-2.5 py-1 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 text-xs font-medium text-slate-600 cursor-pointer"
                      >
                        {showRewardConfig ? '收起参数配方' : '查看参数配方'}
                      </button>
                    )}
                  </div>
                </div>

                {rewardItems.length === 0 ? (
                  <div className="rounded-xl bg-[#F5F7FA] py-8 text-center text-xs text-slate-400">当前策略暂无分项奖励记录</div>
                ) : (
                  <div className="space-y-3">
                    {rewardItems.map((item) => {
                      const isNeg = item.value < 0;
                      const pct = Math.min(100, (Math.abs(item.value) / maxRewardAbs) * 100);
                      return (
                        <div key={item.key} className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="flex items-center gap-2 text-slate-700 font-medium">
                              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: isNeg ? '#D97706' : item.color }} />
                              {item.label}
                            </span>
                            <span className={`font-mono-num font-semibold ${isNeg ? 'text-amber-700' : 'text-[#1D1D1F]'}`}>
                              {item.value >= 0 ? '+' : ''}
                              {item.value.toFixed(2)}
                            </span>
                          </div>
                          <div className="h-2 rounded-full bg-[#F5F7FA] overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all duration-300"
                              style={{ width: `${Math.max(2, pct)}%`, backgroundColor: isNeg ? '#D97706' : item.color }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {showRewardConfig && Object.keys(activeRewardConfig).length > 0 && (
                  <div className="pt-3 border-t border-slate-100 flex flex-wrap gap-1.5">
                    {Object.entries(activeRewardConfig).map(([k, v]) => (
                      <span key={k} className="px-2 py-0.5 rounded-lg bg-[#F5F7FA] text-[11px] font-mono-num text-slate-600">
                        <span className="text-slate-400">{k}=</span>
                        <span className="text-[#1D1D1F] font-medium">{String(v)}</span>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Tab 3: Running Logs */}
            {analysisTab === 'logs' && (
              <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] overflow-hidden">
                <div className="px-4 py-2.5 border-b border-slate-100 flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-500 font-mono-num">{displayedLogs.length} 行记录</span>
                  <div className="flex items-center gap-3">
                    <label className="inline-flex items-center gap-1.5 text-xs text-slate-500 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={autoScrollLogs}
                        onChange={(e) => setAutoScrollLogs(e.target.checked)}
                        className="rounded border-slate-300 text-[#0071E3]"
                      />
                      <span>自动滚动</span>
                    </label>
                    <button
                      type="button"
                      onClick={() => void handleCopyLogs()}
                      className="h-7 px-2.5 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 text-xs font-medium text-slate-700 inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Copy className="w-3 h-3" />
                      <span>复制</span>
                    </button>
                  </div>
                </div>
                <div ref={logBoxRef} className="bg-[#161B22] text-slate-200 font-mono-num text-[11px] leading-relaxed p-4 max-h-[380px] overflow-y-auto space-y-0.5">
                  {displayedLogs.map((line, i) => (
                    <div
                      key={i}
                      className={`whitespace-pre-wrap break-all ${
                        /error|traceback|failed/i.test(line)
                          ? 'text-rose-400'
                          : /\[done\]|\[onnx\]|exported/i.test(line)
                            ? 'text-emerald-400'
                            : 'text-slate-300'
                      }`}
                    >
                      {line}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Tab 4: Learning Cards */}
            {analysisTab === 'learn' && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                {LEARN_CARDS.map((card) => (
                  <div key={card.title} className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] p-4 space-y-2">
                    <div className="flex items-baseline justify-between gap-2">
                      <h4 className="text-[13px] font-semibold text-[#1D1D1F]">{card.title}</h4>
                      <span className="text-[11px] text-slate-400">{card.subtitle}</span>
                    </div>
                    <p className="text-xs text-slate-600 leading-relaxed">{card.body}</p>
                    <div className="text-[11px] text-[#0071E3] bg-blue-50/70 rounded-xl px-3 py-2">{card.keyPoint}</div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* RIGHT 5 COLS: 真重力验证与策略对比 */}
          <div className="lg:col-span-5 space-y-4 min-w-0">
            <Sim2SimPolicyPlayer
              externalPolicies={overview?.policies}
              preferredPolicyId={preferredPlayerPolicy}
              previewRequest={previewRequest}
              refreshSignal={playerRefreshSignal}
              onPoliciesChanged={() => void fetchOverview(true)}
              onRequestSim2RealExport={(pid) => {
                const matched = runs.find((r) => r.policy_id === pid || r.run_id === pid);
                setSim2realRunId(matched?.run_id || pid);
              }}
              onOptimizeFromStress={handleOptimizeFromStress}
              onToast={onToast}
            />

            <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] p-4 space-y-3">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div>
                  <h3 className="text-[14px] font-semibold tracking-tight text-[#1D1D1F]">策略对比</h3>
                  <p className="text-[11px] text-slate-400 mt-0.5">真重力物理评测结果</p>
                </div>
                <div className="flex items-center gap-1.5">
                  {(overview?.legacy_summary?.legacy_count ?? 0) > 0 && (
                    <button
                      type="button"
                      onClick={() => setPruneDrawerOpen((v) => !v)}
                      className="h-7 px-2.5 rounded-lg bg-amber-50 hover:bg-amber-100/80 border border-amber-200/70 text-amber-800 text-[11px] font-medium inline-flex items-center gap-1 transition cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                      <span>
                        清理旧版 ({overview?.legacy_summary?.legacy_count} · {(overview?.legacy_summary?.reclaimable_mb ?? 0).toFixed(1)} MB)
                      </span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void fetchOverview(false)}
                    title="刷新对比数据"
                    className="p-1.5 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-500 cursor-pointer"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${loadingOverview ? 'animate-spin text-[#0071E3]' : ''}`} />
                  </button>
                </div>
              </div>

              {pruneDrawerOpen && (overview?.legacy_summary?.candidates?.length ?? 0) > 0 && (
                <div className="rounded-xl bg-amber-50/70 border border-amber-200/80 px-3 py-2.5 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-amber-900">
                      将清理 {overview?.legacy_summary?.legacy_count} 个已迭代旧版（保留各系列最新版与基线），释放 {(overview?.legacy_summary?.reclaimable_mb ?? 0).toFixed(1)} MB
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        disabled={pruningLegacy}
                        onClick={() => setPruneDrawerOpen(false)}
                        className="h-6 px-2 rounded-md bg-white border border-slate-200 text-[11px] text-slate-600 hover:bg-slate-50 cursor-pointer"
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        disabled={pruningLegacy}
                        onClick={() => void handlePruneLegacy()}
                        className="h-6 px-2.5 rounded-md bg-rose-600 hover:bg-rose-700 disabled:opacity-50 text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
                      >
                        {pruningLegacy && <Loader2 className="w-3 h-3 animate-spin" />}
                        <span>确认清理</span>
                      </button>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {overview?.legacy_summary?.candidates.map((c) => (
                      <span key={c.policy_id} className="px-1.5 py-0.5 rounded bg-white/90 border border-amber-200/70 text-[10px] font-mono text-slate-600">
                        {c.policy_id} ({c.disk_mb.toFixed(1)} MB)
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {ablationRows.length === 0 ? (
                <div className="rounded-xl bg-[#F5F7FA] py-6 text-center text-xs text-slate-400">暂无策略评测数据</div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-slate-100 text-[11px] font-medium text-slate-400">
                        <th className="py-2 pr-1 font-medium">策略</th>
                        <th className="py-2 px-1 text-right font-medium whitespace-nowrap">存活</th>
                        <th className="py-2 px-1 text-right font-medium whitespace-nowrap">倾角</th>
                        <th className="py-2 px-1 text-right font-medium whitespace-nowrap">抗推</th>
                        <th className="py-2 pl-1 text-right font-medium whitespace-nowrap">操作</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {ablationRows.map((row) => {
                        const runId = row.run_id || runs.find((r) => r.policy_id === row.policy_id)?.run_id || row.policy_id;
                        const matchingRun = runs.find((r) => r.run_id === runId || r.policy_id === row.policy_id);
                        const isBaseline = row.policy_id.toLowerCase().includes('pd') || row.task.toLowerCase().includes('baseline');
                        const isSelected = !viewingLive && selectedRunKey === runId;
                        const hasOnnx = Boolean(row.has_onnx ?? matchingRun?.has_onnx);
                        const installed = Boolean(
                          row.installed_in_studio ??
                            matchingRun?.installed_in_studio ??
                            overview?.policies?.some((p) => p.policy_id === row.policy_id),
                        );
                        const isBestPush = isFiniteNum(row.max_survived_push_n) && row.max_survived_push_n > 0 && row.max_survived_push_n === bestMetrics.maxPush;
                        const isBestTilt = isFiniteNum(row.mean_tilt_deg) && row.mean_tilt_deg === bestMetrics.minTilt;

                        return (
                          <tr
                            key={row.policy_id}
                            onClick={() => matchingRun && setSelectedRunKey(matchingRun.run_id)}
                            className={`transition cursor-pointer ${
                              isSelected ? 'bg-blue-50/50' : isBaseline ? 'bg-rose-50/25 hover:bg-rose-50/50' : 'hover:bg-[#F5F7FA]'
                            }`}
                          >
                            <td className="py-2.5 pr-2 font-medium text-[#1D1D1F]">
                              <span className="inline-flex items-center flex-wrap gap-1">
                                <span className="whitespace-nowrap">{friendlyRunLabel(runId, row.task, row.label)}</span>
                                {matchingRun?.is_legacy && (
                                  <span className="px-1.5 py-0.5 rounded-md bg-slate-100 text-slate-500 text-[10px] font-medium whitespace-nowrap">
                                    旧版
                                  </span>
                                )}
                                {row.motion_fidelity_verdict === 'PASS' && (
                                  <span className="px-1.5 py-0.5 rounded-md bg-emerald-50 text-emerald-700 text-[10px] font-medium whitespace-nowrap">
                                    达标
                                  </span>
                                )}
                                {row.motion_fidelity_verdict === 'UNDER_AMPLITUDE' && (
                                  <span className="px-1.5 py-0.5 rounded-md bg-amber-50 text-amber-700 text-[10px] font-medium whitespace-nowrap">
                                    幅值偏小
                                  </span>
                                )}
                                {isFiniteNum(row.stress_total_count) && row.stress_total_count > 0 && (() => {
                                  const passed = row.stress_passed_count ?? 0;
                                  const total = row.stress_total_count;
                                  const tone =
                                    passed >= total || row.stress_verdict === 'READY'
                                      ? 'bg-emerald-50 text-emerald-700 border-emerald-200/70'
                                      : passed >= total - 1 || row.stress_verdict === 'CONDITIONAL'
                                        ? 'bg-amber-50 text-amber-700 border-amber-200/70'
                                        : 'bg-rose-50 text-rose-600 border-rose-200/70';
                                  const tip = `鲁棒性 QA：${passed}/${total} 通过${isFiniteNum(row.stress_score) ? ` · ${row.stress_score.toFixed(1)}分` : ''}`;
                                  return (
                                    <span
                                      title={tip}
                                      className={`px-1.5 py-0.5 rounded-md border text-[10px] font-mono-num font-medium whitespace-nowrap ${tone}`}
                                    >
                                      {passed}/{total}
                                    </span>
                                  );
                                })()}
                              </span>
                            </td>
                            <td className="py-2 px-1 text-right font-mono-num">
                              <span className={isBaseline && (row.survived_sec ?? 0) < 4 ? 'text-rose-600 font-medium' : (row.survived_sec ?? 0) >= 5 ? 'text-emerald-600 font-semibold' : 'text-[#1D1D1F]'}>
                                {isFiniteNum(row.survived_sec) ? `${row.survived_sec.toFixed(1)}s` : '—'}
                              </span>
                            </td>
                            <td className="py-2 px-1 text-right font-mono-num">
                              <span className={isBestTilt ? 'text-emerald-600 font-semibold' : 'text-slate-700'}>
                                {isFiniteNum(row.mean_tilt_deg) ? `${row.mean_tilt_deg.toFixed(1)}°` : '—'}
                              </span>
                            </td>
                            <td className="py-2 px-1 text-right font-mono-num">
                              <span
                                className={`inline-block px-1 py-0.5 rounded-md text-[10.5px] font-medium ${
                                  isBestPush
                                    ? 'bg-emerald-50 text-emerald-700'
                                    : isBaseline || (row.max_survived_push_n ?? 0) === 0
                                      ? 'bg-rose-50 text-rose-600'
                                      : 'bg-[#F5F7FA] text-slate-700'
                                }`}
                              >
                                {isFiniteNum(row.max_survived_push_n) ? `${row.max_survived_push_n}N` : '—'}
                              </span>
                            </td>
                            <td className="py-2 pl-1 text-right whitespace-nowrap" onClick={(e) => e.stopPropagation()}>
                              {hasOnnx || installed ? (
                                <div className="inline-flex items-center gap-0.5 shrink-0">
                                  {hasOnnx && (
                                    <button
                                      type="button"
                                      title="执行 Sim2Sim 物理评测"
                                      disabled={evaluatingRunId !== null}
                                      onClick={() => void handleEvalRow(row)}
                                      className="h-6 w-6 rounded-md bg-[#F5F7FA] hover:bg-slate-200/70 disabled:opacity-45 text-slate-700 inline-flex items-center justify-center cursor-pointer shrink-0"
                                    >
                                      {evaluatingRunId === runId ? <Loader2 className="w-3 h-3 animate-spin text-[#0071E3]" /> : <ShieldCheck className="w-3.5 h-3.5 text-slate-600" />}
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    disabled={installingRunId === runId}
                                    onClick={() => void handleInstallAndPreview(runId, row.policy_id, installed)}
                                    className="h-6 px-1.5 rounded-md bg-blue-50 hover:bg-blue-100/80 text-[#0071E3] text-[10.5px] font-medium inline-flex items-center gap-0.5 cursor-pointer shrink-0 whitespace-nowrap"
                                  >
                                    {installingRunId === runId ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-2.5 h-2.5 fill-current" />}
                                    <span>预览</span>
                                  </button>
                                  <button
                                    type="button"
                                    title="Sim2Real 部署检查与导出 (.zip)"
                                    onClick={() => setSim2realRunId(runId)}
                                    className="h-6 w-6 rounded-md bg-[#F5F7FA] hover:bg-emerald-50 text-slate-600 hover:text-emerald-700 inline-flex items-center justify-center transition cursor-pointer shrink-0"
                                  >
                                    <Download className="w-3 h-3" />
                                  </button>
                                  {!isBaseline && (
                                    <button
                                      type="button"
                                      disabled={deletingRunId === runId}
                                      title={confirmDeleteRunId === runId ? '再次点击确认彻底删除本地策略与训练记录' : '删除该本地策略'}
                                      onClick={() => void handleDeleteRun(runId)}
                                      className={`h-6 px-1 rounded-md text-[10.5px] font-medium inline-flex items-center justify-center gap-0.5 transition cursor-pointer shrink-0 ${
                                        confirmDeleteRunId === runId
                                          ? 'bg-rose-600 text-white hover:bg-rose-700'
                                          : 'bg-[#F5F7FA] hover:bg-rose-50 text-slate-500 hover:text-rose-600'
                                      }`}
                                    >
                                      {deletingRunId === runId ? (
                                        <Loader2 className="w-3 h-3 animate-spin" />
                                      ) : (
                                        <Trash2 className="w-3 h-3" />
                                      )}
                                      {confirmDeleteRunId === runId && <span>确认</span>}
                                    </button>
                                  )}
                                </div>
                              ) : (
                                <span className="text-[11px] text-slate-400">基线</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {activeSim2SimEval?.push_sweep && activeSim2SimEval.push_sweep.length > 0 && (
                <div className="pt-2.5 border-t border-slate-100 flex items-center justify-between gap-2 flex-wrap">
                  <span className="text-[11px] text-slate-400">选中策略抗推测试</span>
                  <div className="flex items-center gap-1 flex-wrap">
                    {activeSim2SimEval.push_sweep.map((item) => (
                      <span
                        key={item.force_n}
                        className={`px-2 py-0.5 rounded-md text-[10px] font-mono-num font-medium ${
                          item.both_ok ? 'bg-emerald-50 text-emerald-700' : item.forward_ok || item.lateral_ok ? 'bg-amber-50 text-amber-700' : 'bg-slate-100 text-slate-400'
                        }`}
                      >
                        {item.force_n}N {item.both_ok ? '✓' : '×'}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
      <ComputeBackendModal
        open={computeModalOpen}
        targets={computeTargets}
        selectedTargetId={selectedComputeTargetId}
        probes={computeProbes}
        loadingTargets={loadingComputeTargets}
        frameworks={frameworks}
        selectedFramework={selectedFramework}
        onSelectFramework={setSelectedFramework}
        onSelectTarget={handleSelectComputeTarget}
        onTargetsChanged={fetchComputeTargets}
        onProbeUpdated={handleComputeProbesUpdated}
        onToast={onToast}
        onClose={() => setComputeModalOpen(false)}
      />

      <Sim2RealExportModal
        open={Boolean(sim2realRunId)}
        runId={sim2realRunId}
        runLabel={
          sim2realRunSummary
            ? friendlyRunLabel(sim2realRunSummary.run_id, sim2realRunSummary.task, sim2realRunSummary.name)
            : undefined
        }
        onReadinessChanged={() => {
          void fetchOverview(true);
          if (sim2realRunId) void fetchRunDetail(sim2realRunId, true);
        }}
        onToast={onToast}
        onClose={() => setSim2realRunId(null)}
      />
    </section>
  );
};

interface KPICardProps {
  label: string;
  value: string;
  unit?: string;
  delta: number | null;
  deltaUnit: string;
  deltaPrecision?: number;
  higherIsBetter: boolean;
  hint: string;
}

const KPICard: React.FC<KPICardProps> = ({ label, value, unit, delta, deltaUnit, deltaPrecision = 1, higherIsBetter, hint }) => {
  const improved = delta !== null ? (higherIsBetter ? delta >= 0 : delta <= 0) : null;
  return (
    <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] p-3 space-y-1.5 min-w-0 overflow-hidden">
      <div className="text-[11px] font-medium text-slate-400 truncate">{label}</div>
      <div className="flex items-baseline gap-1 font-mono-num tracking-tight text-[#1D1D1F] leading-none whitespace-nowrap">
        <span className="text-[19px] font-semibold">{value}</span>
        {unit && <span className="text-[11px] font-medium text-slate-400">{unit}</span>}
      </div>
      <div className="text-[10.5px] font-mono-num whitespace-nowrap truncate">
        {delta !== null ? (
          <span className={`inline-flex items-center gap-0.5 font-medium whitespace-nowrap ${improved ? 'text-emerald-600' : 'text-amber-600'}`}>
            {delta >= 0 ? <ArrowUpRight className="w-3 h-3 shrink-0" /> : <ArrowDownRight className="w-3 h-3 shrink-0" />}
            {delta >= 0 ? '+' : ''}
            {delta.toFixed(deltaPrecision)}
            {deltaUnit}
          </span>
        ) : (
          <span className="text-slate-400 font-sans">{hint}</span>
        )}
      </div>
    </div>
  );
};

interface MotionFidelityCardProps {
  fidelity: RLMotionFidelity;
  planning: boolean;
  onOptimize: () => void;
}

const MotionFidelityCard: React.FC<MotionFidelityCardProps> = ({ fidelity, planning, onOptimize }) => {
  const verdict = fidelity.pass_verdict;
  const verdictMeta =
    verdict === 'PASS'
      ? { label: '动作达标', pill: 'bg-emerald-50 text-emerald-700 border-emerald-200/80', dot: 'bg-emerald-500' }
      : verdict === 'FELL'
        ? { label: '失衡摔倒', pill: 'bg-rose-50 text-rose-700 border-rose-200/80', dot: 'bg-rose-500' }
        : verdict === 'UNDER_AMPLITUDE'
          ? { label: '幅值偏小', pill: 'bg-amber-50 text-amber-800 border-amber-200/80', dot: 'bg-amber-500' }
          : { label: verdict || '待评估', pill: 'bg-slate-100 text-slate-600 border-slate-200/80', dot: 'bg-slate-400' };

  const num = (v: unknown) => (isFiniteNum(v) ? v : 0);
  const ratioTone = (pct: number) =>
    pct >= 75
      ? { text: 'text-emerald-600', bar: 'bg-emerald-500' }
      : pct >= 45
        ? { text: 'text-amber-600', bar: 'bg-amber-500' }
        : { text: 'text-rose-600', bar: 'bg-rose-500' };

  const latPct = Math.round(num(fidelity.lat_travel_ratio_pct));
  const liftPct = Math.round(num(fidelity.foot_lift_ratio_pct));
  const crouchPct = Math.round(num(fidelity.crouch_ratio_pct));
  const lowerPct = Math.round(num(fidelity.lower_span_ratio_pct));
  const upperPct = Math.round(num(fidelity.upper_span_ratio_pct));

  const singleMetrics = [
    {
      label: '横向跨步',
      value: `${num(fidelity.pelvis_lat_travel_m).toFixed(2)} / ${num(fidelity.ref_pelvis_lat_travel_m).toFixed(2)} m`,
      pct: latPct,
    },
    {
      label: '右脚抬高',
      value: `${(num(fidelity.right_foot_max_lift_m) * 100).toFixed(1)} / ${(num(fidelity.ref_right_foot_max_lift_m) * 100).toFixed(1)} cm`,
      pct: liftPct,
    },
    {
      label: '骨盆下蹲',
      value: `${(num(fidelity.pelvis_crouch_m) * 100).toFixed(1)} / ${(num(fidelity.ref_pelvis_crouch_m) * 100).toFixed(1)} cm`,
      pct: crouchPct,
    },
  ];

  const worstJoints = (fidelity.worst_joints ?? []).slice(0, 3);
  const showOptimizeFooter = verdict !== 'PASS' && worstJoints.length > 0;

  return (
    <div className="rounded-2xl bg-white border border-slate-200/75 shadow-[0_1px_2px_rgba(15,23,42,0.03)] p-4 space-y-3.5">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 min-w-0">
          <Activity className="w-4 h-4 text-[#0071E3] shrink-0" />
          <h3 className="text-[13px] font-semibold tracking-tight text-[#1D1D1F]">动作跟踪指标</h3>
          <span className="text-[11px] text-slate-400">真重力实测 vs 目标轨迹</span>
        </div>
        <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full border text-[11px] font-medium shrink-0 ${verdictMeta.pill}`}>
          <span className={`w-1.5 h-1.5 rounded-full ${verdictMeta.dot}`} />
          <span>{verdictMeta.label}</span>
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        {singleMetrics.map((m) => {
          const tone = ratioTone(m.pct);
          return (
            <div key={m.label} className="rounded-xl bg-[#F5F7FA] px-3 py-2.5 space-y-1.5">
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-[11px] font-medium text-slate-500">{m.label}</span>
                <span className={`text-[11px] font-mono-num font-semibold ${tone.text}`}>{m.pct}%</span>
              </div>
              <div className="text-xs font-mono-num font-medium text-[#1D1D1F]">{m.value}</div>
              <div className="h-1.5 rounded-full bg-slate-200/80 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${tone.bar}`}
                  style={{ width: `${Math.max(2, Math.min(100, m.pct))}%` }}
                />
              </div>
            </div>
          );
        })}

        <div className="rounded-xl bg-[#F5F7FA] px-3 py-2.5 space-y-2">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-[11px] font-medium text-slate-500">关节摆幅</span>
            <span className={`text-[11px] font-mono-num font-semibold ${ratioTone(Math.min(lowerPct, upperPct)).text}`}>
              均值 {Math.round((lowerPct + upperPct) / 2)}%
            </span>
          </div>
          <div className="space-y-1.5">
            {[
              { label: '下肢 12 轴', pct: lowerPct },
              { label: '上肢 17 轴', pct: upperPct },
            ].map((row) => {
              const tone = ratioTone(row.pct);
              return (
                <div key={row.label} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono-num">
                    <span className="text-slate-500 font-sans">{row.label}</span>
                    <span className={`font-semibold ${tone.text}`}>{row.pct}%</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-200/80 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${tone.bar}`}
                      style={{ width: `${Math.max(2, Math.min(100, row.pct))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {showOptimizeFooter && (
        <div className="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex items-center gap-1.5 flex-wrap min-w-0">
            <span className="text-[11px] text-slate-400 shrink-0">最弱关节</span>
            {worstJoints.map((j) => (
              <span
                key={j.joint}
                title={`实测 ${num(j.actual_span_rad).toFixed(2)} / 参考 ${num(j.ref_span_rad).toFixed(2)} rad`}
                className="px-2 py-0.5 rounded-lg bg-[#F5F7FA] border border-slate-200/70 text-[11px] font-mono-num text-slate-600"
              >
                {j.joint} <span className="text-amber-700 font-semibold">{Math.round(num(j.ratio_pct))}%</span>
              </span>
            ))}
          </div>
          <button
            type="button"
            disabled={planning}
            onClick={onOptimize}
            className="h-8 px-3 rounded-xl bg-blue-50 hover:bg-blue-100/80 disabled:opacity-50 text-[#0071E3] text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer shrink-0 whitespace-nowrap"
          >
            {planning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            <span>让 AI 针对性优化</span>
          </button>
        </div>
      )}
    </div>
  );
};
