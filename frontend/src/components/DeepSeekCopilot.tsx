import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Clipboard,
  ClipboardCheck,
  Cpu,
  KeyRound,
  ListChecks,
  Loader2,
  Plug,
  Plus,
  RotateCcw,
  Send,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  Wrench,
  X,
  Zap,
} from 'lucide-react';
import { apiFetch, postJSON, streamSSE } from '@/api/client';
import {
  CopilotRichCard,
  extractRichCardFromToolResult,
  normalizeCardType,
  normalizeToolName,
  parseToolResultObject,
} from '@/components/CopilotCards';
import { MarkdownBody } from '@/components/MarkdownBody';
import { MiniChart } from '@/components/MiniChart';
import type {
  ACPAgentInfo,
  ACPConfigOption,
  ACPPermissionOption,
  ACPPermissionRequest,
  ACPSessionInfo,
  ChatMessage,
  CLIAgentProvidersResponse,
  ComparisonCardData,
  GatewayProbe,
  NLConfig,
  RichCardItem,
  ToolCallItem,
  ViewTab,
} from '@/types';

interface DeepSeekCopilotProps {
  moduleId?: string | null;
  quickPrompts?: string[];
  externalPrompt?: { id: number; text: string } | null;
  onSimStateChanged?: () => void;
  title?: string;
  compact?: boolean;
  workspaceContext?: Record<string, unknown>;
  contextPills?: Array<{ id: string; label: string; pinned?: boolean }>;
  onRemoveContextPill?: (id: string) => void;
  onNavigateTab?: (tab: ViewTab) => void;
  onOpenSim2Real?: (runId: string) => void;
  onOpenSettings?: (section?: 'agent' | 'integrations') => void;
  onClose?: () => void;
}

const DEFAULT_PROMPTS = [
  '检查本地环境与 GPU 算力',
  '对 l7_walk_v1 做 Sim2Real 部署检查',
  '规划 L7 抗推走步 RL 训练参数',
  '测试 L7 在不同地面摩擦和外力下的稳定性',
  '检查 robotera_l7 的 MJCF 模型配置',
];

const TAB_LABELS: Record<string, string> = {
  studio: '互动仿真台',
  learn: '学习实验室',
  motion: '视频动作迁移',
  playground: '物理游乐场',
  rl_lab: 'RL 训练台',
};

interface LlmPreset {
  id: string;
  label: string;
  provider: string;
  baseUrl: string;
  model: string;
  local?: boolean;
}

const LLM_PRESETS: LlmPreset[] = [
  {
    id: 'deepseek',
    label: 'DeepSeek API',
    provider: 'deepseek',
    baseUrl: 'https://api.deepseek.com/v1',
    model: 'deepseek-chat',
  },
  {
    id: 'openai',
    label: 'OpenAI API',
    provider: 'openai',
    baseUrl: 'https://api.openai.com/v1',
    model: 'gpt-4o-mini',
  },
  {
    id: 'ollama',
    label: 'Ollama 本机 (11434)',
    provider: 'ollama',
    baseUrl: 'http://127.0.0.1:11434/v1',
    model: 'qwen2.5:14b',
    local: true,
  },
  {
    id: 'vllm',
    label: 'vLLM 本机 (8000)',
    provider: 'vllm',
    baseUrl: 'http://127.0.0.1:8000/v1',
    model: 'Qwen/Qwen2.5-14B-Instruct',
    local: true,
  },
  {
    id: 'custom',
    label: '自定义 HTTPS',
    provider: 'custom',
    baseUrl: 'https://',
    model: '',
  },
];

function cardFingerprint(card: RichCardItem): string {
  const d = card.data && typeof card.data === 'object' ? card.data : {};
  const runIds = Array.isArray(d.run_ids) ? d.run_ids.join(',') : '';
  const target = [d.run_id ?? d.policy_id ?? d.model_id ?? '', d.mode ?? '', d.url ?? d.filename ?? '', runIds]
    .map((v) => String(v || ''))
    .filter(Boolean)
    .join('|');
  return `${normalizeCardType(card.card_type)}::${normalizeToolName(card.tool)}::${target}`;
}

function upsertRichCard(existing: RichCardItem[] | undefined, incoming: RichCardItem): RichCardItem[] {
  const list = existing ? [...existing] : [];
  const fp = cardFingerprint(incoming);
  const idx = list.findIndex((c) => c.id === incoming.id || cardFingerprint(c) === fp);
  if (idx >= 0) {
    list[idx] = { ...list[idx], ...incoming };
    return list;
  }
  return [...list, incoming];
}

interface ACPAgentsResponse {
  ok: boolean;
  agents: Array<
    ACPAgentInfo & {
      binary?: string;
      version?: string;
      acp_command?: string[];
      protocol?: string;
    }
  >;
  default_agent_id: string | null;
  installed_count: number;
  live_studio_url: string | null;
}

interface UnifiedAgentItem {
  id: string;
  name: string;
  binary: string;
  description: string;
  installed: boolean;
  acp_supported: boolean;
  cli_supported: boolean;
  custom: boolean;
  version: string;
  install_hint: string;
  command?: string[];
  protocol: string;
}

interface ACPPlanEntry {
  content?: string;
  text?: string;
  title?: string;
  status?: string;
  priority?: string;
}

interface CopilotMessage extends ChatMessage {
  permissionRequests?: ACPPermissionRequest[];
  planEntries?: ACPPlanEntry[];
}

interface ACPConfigControl {
  id: string;
  label: string;
  currentValue: string;
  options: Array<{ value: string; name: string; description?: string }>;
}

const WELCOME_MESSAGE: CopilotMessage = {
  id: 'welcome',
  role: 'assistant',
  mode: 'ready',
  content: '直接输入指令操控 MuJoCo 仿真、规划 RL 训练或执行 Sim2Real 门禁检查。',
};

function parseCommandArgs(raw: string): string[] {
  const args: string[] = [];
  let current = '';
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (/\s/.test(ch)) {
      if (current) {
        args.push(current);
        current = '';
      }
    } else {
      current += ch;
    }
  }
  if (current) args.push(current);
  return args;
}

function mergeAgentCatalog(
  cli: CLIAgentProvidersResponse | null,
  acpRes: ACPAgentsResponse | null,
): UnifiedAgentItem[] {
  const acpMap = new Map((acpRes?.agents ?? []).map((a) => [a.id, a]));
  const seen = new Set<string>();
  const out: UnifiedAgentItem[] = [];

  for (const p of cli?.providers ?? []) {
    const acp = acpMap.get(p.id);
    seen.add(p.id);
    const acpSupported = Boolean(acp?.acp_supported || p.acp_supported);
    const installed = Boolean(p.installed || acp?.installed);
    const cliSupported = Boolean(p.installed);
    out.push({
      id: p.id,
      name: p.name || acp?.name || p.id,
      binary: p.binary || acp?.binary || p.id,
      description: acpSupported && acp?.description ? acp.description : p.description || acp?.description || '',
      installed,
      acp_supported: acpSupported,
      cli_supported: cliSupported,
      custom: false,
      version: p.version || acp?.version || '',
      install_hint: p.install_hint || acp?.install_hint || '',
      command: acp?.acp_command || acp?.command || p.acp_command,
      protocol: acpSupported ? 'acp' : p.protocol || 'cli',
    });
  }

  for (const a of acpRes?.agents ?? []) {
    if (seen.has(a.id)) continue;
    seen.add(a.id);
    out.push({
      id: a.id,
      name: a.name || a.id,
      binary: a.binary || a.command?.[0] || a.id,
      description: a.description || '',
      installed: Boolean(a.installed),
      acp_supported: Boolean(a.acp_supported),
      cli_supported: false,
      custom: Boolean(a.custom || a.id.startsWith('custom:')),
      version: a.version || '',
      install_hint: a.install_hint || '',
      command: a.command || a.acp_command,
      protocol: 'acp',
    });
  }

  return out;
}

function pickAutoApproveOptionId(options: ACPPermissionOption[]): string | null {
  for (const preferredKind of ['allow_always', 'allow_once']) {
    const hit = options.find((o) => String(o.kind || '').toLowerCase() === preferredKind && o.optionId);
    if (hit) return hit.optionId;
  }
  const byName = options.find((o) => {
    const k = `${o.optionId || ''} ${o.name || ''}`.toLowerCase();
    return o.optionId && (k.includes('allow') || k.includes('approve') || k.includes('允许'));
  });
  if (byName) return byName.optionId;
  const nonReject = options.find(
    (o) => o.optionId && !String(o.kind || '').toLowerCase().includes('reject'),
  );
  if (nonReject) return nonReject.optionId;
  return options[0]?.optionId ?? null;
}

function formatConfigLabel(opt: ACPConfigOption): string {
  const key = (opt.category || opt.id || '').toLowerCase();
  if (key === 'mode') return '模式';
  if (key === 'model') return '模型';
  if (key === 'thought_level' || key === 'reasoning_effort') return '思考强度';
  return opt.name || opt.id;
}

function extractAcpConfigControls(session: ACPSessionInfo | null): ACPConfigControl[] {
  if (!session) return [];
  const controls: ACPConfigControl[] = [];
  const seenKeys = new Set<string>();

  const pushFromOption = (opt: ACPConfigOption) => {
    if (!opt || !opt.id || !Array.isArray(opt.options) || opt.options.length === 0) return;
    const canonical = (opt.category || opt.id).toLowerCase();
    if (seenKeys.has(opt.id) || seenKeys.has(canonical)) return;
    seenKeys.add(opt.id);
    seenKeys.add(canonical);
    const mappedOptions = opt.options.map((c) => ({
      value: c.value,
      name: c.name || c.value,
      description: c.description,
    }));
    const currentValue = opt.currentValue ?? mappedOptions[0]?.value ?? '';
    if (currentValue && !mappedOptions.some((o) => o.value === currentValue)) {
      mappedOptions.unshift({ value: currentValue, name: currentValue, description: undefined });
    }
    controls.push({
      id: opt.id,
      label: formatConfigLabel(opt),
      currentValue,
      options: mappedOptions,
    });
  };

  const rawOpts = Array.isArray(session.config_options) ? session.config_options : [];
  for (const priority of ['mode', 'model', 'thought_level', 'reasoning_effort']) {
    const match = rawOpts.find(
      (o) => o.id.toLowerCase() === priority || (o.category || '').toLowerCase() === priority,
    );
    if (match) pushFromOption(match);
  }
  for (const opt of rawOpts) {
    pushFromOption(opt);
  }

  if (!seenKeys.has('mode') && session.modes?.availableModes && session.modes.availableModes.length > 0) {
    seenKeys.add('mode');
    controls.unshift({
      id: 'mode',
      label: '模式',
      currentValue: session.modes.currentModeId ?? session.modes.availableModes[0]?.id ?? '',
      options: session.modes.availableModes.map((m) => ({
        value: m.id,
        name: m.name || m.id,
        description: m.description,
      })),
    });
  }

  if (!seenKeys.has('model') && session.models?.availableModels && session.models.availableModels.length > 0) {
    seenKeys.add('model');
    const modeIdx = controls.findIndex((c) => c.id === 'mode');
    const modelCtrl: ACPConfigControl = {
      id: 'model',
      label: '模型',
      currentValue: session.models.currentModelId ?? session.models.availableModels[0]?.modelId ?? '',
      options: session.models.availableModels.map((m) => ({
        value: m.modelId,
        name: m.name || m.modelId,
      })),
    };
    if (modeIdx >= 0) {
      controls.splice(modeIdx + 1, 0, modelCtrl);
    } else {
      controls.unshift(modelCtrl);
    }
  }

  return controls;
}

export const DeepSeekCopilot: React.FC<DeepSeekCopilotProps> = ({
  moduleId = null,
  quickPrompts = DEFAULT_PROMPTS,
  externalPrompt = null,
  onSimStateChanged,
  title = 'MujoLab Agent · AI 仿真助手',
  compact = false,
  workspaceContext,
  contextPills,
  onRemoveContextPill,
  onNavigateTab,
  onOpenSim2Real,
  onOpenSettings,
  onClose,
}) => {
  const [messages, setMessages] = useState<CopilotMessage[]>([WELCOME_MESSAGE]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [config, setConfig] = useState<NLConfig | null>(null);
  const [gateway, setGateway] = useState<GatewayProbe | null>(null);
  const [cliInfo, setCliInfo] = useState<CLIAgentProvidersResponse | null>(null);
  const [acpAgentsRes, setAcpAgentsRes] = useState<ACPAgentsResponse | null>(null);
  const [connMode, setConnMode] = useState<'cli' | 'api'>('api');
  const [selectedCli, setSelectedCli] = useState<string>('agy');
  const [settingsTab, setSettingsTab] = useState<'cli' | 'api' | 'external'>('cli');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});

  // Persistent ACP session & live controls
  const [acpSession, setAcpSession] = useState<ACPSessionInfo | null>(null);
  const [acpAutoApprove, setAcpAutoApprove] = useState(false);
  const [updatingConfigId, setUpdatingConfigId] = useState<string | null>(null);
  const [acpConfigError, setAcpConfigError] = useState<string | null>(null);
  const [resolvingPerms, setResolvingPerms] = useState<Record<string, boolean>>({});

  // Custom ACP agent registration state
  const [showCustomAcpForm, setShowCustomAcpForm] = useState(false);
  const [customAcpId, setCustomAcpId] = useState('');
  const [customAcpName, setCustomAcpName] = useState('');
  const [customAcpCommand, setCustomAcpCommand] = useState('');
  const [customAcpDesc, setCustomAcpDesc] = useState('');
  const [savingCustomAcp, setSavingCustomAcp] = useState(false);
  const [customAcpError, setCustomAcpError] = useState<string | null>(null);
  const [deletingCustomId, setDeletingCustomId] = useState<string | null>(null);

  // Settings form state
  const [provider, setProvider] = useState('deepseek');
  const [baseUrl, setBaseUrl] = useState('https://api.deepseek.com/v1');
  const [modelName, setModelName] = useState('deepseek-chat');
  const [apiKeyInput, setApiKeyInput] = useState('');
  const [testMsg, setTestMsg] = useState<string | null>(null);
  const [savingCfg, setSavingCfg] = useState(false);

  const listEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const lastExtIdRef = useRef<number>(0);
  const abortCtrlRef = useRef<AbortController | null>(null);
  const acpSessionRef = useRef<ACPSessionInfo | null>(null);
  const activeTurnSessionIdRef = useRef<string | null>(null);
  const initializedAgentRef = useRef(false);

  const setLiveAcpSession = (next: ACPSessionInfo | null) => {
    acpSessionRef.current = next;
    setAcpSession(next);
    if (next && typeof next.auto_approve === 'boolean') {
      setAcpAutoApprove(next.auto_approve);
    }
  };

  const closeAcpSession = (sessionId?: string | null) => {
    const sid = sessionId ?? acpSessionRef.current?.session_id;
    if (!sid) return;
    if (acpSessionRef.current?.session_id === sid) {
      acpSessionRef.current = null;
      setAcpSession(null);
    }
    void apiFetch(`/api/agent/acp/sessions/${encodeURIComponent(sid)}`, {
      method: 'DELETE',
    }).catch(() => {});
  };

  useEffect(() => {
    return () => {
      const turnSid = activeTurnSessionIdRef.current;
      const liveSid = acpSessionRef.current?.session_id;
      if (turnSid) {
        void fetch(`/api/agent/acp/sessions/${encodeURIComponent(turnSid)}/cancel`, {
          method: 'POST',
          keepalive: true,
        }).catch(() => {});
      }
      if (liveSid) {
        void fetch(`/api/agent/acp/sessions/${encodeURIComponent(liveSid)}`, {
          method: 'DELETE',
          keepalive: true,
        }).catch(() => {});
      }
      abortCtrlRef.current?.abort();
      abortCtrlRef.current = null;
    };
  }, []);

  const refreshAgents = async (selectAgentId?: string) => {
    const [cli, acpRes] = await Promise.all([
      apiFetch<CLIAgentProvidersResponse>('/api/agent/cli/providers').catch(() => null),
      apiFetch<ACPAgentsResponse>('/api/agent/acp/agents').catch(() => null),
    ]);
    if (cli) setCliInfo(cli);
    if (acpRes) setAcpAgentsRes(acpRes);
    if (selectAgentId) {
      setSelectedCli(selectAgentId);
    }
    return { cli, acpRes };
  };

  const loadConfig = async () => {
    try {
      const [cfg, gw, cli, acpRes] = await Promise.all([
        apiFetch<NLConfig>('/api/nl/config'),
        apiFetch<GatewayProbe>('/api/nl/gateway_probe').catch(() => ({
          available: false,
          base_url: 'http://127.0.0.1:3425/v1',
          models: [],
        })),
        apiFetch<CLIAgentProvidersResponse>('/api/agent/cli/providers').catch(() => null),
        apiFetch<ACPAgentsResponse>('/api/agent/acp/agents').catch(() => null),
      ]);
      setConfig(cfg);
      setGateway(gw);
      setCliInfo(cli);
      setAcpAgentsRes(acpRes);
      setProvider(cfg.provider || 'deepseek');
      setBaseUrl(cfg.base_url || 'https://api.deepseek.com/v1');
      setModelName(cfg.model || 'deepseek-chat');

      const merged = mergeAgentCatalog(cli, acpRes);
      const preferredId =
        merged.find((a) => a.installed && a.acp_supported)?.id ||
        acpRes?.default_agent_id ||
        cli?.default_agent_id ||
        merged.find((a) => a.installed)?.id ||
        null;

      if (!initializedAgentRef.current && preferredId) {
        initializedAgentRef.current = true;
        setSelectedCli(preferredId);
        if (!cfg.configured) {
          setConnMode('cli');
        }
      }
    } catch {
      /* ignore */
    }
  };

  const copySnippet = (key: string, text: string) => {
    navigator.clipboard?.writeText(text).then(
      () => {
        setCopiedKey(key);
        window.setTimeout(() => setCopiedKey((cur) => (cur === key ? null : cur)), 1500);
      },
      () => {},
    );
  };

  useEffect(() => {
    void loadConfig();
  }, []);

  useEffect(() => {
    if (!showSettings) {
      listEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, showSettings]);

  // Auto-size textarea cleanly up to 120px
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(120, Math.max(46, el.scrollHeight))}px`;
  }, [input]);

  const connectLocalGateway = async () => {
    setSavingCfg(true);
    setTestMsg(null);
    try {
      const recModel = gateway?.recommended_model || gateway?.models?.[0] || 'local-model';
      const updated = await postJSON<NLConfig>('/api/nl/config', {
        provider: 'local_deepseek',
        base_url: gateway?.base_url || 'http://127.0.0.1:3425/v1',
        model: recModel,
        use_llm: true,
      });
      setConfig(updated);
      setProvider(updated.provider);
      setBaseUrl(updated.base_url);
      setModelName(updated.model);
      setConnMode('api');
      setTestMsg(`已接入本机网关（${recModel}）`);
    } catch (err) {
      setTestMsg(err instanceof Error ? err.message : '连接失败');
    } finally {
      setSavingCfg(false);
    }
  };

  const saveConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingCfg(true);
    setTestMsg(null);
    try {
      const payload: Record<string, unknown> = {
        provider,
        base_url: baseUrl.trim(),
        model: modelName.trim(),
        use_llm: true,
      };
      if (apiKeyInput.trim()) payload.api_key = apiKeyInput.trim();
      const updated = await postJSON<NLConfig>('/api/nl/config', payload);
      setConfig(updated);
      setConnMode('api');
      setApiKeyInput('');
      setTestMsg('配置已安全保存到本机（0600 权限）');
    } catch (err) {
      setTestMsg(err instanceof Error ? err.message : '保存失败');
    } finally {
      setSavingCfg(false);
    }
  };

  const runConnTest = async () => {
    setTestMsg('正在检测模型连通性…');
    try {
      const probePayload: Record<string, unknown> = {
        provider,
        base_url: baseUrl.trim(),
        model: modelName.trim(),
      };
      if (apiKeyInput.trim()) probePayload.api_key = apiKeyInput.trim();
      const res = await postJSON<{
        ok: boolean;
        latency_ms?: number;
        message?: string;
        detail?: string;
        model?: string;
      }>('/api/nl/test', probePayload);
      setTestMsg(
        res.ok
          ? `连接成功（${res.model ?? modelName}, ${res.latency_ms ?? 0}ms）`
          : `未连通：${res.message ?? res.detail ?? '请检查配置'}`,
      );
    } catch (err) {
      setTestMsg(err instanceof Error ? err.message : '检测失败');
    }
  };

  const agentCatalog = useMemo(() => mergeAgentCatalog(cliInfo, acpAgentsRes), [cliInfo, acpAgentsRes]);
  const installedAgents = useMemo(() => agentCatalog.filter((a) => a.installed), [agentCatalog]);
  const activeAgent = useMemo(
    () => agentCatalog.find((a) => a.id === selectedCli && a.installed) ?? null,
    [agentCatalog, selectedCli],
  );
  const defaultInstalledAgent = useMemo(
    () =>
      agentCatalog.find((a) => a.installed && a.acp_supported) ??
      agentCatalog.find((a) => a.installed) ??
      null,
    [agentCatalog],
  );

  const handleOpenAgentTerminal = (agentId: string) => {
    window.dispatchEvent(
      new CustomEvent('mujolab:open-terminal', {
        detail: { preset: `agent_tui:${agentId}` },
      }),
    );
  };

  const handleSelectAgent = (agentId: string) => {
    if (acpSessionRef.current && acpSessionRef.current.agent_id !== agentId) {
      closeAcpSession(acpSessionRef.current.session_id);
    }
    setSelectedCli(agentId);
    setConnMode('cli');
    setAcpConfigError(null);
  };

  const handleStopGeneration = () => {
    const turnSid = activeTurnSessionIdRef.current || acpSessionRef.current?.session_id;
    if (turnSid && activeTurnSessionIdRef.current) {
      void postJSON(`/api/agent/acp/sessions/${encodeURIComponent(turnSid)}/cancel`, {}).catch(() => {});
    }
    abortCtrlRef.current?.abort();
  };

  const handleNewSession = () => {
    if (busy) {
      handleStopGeneration();
    }
    closeAcpSession();
    setMessages([WELCOME_MESSAGE]);
    setExpandedTools({});
    setAcpConfigError(null);
  };

  const handleUpdateAcpConfig = async (configId: string, value: string | boolean) => {
    const sess = acpSessionRef.current;
    if (!sess) return;
    setUpdatingConfigId(configId);
    setAcpConfigError(null);
    try {
      const res = await postJSON<{
        ok?: boolean;
        models?: ACPSessionInfo['models'];
        modes?: ACPSessionInfo['modes'];
        config_options?: ACPConfigOption[];
        auto_approve?: boolean;
      }>(`/api/agent/acp/sessions/${encodeURIComponent(sess.session_id)}/config`, {
        config_id: configId,
        value,
      });
      const updated: ACPSessionInfo = {
        ...sess,
        models: res.models !== undefined ? res.models : sess.models,
        modes: res.modes !== undefined ? res.modes : sess.modes,
        config_options: Array.isArray(res.config_options) ? res.config_options : sess.config_options,
        auto_approve: typeof res.auto_approve === 'boolean' ? res.auto_approve : sess.auto_approve,
      };
      setLiveAcpSession(updated);
    } catch (err) {
      setAcpConfigError(err instanceof Error ? err.message : '更新 ACP 配置失败');
    } finally {
      setUpdatingConfigId(null);
    }
  };

  const handleRespondPermission = async (
    msgId: string,
    req: ACPPermissionRequest,
    choice: { optionId: string | null; cancelled: boolean; allowSession: boolean; label: string },
  ) => {
    const sid = req.session_id || acpSessionRef.current?.session_id;
    if (!sid) return;
    setResolvingPerms((prev) => ({ ...prev, [req.request_id]: true }));
    try {
      const res = await postJSON<{ ok?: boolean; auto_approve?: boolean }>(
        `/api/agent/acp/sessions/${encodeURIComponent(sid)}/permission`,
        {
          request_id: req.request_id,
          option_id: choice.optionId,
          cancelled: choice.cancelled,
          allow_session: choice.allowSession,
        },
      );
      if (res.auto_approve && acpSessionRef.current) {
        setLiveAcpSession({ ...acpSessionRef.current, auto_approve: true });
      }
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId
            ? {
                ...m,
                permissionRequests: (m.permissionRequests ?? []).map((p) =>
                  p.request_id === req.request_id
                    ? { ...p, resolved: true, chosen_label: choice.label }
                    : p,
                ),
              }
            : m,
        ),
      );
    } catch (err) {
      const errLabel = err instanceof Error ? err.message : '处理失败';
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId
            ? {
                ...m,
                permissionRequests: (m.permissionRequests ?? []).map((p) =>
                  p.request_id === req.request_id
                    ? { ...p, resolved: true, chosen_label: `失败：${errLabel}` }
                    : p,
                ),
              }
            : m,
        ),
      );
    } finally {
      setResolvingPerms((prev) => {
        const next = { ...prev };
        delete next[req.request_id];
        return next;
      });
    }
  };

  const handleRegisterCustomAcp = async (e: React.FormEvent) => {
    e.preventDefault();
    setCustomAcpError(null);
    const id = customAcpId.trim();
    const name = customAcpName.trim();
    const argv = parseCommandArgs(customAcpCommand.trim());
    if (!id) {
      setCustomAcpError('请输入 Agent ID（如 my-agent）');
      return;
    }
    if (!name) {
      setCustomAcpError('请输入显示名称');
      return;
    }
    if (argv.length === 0) {
      setCustomAcpError('请输入启动命令（如 my-agent --acp）');
      return;
    }
    setSavingCustomAcp(true);
    try {
      const res = await postJSON<{ ok: boolean; agent?: ACPAgentInfo }>(
        '/api/agent/acp/agents/custom',
        {
          id,
          name,
          command: argv,
          description: customAcpDesc.trim(),
        },
      );
      const created = res.agent;
      await refreshAgents(created?.installed ? created.id : undefined);
      if (created?.installed) {
        if (acpSessionRef.current && acpSessionRef.current.agent_id !== created.id) {
          closeAcpSession(acpSessionRef.current.session_id);
        }
        setConnMode('cli');
      }
      setCustomAcpId('');
      setCustomAcpName('');
      setCustomAcpCommand('');
      setCustomAcpDesc('');
      setShowCustomAcpForm(false);
      setTestMsg(
        created?.installed
          ? `已注册并启用自定义 ACP Agent：${created.name}`
          : `已注册自定义 ACP Agent：${created?.name || name}（可执行文件待就绪）`,
      );
    } catch (err) {
      setCustomAcpError(err instanceof Error ? err.message : '注册失败');
    } finally {
      setSavingCustomAcp(false);
    }
  };

  const handleDeleteCustomAcp = async (agentId: string) => {
    setDeletingCustomId(agentId);
    setCustomAcpError(null);
    try {
      await apiFetch(`/api/agent/acp/agents/custom/${encodeURIComponent(agentId)}`, {
        method: 'DELETE',
      });
      if (acpSessionRef.current?.agent_id === agentId) {
        closeAcpSession(acpSessionRef.current.session_id);
      }
      const { cli, acpRes } = await refreshAgents();
      if (selectedCli === agentId) {
        const merged = mergeAgentCatalog(cli ?? cliInfo, acpRes ?? acpAgentsRes);
        const fallbackId =
          merged.find((a) => a.installed && a.acp_supported)?.id ||
          merged.find((a) => a.installed)?.id ||
          'agy';
        setSelectedCli(fallbackId);
      }
      setTestMsg(`已移除自定义 ACP Agent：${agentId}`);
    } catch (err) {
      setTestMsg(err instanceof Error ? err.message : '移除失败');
    } finally {
      setDeletingCustomId(null);
    }
  };

  const sendMessage = async (overrideText?: string) => {
    const text = (overrideText ?? input).trim();
    if (!text || busy) return;
    if (showSettings) setShowSettings(false);
    setInput('');
    setBusy(true);
    setAcpConfigError(null);

    const userMsg: CopilotMessage = { id: `u-${Date.now()}`, role: 'user', content: text };
    const assistantId = `a-${Date.now() + 1}`;
    const placeholder: CopilotMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      streaming: true,
      thinkingText: '',
      toolCalls: [],
      comparisonCards: [],
      richCards: [],
      permissionRequests: [],
      planEntries: [],
    };

    const historyPayload = messages
      .filter((m) => m.id !== 'welcome')
      .slice(-8)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg, placeholder]);

    const currentAgent = agentCatalog.find((a) => a.id === selectedCli && a.installed) ?? null;
    const useAcpRuntime = connMode === 'cli' && Boolean(currentAgent?.acp_supported);
    const useCliBridge = connMode === 'cli' && !useAcpRuntime && Boolean(currentAgent?.cli_supported);

    const rawExp = workspaceContext?.experiment_result ?? workspaceContext?.latest_ab_result;
    const latestAbResult = rawExp && typeof rawExp === 'object' ? rawExp : undefined;

    const abortCtrl = new AbortController();
    abortCtrlRef.current = abortCtrl;
    let receivedAnyEvent = false;

    const handleStreamEvent = ({ event, data }: { event: string; data: any }) => {
      receivedAnyEvent = true;
      if (event === 'meta') {
        if (useAcpRuntime && acpSessionRef.current) {
          const nextSess: ACPSessionInfo = {
            ...acpSessionRef.current,
            config_options: Array.isArray(data.config_options)
              ? data.config_options
              : acpSessionRef.current.config_options,
            modes: data.modes !== undefined ? data.modes : acpSessionRef.current.modes,
            models: data.models !== undefined ? data.models : acpSessionRef.current.models,
          };
          setLiveAcpSession(nextSess);
        }
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, mode: data.mode || m.mode } : m)),
        );
      } else if (event === 'thinking') {
        const rawThink = String(data.text ?? data.content ?? data.message ?? data.status ?? '');
        if (rawThink.trim() || (useAcpRuntime && rawThink)) {
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== assistantId) return m;
              if (!useAcpRuntime) {
                return { ...m, thinkingText: rawThink.trim() };
              }
              const prevText = m.thinkingText || '';
              const isStatusPrefix =
                prevText.startsWith('正在启动') ||
                prevText.startsWith('正在调用') ||
                prevText.startsWith('等待工具权限');
              const combined = (isStatusPrefix ? '' : prevText) + rawThink;
              return { ...m, thinkingText: combined.slice(-260) };
            }),
          );
        }
      } else if (event === 'plan') {
        const entries = Array.isArray(data.entries) ? (data.entries as ACPPlanEntry[]) : [];
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, planEntries: entries } : m)),
        );
      } else if (event === 'config_update') {
        if (acpSessionRef.current) {
          const nextSess: ACPSessionInfo = {
            ...acpSessionRef.current,
            config_options: Array.isArray(data.config_options)
              ? data.config_options
              : acpSessionRef.current.config_options,
            modes: data.modes !== undefined ? data.modes : acpSessionRef.current.modes,
            models: data.models !== undefined ? data.models : acpSessionRef.current.models,
          };
          setLiveAcpSession(nextSess);
        }
      } else if (event === 'permission_request') {
        const reqId = String(data.request_id || '');
        if (!reqId) return;
        const permReq: ACPPermissionRequest = {
          request_id: reqId,
          session_id: String(data.session_id || acpSessionRef.current?.session_id || ''),
          tool_call: data.tool_call && typeof data.tool_call === 'object' ? data.tool_call : undefined,
          options: Array.isArray(data.options) ? (data.options as ACPPermissionOption[]) : [],
          resolved: false,
        };
        setMessages((prev) =>
          prev.map((m) => {
            if (m.id !== assistantId) return m;
            const existing = m.permissionRequests ?? [];
            if (existing.some((p) => p.request_id === reqId)) return m;
            return {
              ...m,
              thinkingText: '等待工具权限确认…',
              permissionRequests: [...existing, permReq],
            };
          }),
        );
      } else if (event === 'tool_call') {
        const toolName = normalizeToolName(String(data.name || data.tool || data.title || 'sim_tool'));
        const tcId = String(data.id || `${toolName}-${Date.now()}`);
        const item: ToolCallItem = {
          id: tcId,
          name: toolName,
          arguments: data.arguments || data.args,
          status: 'running',
        };
        setMessages((prev) =>
          prev.map((m) => {
            if (m.id !== assistantId) return m;
            const list = m.toolCalls ?? [];
            const idx = data.id ? list.findIndex((t) => t.id === tcId) : -1;
            const nextTools =
              idx >= 0
                ? list.map((t, i) =>
                    i === idx
                      ? {
                          ...t,
                          name: toolName || t.name,
                          arguments: item.arguments && Object.keys(item.arguments).length > 0 ? item.arguments : t.arguments,
                        }
                      : t,
                  )
                : [...list, item];
            return {
              ...m,
              thinkingText: `正在调用 ${toolName}…`,
              toolCalls: nextTools,
            };
          }),
        );
      } else if (event === 'tool_result') {
        const toolName = normalizeToolName(String(data.name || data.tool || ''));
        const parsedResult = parseToolResultObject(data.result) ?? (data.result as Record<string, unknown> | undefined);
        const extractedCard = extractRichCardFromToolResult(
          toolName,
          parsedResult ?? data.result,
          data.id ? `rc-${data.id}` : undefined,
        );
        setMessages((prev) =>
          prev.map((m) => {
            if (m.id !== assistantId) return m;
            let matched = false;
            const nextTools = (m.toolCalls ?? []).map((t) => {
              if (
                (data.id && t.id === data.id) ||
                (!matched && toolName && normalizeToolName(t.name) === toolName && t.status === 'running')
              ) {
                matched = true;
                return {
                  ...t,
                  result: parsedResult ?? data.result,
                  status: (data.ok === false ? 'error' : 'done') as ToolCallItem['status'],
                };
              }
              return t;
            });
            if (!matched && toolName) {
              nextTools.push({
                id: data.id || `${toolName}-${Date.now()}`,
                name: toolName,
                result: parsedResult ?? data.result,
                status: data.ok === false ? 'error' : 'done',
              });
            }
            return {
              ...m,
              toolCalls: nextTools,
              richCards: extractedCard ? upsertRichCard(m.richCards, extractedCard) : m.richCards,
            };
          }),
        );
        onSimStateChanged?.();
      } else if (event === 'rich_card') {
        const rawCard = data.card ?? data;
        if (rawCard && typeof rawCard === 'object') {
          const rawType = String(rawCard.card_type || data.card_type || '');
          const normType = normalizeCardType(rawType);
          const toolName = normalizeToolName(String(rawCard.tool || data.tool || normType));
          const payload = rawCard.data !== undefined ? rawCard.data : rawCard;
          if (normType === 'ab_comparison' && payload && typeof payload === 'object') {
            const abCard = (payload.comparison_card ?? payload.card ?? payload) as ComparisonCardData;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, comparisonCards: [...(m.comparisonCards ?? []), abCard] }
                  : m,
              ),
            );
          } else if (normType) {
            const richItem: RichCardItem = {
              id: String(rawCard.id || data.id || `${normType}-${Date.now()}`),
              card_type: normType,
              tool: toolName,
              data: payload,
            };
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, richCards: upsertRichCard(m.richCards, richItem) } : m,
              ),
            );
          }
        }
      } else if (event === 'comparison_card') {
        const card = (data.card ?? data) as ComparisonCardData;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, comparisonCards: [...(m.comparisonCards ?? []), card] }
              : m,
          ),
        );
      } else if (event === 'delta') {
        const chunk = String(data.content ?? data.text ?? '');
        if (chunk) {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId ? { ...m, thinkingText: '', content: m.content + chunk } : m,
            ),
          );
        }
      } else if (event === 'state_sync') {
        onSimStateChanged?.();
      } else if (event === 'done') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  streaming: false,
                  thinkingText: '',
                  mode: data.mode || m.mode,
                  content: m.content || data.reply || '已完成仿真器操作。',
                }
              : m,
          ),
        );
        onSimStateChanged?.();
      } else if (event === 'error') {
        const errDetail = String(data.error || data.message || '未知错误');
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  streaming: false,
                  thinkingText: '',
                  content: m.content ? `${m.content}\n\n> 错误：${errDetail}` : `调用出错：${errDetail}`,
                }
              : m,
          ),
        );
      }
    };

    try {
      if (useAcpRuntime && currentAgent) {
        const ensureAcpSession = async (forceNew = false): Promise<ACPSessionInfo> => {
          const existing = acpSessionRef.current;
          if (!forceNew && existing && existing.agent_id === selectedCli && existing.alive !== false) {
            return existing;
          }
          if (existing && (forceNew || existing.agent_id !== selectedCli)) {
            closeAcpSession(existing.session_id);
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? { ...m, thinkingText: `正在启动 ${currentAgent.name} ACP 常驻会话…` }
                : m,
            ),
          );
          const created = await postJSON<ACPSessionInfo & { ok?: boolean }>('/api/agent/acp/sessions', {
            agent_id: selectedCli,
            auto_approve: acpAutoApprove,
          });
          setLiveAcpSession(created);
          return created;
        };

        const hadExistingSession = Boolean(
          acpSessionRef.current &&
            acpSessionRef.current.agent_id === selectedCli &&
            acpSessionRef.current.alive !== false,
        );
        let sess = await ensureAcpSession(false);
        if (abortCtrl.signal.aborted) {
          throw new DOMException('Aborted', 'AbortError');
        }
        activeTurnSessionIdRef.current = sess.session_id;

        const acpBody: Record<string, unknown> = {
          message: text,
          ...(workspaceContext ? { workspace_context: workspaceContext } : {}),
        };

        try {
          await streamSSE(
            `/api/agent/acp/sessions/${encodeURIComponent(sess.session_id)}/prompt`,
            acpBody,
            handleStreamEvent,
            abortCtrl.signal,
          );
        } catch (acpErr) {
          const errMsg = acpErr instanceof Error ? acpErr.message : String(acpErr);
          const isStaleSession =
            hadExistingSession &&
            !receivedAnyEvent &&
            !(acpErr instanceof DOMException && acpErr.name === 'AbortError') &&
            (errMsg.includes('404') ||
              errMsg.includes('410') ||
              errMsg.includes('已关闭') ||
              errMsg.includes('不存在') ||
              errMsg.includes('退出'));
          if (isStaleSession) {
            sess = await ensureAcpSession(true);
            activeTurnSessionIdRef.current = sess.session_id;
            await streamSSE(
              `/api/agent/acp/sessions/${encodeURIComponent(sess.session_id)}/prompt`,
              acpBody,
              handleStreamEvent,
              abortCtrl.signal,
            );
          } else {
            throw acpErr;
          }
        }
      } else {
        const endpoint = useCliBridge
          ? '/api/agent/cli/chat/stream'
          : moduleId
            ? '/api/learn/coach/stream'
            : '/api/nl/chat/stream';

        const body: Record<string, unknown> = useCliBridge
          ? {
              agent_id: selectedCli,
              message: text,
              history: historyPayload,
              ...(workspaceContext ? { workspace_context: workspaceContext } : {}),
            }
          : moduleId
            ? {
                module_id: moduleId,
                message: text,
                history: historyPayload,
                use_llm: true,
                ...(workspaceContext ? { workspace_context: workspaceContext } : {}),
                ...(latestAbResult ? { experiment_result: latestAbResult } : {}),
              }
            : {
                message: text,
                history: historyPayload,
                module_id: moduleId,
                use_llm: true,
                ...(workspaceContext ? { workspace_context: workspaceContext } : {}),
                ...(latestAbResult ? { experiment_result: latestAbResult } : {}),
              };

        await streamSSE(endpoint, body, handleStreamEvent, abortCtrl.signal);
      }
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === 'AbortError';
      if (isAbort) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  streaming: false,
                  thinkingText: '',
                  content: m.content ? `${m.content}\n\n（已停止生成）` : '已停止本次请求。',
                }
              : m,
          ),
        );
      } else if (!useAcpRuntime && !useCliBridge && !moduleId && !receivedAnyEvent) {
        try {
          const res = await postJSON('/api/nl/command', { text, use_llm: true });
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? { ...m, streaming: false, thinkingText: '', mode: res.mode, content: res.reply || '已执行指令。' }
                : m,
            ),
          );
          onSimStateChanged?.();
        } catch (e2) {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    streaming: false,
                    thinkingText: '',
                    content: `请求失败：${err instanceof Error ? err.message : String(e2)}`,
                  }
                : m,
            ),
          );
        }
      } else {
        const errMsg = err instanceof Error ? err.message : String(err);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  streaming: false,
                  thinkingText: '',
                  content: m.content ? `${m.content}\n\n> 连接中断：${errMsg}` : `请求失败：${errMsg}`,
                }
              : m,
          ),
        );
      }
    } finally {
      activeTurnSessionIdRef.current = null;
      if (abortCtrlRef.current === abortCtrl) {
        abortCtrlRef.current = null;
      }
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, streaming: false, thinkingText: '' } : m)),
      );
      setBusy(false);
    }
  };

  // Stable ref so externalPrompt always runs against latest workspaceContext / provider mode
  const sendMessageRef = useRef(sendMessage);
  sendMessageRef.current = sendMessage;

  useEffect(() => {
    if (externalPrompt && externalPrompt.id !== lastExtIdRef.current && externalPrompt.text.trim()) {
      lastExtIdRef.current = externalPrompt.id;
      void sendMessageRef.current(externalPrompt.text);
    }
  }, [externalPrompt]);

  const activeAcpSession =
    connMode === 'cli' && acpSession && acpSession.agent_id === selectedCli ? acpSession : null;
  const acpConfigControls = useMemo(
    () => extractAcpConfigControls(activeAcpSession),
    [activeAcpSession],
  );
  const ctxTab = typeof workspaceContext?.active_tab === 'string' ? workspaceContext.active_tab : null;
  const ctxModel = typeof workspaceContext?.model_id === 'string' ? workspaceContext.model_id : null;
  const ctxRun = typeof workspaceContext?.selected_run_id === 'string' ? workspaceContext.selected_run_id : null;

  const toggleToolExpand = (key: string) => {
    setExpandedTools((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div
      className={`flex flex-col h-full bg-white overflow-hidden ${
        onClose ? 'rounded-none border-0' : 'rounded-2xl border border-slate-200/80'
      }`}
    >
      {/* Single Streamlined 40px Agent Header (merges title + runtime selector) */}
      <div className="h-[40px] px-3 border-b border-[var(--ide-border)] flex items-center justify-between gap-2 bg-[var(--ide-panel)] shrink-0">
        <div className="flex items-center gap-1.5 min-w-0 flex-1">
          <Sparkles className="w-3.5 h-3.5 text-[var(--ide-accent)] shrink-0" />
          {!showSettings && connMode === 'cli' && installedAgents.length > 0 ? (
            <select
              aria-label="选择本机 Agent"
              value={selectedCli}
              disabled={busy}
              onChange={(e) => {
                if (e.target.value === '__register_custom__') {
                  setSettingsTab('cli');
                  setShowCustomAcpForm(true);
                  setShowSettings(true);
                  return;
                }
                handleSelectAgent(e.target.value);
              }}
              className="h-6.5 max-w-[180px] rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] px-1.5 text-[11.5px] font-medium text-[var(--ide-ink)] focus:outline-none focus:border-[var(--ide-accent)] transition cursor-pointer truncate disabled:opacity-60"
            >
              {installedAgents.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
              <option value="__register_custom__">+ 自定义 ACP Agent…</option>
            </select>
          ) : (
            <span className="text-[12px] font-semibold text-[var(--ide-ink)] truncate">{title}</span>
          )}
          <span
            className="w-1.5 h-1.5 rounded-full shrink-0"
            style={{
              backgroundColor:
                connMode === 'cli' && activeAgent
                  ? activeAgent.acp_supported
                    ? 'var(--ide-accent)'
                    : 'var(--ide-ok)'
                  : config?.configured
                    ? 'var(--ide-ok)'
                    : 'var(--ide-warn)',
            }}
            title={
              connMode === 'cli' && activeAgent
                ? `${activeAgent.acp_supported ? 'ACP 常驻' : 'CLI'} · ${activeAgent.name}`
                : config?.configured
                  ? `API · ${config.model}`
                  : '离线物理工具模式'
            }
          />
        </div>

        <div className="flex items-center gap-0.5 shrink-0">
          {!showSettings && connMode === 'cli' && activeAgent && (
            <button
              type="button"
              onClick={() => handleOpenAgentTerminal(activeAgent.id)}
              title={`在终端打开 ${activeAgent.name} TUI`}
              className="w-6.5 h-6.5 rounded hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
            >
              <Terminal className="w-3.5 h-3.5" />
            </button>
          )}
          {!showSettings && (messages.length > 1 || Boolean(acpSession)) && (
            <button
              type="button"
              onClick={handleNewSession}
              title="开始新对话"
              className="w-6.5 h-6.5 rounded hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowSettings((s) => !s)}
            title={showSettings ? '返回对话' : '切换 Agent 后端 / API 配置'}
            className={`w-6.5 h-6.5 rounded flex items-center justify-center transition cursor-pointer ${
              showSettings
                ? 'bg-[var(--ide-accent)] text-white'
                : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] hover:bg-[var(--ide-surface-hover)]'
            }`}
          >
            <Settings2 className="w-3.5 h-3.5" />
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="收起 MujoLab Agent"
              title="收起 Agent (⌘K)"
              className="w-6.5 h-6.5 rounded hover:bg-[var(--ide-surface-hover)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] flex items-center justify-center transition cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Subtle Live Workspace Context Bar (hidden when IDE contextPills strip is active) */}
      {!showSettings && (!contextPills || contextPills.length === 0) && (ctxTab || ctxModel || ctxRun) && (
        <div className="px-3.5 py-1.5 bg-slate-50/70 border-b border-slate-100 flex items-center gap-1.5 flex-wrap text-[10px] text-slate-500 shrink-0">
          <span className="text-slate-400">同步上下文</span>
          {ctxTab && (
            <span className="px-1.5 py-0.5 rounded-md bg-white border border-slate-200/80 text-slate-700 font-medium">
              {TAB_LABELS[ctxTab] || ctxTab}
            </span>
          )}
          {ctxModel && (
            <span className="px-1.5 py-0.5 rounded-md bg-white border border-slate-200/80 font-mono-num text-slate-600">
              {ctxModel}
            </span>
          )}
          {ctxRun && (
            <span className="px-1.5 py-0.5 rounded-md bg-blue-50/70 border border-blue-200/70 font-mono-num text-blue-700 truncate max-w-[140px]">
              {ctxRun}
            </span>
          )}
        </div>
      )}

      {/* Zero-API-Key Local ACP/CLI Quick Banner */}
      {connMode === 'api' && !config?.configured && defaultInstalledAgent && !showSettings && (
        <div
          className={`px-3.5 py-2 border-b flex items-center justify-between gap-2 shrink-0 ${
            defaultInstalledAgent.acp_supported
              ? 'bg-blue-50/80 border-blue-100'
              : 'bg-emerald-50/80 border-emerald-100'
          }`}
        >
          <div
            className={`text-[11px] flex items-center gap-1.5 min-w-0 ${
              defaultInstalledAgent.acp_supported ? 'text-blue-900' : 'text-emerald-900'
            }`}
          >
            <Terminal
              className={`w-3.5 h-3.5 shrink-0 ${
                defaultInstalledAgent.acp_supported ? 'text-blue-600' : 'text-emerald-600'
              }`}
            />
            <span className="truncate">
              检测到本机 <b>{defaultInstalledAgent.name}</b>（
              {defaultInstalledAgent.acp_supported ? 'ACP 常驻 · 免 Key' : 'CLI 免 Key'}）
            </span>
          </div>
          <button
            type="button"
            onClick={() => handleSelectAgent(defaultInstalledAgent.id)}
            className={`px-2.5 py-1 rounded-lg text-white text-[11px] font-semibold transition shrink-0 cursor-pointer ${
              defaultInstalledAgent.acp_supported
                ? 'bg-[#0071E3] hover:bg-blue-700'
                : 'bg-emerald-600 hover:bg-emerald-700'
            }`}
          >
            {defaultInstalledAgent.acp_supported ? '启用 ACP' : '切到 CLI'}
          </button>
        </div>
      )}

      {/* Local Gateway Quick-Connect Banner */}
      {connMode === 'api' && gateway?.available && !config?.configured && !defaultInstalledAgent && !showSettings && (
        <div className="px-3.5 py-2 bg-blue-50/80 border-b border-blue-100 flex items-center justify-between gap-2 shrink-0">
          <div className="text-[11px] text-blue-900 flex items-center gap-1.5 min-w-0">
            <Cpu className="w-3.5 h-3.5 text-blue-600 shrink-0" />
            <span className="truncate">
              检测到本机模型网关（<b>{gateway.recommended_model || '本地模型'}</b>）
            </span>
          </div>
          <button
            type="button"
            disabled={savingCfg}
            onClick={connectLocalGateway}
            className="px-2.5 py-1 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-semibold transition shrink-0 cursor-pointer"
          >
            一键接入
          </button>
        </div>
      )}

      {/* FULL-BODY SETTINGS OVERLAY VIEW (replaces message stream cleanly when open) */}
      {showSettings ? (
        <div className="flex-1 overflow-y-auto p-3.5 bg-[#F6F8FB] space-y-3 text-xs">
          <div className="flex items-center justify-between gap-2">
            <div className="inline-flex items-center bg-slate-200/75 p-0.5 rounded-xl gap-0.5">
              <button
                type="button"
                onClick={() => setSettingsTab('cli')}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 transition cursor-pointer ${
                  settingsTab === 'cli' ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Terminal className="w-3 h-3" />
                <span>ACP / CLI</span>
              </button>
              <button
                type="button"
                onClick={() => setSettingsTab('api')}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 transition cursor-pointer ${
                  settingsTab === 'api' ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <KeyRound className="w-3 h-3" />
                <span>API 接口</span>
              </button>
              <button
                type="button"
                onClick={() => setSettingsTab('external')}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 transition cursor-pointer ${
                  settingsTab === 'external' ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Plug className="w-3 h-3" />
                <span>外部接入</span>
              </button>
            </div>
            <button
              type="button"
              onClick={() => setShowSettings(false)}
              className="px-2 py-1 rounded-lg bg-white border border-slate-200 hover:bg-slate-100 text-slate-600 text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
            >
              <ArrowLeft className="w-3 h-3" />
              <span>返回对话</span>
            </button>
          </div>

          {settingsTab === 'cli' && (
            <div className="space-y-2.5">
              <p className="text-[11px] text-slate-500 leading-relaxed">
                优先直连本机 ACP 常驻会话（零冷启动、实时切换模式与模型、支持工具权限交互）或 CLI Agent，免 API Key 自动挂载 31 个 MCP 仿真工具。
              </p>
              <div className="space-y-2">
                {!cliInfo && !acpAgentsRes && (
                  <div className="p-3 rounded-xl bg-white border border-slate-200/80 text-[11px] text-slate-500 flex items-center gap-2">
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-600" />
                    <span>正在探测本机 ACP / CLI Agent…</span>
                  </div>
                )}
                {agentCatalog.map((agent) => {
                  const active = connMode === 'cli' && selectedCli === agent.id;
                  return (
                    <div
                      key={agent.id}
                      className={`p-3 rounded-xl border transition space-y-2 ${
                        active
                          ? agent.acp_supported
                            ? 'bg-blue-50/60 border-blue-300'
                            : 'bg-emerald-50/70 border-emerald-300'
                          : 'bg-white border-slate-200/80'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            <span
                              className={`w-2 h-2 rounded-full shrink-0 ${
                                agent.installed
                                  ? agent.acp_supported
                                    ? 'bg-blue-500'
                                    : 'bg-emerald-500'
                                  : 'bg-slate-300'
                              }`}
                            />
                            <span className="font-semibold text-slate-900 truncate">{agent.name}</span>
                            {agent.acp_supported ? (
                              <span className="px-1.5 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200/80 text-[9.5px] font-semibold shrink-0">
                                ACP 常驻
                              </span>
                            ) : agent.installed ? (
                              <span className="px-1.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200/80 text-[9.5px] font-semibold shrink-0">
                                CLI
                              </span>
                            ) : null}
                            {agent.custom && (
                              <span className="px-1.5 py-0.5 rounded-full bg-slate-100 text-slate-600 border border-slate-200 text-[9.5px] font-medium shrink-0">
                                自定义
                              </span>
                            )}
                            <span className="text-[10px] font-mono-num text-slate-400 truncate">
                              {agent.installed ? agent.version || agent.binary : '未安装'}
                            </span>
                          </div>
                          <div className="text-[10.5px] text-slate-500 mt-0.5 leading-snug">
                            {agent.installed ? agent.description : `安装提示：${agent.install_hint}`}
                          </div>
                          {agent.custom && agent.command && agent.command.length > 0 && (
                            <div className="text-[10px] font-mono text-slate-400 mt-0.5 truncate">
                              命令：{agent.command.join(' ')}
                            </div>
                          )}
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          {agent.installed && (
                            <button
                              type="button"
                              onClick={() => handleOpenAgentTerminal(agent.id)}
                              title={`在终端打开 ${agent.name} TUI`}
                              className="px-2 py-1 rounded-lg bg-slate-100 hover:bg-blue-50 text-slate-600 hover:text-blue-700 text-[10.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer"
                            >
                              <Terminal className="w-3 h-3" />
                              <span>TUI</span>
                            </button>
                          )}
                          <button
                            type="button"
                            disabled={!agent.installed}
                            onClick={() => {
                              handleSelectAgent(agent.id);
                              setTestMsg(
                                agent.acp_supported
                                  ? `已切换为 ${agent.name}（ACP 常驻多轮会话）`
                                  : `已切换为本机 ${agent.name}（CLI 免 API Key）`,
                              );
                            }}
                            className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold shrink-0 transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                              active
                                ? agent.acp_supported
                                  ? 'bg-[#0071E3] text-white'
                                  : 'bg-emerald-600 text-white'
                                : 'bg-slate-100 hover:bg-blue-50 hover:text-blue-700 text-slate-700'
                            }`}
                          >
                            {active ? '使用中' : '启用'}
                          </button>
                          {agent.custom && (
                            <button
                              type="button"
                              disabled={deletingCustomId === agent.id}
                              onClick={() => void handleDeleteCustomAcp(agent.id)}
                              title="移除此自定义 Agent"
                              className="p-1 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition cursor-pointer disabled:opacity-40"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Collapsible Custom ACP Agent Registration */}
              <div className="rounded-xl bg-white border border-slate-200/80 overflow-hidden">
                <button
                  type="button"
                  onClick={() => {
                    setShowCustomAcpForm((v) => !v);
                    setCustomAcpError(null);
                  }}
                  className="w-full px-3 py-2 flex items-center justify-between text-[11px] font-semibold text-slate-700 hover:bg-slate-50 transition cursor-pointer"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Plus className="w-3.5 h-3.5 text-[#0071E3]" />
                    <span>+ 注册自定义 ACP Agent</span>
                  </span>
                  {showCustomAcpForm ? (
                    <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
                  )}
                </button>
                {showCustomAcpForm && (
                  <form
                    onSubmit={handleRegisterCustomAcp}
                    className="p-3 pt-2 border-t border-slate-100 space-y-2.5 bg-slate-50/40"
                  >
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="text-[10px] font-medium text-slate-500 block mb-1">ID</label>
                        <input
                          value={customAcpId}
                          onChange={(e) => setCustomAcpId(e.target.value)}
                          placeholder="如 my-agent"
                          className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-mono-num focus:outline-none focus:border-blue-400"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] font-medium text-slate-500 block mb-1">名称</label>
                        <input
                          value={customAcpName}
                          onChange={(e) => setCustomAcpName(e.target.value)}
                          placeholder="如 My ACP Agent"
                          className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs focus:outline-none focus:border-blue-400"
                        />
                      </div>
                    </div>
                    <div>
                      <label className="text-[10px] font-medium text-slate-500 block mb-1">
                        启动命令（空格分隔参数，支持可执行文件路径）
                      </label>
                      <input
                        value={customAcpCommand}
                        onChange={(e) => setCustomAcpCommand(e.target.value)}
                        placeholder="my-agent --acp"
                        className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-mono-num focus:outline-none focus:border-blue-400"
                      />
                    </div>
                    <div>
                      <label className="text-[10px] font-medium text-slate-500 block mb-1">说明（可选）</label>
                      <input
                        value={customAcpDesc}
                        onChange={(e) => setCustomAcpDesc(e.target.value)}
                        placeholder="用途简介"
                        className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs focus:outline-none focus:border-blue-400"
                      />
                    </div>
                    {customAcpError && (
                      <div className="text-[11px] text-rose-600 font-medium">{customAcpError}</div>
                    )}
                    <div className="flex items-center gap-2 pt-0.5">
                      <button
                        type="submit"
                        disabled={savingCustomAcp}
                        className="px-3 py-1.5 rounded-lg bg-[#0071E3] hover:bg-blue-700 disabled:opacity-50 text-white text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer"
                      >
                        {savingCustomAcp && <Loader2 className="w-3 h-3 animate-spin" />}
                        <span>注册并刷新</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setShowCustomAcpForm(false);
                          setCustomAcpError(null);
                        }}
                        className="px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 hover:bg-slate-100 text-slate-600 text-[11px] font-medium cursor-pointer"
                      >
                        取消
                      </button>
                    </div>
                  </form>
                )}
              </div>

              {testMsg && <div className="text-[11px] text-emerald-700 font-medium">{testMsg}</div>}
            </div>
          )}

          {settingsTab === 'external' && cliInfo?.integrations && (
            <div className="space-y-2.5">
              <p className="text-[11px] text-slate-500 leading-relaxed">
                将外部客户端（<b>Orca / Sharkode / Magpie / Cursor / Claude Desktop</b>）接入当前 3D 仿真台与 RL / Sim2Real MCP 工具集：
              </p>
              <div className="space-y-2">
                {cliInfo.integrations.external_apps.map((app) => (
                  <div key={app.id} className="p-2.5 rounded-xl bg-white border border-slate-200/80 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-800 text-[11px] flex items-center gap-1.5">
                        <span
                          className={`w-1.5 h-1.5 rounded-full ${app.detected ? 'bg-emerald-500' : 'bg-slate-300'}`}
                        />
                        {app.name}
                      </span>
                      <button
                        type="button"
                        onClick={() => copySnippet(app.id, app.command)}
                        className="px-2 py-0.5 rounded-md bg-slate-100 hover:bg-slate-200 text-slate-700 text-[10px] font-medium inline-flex items-center gap-1 cursor-pointer shrink-0"
                      >
                        {copiedKey === app.id ? (
                          <ClipboardCheck className="w-3 h-3 text-emerald-600" />
                        ) : (
                          <Clipboard className="w-3 h-3" />
                        )}
                        <span>{copiedKey === app.id ? '已复制' : '复制命令'}</span>
                      </button>
                    </div>
                    <div className="text-[10.5px] text-slate-500">{app.detail}</div>
                    <pre className="text-[10px] bg-slate-900 text-slate-100 rounded-lg px-2.5 py-2 overflow-x-auto font-mono whitespace-pre-wrap break-all">
                      {app.command}
                    </pre>
                  </div>
                ))}
              </div>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-[10.5px] font-semibold text-slate-600">通用 MCP JSON 配置</span>
                  <button
                    type="button"
                    onClick={() => copySnippet('mcp-json', cliInfo.integrations.mcp_config_json)}
                    className="px-2 py-0.5 rounded-md bg-blue-50 hover:bg-blue-100 text-blue-700 text-[10px] font-medium inline-flex items-center gap-1 cursor-pointer"
                  >
                    {copiedKey === 'mcp-json' ? <ClipboardCheck className="w-3 h-3" /> : <Clipboard className="w-3 h-3" />}
                    <span>{copiedKey === 'mcp-json' ? '已复制 JSON' : '复制 MCP JSON'}</span>
                  </button>
                </div>
                <pre className="text-[10px] bg-slate-950 text-slate-100 rounded-xl p-2.5 overflow-x-auto font-mono leading-relaxed max-h-48">
                  {cliInfo.integrations.mcp_config_json}
                </pre>
              </div>
            </div>
          )}

          {settingsTab === 'api' && (
            <form onSubmit={saveConfig} className="space-y-3 rounded-2xl bg-white border border-slate-200/80 p-3.5">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-800 flex items-center gap-1.5">
                  <KeyRound className="w-3.5 h-3.5 text-blue-600" />
                  OpenAI 兼容 API 设置
                </span>
                {connMode === 'cli' && (
                  <button
                    type="button"
                    onClick={() => setConnMode('api')}
                    className="px-2 py-0.5 rounded-lg bg-blue-50 text-blue-700 text-[10px] font-semibold cursor-pointer"
                  >
                    切回 API 模式
                  </button>
                )}
              </div>

              <div className="space-y-1">
                <div className="text-[10px] font-medium text-slate-500">快捷预设</div>
                <div className="flex flex-wrap gap-1.5">
                  {LLM_PRESETS.map((preset) => {
                    const isActive =
                      provider === preset.provider &&
                      (preset.provider === 'custom' || baseUrl.trim() === preset.baseUrl);
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => {
                          setProvider(preset.provider);
                          if (preset.provider === 'custom') {
                            if (!baseUrl.startsWith('https://')) setBaseUrl('https://');
                          } else {
                            setBaseUrl(preset.baseUrl);
                            setModelName(preset.model);
                          }
                          setTestMsg(null);
                        }}
                        className={`px-2 py-1 rounded-lg border text-[11px] font-medium transition cursor-pointer ${
                          isActive
                            ? 'bg-blue-600 text-white border-blue-600'
                            : 'bg-white hover:bg-blue-50 text-slate-700 hover:text-blue-700 border-slate-200'
                        }`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[10px] font-medium text-slate-500 block mb-1">模型渠道</label>
                  <select
                    value={provider}
                    onChange={(e) => {
                      const p = e.target.value;
                      setProvider(p);
                      if (p === 'deepseek') {
                        setBaseUrl('https://api.deepseek.com/v1');
                        setModelName('deepseek-chat');
                      } else if (p === 'deepseek_reasoner') {
                        setBaseUrl('https://api.deepseek.com/v1');
                        setModelName('deepseek-reasoner');
                      } else if (p === 'local_deepseek') {
                        setBaseUrl(gateway?.base_url || 'http://127.0.0.1:3425/v1');
                        setModelName(gateway?.recommended_model || 'local-model');
                      } else if (p === 'openai') {
                        setBaseUrl('https://api.openai.com/v1');
                        setModelName('gpt-4o-mini');
                      } else if (p === 'openrouter') {
                        setBaseUrl('https://openrouter.ai/api/v1');
                        setModelName('deepseek/deepseek-chat');
                      } else if (p === 'ollama') {
                        setBaseUrl('http://127.0.0.1:11434/v1');
                        setModelName('qwen2.5:14b');
                      } else if (p === 'vllm') {
                        setBaseUrl('http://127.0.0.1:8000/v1');
                        setModelName('Qwen/Qwen2.5-14B-Instruct');
                      }
                    }}
                    className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs"
                  >
                    <option value="deepseek">DeepSeek API (deepseek-chat)</option>
                    <option value="deepseek_reasoner">DeepSeek Reasoner (R1)</option>
                    <option value="openai">OpenAI API (Compatible)</option>
                    <option value="openrouter">OpenRouter (Multi-Model)</option>
                    <option value="ollama">Ollama 本机 (11434)</option>
                    <option value="vllm">vLLM 本机 (8000)</option>
                    <option value="local_deepseek">本机模型网关 (127.0.0.1:3425)</option>
                    <option value="custom">自定义 HTTPS 端点</option>
                  </select>
                </div>
                <div>
                  <label className="text-[10px] font-medium text-slate-500 block mb-1">模型名</label>
                  <input
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    placeholder="如 deepseek-chat / qwen2.5:14b"
                    className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-mono-num"
                  />
                </div>
              </div>

              <div>
                <label className="text-[10px] font-medium text-slate-500 block mb-1">Base URL</label>
                <input
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="https://api.openai.com/v1"
                  className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-mono-num"
                />
              </div>

              {provider !== 'local_deepseek' && (
                <div>
                  <label className="text-[10px] font-medium text-slate-500 block mb-1">
                    {provider === 'ollama' || provider === 'vllm'
                      ? 'API Key（本机服务默认可留空）'
                      : `API Key（本机 0600 权限保存，${config?.configured ? `已配置 ${config.masked_key}` : '未配置'}）`}
                  </label>
                  <input
                    type="password"
                    value={apiKeyInput}
                    onChange={(e) => setApiKeyInput(e.target.value)}
                    placeholder={provider === 'ollama' || provider === 'vllm' ? '可留空' : 'sk-...'}
                    className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-mono-num"
                  />
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <button
                  type="submit"
                  disabled={savingCfg}
                  className="px-3 py-1.5 rounded-lg bg-[#0071E3] hover:bg-blue-700 text-white text-xs font-semibold cursor-pointer"
                >
                  保存并启用 API
                </button>
                <button
                  type="button"
                  onClick={runConnTest}
                  className="px-3 py-1.5 rounded-lg bg-white border border-slate-200 hover:bg-slate-100 text-slate-700 text-xs font-medium cursor-pointer"
                >
                  测试连通性
                </button>
                {gateway?.available && (
                  <button
                    type="button"
                    onClick={connectLocalGateway}
                    className="px-2.5 py-1.5 rounded-lg bg-emerald-50 text-emerald-700 border border-emerald-200 hover:bg-emerald-100 text-xs font-medium cursor-pointer"
                  >
                    用本机网关
                  </button>
                )}
              </div>
              {testMsg && <div className="text-[11px] text-blue-700 font-medium">{testMsg}</div>}
            </form>
          )}
        </div>
      ) : (
        <>
          {/* Message Stream */}
          <div className="flex-1 overflow-y-auto p-3.5 space-y-3 bg-gradient-to-b from-white to-[#F6F8FB]/60">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex flex-col gap-2 ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
              >
                {/* Live Thinking Status Line */}
                {msg.role === 'assistant' && msg.streaming && msg.thinkingText && (
                  <div className="w-full px-2.5 py-1.5 rounded-xl bg-blue-50/70 border border-blue-100 text-[11px] text-blue-700 flex items-start gap-2">
                    <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 mt-0.5" />
                    <span className="line-clamp-2 break-words">{msg.thinkingText}</span>
                  </div>
                )}

                {/* ACP Plan Checklist */}
                {msg.planEntries && msg.planEntries.length > 0 && (
                  <div className="w-full rounded-xl bg-slate-50/90 border border-slate-200/80 px-2.5 py-2 space-y-1">
                    <div className="text-[10px] font-semibold text-slate-500 flex items-center gap-1">
                      <ListChecks className="w-3 h-3 text-blue-600" />
                      <span>执行计划</span>
                    </div>
                    <div className="space-y-1">
                      {msg.planEntries.map((entry, ei) => {
                        const st = String(entry.status || '').toLowerCase();
                        const label = entry.content || entry.title || entry.text || '';
                        if (!label) return null;
                        return (
                          <div key={ei} className="flex items-start gap-1.5 text-[11px] text-slate-700 leading-snug">
                            {st === 'completed' || st === 'done' ? (
                              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0 mt-0.5" />
                            ) : st === 'in_progress' || st === 'running' ? (
                              <Loader2 className="w-3.5 h-3.5 text-blue-600 animate-spin shrink-0 mt-0.5" />
                            ) : (
                              <Circle className="w-3 h-3 text-slate-300 shrink-0 mt-0.5" />
                            )}
                            <span className={st === 'completed' || st === 'done' ? 'text-slate-500 line-through' : ''}>
                              {label}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Interactive ACP Permission Approval Cards */}
                {msg.permissionRequests && msg.permissionRequests.length > 0 && (
                  <div className="w-full space-y-2">
                    {msg.permissionRequests.map((perm) => {
                      const toolTitle =
                        perm.tool_call?.title || perm.tool_call?.kind || perm.tool_call?.toolCallId || '工具执行请求';
                      const rawInput = perm.tool_call?.rawInput;
                      const hasArgs = Boolean(rawInput && Object.keys(rawInput).length > 0);
                      const isResolving = Boolean(resolvingPerms[perm.request_id]);

                      if (perm.resolved) {
                        const isRejected =
                          perm.chosen_label?.includes('拒绝') || perm.chosen_label?.includes('失败');
                        return (
                          <div
                            key={perm.request_id}
                            className={`w-full rounded-xl border px-3 py-2 flex items-center justify-between gap-2 text-[11px] ${
                              isRejected
                                ? 'bg-slate-50 border-slate-200 text-slate-600'
                                : 'bg-emerald-50/70 border-emerald-200/80 text-emerald-800'
                            }`}
                          >
                            <div className="flex items-center gap-1.5 min-w-0">
                              {isRejected ? (
                                <X className="w-3.5 h-3.5 text-rose-500 shrink-0" />
                              ) : (
                                <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                              )}
                              <span className="font-medium truncate">{toolTitle}</span>
                            </div>
                            <span className="px-2 py-0.5 rounded-full bg-white/90 border border-slate-200/80 text-[10px] font-semibold shrink-0">
                              {perm.chosen_label || '已处理'}
                            </span>
                          </div>
                        );
                      }

                      const autoOptionId = pickAutoApproveOptionId(perm.options);
                      return (
                        <div
                          key={perm.request_id}
                          className="w-full rounded-2xl bg-amber-50/85 border border-amber-300/80 p-3 shadow-2xs space-y-2"
                        >
                          <div className="flex items-start gap-2">
                            <div className="w-6 h-6 rounded-lg bg-amber-500/15 text-amber-700 flex items-center justify-center shrink-0 mt-0.5">
                              <ShieldAlert className="w-3.5 h-3.5" />
                            </div>
                            <div className="min-w-0 flex-1">
                              <div className="text-[11px] font-bold text-amber-950 flex items-center gap-1.5 flex-wrap">
                                <span>需要权限确认</span>
                                {perm.tool_call?.kind && (
                                  <span className="px-1.5 py-0.5 rounded bg-amber-100/90 text-amber-800 text-[9.5px] font-mono-num">
                                    {perm.tool_call.kind}
                                  </span>
                                )}
                              </div>
                              <div className="text-xs font-semibold text-slate-900 mt-0.5 break-words">
                                {toolTitle}
                              </div>
                            </div>
                          </div>

                          {hasArgs && (
                            <pre className="text-[10px] font-mono bg-white/90 border border-amber-200/80 rounded-xl px-2.5 py-1.5 text-slate-700 max-h-24 overflow-auto whitespace-pre-wrap break-all">
                              {JSON.stringify(rawInput, null, 2)}
                            </pre>
                          )}

                          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                            {perm.options.map((opt) => {
                              const kindL = String(opt.kind || '').toLowerCase();
                              const isRejectOpt = kindL.includes('reject');
                              const isAllowAlways = kindL === 'allow_always';
                              return (
                                <button
                                  key={opt.optionId}
                                  type="button"
                                  disabled={isResolving}
                                  onClick={() =>
                                    void handleRespondPermission(msg.id, perm, {
                                      optionId: opt.optionId,
                                      cancelled: false,
                                      allowSession: isAllowAlways,
                                      label: opt.name || opt.optionId,
                                    })
                                  }
                                  className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer disabled:opacity-50 inline-flex items-center gap-1 ${
                                    isRejectOpt
                                      ? 'bg-white border border-rose-200 text-rose-700 hover:bg-rose-50'
                                      : 'bg-[#0071E3] hover:bg-blue-700 text-white'
                                  }`}
                                >
                                  {!isRejectOpt && <Check className="w-3 h-3" />}
                                  <span>{opt.name || opt.optionId}</span>
                                </button>
                              );
                            })}
                            <button
                              type="button"
                              disabled={isResolving || !autoOptionId}
                              onClick={() =>
                                void handleRespondPermission(msg.id, perm, {
                                  optionId: autoOptionId,
                                  cancelled: false,
                                  allowSession: true,
                                  label: '本会话自动允许',
                                })
                              }
                              className="px-2.5 py-1 rounded-lg bg-blue-50 hover:bg-blue-100 border border-blue-200/80 text-blue-700 text-[11px] font-semibold transition cursor-pointer disabled:opacity-50"
                            >
                              本会话自动允许
                            </button>
                            <button
                              type="button"
                              disabled={isResolving}
                              onClick={() =>
                                void handleRespondPermission(msg.id, perm, {
                                  optionId: null,
                                  cancelled: true,
                                  allowSession: false,
                                  label: '已拒绝',
                                })
                              }
                              className="px-2.5 py-1 rounded-lg bg-white hover:bg-rose-50 border border-slate-200 hover:border-rose-200 text-slate-600 hover:text-rose-700 text-[11px] font-medium transition cursor-pointer disabled:opacity-50"
                            >
                              拒绝
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Click-to-Expand Tool Call Badges */}
                {msg.toolCalls && msg.toolCalls.length > 0 && (
                  <div className="w-full space-y-1.5">
                    {msg.toolCalls.map((tc, i) => {
                      const tKey = `${msg.id}-${tc.id || i}`;
                      const expanded = Boolean(expandedTools[tKey]);
                      const hasDetails =
                        (tc.arguments && Object.keys(tc.arguments).length > 0) ||
                        tc.result !== undefined;
                      const formattedPayload = expanded
                        ? JSON.stringify(
                            {
                              ...(tc.arguments && Object.keys(tc.arguments).length > 0
                                ? { arguments: tc.arguments }
                                : {}),
                              ...(tc.result !== undefined ? { result: tc.result } : {}),
                            },
                            null,
                            2,
                          )
                        : '';
                      return (
                        <div
                          key={tKey}
                          className="rounded-xl bg-slate-50 border border-slate-200/80 overflow-hidden text-[11px]"
                        >
                          <button
                            type="button"
                            onClick={() => hasDetails && toggleToolExpand(tKey)}
                            className={`w-full px-2.5 py-1.5 flex items-center justify-between gap-2 text-left transition ${
                              hasDetails ? 'hover:bg-slate-100/80 cursor-pointer' : 'cursor-default'
                            }`}
                          >
                            <div className="flex items-center gap-1.5 min-w-0">
                              {hasDetails ? (
                                expanded ? (
                                  <ChevronDown className="w-3 h-3 text-slate-400 shrink-0" />
                                ) : (
                                  <ChevronRight className="w-3 h-3 text-slate-400 shrink-0" />
                                )
                              ) : null}
                              {tc.status === 'running' ? (
                                <Loader2 className="w-3.5 h-3.5 text-blue-600 animate-spin shrink-0" />
                              ) : tc.status === 'error' ? (
                                <AlertCircle className="w-3.5 h-3.5 text-rose-600 shrink-0" />
                              ) : (
                                <Wrench className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                              )}
                              <span className="font-mono-num font-semibold text-slate-800 truncate">
                                {tc.name}
                              </span>
                              {tc.arguments && Object.keys(tc.arguments).length > 0 && (
                                <span className="text-slate-400 font-mono-num truncate text-[10px]">
                                  {JSON.stringify(tc.arguments)}
                                </span>
                              )}
                            </div>
                            {tc.status === 'done' && (
                              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                            )}
                          </button>

                          {expanded && formattedPayload && (
                            <div className="border-t border-slate-200/70 bg-slate-950 text-slate-100 p-2.5 space-y-1.5">
                              <div className="flex items-center justify-between text-[10px] text-slate-400">
                                <span>工具调用与返回 JSON</span>
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    copySnippet(tKey, formattedPayload);
                                  }}
                                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
                                >
                                  {copiedKey === tKey ? (
                                    <ClipboardCheck className="w-3 h-3 text-emerald-400" />
                                  ) : (
                                    <Clipboard className="w-3 h-3" />
                                  )}
                                  <span>{copiedKey === tKey ? '已复制' : '复制'}</span>
                                </button>
                              </div>
                              <pre className="text-[10px] font-mono leading-relaxed overflow-x-auto max-h-48 whitespace-pre-wrap break-all">
                                {formattedPayload}
                              </pre>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Rich Interactive Research Cards (Sim2Real, DR Sweep, Filmstrip, RL Plan/Compare, Audit) */}
                {msg.richCards && msg.richCards.length > 0 && (
                  <div className="w-full space-y-2">
                    {msg.richCards.map((card) => (
                      <CopilotRichCard
                        key={card.id}
                        card={card}
                        callbacks={{
                          onNavigateTab,
                          onOpenSim2Real,
                          onSendPrompt: (p) => void sendMessage(p),
                        }}
                      />
                    ))}
                  </div>
                )}

                {/* Inline A/B Comparison Cards */}
                {msg.comparisonCards &&
                  msg.comparisonCards.map((card, idx) => {
                    const labelA = card.label_a ?? card.variant_a?.label ?? '方案 A';
                    const labelB = card.label_b ?? card.variant_b?.label ?? '方案 B';
                    const metricsA = card.metrics_a ?? card.variant_a?.metrics ?? {};
                    const metricsB = card.metrics_b ?? card.variant_b?.metrics ?? {};
                    const curvesA = card.curves_a ?? card.variant_a?.curves;
                    const curvesB = card.curves_b ?? card.variant_b?.curves;
                    const chartPts =
                      curvesA?.t && curvesA.t.length > 2
                        ? curvesA.t.map((tVal, ci) => ({
                            t: tVal,
                            a: curvesA.base_z?.[ci],
                            b: curvesB?.base_z?.[ci],
                          }))
                        : [];

                    return (
                      <div
                        key={idx}
                        className="w-full rounded-2xl bg-white border border-blue-200/80 p-3 shadow-2xs space-y-2.5"
                      >
                        <div>
                          <div className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                            <Zap className="w-3.5 h-3.5 text-blue-600" />
                            {card.title || '真实物理对照实验结果'}
                          </div>
                          {(card.subtitle || card.description) && (
                            <div className="text-[10px] text-slate-500 mt-0.5">
                              {card.subtitle || card.description}
                            </div>
                          )}
                        </div>

                        {card.rows && card.rows.length > 0 ? (
                          <div className="rounded-xl border border-slate-200/70 overflow-hidden text-[10px]">
                            <div className="grid grid-cols-3 bg-slate-50 px-2.5 py-1 font-bold text-slate-600">
                              <span>核心指标</span>
                              <span className="text-amber-700 truncate">{labelA}</span>
                              <span className="text-blue-700 truncate">{labelB}</span>
                            </div>
                            {card.rows.slice(0, 6).map((row) => (
                              <div
                                key={row.key}
                                className={`grid grid-cols-3 px-2.5 py-1 border-t border-slate-100 ${
                                  row.primary ? 'bg-blue-50/40 font-semibold' : ''
                                }`}
                              >
                                <span className="text-slate-600 truncate">{row.label}</span>
                                <span className="font-mono-num text-slate-800">
                                  {typeof row.a === 'boolean'
                                    ? row.a
                                      ? '✓ 稳定'
                                      : '✕ 倒地'
                                    : `${row.a}${row.unit ?? ''}`}
                                </span>
                                <span className="font-mono-num text-slate-800">
                                  {typeof row.b === 'boolean'
                                    ? row.b
                                      ? '✓ 稳定'
                                      : '✕ 倒地'
                                    : `${row.b}${row.unit ?? ''}`}
                                </span>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <div className="grid grid-cols-2 gap-2">
                            {[
                              { lbl: labelA, m: metricsA, tone: 'border-amber-200 bg-amber-50/40', dot: 'bg-amber-500' },
                              { lbl: labelB, m: metricsB, tone: 'border-blue-200 bg-blue-50/40', dot: 'bg-blue-600' },
                            ].map(({ lbl, m, tone, dot }, vi) => (
                              <div key={vi} className={`rounded-xl border p-2 ${tone} space-y-1`}>
                                <div className="text-[11px] font-bold text-slate-800 flex items-center gap-1.5">
                                  <span className={`w-2 h-2 rounded-full ${dot}`} />
                                  {lbl}
                                </div>
                                {Object.entries(m)
                                  .slice(0, 4)
                                  .map(([k, val]) => (
                                    <div key={k} className="flex justify-between text-[10px]">
                                      <span className="text-slate-500">{k}</span>
                                      <span className="font-mono-num font-semibold text-slate-800">
                                        {typeof val === 'number' ? val.toFixed(2) : String(val)}
                                      </span>
                                    </div>
                                  ))}
                              </div>
                            ))}
                          </div>
                        )}

                        {chartPts.length > 2 && (
                          <MiniChart
                            title="质心高度对比"
                            unit="m"
                            labelA={labelA}
                            labelB={labelB}
                            points={chartPts}
                            height={92}
                          />
                        )}
                        {(card.winner_note || card.engineering_takeaway || card.takeaway) && (
                          <div className="text-[11px] text-slate-700 bg-slate-50 rounded-lg px-2.5 py-1.5 leading-relaxed">
                            {card.winner_note || card.engineering_takeaway || card.takeaway}
                          </div>
                        )}
                      </div>
                    );
                  })}

                {/* Text bubble */}
                {(msg.content || msg.streaming) && (
                  <div
                    className={`max-w-[94%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed ${
                      msg.role === 'user'
                        ? 'bg-[#0071E3] text-white rounded-br-md shadow-xs whitespace-pre-wrap'
                        : 'bg-slate-100/90 text-slate-800 rounded-bl-md border border-slate-200/60'
                    }`}
                  >
                    {msg.content ? (
                      msg.role === 'assistant' ? (
                        <MarkdownBody text={msg.content} />
                      ) : (
                        msg.content
                      )
                    ) : (
                      <span className="inline-flex items-center gap-1.5 text-slate-500">
                        <Bot className="w-3.5 h-3.5 animate-pulse" />
                        {msg.thinkingText || '正在思考并调度仿真器工具…'}
                      </span>
                    )}
                    {msg.streaming && msg.content && (
                      <span className="inline-block w-1.5 h-3.5 bg-blue-600 ml-0.5 align-middle animate-pulse" />
                    )}
                  </div>
                )}
              </div>
            ))}
            <div ref={listEndRef} />
          </div>

          {/* Concise Starter Chips (only before first user turn) */}
          {!compact && messages.length <= 1 && (
            <div className="px-3 py-2 border-t border-[var(--ide-border)] bg-[var(--ide-panel)]/50 flex flex-wrap gap-1.5 shrink-0">
              {quickPrompts.slice(0, 3).map((q) => (
                <button
                  key={q}
                  type="button"
                  disabled={busy}
                  onClick={() => void sendMessage(q)}
                  className="px-2.5 py-1 rounded-md bg-[var(--ide-surface)] hover:bg-[var(--ide-accent-soft)] border border-[var(--ide-border)] text-[11px] text-[var(--ide-ink-muted)] hover:text-[var(--ide-accent)] leading-snug text-left transition cursor-pointer"
                >
                  {q}
                </button>
              ))}
            </div>
          )}

          {/* Live ACP Session Config Bar (Mode / Model / Thought Level / Auto-Approve) */}
          {activeAcpSession && (
            <div className="px-3 py-1.5 border-t border-slate-100 bg-[#F8FAFC] space-y-1 shrink-0">
              <div className="flex items-center gap-1.5 flex-wrap">
                <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-blue-700 shrink-0">
                  <SlidersHorizontal className="w-3 h-3" />
                  <span>ACP</span>
                </span>
                {acpConfigControls.map((ctrl) => (
                  <label
                    key={ctrl.id}
                    className="inline-flex items-center gap-1 rounded-lg bg-white border border-slate-200/80 px-1.5 py-0.5 text-[10.5px] text-slate-600 max-w-full"
                  >
                    <span className="text-slate-400 shrink-0">{ctrl.label}</span>
                    <select
                      aria-label={`ACP ${ctrl.label}`}
                      value={ctrl.currentValue}
                      disabled={Boolean(updatingConfigId)}
                      onChange={(e) => void handleUpdateAcpConfig(ctrl.id, e.target.value)}
                      className="bg-transparent text-slate-800 font-medium text-[10.5px] max-w-[125px] truncate focus:outline-none cursor-pointer disabled:opacity-50"
                    >
                      {ctrl.options.map((o) => (
                        <option key={o.value} value={o.value}>
                          {o.name}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
                <button
                  type="button"
                  disabled={Boolean(updatingConfigId)}
                  onClick={() => void handleUpdateAcpConfig('auto_approve', !Boolean(activeAcpSession.auto_approve))}
                  title="开启后本会话不再弹出工具权限确认"
                  className={`px-2 py-0.5 rounded-lg border text-[10px] font-semibold transition cursor-pointer shrink-0 disabled:opacity-50 ${
                    activeAcpSession.auto_approve
                      ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
                      : 'bg-white border-slate-200 text-slate-500 hover:text-slate-800'
                  }`}
                >
                  {activeAcpSession.auto_approve ? '自动允许：开' : '自动允许：关'}
                </button>
                {updatingConfigId && <Loader2 className="w-3 h-3 animate-spin text-blue-600 shrink-0" />}
              </div>
              {acpConfigError && (
                <div className="text-[10px] text-rose-600 truncate">{acpConfigError}</div>
              )}
            </div>
          )}

          {/* Live @ Workspace Context Pills Strip */}
          {contextPills && contextPills.length > 0 && (
            <div className="px-2.5 py-1.5 border-t border-slate-100 bg-slate-50/80 flex flex-wrap items-center gap-1 shrink-0">
              {contextPills.map((pill) => (
                <span
                  key={pill.id}
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-blue-50 border border-blue-200/80 text-[10px] font-mono-num text-blue-700"
                >
                  <span className="truncate max-w-[160px]">{pill.label}</span>
                  {!pill.pinned && onRemoveContextPill && (
                    <button
                      type="button"
                      onClick={() => onRemoveContextPill(pill.id)}
                      aria-label={`移除上下文 ${pill.label}`}
                      className="hover:text-rose-600 cursor-pointer"
                    >
                      <X className="w-2.5 h-2.5" />
                    </button>
                  )}
                </span>
              ))}
            </div>
          )}

          {/* Auto-Sizing Multi-line Composer (Enter sends, Shift+Enter newline) */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void sendMessage();
            }}
            className="p-2.5 border-t border-slate-200/80 bg-white flex items-end gap-2 shrink-0"
          >
            <textarea
              ref={textareaRef}
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void sendMessage();
                }
              }}
              placeholder="输入科研指令（Enter 发送 · Shift+Enter 换行）"
              className="flex-1 min-w-0 resize-none bg-slate-100/80 focus:bg-white rounded-xl px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 border border-transparent focus:border-blue-400 outline-none transition leading-relaxed max-h-[120px]"
            />
            {busy ? (
              <button
                type="button"
                onClick={handleStopGeneration}
                title="停止生成"
                className="w-9 h-9 rounded-xl bg-rose-600 hover:bg-rose-700 text-white flex items-center justify-center transition shrink-0 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                title="发送 (Enter)"
                className="w-9 h-9 rounded-xl bg-[#0071E3] hover:bg-blue-700 disabled:bg-slate-200 text-white flex items-center justify-center transition shrink-0 cursor-pointer"
              >
                <Send className="w-3.5 h-3.5" />
              </button>
            )}
          </form>
        </>
      )}
    </div>
  );
};
