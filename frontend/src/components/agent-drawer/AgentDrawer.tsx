import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Cpu,
  RotateCcw,
  Send,
  Settings2,
  Sparkles,
  Square,
  Terminal,
  X,
} from 'lucide-react';
import { apiFetch, postJSON, streamSSE } from '@/api/client';
import {
  extractRichCardFromToolResult,
  normalizeCardType,
  normalizeToolName,
  parseToolResultObject,
} from '@/components/CopilotCards';
import type {
  ACPAgentInfo,
  ACPConfigOption,
  ACPPermissionOption,
  ACPPermissionRequest,
  ACPSessionInfo,
  CLIAgentProvidersResponse,
  ComparisonCardData,
  GatewayProbe,
  NLConfig,
  RichCardItem,
  ToolCallItem,
} from '@/types';
import {
  extractAcpConfigControls,
  mergeAgentCatalog,
  parseCommandArgs,
  upsertRichCard,
} from './acpUtils';
import { AgentConfigBar } from './AgentConfigBar';
import { AgentSettingsPanel } from './AgentSettingsPanel';
import { MessageItem } from './MessageItem';
import {
  DEFAULT_PROMPTS,
  TAB_LABELS,
  WELCOME_MESSAGE,
  type ACPAgentsResponse,
  type ACPPlanEntry,
  type AgentDrawerProps,
  type CopilotMessage,
} from './types';

export const AgentDrawer: React.FC<AgentDrawerProps> = ({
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
    if (selectAgentId) setSelectedCli(selectAgentId);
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
        merged.find((a) => a.installed && a.usable !== false && !a.deprecated && a.acp_supported)?.id ||
        acpRes?.default_agent_id ||
        cli?.default_agent_id ||
        merged.find((a) => a.installed && a.usable !== false && !a.deprecated)?.id ||
        merged.find((a) => a.installed)?.id ||
        null;

      if (!initializedAgentRef.current && preferredId) {
        initializedAgentRef.current = true;
        setSelectedCli(preferredId);
        if (!cfg.configured) setConnMode('cli');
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
    if (!showSettings) listEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, showSettings]);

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
  const installedAgents = useMemo(
    () => agentCatalog.filter((a) => a.installed && a.usable !== false && !a.deprecated),
    [agentCatalog],
  );
  const activeAgent = useMemo(
    () => agentCatalog.find((a) => a.id === selectedCli && a.installed) ?? null,
    [agentCatalog, selectedCli],
  );
  const defaultInstalledAgent = useMemo(
    () =>
      agentCatalog.find((a) => a.installed && a.usable !== false && !a.deprecated && a.acp_supported) ??
      agentCatalog.find((a) => a.installed && a.usable !== false && !a.deprecated) ??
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
    if (busy) handleStopGeneration();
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
      setLiveAcpSession({
        ...sess,
        models: res.models !== undefined ? res.models : sess.models,
        modes: res.modes !== undefined ? res.modes : sess.modes,
        config_options: Array.isArray(res.config_options) ? res.config_options : sess.config_options,
        auto_approve: typeof res.auto_approve === 'boolean' ? res.auto_approve : sess.auto_approve,
      });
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
        { id, name, command: argv, description: customAcpDesc.trim() },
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
      if (event === 'ping') {
        return;
      }
      if (event === 'meta') {
        if (useAcpRuntime && acpSessionRef.current) {
          setLiveAcpSession({
            ...acpSessionRef.current,
            config_options: Array.isArray(data.config_options)
              ? data.config_options
              : acpSessionRef.current.config_options,
            modes: data.modes !== undefined ? data.modes : acpSessionRef.current.modes,
            models: data.models !== undefined ? data.models : acpSessionRef.current.models,
          });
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
              if (!useAcpRuntime) return { ...m, thinkingText: rawThink.trim() };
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
          setLiveAcpSession({
            ...acpSessionRef.current,
            config_options: Array.isArray(data.config_options)
              ? data.config_options
              : acpSessionRef.current.config_options,
            modes: data.modes !== undefined ? data.modes : acpSessionRef.current.modes,
            models: data.models !== undefined ? data.models : acpSessionRef.current.models,
          });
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
            return { ...m, thinkingText: `正在调用 ${toolName}…`, toolCalls: nextTools };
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
          const normType = normalizeCardType(String(rawCard.card_type || data.card_type || ''));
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
      if (abortCtrlRef.current === abortCtrl) abortCtrlRef.current = null;
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, streaming: false, thinkingText: '' } : m)),
      );
      setBusy(false);
    }
  };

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
      {/* Streamlined 40px Agent Header */}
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

      {/* Subtle Live Workspace Context Bar */}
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

      {showSettings ? (
        <AgentSettingsPanel
          settingsTab={settingsTab}
          setSettingsTab={setSettingsTab}
          onCloseSettings={() => setShowSettings(false)}
          connMode={connMode}
          setConnMode={setConnMode}
          selectedCli={selectedCli}
          cliInfo={cliInfo}
          acpAgentsRes={acpAgentsRes}
          agentCatalog={agentCatalog}
          onSelectAgent={handleSelectAgent}
          onOpenAgentTerminal={handleOpenAgentTerminal}
          showCustomAcpForm={showCustomAcpForm}
          setShowCustomAcpForm={setShowCustomAcpForm}
          customAcpId={customAcpId}
          setCustomAcpId={setCustomAcpId}
          customAcpName={customAcpName}
          setCustomAcpName={setCustomAcpName}
          customAcpCommand={customAcpCommand}
          setCustomAcpCommand={setCustomAcpCommand}
          customAcpDesc={customAcpDesc}
          setCustomAcpDesc={setCustomAcpDesc}
          savingCustomAcp={savingCustomAcp}
          customAcpError={customAcpError}
          setCustomAcpError={setCustomAcpError}
          deletingCustomId={deletingCustomId}
          onRegisterCustomAcp={(e) => void handleRegisterCustomAcp(e)}
          onDeleteCustomAcp={(id) => void handleDeleteCustomAcp(id)}
          copiedKey={copiedKey}
          onCopySnippet={copySnippet}
          config={config}
          gateway={gateway}
          provider={provider}
          setProvider={setProvider}
          baseUrl={baseUrl}
          setBaseUrl={setBaseUrl}
          modelName={modelName}
          setModelName={setModelName}
          apiKeyInput={apiKeyInput}
          setApiKeyInput={setApiKeyInput}
          testMsg={testMsg}
          setTestMsg={setTestMsg}
          savingCfg={savingCfg}
          onSaveConfig={(e) => void saveConfig(e)}
          onRunConnTest={() => void runConnTest()}
          onConnectLocalGateway={() => void connectLocalGateway()}
        />
      ) : (
        <>
          <div className="flex-1 overflow-y-auto p-3.5 space-y-3 bg-gradient-to-b from-white to-[#F6F8FB]/60">
            {messages.map((msg) => (
              <MessageItem
                key={msg.id}
                message={msg}
                expandedTools={expandedTools}
                resolvingPerms={resolvingPerms}
                copiedKey={copiedKey}
                onToggleToolExpand={toggleToolExpand}
                onCopySnippet={copySnippet}
                onRespondPermission={(msgId, perm, choice) => void handleRespondPermission(msgId, perm, choice)}
                onNavigateTab={onNavigateTab}
                onOpenSim2Real={onOpenSim2Real}
                onSendPrompt={(p) => void sendMessage(p)}
              />
            ))}
            <div ref={listEndRef} />
          </div>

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

          {activeAcpSession && (
            <AgentConfigBar
              session={activeAcpSession}
              controls={acpConfigControls}
              updatingConfigId={updatingConfigId}
              configError={acpConfigError}
              onUpdateConfig={(id, val) => void handleUpdateAcpConfig(id, val)}
            />
          )}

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
