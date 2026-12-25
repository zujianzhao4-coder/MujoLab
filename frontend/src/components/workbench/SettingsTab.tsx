import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Bot,
  Boxes,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  FileJson,
  Keyboard,
  Loader2,
  Play,
  Plug,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Server,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  Webhook,
  Wrench,
  XCircle,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type {
  ComputeTarget,
  GatewayProbe,
  IntegrationsManifest,
  ModelSpec,
  NLConfig,
  SettingFieldSpec,
  SettingsSectionId,
  SettingsSnapshot,
} from '@/types';

interface SettingsTabProps {
  snapshot: SettingsSnapshot | null;
  loading: boolean;
  initialSection?: SettingsSectionId;
  initialMode?: 'form' | 'json';
  models: ModelSpec[];
  computeTargets: ComputeTarget[];
  onPatchSettings: (patch: Record<string, unknown>, opts?: { applyToSim?: boolean }) => Promise<SettingsSnapshot | null>;
  onReplaceRawSettings: (rawJson: string) => Promise<SettingsSnapshot | null>;
  onResetSettings: (opts?: { section?: SettingsSectionId; keys?: string[] }) => Promise<SettingsSnapshot | null>;
  onApplySimDefaults: () => Promise<void>;
  onRefreshComputeTargets: () => Promise<void>;
  onToast: (msg: string) => void;
}

const SECTION_ICONS: Record<SettingsSectionId, React.ComponentType<{ className?: string }>> = {
  workbench: SlidersHorizontal,
  simulation: Boxes,
  agent: Bot,
  training: Cpu,
  sim2real: ShieldCheck,
  integrations: Plug,
  keybindings: Keyboard,
};

const LLM_PROVIDER_PRESETS = [
  { id: 'deepseek', label: 'DeepSeek API', base_url: 'https://api.deepseek.com/v1', model: 'deepseek-chat' },
  { id: 'local_deepseek', label: '本机推理网关 (3425)', base_url: 'http://127.0.0.1:3425/v1', model: 'auto' },
  { id: 'ollama', label: 'Ollama 本机 (11434)', base_url: 'http://127.0.0.1:11434/v1', model: 'qwen2.5:14b' },
  { id: 'openai', label: 'OpenAI 兼容接口', base_url: 'https://api.openai.com/v1', model: 'gpt-4o-mini' },
];

function getValueByDottedKey(root: Record<string, any> | undefined, dottedKey: string): unknown {
  if (!root) return undefined;
  const [sec, leaf] = dottedKey.split('.', 2);
  return root[sec]?.[leaf];
}

function formatKeyChord(e: React.KeyboardEvent): string | null {
  const ignore = new Set(['Meta', 'Control', 'Shift', 'Alt']);
  if (ignore.has(e.key)) return null;
  const parts: string[] = [];
  if (e.metaKey || e.ctrlKey) parts.push('Mod');
  if (e.altKey) parts.push('Alt');
  if (e.shiftKey) parts.push('Shift');
  let key = e.key;
  if (key === ' ') key = 'Space';
  else if (key.length === 1) key = key.toUpperCase();
  parts.push(key);
  return parts.join('+');
}

export const SettingsTab: React.FC<SettingsTabProps> = ({
  snapshot,
  loading,
  initialSection = 'workbench',
  initialMode = 'form',
  models,
  computeTargets,
  onPatchSettings,
  onReplaceRawSettings,
  onResetSettings,
  onApplySimDefaults,
  onRefreshComputeTargets,
  onToast,
}) => {
  const [activeSection, setActiveSection] = useState<SettingsSectionId>(initialSection);
  const [viewMode, setViewMode] = useState<'form' | 'json'>(initialMode);
  const [searchQuery, setSearchQuery] = useState('');
  const [onlyModified, setOnlyModified] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Draft values for text/number inputs before commit
  const [draftValues, setDraftValues] = useState<Record<string, string>>({});
  const [recordingKey, setRecordingKey] = useState<string | null>(null);
  const [applyingSim, setApplyingSim] = useState(false);

  // Raw JSON source editor state
  const [rawText, setRawText] = useState('');
  const [rawDirty, setRawDirty] = useState(false);
  const [rawError, setRawError] = useState<string | null>(null);
  const [savingRaw, setSavingRaw] = useState(false);

  // Live LLM API config (synced with /api/nl/config)
  const [nlConfig, setNlConfig] = useState<NLConfig | null>(null);
  const [llmProvider, setLlmProvider] = useState('deepseek');
  const [llmBaseUrl, setLlmBaseUrl] = useState('https://api.deepseek.com/v1');
  const [llmModel, setLlmModel] = useState('deepseek-chat');
  const [llmApiKey, setLlmApiKey] = useState('');
  const [savingLlm, setSavingLlm] = useState(false);
  const [testingLlm, setTestingLlm] = useState(false);
  const [llmStatusMsg, setLlmStatusMsg] = useState<string | null>(null);
  const [gatewayProbe, setGatewayProbe] = useState<GatewayProbe | null>(null);

  // Live Compute Targets sub-panel
  const [probingTargetId, setProbingTargetId] = useState<string | null>(null);
  const [showAddSsh, setShowAddSsh] = useState(false);
  const [sshName, setSshName] = useState('');
  const [sshHost, setSshHost] = useState('');
  const [sshUser, setSshUser] = useState('root');
  const [sshPort, setSshPort] = useState('22');
  const [sshWorkDir, setSshWorkDir] = useState('~/mujolab_work');
  const [savingSsh, setSavingSsh] = useState(false);

  // Live Integrations & Tool Registry Explorer
  const [integrations, setIntegrations] = useState<IntegrationsManifest | null>(null);
  const [loadingIntegrations, setLoadingIntegrations] = useState(false);
  const [testingWebhook, setTestingWebhook] = useState(false);
  const [webhookTestRes, setWebhookTestRes] = useState<{ ok: boolean; status_code?: number | null; latency_ms?: number; error?: string } | null>(null);
  const [agentTools, setAgentTools] = useState<Array<{ name: string; description: string; inputSchema?: Record<string, unknown> }>>([]);
  const [toolSearch, setToolSearch] = useState('');
  const [expandedTool, setExpandedTool] = useState<string | null>(null);
  const [toolTestArgs, setToolTestArgs] = useState<string>('{}');
  const [toolTestResult, setToolTestResult] = useState<string | null>(null);
  const [runningToolTest, setRunningToolTest] = useState(false);

  useEffect(() => {
    setActiveSection(initialSection);
  }, [initialSection]);

  useEffect(() => {
    setViewMode(initialMode);
  }, [initialMode]);

  useEffect(() => {
    if (!snapshot) return;
    if (!rawDirty) {
      const doc = { version: snapshot.version, ...snapshot.effective };
      setRawText(JSON.stringify(doc, null, 2));
      setRawError(null);
    }
  }, [snapshot, rawDirty]);

  const copyText = useCallback(
    async (id: string, text: string) => {
      try {
        await navigator.clipboard.writeText(text);
        setCopiedId(id);
        onToast('已复制到剪贴板');
        window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1600);
      } catch {
        onToast('复制失败，请手动选中复制');
      }
    },
    [onToast],
  );

  // Load LLM config when visiting Agent section
  const loadLlmConfig = useCallback(async () => {
    try {
      const [cfg, gw] = await Promise.all([
        apiFetch<NLConfig>('/api/nl/config').catch(() => null),
        apiFetch<GatewayProbe>('/api/nl/gateway_probe').catch(() => null),
      ]);
      if (cfg) {
        setNlConfig(cfg);
        setLlmProvider(cfg.provider || 'deepseek');
        setLlmBaseUrl(cfg.base_url || 'https://api.deepseek.com/v1');
        setLlmModel(cfg.model || 'deepseek-chat');
      }
      if (gw) setGatewayProbe(gw);
    } catch {
      /* ignore */
    }
  }, []);

  // Load Integrations & Tool Registry when visiting Integrations section
  const loadIntegrations = useCallback(async () => {
    setLoadingIntegrations(true);
    try {
      const [intRes, toolsRes] = await Promise.all([
        apiFetch<IntegrationsManifest>('/api/settings/integrations'),
        apiFetch<{ mcp_tools?: Array<{ name: string; description: string; inputSchema?: Record<string, unknown> }> }>(
          '/api/agent/tools',
        ).catch(() => null),
      ]);
      setIntegrations(intRes);
      if (Array.isArray(toolsRes?.mcp_tools)) {
        setAgentTools(toolsRes.mcp_tools);
      }
    } catch {
      /* ignore */
    } finally {
      setLoadingIntegrations(false);
    }
  }, []);

  useEffect(() => {
    if (activeSection === 'agent') void loadLlmConfig();
    if (activeSection === 'integrations') void loadIntegrations();
  }, [activeSection, loadLlmConfig, loadIntegrations]);

  const modifiedSet = useMemo(() => new Set(snapshot?.modified_keys ?? []), [snapshot?.modified_keys]);

  const modifiedCountBySection = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const k of snapshot?.modified_keys ?? []) {
      const sec = k.split('.', 1)[0];
      counts[sec] = (counts[sec] ?? 0) + 1;
    }
    return counts;
  }, [snapshot?.modified_keys]);

  const visibleFields = useMemo(() => {
    const all = snapshot?.schema ?? [];
    const q = searchQuery.trim().toLowerCase();
    return all.filter((f) => {
      if (onlyModified && !modifiedSet.has(f.key)) return false;
      if (q) {
        return `${f.key} ${f.title} ${f.description} ${f.section}`.toLowerCase().includes(q);
      }
      return f.section === activeSection;
    });
  }, [snapshot?.schema, searchQuery, onlyModified, modifiedSet, activeSection]);

  const filteredTools = useMemo(() => {
    const q = toolSearch.trim().toLowerCase();
    if (!q) return agentTools;
    return agentTools.filter((t) => `${t.name} ${t.description}`.toLowerCase().includes(q));
  }, [agentTools, toolSearch]);

  const commitField = async (spec: SettingFieldSpec, nextVal: unknown) => {
    const res = await onPatchSettings({ [spec.key]: nextVal });
    if (res) {
      setDraftValues((prev) => {
        const next = { ...prev };
        delete next[spec.key];
        return next;
      });
    }
  };

  const handleSaveRawJson = async () => {
    setRawError(null);
    try {
      JSON.parse(rawText);
    } catch (err) {
      setRawError(err instanceof Error ? err.message : 'JSON 语法错误');
      return;
    }
    setSavingRaw(true);
    try {
      const res = await onReplaceRawSettings(rawText);
      if (res) {
        setRawDirty(false);
        const doc = { version: res.version, ...res.effective };
        setRawText(JSON.stringify(doc, null, 2));
        onToast('settings.json 已校验并生效');
      }
    } catch (err) {
      setRawError(err instanceof Error ? err.message : '保存失败');
    } finally {
      setSavingRaw(false);
    }
  };

  const handleSaveLlm = async () => {
    setSavingLlm(true);
    setLlmStatusMsg(null);
    try {
      const body: Record<string, unknown> = {
        provider: llmProvider,
        base_url: llmBaseUrl.trim(),
        model: llmModel.trim(),
      };
      if (llmApiKey.trim()) body.api_key = llmApiKey.trim();
      const res = await postJSON<NLConfig>('/api/nl/config', body);
      setNlConfig(res);
      setLlmApiKey('');
      setLlmStatusMsg('已保存至本机 llm_config.json（0600 权限）');
      onToast('LLM API 配置已保存');
    } catch (err) {
      setLlmStatusMsg(err instanceof Error ? err.message : '保存失败');
    } finally {
      setSavingLlm(false);
    }
  };

  const handleTestLlm = async () => {
    setTestingLlm(true);
    setLlmStatusMsg(null);
    try {
      const body: Record<string, unknown> = {
        provider: llmProvider,
        base_url: llmBaseUrl.trim(),
        model: llmModel.trim(),
      };
      if (llmApiKey.trim()) body.api_key = llmApiKey.trim();
      const res = await postJSON<{ ok: boolean; latency_ms?: number; message?: string; detail?: string }>('/api/nl/test', body);
      setLlmStatusMsg(
        res.ok
          ? `连通成功${res.latency_ms ? ` (${res.latency_ms} ms)` : ''}`
          : `未连通：${res.message || res.detail || '请检查地址与密钥'}`,
      );
    } catch (err) {
      setLlmStatusMsg(err instanceof Error ? err.message : '连通测试失败');
    } finally {
      setTestingLlm(false);
    }
  };

  const handleProbeCompute = async (targetId: string) => {
    setProbingTargetId(targetId);
    try {
      const res = await postJSON<{ ok?: boolean; detail?: string; gpu?: string }>('/api/rl/compute/probe', {
        target_id: targetId,
      });
      await onRefreshComputeTargets();
      onToast(res.ok ? `节点 ${targetId} 探测正常` : `节点 ${targetId}：${res.detail || '探测异常'}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '节点探测失败');
    } finally {
      setProbingTargetId(null);
    }
  };

  const handleAddSshTarget = async () => {
    if (!sshHost.trim()) {
      onToast('请填写 SSH 主机地址');
      return;
    }
    setSavingSsh(true);
    try {
      await postJSON('/api/rl/compute/targets', {
        kind: 'ssh',
        name: sshName.trim() || `SSH ${sshHost.trim()}`,
        host: sshHost.trim(),
        user: sshUser.trim() || 'root',
        port: parseInt(sshPort, 10) || 22,
        remote_workdir: sshWorkDir.trim() || '~/mujolab_work',
      });
      setShowAddSsh(false);
      setSshName('');
      setSshHost('');
      await onRefreshComputeTargets();
      onToast('已添加远程 SSH 算力节点');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '添加算力节点失败');
    } finally {
      setSavingSsh(false);
    }
  };

  const handleDeleteCompute = async (targetId: string) => {
    try {
      await apiFetch(`/api/rl/compute/targets/${encodeURIComponent(targetId)}`, { method: 'DELETE' });
      await onRefreshComputeTargets();
      onToast(`已移除算力节点 ${targetId}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '删除节点失败');
    }
  };

  const handleTestWebhook = async () => {
    setTestingWebhook(true);
    setWebhookTestRes(null);
    try {
      const currentUrl =
        draftValues['integrations.webhook_url'] ??
        String(getValueByDottedKey(snapshot?.effective as any, 'integrations.webhook_url') ?? '');
      const res = await postJSON<{ ok: boolean; status_code?: number | null; latency_ms?: number; error?: string }>(
        '/api/settings/webhook/test',
        { webhook_url: currentUrl },
      );
      setWebhookTestRes(res);
    } catch (err) {
      setWebhookTestRes({ ok: false, error: err instanceof Error ? err.message : '测试失败' });
    } finally {
      setTestingWebhook(false);
    }
  };

  const handleRunToolTest = async (toolName: string) => {
    setRunningToolTest(true);
    setToolTestResult(null);
    try {
      const parsed = toolTestArgs.trim() ? JSON.parse(toolTestArgs) : {};
      const res = await postJSON('/api/agent/execute', { tool: toolName, arguments: parsed });
      setToolTestResult(JSON.stringify(res, null, 2));
    } catch (err) {
      setToolTestResult(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }, null, 2));
    } finally {
      setRunningToolTest(false);
    }
  };

  const handleExportSettingsJson = () => {
    if (!snapshot) return;
    const blob = new Blob([JSON.stringify({ version: snapshot.version, ...snapshot.effective }, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'mujolab-settings.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const renderSettingRow = (spec: SettingFieldSpec) => {
    const val = getValueByDottedKey(snapshot?.effective as any, spec.key);
    const isModified = modifiedSet.has(spec.key);
    const draft = draftValues[spec.key];
    const hasDraft = draft !== undefined && draft !== String(val ?? '');

    return (
      <div
        key={spec.key}
        className={`relative px-3.5 py-2.5 rounded-md border transition ${
          isModified
            ? 'bg-[var(--ide-surface)] border-[var(--ide-accent)]/35 border-l-2 border-l-[var(--ide-accent)]'
            : 'bg-[var(--ide-surface)] border-[var(--ide-border)]'
        }`}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 flex-1 space-y-0.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[12.5px] font-semibold text-[var(--ide-ink)]">{spec.title}</span>
              <button
                type="button"
                title="点击复制点分配置键名"
                onClick={() => void copyText(`key:${spec.key}`, spec.key)}
                className="px-1.5 py-0.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[10px] font-mono-num text-[var(--ide-ink-subtle)] hover:text-[var(--ide-accent)] cursor-pointer"
              >
                {copiedId === `key:${spec.key}` ? '已复制' : spec.key}
              </button>
              {isModified && (
                <button
                  type="button"
                  title="恢复此项默认值"
                  onClick={() => void onResetSettings({ keys: [spec.key] })}
                  className="text-[10px] text-[var(--ide-accent)] hover:underline inline-flex items-center gap-0.5 cursor-pointer"
                >
                  <RotateCcw className="w-2.5 h-2.5" />
                  重置
                </button>
              )}
            </div>
            <p className="text-[11px] text-[var(--ide-ink-muted)] leading-relaxed">{spec.description}</p>
          </div>

          {/* Right Control */}
          <div className="shrink-0 flex items-center gap-1.5">
            {spec.type === 'boolean' && (
              <button
                type="button"
                role="switch"
                aria-checked={Boolean(val)}
                onClick={() => void commitField(spec, !Boolean(val))}
                className={`w-9 h-5 rounded-full p-0.5 flex items-center transition cursor-pointer ${
                  val ? 'bg-[var(--ide-accent)] justify-end' : 'bg-[var(--ide-border-strong)] justify-start'
                }`}
              >
                <span className="w-4 h-4 rounded-full bg-white shadow-xs" />
              </button>
            )}

            {spec.type === 'enum' && (
              <select
                value={String(val ?? spec.default ?? '')}
                onChange={(e) => void commitField(spec, e.target.value)}
                className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)] cursor-pointer max-w-[230px]"
              >
                {(spec.enum ?? []).map((opt) => (
                  <option key={opt} value={opt}>
                    {spec.enum_labels?.[opt] || opt}
                  </option>
                ))}
              </select>
            )}

            {spec.key === 'simulation.default_model_id' && models.length > 0 && (
              <select
                value={String(val ?? spec.default ?? 'robotera_l7')}
                onChange={(e) => void commitField(spec, e.target.value)}
                className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)] cursor-pointer max-w-[220px]"
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} · {m.name.replace(/\s*[（(][^）)]*[）)]\s*/g, '').trim()}
                  </option>
                ))}
              </select>
            )}

            {spec.key === 'training.default_compute_target' && computeTargets.length > 0 && (
              <select
                value={String(val ?? 'local')}
                onChange={(e) => void commitField(spec, e.target.value)}
                className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)] cursor-pointer max-w-[200px]"
              >
                <option value="local">local（本机）</option>
                {computeTargets
                  .filter((t) => t.id !== 'local')
                  .map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name || t.id} ({t.kind})
                    </option>
                  ))}
              </select>
            )}

            {(spec.type === 'integer' || spec.type === 'number') && (
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  min={spec.min}
                  max={spec.max}
                  step={spec.step ?? (spec.type === 'integer' ? 1 : 0.1)}
                  value={draft ?? String(val ?? spec.default ?? '')}
                  onChange={(e) => setDraftValues((prev) => ({ ...prev, [spec.key]: e.target.value }))}
                  onBlur={() => {
                    if (hasDraft) {
                      const num = spec.type === 'integer' ? parseInt(draft, 10) : parseFloat(draft);
                      if (Number.isFinite(num)) void commitField(spec, num);
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      const raw = draft ?? String(val ?? '');
                      const num = spec.type === 'integer' ? parseInt(raw, 10) : parseFloat(raw);
                      if (Number.isFinite(num)) void commitField(spec, num);
                    }
                  }}
                  className="w-24 h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
                />
                {spec.min !== undefined && spec.max !== undefined && (
                  <span className="w-16 text-right text-[10px] font-mono-num text-[var(--ide-ink-subtle)] shrink-0">
                    [{spec.min}..{spec.max}]
                  </span>
                )}
              </div>
            )}

            {(spec.type === 'string' || spec.type === 'path' || spec.type === 'url') &&
              spec.key !== 'simulation.default_model_id' &&
              spec.key !== 'training.default_compute_target' && (
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={draft ?? String(val ?? '')}
                    placeholder={spec.type === 'url' ? 'https://hooks.example.com/...' : spec.type === 'path' ? '/path/to/dir（留空使用默认）' : ''}
                    onChange={(e) => setDraftValues((prev) => ({ ...prev, [spec.key]: e.target.value }))}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') void commitField(spec, draft ?? String(val ?? ''));
                    }}
                    className="w-56 h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
                  />
                  {hasDraft && (
                    <button
                      type="button"
                      onClick={() => void commitField(spec, draft)}
                      className="h-7 px-2 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium cursor-pointer"
                    >
                      保存
                    </button>
                  )}
                </div>
              )}

            {spec.type === 'keybinding' && (
              <div className="flex items-center gap-1.5">
                {recordingKey === spec.key ? (
                  <input
                    autoFocus
                    readOnly
                    value="请按下组合键（ESC 取消）…"
                    onBlur={() => setRecordingKey(null)}
                    onKeyDown={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      if (e.key === 'Escape') {
                        setRecordingKey(null);
                        return;
                      }
                      const chord = formatKeyChord(e);
                      if (chord) {
                        setRecordingKey(null);
                        void commitField(spec, chord);
                      }
                    }}
                    className="w-44 h-7 px-2 rounded bg-[var(--ide-accent-soft)] border border-[var(--ide-accent)] text-[11px] font-mono-num text-[var(--ide-accent)] outline-none"
                  />
                ) : (
                  <>
                    <kbd className="h-7 px-2.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border-strong)] text-[11.5px] font-mono-num font-semibold text-[var(--ide-ink)] inline-flex items-center">
                      {String(val ?? spec.default ?? '')}
                    </kbd>
                    <button
                      type="button"
                      onClick={() => setRecordingKey(spec.key)}
                      className="h-7 px-2 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] cursor-pointer"
                    >
                      录键
                    </button>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div id="settings-workbench" className="h-full w-full flex flex-col bg-[var(--ide-bg)] text-[var(--ide-ink)] overflow-hidden">
      {/* 34px Aligned Top Bar */}
      <div className="h-[34px] px-2.5 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0 flex-1 max-w-[420px]">
          <div className="flex items-center gap-1.5 flex-1 h-6 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] focus-within:border-[var(--ide-accent)]">
            <Search className="w-3 h-3 text-[var(--ide-ink-subtle)] shrink-0" />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="搜索设置项、键名（如 simulation.default_kp）…"
              className="flex-1 bg-transparent text-[11px] text-[var(--ide-ink)] placeholder:text-[var(--ide-ink-subtle)] outline-none min-w-0"
            />
          </div>
          <button
            type="button"
            onClick={() => setOnlyModified((v) => !v)}
            className={`h-6 px-2 rounded text-[10.5px] font-medium border whitespace-nowrap transition cursor-pointer ${
              onlyModified
                ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/40 text-[var(--ide-accent)]'
                : 'bg-[var(--ide-surface)] border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
            }`}
          >
            已修改 ({snapshot?.modified_keys.length ?? 0})
          </button>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {/* Form vs settings.json Source Switcher */}
          <div className="flex items-center bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded p-0.5">
            <button
              type="button"
              onClick={() => setViewMode('form')}
              className={`h-5 px-2 rounded-[3px] text-[10.5px] font-medium inline-flex items-center gap-1 cursor-pointer transition ${
                viewMode === 'form'
                  ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] shadow-2xs'
                  : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
              }`}
            >
              <SlidersHorizontal className="w-3 h-3" />
              表单
            </button>
            <button
              type="button"
              onClick={() => setViewMode('json')}
              className={`h-5 px-2 rounded-[3px] text-[10.5px] font-medium inline-flex items-center gap-1 cursor-pointer transition ${
                viewMode === 'json'
                  ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] shadow-2xs'
                  : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
              }`}
            >
              <FileJson className="w-3 h-3" />
              settings.json
            </button>
          </div>

          <button
            type="button"
            onClick={handleExportSettingsJson}
            title="导出当前 settings.json"
            className="h-6 px-2 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] inline-flex items-center gap-1 cursor-pointer"
          >
            <Download className="w-3 h-3" />
            导出
          </button>

          <button
            type="button"
            onClick={() => void onResetSettings({ section: activeSection })}
            title="重置当前分组为默认值"
            className="h-6 px-2 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)] inline-flex items-center gap-1 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            重置分组
          </button>
        </div>
      </div>

      {/* Main Split Body */}
      {loading && !snapshot ? (
        <div className="flex-1 flex items-center justify-center gap-2 text-xs text-[var(--ide-ink-muted)]">
          <Loader2 className="w-4 h-4 animate-spin text-[var(--ide-accent)]" />
          正在加载工作台配置与 Schema…
        </div>
      ) : viewMode === 'json' ? (
        /* VS Code-style settings.json Source Editor */
        <div className="flex-1 min-h-0 flex flex-col p-3 gap-2.5 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-2 min-w-0">
              <FileJson className="w-3.5 h-3.5 text-[var(--ide-accent)] shrink-0" />
              <span className="font-mono-num text-[var(--ide-ink-muted)] truncate" title={snapshot?.config_path}>
                {snapshot?.config_path || '~/.config/mujolab/settings.json'}
              </span>
              {rawDirty && (
                <span className="px-1.5 py-0.5 rounded bg-[var(--ide-warn-soft)] text-[var(--ide-warn)] text-[10px] font-medium">
                  未保存
                </span>
              )}
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <a
                href="/api/settings/schema"
                target="_blank"
                rel="noreferrer"
                className="h-6 px-2 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink-muted)] inline-flex items-center gap-1"
              >
                <Code2 className="w-3 h-3" />
                JSON Schema
                <ExternalLink className="w-2.5 h-2.5" />
              </a>
              <button
                type="button"
                onClick={() => {
                  try {
                    setRawText(JSON.stringify(JSON.parse(rawText), null, 2));
                    setRawError(null);
                  } catch (err) {
                    setRawError(err instanceof Error ? err.message : 'JSON 语法错误');
                  }
                }}
                className="h-6 px-2 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] text-[var(--ide-ink-muted)] cursor-pointer"
              >
                格式化
              </button>
              <button
                type="button"
                disabled={savingRaw}
                onClick={() => void handleSaveRawJson()}
                className="h-6 px-2.5 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] disabled:opacity-50 text-white text-[10.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                {savingRaw ? <Loader2 className="w-3 h-3 animate-spin" /> : <Save className="w-3 h-3" />}
                保存并生效
              </button>
            </div>
          </div>

          {rawError && (
            <div className="px-3 py-2 rounded bg-[var(--ide-danger-soft)] border border-[var(--ide-danger)]/35 text-[11px] text-[var(--ide-danger)] font-mono-num">
              校验失败：{rawError}
            </div>
          )}

          <textarea
            aria-label="settings.json 源码编辑器"
            spellCheck={false}
            value={rawText}
            onChange={(e) => {
              setRawText(e.target.value);
              setRawDirty(true);
              setRawError(null);
            }}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
                e.preventDefault();
                void handleSaveRawJson();
              }
            }}
            className="flex-1 w-full p-3 rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] font-mono-num text-[12px] leading-relaxed text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)] resize-none"
          />
        </div>
      ) : (
        /* Structured Form + Real Sub-Panels */
        <div className="flex-1 min-h-0 flex overflow-hidden">
          {/* Left Section TOC */}
          <nav
            aria-label="设置分组"
            className="w-[178px] shrink-0 border-r border-[var(--ide-border)] bg-[var(--ide-panel)] p-2 space-y-0.5 overflow-y-auto"
          >
            {(snapshot?.sections ?? []).map((sec) => {
              const Icon = SECTION_ICONS[sec.id] ?? SlidersHorizontal;
              const active = !searchQuery.trim() && activeSection === sec.id;
              const modCount = modifiedCountBySection[sec.id] ?? 0;
              return (
                <button
                  key={sec.id}
                  type="button"
                  onClick={() => {
                    setSearchQuery('');
                    setActiveSection(sec.id);
                  }}
                  className={`w-full px-2.5 py-2 rounded text-left text-[11.5px] flex items-center justify-between gap-1.5 transition cursor-pointer ${
                    active
                      ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] font-semibold'
                      : 'text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)] hover:text-[var(--ide-ink)]'
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <Icon className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{sec.title}</span>
                  </span>
                  {modCount > 0 && (
                    <span className="px-1.5 py-0.2 rounded-full bg-[var(--ide-accent)] text-white text-[9.5px] font-mono-num font-bold shrink-0">
                      {modCount}
                    </span>
                  )}
                </button>
              );
            })}

            <div className="pt-3 mt-3 border-t border-[var(--ide-border)] px-2 space-y-1 text-[10px] text-[var(--ide-ink-subtle)]">
              <div className="font-semibold uppercase tracking-wider">持久化文件</div>
              <div className="font-mono-num truncate" title={snapshot?.config_path}>
                {snapshot?.config_path?.split('/').slice(-2).join('/') || 'settings.json'}
              </div>
              <button
                type="button"
                onClick={() => void onResetSettings()}
                className="mt-1 text-[10.5px] text-[var(--ide-danger)] hover:underline cursor-pointer"
              >
                恢复全部默认配置
              </button>
            </div>
          </nav>

          {/* Right Form Content */}
          <div className="flex-1 min-w-0 overflow-y-auto p-4 space-y-4">
            {/* Active Section Header */}
            {!searchQuery.trim() && (
              <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--ide-border)]">
                <div>
                  <h2 className="text-sm font-semibold text-[var(--ide-ink)]">
                    {snapshot?.sections.find((s) => s.id === activeSection)?.title}
                  </h2>
                  <p className="text-[11px] text-[var(--ide-ink-muted)] mt-0.5">
                    {snapshot?.sections.find((s) => s.id === activeSection)?.description}
                  </p>
                </div>

                {activeSection === 'simulation' && (
                  <button
                    type="button"
                    disabled={applyingSim}
                    onClick={async () => {
                      setApplyingSim(true);
                      try {
                        await onApplySimDefaults();
                      } finally {
                        setApplyingSim(false);
                      }
                    }}
                    className="h-7 px-3 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] disabled:opacity-50 text-white text-[11px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    {applyingSim ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                    立即应用默认参数到当前仿真
                  </button>
                )}
              </div>
            )}

            {/* Schema-driven Settings Rows (for Integrations, render live API/MCP Hub above optional path/webhook fields!) */}
            {(!searchQuery.trim() && activeSection === 'integrations') ? null : (
            <div className="space-y-2">
              {visibleFields.length === 0 ? (
                <div className="py-8 text-center text-xs text-[var(--ide-ink-subtle)] border border-dashed border-[var(--ide-border)] rounded-md">
                  当前筛选条件下无匹配配置项
                </div>
              ) : (
                visibleFields.map(renderSettingRow)
              )}
            </div>
            )}

            {/* SECTION-SPECIFIC REAL ENGINEERING SUB-PANELS */}

            {/* A. Agent -> Real LLM API Provider Config */}
            {!searchQuery.trim() && activeSection === 'agent' && (
              <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] p-3.5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-[var(--ide-ink)]">OpenAI / DeepSeek / Ollama API 接口配置</div>
                    <div className="text-[10.5px] text-[var(--ide-ink-muted)]">
                      密钥仅以 0600 权限保存在本机 <code className="font-mono-num">llm_config.json</code>，支持本机零 Key 推理网关。
                      {nlConfig?.configured && (
                        <span className="ml-1.5 text-[var(--ide-ok)] font-medium">
                          当前已配置：{nlConfig.masked_key || nlConfig.provider}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {LLM_PROVIDER_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => {
                          setLlmProvider(p.id);
                          setLlmBaseUrl(p.base_url);
                          setLlmModel(p.model);
                        }}
                        className={`px-2 py-0.5 rounded border text-[10.5px] cursor-pointer transition ${
                          llmProvider === p.id
                            ? 'bg-[var(--ide-accent-soft)] border-[var(--ide-accent)]/40 text-[var(--ide-accent)] font-medium'
                            : 'bg-[var(--ide-panel)] border-[var(--ide-border)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
                        }`}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                  <div className="space-y-1">
                    <label className="text-[10.5px] text-[var(--ide-ink-muted)]">Base URL</label>
                    <input
                      value={llmBaseUrl}
                      onChange={(e) => setLlmBaseUrl(e.target.value)}
                      className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[10.5px] text-[var(--ide-ink-muted)]">Model ID</label>
                    <input
                      value={llmModel}
                      onChange={(e) => setLlmModel(e.target.value)}
                      className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[10.5px] text-[var(--ide-ink-muted)]">
                      API Key {nlConfig?.masked_key ? `（留空保持 ${nlConfig.masked_key}）` : '（本机网关可留空）'}
                    </label>
                    <input
                      type="password"
                      value={llmApiKey}
                      onChange={(e) => setLlmApiKey(e.target.value)}
                      placeholder="sk-..."
                      className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11.5px] font-mono-num text-[var(--ide-ink)] outline-none focus:border-[var(--ide-accent)]"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="text-[11px] text-[var(--ide-ink-muted)]">
                    {gatewayProbe?.available && (
                      <span className="text-[var(--ide-ok)] mr-2">
                        ● 本机 3425 推理网关在线（{gatewayProbe.models?.slice(0, 2).join(', ') || 'auto'}）
                      </span>
                    )}
                    {llmStatusMsg && <span className="font-medium text-[var(--ide-ink)]">{llmStatusMsg}</span>}
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={testingLlm}
                      onClick={() => void handleTestLlm()}
                      className="h-7 px-2.5 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] text-[var(--ide-ink)] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                    >
                      {testingLlm ? <Loader2 className="w-3 h-3 animate-spin" /> : <Wrench className="w-3 h-3" />}
                      测试连通
                    </button>
                    <button
                      type="button"
                      disabled={savingLlm}
                      onClick={() => void handleSaveLlm()}
                      className="h-7 px-3 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                    >
                      {savingLlm ? <Loader2 className="w-3 h-3 animate-spin" /> : <Save className="w-3 h-3" />}
                      保存 LLM 配置
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* B. Training -> Live Compute Targets Manager */}
            {!searchQuery.trim() && activeSection === 'training' && (
              <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] p-3.5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-[var(--ide-ink)] flex items-center gap-1.5">
                      <Server className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                      算力节点注册表（Local / Colab / Remote SSH）
                    </div>
                    <div className="text-[10.5px] text-[var(--ide-ink-muted)]">
                      对应 <code className="font-mono-num">/api/rl/compute/targets</code>，训练引擎与 Agent 均直接调度此处注册节点。
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowAddSsh((v) => !v)}
                    className="h-7 px-2.5 rounded bg-[var(--ide-accent-soft)] hover:bg-[var(--ide-accent)] text-[var(--ide-accent)] hover:text-white text-[11px] font-medium inline-flex items-center gap-1 transition cursor-pointer"
                  >
                    <Plus className="w-3 h-3" />
                    添加 SSH 节点
                  </button>
                </div>

                {showAddSsh && (
                  <div className="p-2.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] grid grid-cols-2 md:grid-cols-5 gap-2">
                    <input
                      value={sshName}
                      onChange={(e) => setSshName(e.target.value)}
                      placeholder="节点别名（如 A100-Lab）"
                      className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] outline-none"
                    />
                    <input
                      value={sshHost}
                      onChange={(e) => setSshHost(e.target.value)}
                      placeholder="主机 IP / 域名"
                      className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] font-mono-num outline-none"
                    />
                    <input
                      value={sshUser}
                      onChange={(e) => setSshUser(e.target.value)}
                      placeholder="SSH 用户"
                      className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] font-mono-num outline-none"
                    />
                    <input
                      value={sshPort}
                      onChange={(e) => setSshPort(e.target.value)}
                      placeholder="端口 (22)"
                      className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] font-mono-num outline-none"
                    />
                    <div className="flex items-center gap-1">
                      <input
                        value={sshWorkDir}
                        onChange={(e) => setSshWorkDir(e.target.value)}
                        placeholder="远端工作目录"
                        className="flex-1 min-w-0 h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] font-mono-num outline-none"
                      />
                      <button
                        type="button"
                        disabled={savingSsh}
                        onClick={() => void handleAddSshTarget()}
                        className="h-7 px-2.5 rounded bg-[var(--ide-accent)] text-white text-[11px] font-medium shrink-0 cursor-pointer"
                      >
                        {savingSsh ? '…' : '保存'}
                      </button>
                    </div>
                  </div>
                )}

                <div className="divide-y divide-[var(--ide-border)] border border-[var(--ide-border)] rounded overflow-hidden">
                  {computeTargets.length === 0 ? (
                    <div className="px-3 py-4 text-center text-[11px] text-[var(--ide-ink-subtle)]">
                      暂未检测到外部节点（默认本机执行）
                    </div>
                  ) : (
                    computeTargets.map((t) => (
                      <div key={t.id} className="px-3 py-2 flex items-center justify-between gap-2 text-[11.5px]">
                        <div className="min-w-0">
                          <div className="font-medium text-[var(--ide-ink)] flex items-center gap-1.5">
                            <span>{t.name || t.id}</span>
                            <span className="px-1.5 py-0.2 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[10px] font-mono-num text-[var(--ide-ink-subtle)]">
                              {t.kind}
                            </span>
                            {t.enabled && <CheckCircle2 className="w-3.5 h-3.5 text-[var(--ide-ok)]" />}
                          </div>
                          <div className="text-[10.5px] font-mono-num text-[var(--ide-ink-muted)] truncate">
                            {t.gpu_hint || (t.host ? `${t.user || 'root'}@${t.host}:${t.port || 22}` : t.description || t.id)}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <button
                            type="button"
                            disabled={probingTargetId === t.id}
                            onClick={() => void handleProbeCompute(t.id)}
                            className="h-6 px-2 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] inline-flex items-center gap-1 cursor-pointer"
                          >
                            <RefreshCw className={`w-3 h-3 ${probingTargetId === t.id ? 'animate-spin' : ''}`} />
                            探测
                          </button>
                          {t.kind === 'ssh' && (
                            <button
                              type="button"
                              onClick={() => void handleDeleteCompute(t.id)}
                              className="h-6 w-6 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-danger-soft)] hover:text-[var(--ide-danger)] border border-[var(--ide-border)] flex items-center justify-center cursor-pointer"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          )}
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            )}

            {/* C. Integrations -> Live API / WS / OpenAPI / MCP / 33-Tool Explorer FIRST, then optional Paths & Webhook */}
            {!searchQuery.trim() && activeSection === 'integrations' && (
              <div className="space-y-4">
                {loadingIntegrations && !integrations ? (
                  <div className="py-6 flex items-center justify-center gap-2 text-xs text-[var(--ide-ink-muted)]">
                    <Loader2 className="w-4 h-4 animate-spin text-[var(--ide-accent)]" />
                    正在探测实时服务接口与 MCP 工具注册表…
                  </div>
                ) : integrations ? (
                  <>
                    {/* 1. Core Endpoints & Protocol Entry Points */}
                    <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] p-3.5 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-[var(--ide-ink)]">实时服务协议与接口入口</span>
                        <div className="flex items-center gap-2 text-[10.5px]">
                          <a
                            href={integrations.endpoints.docs_url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-[var(--ide-accent)] hover:underline inline-flex items-center gap-0.5"
                          >
                            Swagger Docs
                            <ExternalLink className="w-2.5 h-2.5" />
                          </a>
                          <a
                            href={integrations.endpoints.openapi_url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-[var(--ide-accent)] hover:underline inline-flex items-center gap-0.5"
                          >
                            OpenAPI JSON
                            <ExternalLink className="w-2.5 h-2.5" />
                          </a>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[11px]">
                        {[
                          { id: 'ep-rest', label: 'REST API Base', val: integrations.endpoints.base_url },
                          { id: 'ep-ws', label: 'WebSocket 3D / Telemetry', val: integrations.endpoints.ws_sim_url },
                          { id: 'ep-exec', label: 'Unified Agent Execute', val: integrations.endpoints.agent_execute_url },
                          { id: 'ep-schema', label: 'Settings JSON Schema', val: integrations.endpoints.settings_schema_url },
                        ].map((item) => (
                          <div
                            key={item.id}
                            className="px-2.5 py-1.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] flex items-center justify-between gap-2"
                          >
                            <div className="min-w-0">
                              <div className="text-[10px] text-[var(--ide-ink-subtle)]">{item.label}</div>
                              <div className="font-mono-num text-[11px] text-[var(--ide-ink)] truncate">{item.val}</div>
                            </div>
                            <button
                              type="button"
                              onClick={() => void copyText(item.id, item.val)}
                              className="h-6 px-1.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[var(--ide-ink-muted)] cursor-pointer shrink-0"
                            >
                              {copiedId === item.id ? <Check className="w-3 h-3 text-[var(--ide-ok)]" /> : <Copy className="w-3 h-3" />}
                            </button>
                          </div>
                        ))}
                      </div>

                      {/* REST Endpoint Catalog Table */}
                      <div className="rounded border border-[var(--ide-border)] overflow-hidden">
                        <table className="w-full text-left border-collapse text-[11px]">
                          <thead>
                            <tr className="bg-[var(--ide-panel)] border-b border-[var(--ide-border)] text-[10px] text-[var(--ide-ink-subtle)] uppercase">
                              <th className="px-2.5 py-1.5 font-semibold whitespace-nowrap">方法</th>
                              <th className="px-2.5 py-1.5 font-semibold whitespace-nowrap">接口路径</th>
                              <th className="px-2.5 py-1.5 font-semibold">用途</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--ide-border)]">
                            {integrations.rest_catalog.map((row) => (
                              <tr key={`${row.method}-${row.path}`} className="hover:bg-[var(--ide-surface-hover)]">
                                <td className="px-2.5 py-1.5 font-mono-num text-[10px] font-semibold text-[var(--ide-accent)] whitespace-nowrap">
                                  {row.method}
                                </td>
                                <td className="px-2.5 py-1.5 font-mono-num text-[10.5px] text-[var(--ide-ink)] whitespace-nowrap">
                                  {row.path}
                                </td>
                                <td className="px-2.5 py-1.5 text-[var(--ide-ink-muted)]">{row.description}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* 2. MCP Server & External Agent Clients */}
                    <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] p-3.5 space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <div className="text-xs font-semibold text-[var(--ide-ink)]">
                            MCP Server 与外部 Agent 接入（{integrations.mcp.tool_count} 个统一工具）
                          </div>
                          <div className="text-[10.5px] text-[var(--ide-ink-muted)]">
                            标准 JSON-RPC 2.0 over stdio，自动发现实时运行中的 Studio 视口实例
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => void copyText('mcp-json', integrations.mcp.mcp_config_json)}
                          className="h-6 px-2 rounded bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] text-[10.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                        >
                          {copiedId === 'mcp-json' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                          复制 mcpServers JSON
                        </button>
                      </div>

                      <pre className="p-2.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[10.5px] font-mono-num text-[var(--ide-ink)] overflow-x-auto leading-relaxed">
                        {integrations.mcp.mcp_config_json}
                      </pre>

                      {integrations.mcp.external_apps && integrations.mcp.external_apps.length > 0 && (
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                          {integrations.mcp.external_apps.map((app) => (
                            <div
                              key={app.id}
                              className="p-2.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-1.5"
                            >
                              <div className="flex items-center justify-between gap-1">
                                <span className="text-[11.5px] font-semibold text-[var(--ide-ink)] truncate">{app.name}</span>
                                <span
                                  className="px-1.5 py-0.2 rounded text-[9.5px] font-medium shrink-0"
                                  style={{
                                    backgroundColor: app.detected ? 'var(--ide-ok-soft)' : 'var(--ide-surface)',
                                    color: app.detected ? 'var(--ide-ok)' : 'var(--ide-ink-subtle)',
                                  }}
                                >
                                  {app.detected ? '已检测' : '未安装'}
                                </span>
                              </div>
                              <div className="flex items-center gap-1">
                                <code className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[10px] font-mono-num text-[var(--ide-ink-muted)] truncate">
                                  {app.command}
                                </code>
                                <button
                                  type="button"
                                  onClick={() => void copyText(`cmd:${app.id}`, app.command)}
                                  className="h-6 px-1.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[var(--ide-ink-muted)] cursor-pointer shrink-0"
                                >
                                  {copiedId === `cmd:${app.id}` ? <Check className="w-3 h-3 text-[var(--ide-ok)]" /> : <Copy className="w-3 h-3" />}
                                </button>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* 3. Python SDK & cURL Quick Snippets */}
                    <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] p-3.5 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-[var(--ide-ink)]">外部脚本调用示例（Python / cURL）</span>
                        <button
                          type="button"
                          onClick={() => void copyText('py-sdk', integrations.snippets.python)}
                          className="h-6 px-2 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[10.5px] inline-flex items-center gap-1 cursor-pointer"
                        >
                          {copiedId === 'py-sdk' ? <Check className="w-3 h-3 text-[var(--ide-ok)]" /> : <Copy className="w-3 h-3" />}
                          复制 Python 示例
                        </button>
                      </div>
                      <pre className="p-2.5 rounded bg-[var(--ide-panel)] border border-[var(--ide-border)] text-[10.5px] font-mono-num text-[var(--ide-ink)] overflow-x-auto leading-relaxed">
                        {integrations.snippets.python}
                      </pre>
                    </div>

                    {/* 4. Interactive 33-Tool Registry Inspector & Live Caller */}
                    <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] p-3.5 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <div className="text-xs font-semibold text-[var(--ide-ink)]">
                            统一 Agent / MCP 工具契约浏览器（{agentTools.length} 个）
                          </div>
                          <div className="text-[10.5px] text-[var(--ide-ink-muted)]">
                            查看任意工具的入参 Schema，并可直接通过 <code className="font-mono-num">POST /api/agent/execute</code> 在线调试
                          </div>
                        </div>
                        <input
                          value={toolSearch}
                          onChange={(e) => setToolSearch(e.target.value)}
                          placeholder="过滤工具名或描述…"
                          className="h-6 w-44 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[11px] outline-none focus:border-[var(--ide-accent)]"
                        />
                      </div>

                      <div className="max-h-[300px] overflow-y-auto divide-y divide-[var(--ide-border)] border border-[var(--ide-border)] rounded">
                        {filteredTools.map((tool) => {
                          const open = expandedTool === tool.name;
                          return (
                            <div key={tool.name} className="bg-[var(--ide-surface)]">
                              <button
                                type="button"
                                onClick={() => {
                                  setExpandedTool(open ? null : tool.name);
                                  setToolTestArgs('{}');
                                  setToolTestResult(null);
                                }}
                                className="w-full px-2.5 py-1.5 text-left hover:bg-[var(--ide-surface-hover)] flex items-center justify-between gap-2 cursor-pointer"
                              >
                                <span className="font-mono-num text-[11px] font-semibold text-[var(--ide-accent)] shrink-0">
                                  {tool.name}
                                </span>
                                <span className="text-[10.5px] text-[var(--ide-ink-muted)] truncate flex-1">
                                  {tool.description}
                                </span>
                              </button>
                              {open && (
                                <div className="px-3 py-2.5 bg-[var(--ide-panel)] border-t border-[var(--ide-border)] space-y-2">
                                  <div className="text-[11px] text-[var(--ide-ink)]">{tool.description}</div>
                                  <details className="text-[10.5px]">
                                    <summary className="cursor-pointer text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]">
                                      查看 inputSchema
                                    </summary>
                                    <pre className="mt-1 p-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] font-mono-num text-[10px] overflow-x-auto">
                                      {JSON.stringify(tool.inputSchema ?? {}, null, 2)}
                                    </pre>
                                  </details>
                                  <div className="flex items-start gap-2">
                                    <input
                                      value={toolTestArgs}
                                      onChange={(e) => setToolTestArgs(e.target.value)}
                                      placeholder='JSON 参数，如 {"section":"simulation"}'
                                      className="flex-1 h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] font-mono-num text-[11px] outline-none"
                                    />
                                    <button
                                      type="button"
                                      disabled={runningToolTest}
                                      onClick={() => void handleRunToolTest(tool.name)}
                                      className="h-7 px-2.5 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer shrink-0"
                                    >
                                      {runningToolTest ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                                      试调
                                    </button>
                                  </div>
                                  {toolTestResult && (
                                    <pre className="p-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] font-mono-num text-[10px] max-h-40 overflow-auto text-[var(--ide-ink)]">
                                      {toolTestResult}
                                    </pre>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </>
                ) : null}

                {/* Custom Paths & Webhook Settings (below primary API/MCP Hub) */}
                <div className="pt-2 border-t border-[var(--ide-border)] space-y-2">
                  <div className="text-xs font-semibold text-[var(--ide-ink)]">自定义路径与 Webhook 回调配置</div>
                  {visibleFields.map(renderSettingRow)}
                  <div className="rounded-md bg-[var(--ide-surface)] border border-[var(--ide-border)] p-3 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs">
                      <Webhook className="w-4 h-4 text-[var(--ide-accent)] shrink-0" />
                      <div>
                        <div className="font-semibold text-[var(--ide-ink)]">Webhook 回调连通性验证</div>
                        <div className="text-[10.5px] text-[var(--ide-ink-muted)]">
                          发送 <code className="font-mono-num">mujolab.webhook.test</code> 事件载荷测试远端接收服务
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      {webhookTestRes && (
                        <span
                          className={`text-[11px] font-mono-num inline-flex items-center gap-1 ${
                            webhookTestRes.ok ? 'text-[var(--ide-ok)]' : 'text-[var(--ide-danger)]'
                          }`}
                        >
                          {webhookTestRes.ok ? <CheckCircle2 className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
                          {webhookTestRes.ok
                            ? `HTTP ${webhookTestRes.status_code} · ${webhookTestRes.latency_ms}ms`
                            : webhookTestRes.error || `HTTP ${webhookTestRes.status_code}`}
                        </span>
                      )}
                      <button
                        type="button"
                        disabled={testingWebhook}
                        onClick={() => void handleTestWebhook()}
                        className="h-7 px-2.5 rounded bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                      >
                        {testingWebhook ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                        测试 Webhook
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
