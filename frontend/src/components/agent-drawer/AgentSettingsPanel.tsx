import React from 'react';
import {
  ArrowLeft,
  ChevronDown,
  ChevronRight,
  Clipboard,
  ClipboardCheck,
  KeyRound,
  Loader2,
  Plug,
  Plus,
  Terminal,
  Trash2,
} from 'lucide-react';
import type { CLIAgentProvidersResponse, GatewayProbe, NLConfig } from '@/types';
import { LLM_PRESETS, type ACPAgentsResponse, type UnifiedAgentItem } from './types';

interface AgentSettingsPanelProps {
  settingsTab: 'cli' | 'api' | 'external';
  setSettingsTab: (tab: 'cli' | 'api' | 'external') => void;
  onCloseSettings: () => void;
  connMode: 'cli' | 'api';
  setConnMode: (mode: 'cli' | 'api') => void;
  selectedCli: string;
  cliInfo: CLIAgentProvidersResponse | null;
  acpAgentsRes: ACPAgentsResponse | null;
  agentCatalog: UnifiedAgentItem[];
  onSelectAgent: (agentId: string) => void;
  onOpenAgentTerminal: (agentId: string) => void;
  showCustomAcpForm: boolean;
  setShowCustomAcpForm: React.Dispatch<React.SetStateAction<boolean>>;
  customAcpId: string;
  setCustomAcpId: (v: string) => void;
  customAcpName: string;
  setCustomAcpName: (v: string) => void;
  customAcpCommand: string;
  setCustomAcpCommand: (v: string) => void;
  customAcpDesc: string;
  setCustomAcpDesc: (v: string) => void;
  savingCustomAcp: boolean;
  customAcpError: string | null;
  setCustomAcpError: (v: string | null) => void;
  deletingCustomId: string | null;
  onRegisterCustomAcp: (e: React.FormEvent) => void;
  onDeleteCustomAcp: (agentId: string) => void;
  copiedKey: string | null;
  onCopySnippet: (key: string, text: string) => void;
  config: NLConfig | null;
  gateway: GatewayProbe | null;
  provider: string;
  setProvider: (v: string) => void;
  baseUrl: string;
  setBaseUrl: (v: string) => void;
  modelName: string;
  setModelName: (v: string) => void;
  apiKeyInput: string;
  setApiKeyInput: (v: string) => void;
  testMsg: string | null;
  setTestMsg: (v: string | null) => void;
  savingCfg: boolean;
  onSaveConfig: (e: React.FormEvent) => void;
  onRunConnTest: () => void;
  onConnectLocalGateway: () => void;
}

export const AgentSettingsPanel: React.FC<AgentSettingsPanelProps> = ({
  settingsTab,
  setSettingsTab,
  onCloseSettings,
  connMode,
  setConnMode,
  selectedCli,
  cliInfo,
  acpAgentsRes,
  agentCatalog,
  onSelectAgent,
  onOpenAgentTerminal,
  showCustomAcpForm,
  setShowCustomAcpForm,
  customAcpId,
  setCustomAcpId,
  customAcpName,
  setCustomAcpName,
  customAcpCommand,
  setCustomAcpCommand,
  customAcpDesc,
  setCustomAcpDesc,
  savingCustomAcp,
  customAcpError,
  setCustomAcpError,
  deletingCustomId,
  onRegisterCustomAcp,
  onDeleteCustomAcp,
  copiedKey,
  onCopySnippet,
  config,
  gateway,
  provider,
  setProvider,
  baseUrl,
  setBaseUrl,
  modelName,
  setModelName,
  apiKeyInput,
  setApiKeyInput,
  testMsg,
  setTestMsg,
  savingCfg,
  onSaveConfig,
  onRunConnTest,
  onConnectLocalGateway,
}) => (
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
        onClick={onCloseSettings}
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
            const isDeprecated = Boolean(agent.deprecated || agent.usable === false);
            return (
              <div
                key={agent.id}
                className={`p-3 rounded-xl border transition space-y-2 ${
                  isDeprecated
                    ? 'bg-amber-50/50 border-amber-200/80'
                    : active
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
                          isDeprecated
                            ? 'bg-amber-500'
                            : agent.installed
                              ? agent.acp_supported
                                ? 'bg-blue-500'
                                : 'bg-emerald-500'
                              : 'bg-slate-300'
                        }`}
                      />
                      <span className="font-semibold text-slate-900 truncate">{agent.name}</span>
                      {isDeprecated ? (
                        <span className="px-1.5 py-0.5 rounded-full bg-amber-100 text-amber-800 border border-amber-200 text-[9.5px] font-semibold shrink-0">
                          已停用
                        </span>
                      ) : agent.acp_supported ? (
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
                    <div className={`text-[10.5px] mt-0.5 leading-snug ${isDeprecated ? 'text-amber-800' : 'text-slate-500'}`}>
                      {agent.installed ? agent.status_reason || agent.description : `安装提示：${agent.install_hint}`}
                    </div>
                    {agent.custom && agent.command && agent.command.length > 0 && (
                      <div className="text-[10px] font-mono text-slate-400 mt-0.5 truncate">
                        命令：{agent.command.join(' ')}
                      </div>
                    )}
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {agent.installed && !isDeprecated && (
                      <button
                        type="button"
                        onClick={() => onOpenAgentTerminal(agent.id)}
                        title={`在终端打开 ${agent.name} TUI`}
                        className="px-2 py-1 rounded-lg bg-slate-100 hover:bg-blue-50 text-slate-600 hover:text-blue-700 text-[10.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer"
                      >
                        <Terminal className="w-3 h-3" />
                        <span>TUI</span>
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={!agent.installed || isDeprecated}
                      title={isDeprecated ? agent.status_reason || '该 Agent 不可用' : undefined}
                      onClick={() => {
                        onSelectAgent(agent.id);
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
                      {isDeprecated ? '不可用' : active ? '使用中' : '启用'}
                    </button>
                    {agent.custom && (
                      <button
                        type="button"
                        disabled={deletingCustomId === agent.id}
                        onClick={() => onDeleteCustomAcp(agent.id)}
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
              onSubmit={onRegisterCustomAcp}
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
                  onClick={() => onCopySnippet(app.id, app.command)}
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
              onClick={() => onCopySnippet('mcp-json', cliInfo.integrations.mcp_config_json)}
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
      <form onSubmit={onSaveConfig} className="space-y-3 rounded-2xl bg-white border border-slate-200/80 p-3.5">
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
            onClick={onRunConnTest}
            className="px-3 py-1.5 rounded-lg bg-white border border-slate-200 hover:bg-slate-100 text-slate-700 text-xs font-medium cursor-pointer"
          >
            测试连通性
          </button>
          {gateway?.available && (
            <button
              type="button"
              onClick={onConnectLocalGateway}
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
);
