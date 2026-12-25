import type {
  ACPAgentInfo,
  ACPPermissionRequest,
  ChatMessage,
  ViewTab,
} from '@/types';

export interface DeepSeekCopilotProps {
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

export type AgentDrawerProps = DeepSeekCopilotProps;

export const DEFAULT_PROMPTS = [
  '检查本地环境与 GPU 算力',
  '对 l7_walk_v1 做 Sim2Real 部署检查',
  '规划 L7 抗推走步 RL 训练参数',
  '测试 L7 在不同地面摩擦和外力下的稳定性',
  '检查 robotera_l7 的 MJCF 模型配置',
];

export const TAB_LABELS: Record<string, string> = {
  studio: '互动仿真台',
  learn: '学习实验室',
  motion: '视频动作迁移',
  playground: '物理游乐场',
  rl_lab: 'RL 训练台',
};

export interface LlmPreset {
  id: string;
  label: string;
  provider: string;
  baseUrl: string;
  model: string;
  local?: boolean;
}

export const LLM_PRESETS: LlmPreset[] = [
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

export interface ACPAgentsResponse {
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

export interface UnifiedAgentItem {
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
  usable?: boolean;
  deprecated?: boolean;
  status_reason?: string;
}

export interface ACPPlanEntry {
  content?: string;
  text?: string;
  title?: string;
  status?: string;
  priority?: string;
}

export interface CopilotMessage extends ChatMessage {
  permissionRequests?: ACPPermissionRequest[];
  planEntries?: ACPPlanEntry[];
}

export interface ACPConfigControl {
  id: string;
  label: string;
  currentValue: string;
  options: Array<{ value: string; name: string; description?: string }>;
}

export const WELCOME_MESSAGE: CopilotMessage = {
  id: 'welcome',
  role: 'assistant',
  mode: 'ready',
  content: '直接输入指令操控 MuJoCo 仿真、规划 RL 训练或执行 Sim2Real 部署检查。',
};
