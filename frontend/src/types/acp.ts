export interface CLIAgentProviderInfo {
  id: string;
  name: string;
  binary: string;
  description: string;
  installed: boolean;
  binary_path: string;
  version: string;
  supports_mcp: boolean;
  supports_stream_json: boolean;
  install_hint: string;
  mcp_setup_cmd: string;
  acp_supported?: boolean;
  acp_command?: string[];
  protocol?: 'acp' | 'stream-json' | 'cli' | string;
  usable?: boolean;
  deprecated?: boolean;
  status_reason?: string;
}

export interface ACPAgentInfo {
  id: string;
  name: string;
  description?: string;
  installed: boolean;
  acp_supported: boolean;
  command: string[];
  binary_path?: string;
  custom?: boolean;
  install_hint?: string;
  usable?: boolean;
  deprecated?: boolean;
  status_reason?: string;
}

export interface ACPConfigOptionChoice {
  value: string;
  name: string;
  description?: string;
}

export interface ACPConfigOption {
  id: string;
  name: string;
  category?: string;
  type?: string;
  currentValue?: string;
  options?: ACPConfigOptionChoice[];
}

export interface ACPSessionInfo {
  session_id: string;
  remote_session_id?: string;
  agent_id: string;
  agent_name?: string;
  auto_approve?: boolean;
  busy?: boolean;
  alive?: boolean;
  created_at?: number;
  agent_info?: { name?: string; version?: string };
  models?: {
    availableModels?: Array<{ modelId: string; name?: string }>;
    currentModelId?: string;
  } | null;
  modes?: {
    currentModeId?: string;
    availableModes?: Array<{ id: string; name?: string; description?: string }>;
  } | null;
  config_options?: ACPConfigOption[];
}

export interface ACPPermissionOption {
  optionId: string;
  name: string;
  kind?: string;
}

export interface ACPPermissionRequest {
  request_id: string;
  session_id: string;
  tool_call?: {
    toolCallId?: string;
    name?: string;
    title?: string;
    kind?: string;
    rawInput?: Record<string, unknown>;
    args?: Record<string, unknown>;
  };
  options: ACPPermissionOption[];
  resolved?: boolean;
  chosen_label?: string;
}

export interface TerminalStatus {
  ok: boolean;
  enabled: boolean;
  token?: string;
  platform?: string;
  pty_supported: boolean;
  active_sessions: number;
  max_sessions: number;
  reason?: string;
}

export interface TerminalPreset {
  id: string;
  kind: 'shell' | 'agent_tui' | 'ssh_compute' | 'custom' | string;
  label: string;
  description?: string;
  command_preview?: string;
  available?: boolean;
}

export interface TerminalSessionInfo {
  session_id: string;
  title: string;
  preset: string;
  cols: number;
  rows: number;
  alive: boolean;
  pid?: number;
  created_at?: number;
}

export interface CLIAgentExternalApp {
  id: string;
  name: string;
  detected: boolean;
  detail: string;
  command: string;
}

export interface CLIAgentProvidersResponse {
  ok: boolean;
  providers: CLIAgentProviderInfo[];
  default_agent_id: string | null;
  installed_count: number;
  live_studio_url: string | null;
  integrations: {
    mcp_config_json: string;
    mcp_server_command: string;
    shell_cli_examples: Record<string, string>;
    external_apps: CLIAgentExternalApp[];
  };
}
