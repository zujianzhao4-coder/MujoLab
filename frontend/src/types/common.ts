import type { ControlMode, GravityPreset, RenderMode, SurfacePreset } from './sim';

/* =========================================================================
 * System Version, Online Update & Workspace Storage Cleanup
 * ========================================================================= */

export interface SystemStorageStats {
  logs_mb: number;
  logs_files: number;
  work_mb: number;
  work_dirs: number;
  exports_mb: number;
  exports_files: number;
  models_mb: number;
  policies_mb: number;
}

export interface SystemVersionInfo {
  ok?: boolean;
  app_name: string;
  version: string;
  repo: string;
  install_mode: 'git' | 'package' | 'docker' | string;
  git?: {
    branch?: string;
    commit?: string;
    dirty?: boolean;
    remote_url?: string;
  };
  python_version?: string;
  platform?: string;
  app_bundle_path?: string | null;
  storage?: SystemStorageStats;
}

export interface UpdateCheckResult {
  ok: boolean;
  current_version: string;
  latest_version: string;
  update_available: boolean;
  repo: string;
  release_url: string;
  release_notes: string;
  published_at?: string;
  install_mode: string;
  commits_behind?: number | null;
  behind_ref?: string;
  app_bundle_path?: string | null;
  app_bundle_version?: string;
  app_needs_refresh?: boolean;
  app_refresh_reason?: string;
  can_auto_update: boolean;
  upgrade_hint?: string;
  network_ok: boolean;
  note?: string;
  checked_at?: number;
}

export interface UpdateJobStatus {
  ok?: boolean;
  job_id: string;
  status: 'queued' | 'running' | 'done' | 'failed';
  progress: number;
  step: string;
  logs: string[];
  error?: string;
  new_version?: string;
  restart_required?: boolean;
  dry_run?: boolean;
}

export interface SystemCleanupResult {
  ok?: boolean;
  freed_mb?: number;
  removed_files?: number;
  removed_dirs?: number;
  logs_removed?: number;
  work_removed?: number;
  message?: string;
  storage?: SystemStorageStats;
}

export type SettingsSectionId =
  | 'workbench'
  | 'simulation'
  | 'agent'
  | 'training'
  | 'sim2real'
  | 'integrations'
  | 'keybindings';

export interface SettingsSectionSpec {
  id: SettingsSectionId;
  title: string;
  description: string;
}

export interface SettingFieldSpec {
  key: string;
  section: SettingsSectionId;
  type: 'boolean' | 'integer' | 'number' | 'enum' | 'string' | 'path' | 'url' | 'keybinding';
  title: string;
  description: string;
  default: unknown;
  enum?: string[];
  enum_labels?: Record<string, string>;
  min?: number;
  max?: number;
  step?: number;
}

export interface WorkspaceSettings {
  workbench: {
    theme: 'light' | 'dark';
    stage_theme: 'light' | 'dark';
    default_activity: 'scene' | 'motion' | 'train' | 'verify' | 'labs';
    sidebar_width: number;
    agent_width: number;
    bottom_height: number;
    auto_open_problems_on_fail: boolean;
    telemetry_history_samples: number;
  };
  simulation: {
    default_model_id: string;
    default_control_mode: ControlMode;
    render_mode: RenderMode;
    sim_speed: number;
    default_kp: number;
    default_kd: number;
    default_gravity_preset: GravityPreset;
    default_surface_preset: SurfacePreset;
    video_export_fps: number;
    video_export_aspect: '16:9' | '9:16' | '1:1';
  };
  agent: {
    runtime_mode: 'acp' | 'cli' | 'api';
    preferred_cli_agent: 'agy' | 'claude' | 'codex' | 'gemini' | 'opencode';
    max_tool_rounds: number;
    auto_attach_workspace_context: boolean;
  };
  training: {
    default_framework: 'mjx' | 'pytorch_mjlab';
    default_compute_target: string;
    default_task: 'walk' | 'stand' | 'shanshenbu';
    default_eval_duration_sec: number;
  };
  sim2real: {
    default_target_sdk: 'generic_onnx' | 'robotera_sdk' | 'unitree_sdk2' | 'ros2_control';
    control_hz: number;
    max_tilt_deg: number;
    max_torque_utilization_pct: number;
    require_stress_pass: boolean;
  };
  integrations: {
    custom_models_dir: string;
    custom_exports_dir: string;
    webhook_url: string;
    webhook_on_train_complete: boolean;
    webhook_on_sim2real_export: boolean;
    mcp_auto_discover_live_studio: boolean;
  };
  keybindings: {
    command_palette: string;
    open_settings: string;
    toggle_sidebar: string;
    toggle_bottom_panel: string;
    toggle_agent: string;
    toggle_split: string;
  };
}

export interface SettingsSnapshot {
  ok: boolean;
  version: number;
  config_path: string;
  sections: SettingsSectionSpec[];
  schema: SettingFieldSpec[];
  defaults: WorkspaceSettings;
  user: Record<string, Record<string, unknown>>;
  effective: WorkspaceSettings;
  modified_keys: string[];
  applied_sim?: Record<string, unknown>;
}

export interface IntegrationsManifest {
  ok: boolean;
  version: string;
  endpoints: {
    base_url: string;
    ws_sim_url: string;
    openapi_url: string;
    docs_url: string;
    health_url: string;
    settings_url: string;
    settings_schema_url: string;
    agent_tools_url: string;
    agent_execute_url: string;
  };
  rest_catalog: Array<{
    group: string;
    method: string;
    path: string;
    description: string;
  }>;
  mcp: {
    live_server_file: string;
    live_studio_url: string;
    tool_count: number;
    mcp_config_json: string;
    mcp_server_command: string;
    shell_cli_examples?: Record<string, string>;
    external_apps?: Array<{
      id: string;
      name: string;
      detected: boolean;
      detail: string;
      command: string;
    }>;
  };
  snippets: {
    curl: Record<string, string>;
    python: string;
  };
  paths: {
    config_dir: string;
    models_dir: { configured: string; resolved: string; using_custom: boolean; exists: boolean; is_dir: boolean };
    exports_dir: { configured: string; resolved: string; using_custom: boolean; exists: boolean; is_dir: boolean };
    motions_dir: string;
    policies_dir: string;
  };
  security: {
    remote_terminal_enabled: boolean;
    webhook_configured: boolean;
    mcp_auto_discover: boolean;
  };
}
