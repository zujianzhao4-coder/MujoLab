import type { Frame3D, SimTelemetry } from './sim';

export interface PolicyEnvironment {
  gravity_preset: string;
  gravity_z: number;
  surface_preset: string;
  friction_mu: number;
  payload_kg: number;
  wind_n: number;
  wind_dir_deg: number;
  kp_scale: number;
  action_delay_steps: number;
  obs_noise_scale: number;
}

export interface PolicyCamera {
  mode: string;
  azimuth: number;
  elevation: number;
  distance_scale: number;
  pan: [number, number] | number[];
  preset?: string;
}

export interface PolicyTelemetryHistory {
  t: number[];
  base_z: number[];
  pitch?: number[];
  roll?: number[];
  tilt_deg: number[];
  v_fwd: number[];
  torque_rms: number[];
  grf_total: number[];
  left_contact?: number[];
  right_contact?: number[];
}

export interface PolicyStressScenario {
  id: string;
  label: string;
  passed: boolean;
  survived_s: number;
  target_s: number;
  max_tilt_deg: number;
  torque_rms_nm: number;
  torque_sat_pct: number;
  mean_slip_mm_s: number;
  v_fwd_mean: number;
  note: string;
}

export interface PolicyStressReport {
  ok: boolean;
  policy_id: string;
  model_id: string;
  tested_at: number;
  passed_count: number;
  total_count: number;
  readiness_score: number;
  verdict: 'READY' | 'CONDITIONAL' | 'NOT_READY' | string;
  scenarios: PolicyStressScenario[];
  bottlenecks: string[];
}

export interface RLPreparedMotion {
  ok?: boolean;
  motion_id: string;
  motion_name: string;
  model_id: string;
  ref_npz: string;
  frames: number;
  duration_s: number;
  v_fwd_max?: number;
  v_lat_max?: number;
  suggested_policy_id?: string;
  suggested_prompt: string;
}

export interface PolicyRunnerState {
  ok?: boolean;
  running: boolean;
  paused: boolean;
  policy_id: string | null;
  model_id: string;
  cmd_vel: { vx: number; vy: number; yaw_rate: number };
  step_count?: number;
  sim_time: number;
  base_z: number;
  base_rpy: [number, number, number] | number[];
  v_fwd?: number;
  v_lat?: number;
  yaw_rate?: number;
  torque_rms_nm?: number;
  peak_torque_nm?: number;
  torque_sat_pct?: number;
  left_grf_n?: number;
  right_grf_n?: number;
  slip_mm_s?: number;
  phase_pct?: number | null;
  cycle_time?: number | null;
  fell: boolean;
  finite?: boolean;
  foot_contacts: [boolean, boolean] | boolean[];
  last_push?: { force_n: number; angle_deg: number; duration_s: number; t: number } | null;
  environment?: PolicyEnvironment;
  camera?: PolicyCamera;
  history?: PolicyTelemetryHistory;
  recording?: boolean;
}

export interface PolicyWsFrame {
  type: 'policy_frame' | 'policy_webgl_frame' | string;
  t?: number;
  frame_jpeg?: string;
  state?: PolicyRunnerState;
  model_id?: string;
  scene_epoch?: number;
  ngeom?: number;
  geom_xpos_b64?: string;
  geom_xmat_b64?: string;
  ghost_geom_xpos_b64?: string;
  ghost_geom_xmat_b64?: string;
  com_xyz?: [number, number, number] | null;
  com_vel_xyz?: [number, number, number] | null;
  cop_xyz?: [number, number, number] | null;
  contacts?: Frame3D['contacts'];
  joint_states?: Frame3D['joint_states'];
  perturb?: Frame3D['perturb'];
  telemetry?: Partial<SimTelemetry>;
  environment?: PolicyEnvironment;
}

export interface EnvMirrorSpec {
  key: string;
  label: string;
  index_url: string;
}

export interface EnvCategorySummary {
  key: string;
  title: string;
  order: number;
  total: number;
  ok: number;
  missing_required: number;
  missing_optional: number;
  warnings: number;
}

export interface EnvComponentStatus {
  id: string;
  name: string;
  category: string;
  category_title: string;
  required: boolean;
  description: string;
  status: 'ok' | 'missing' | 'outdated' | 'warning' | 'error';
  installed_version: string;
  expected_version: string;
  detail: string;
  hint: string;
  can_auto_deploy: boolean;
  deploy_action_label: string;
  estimated_size_mb: number;
  docs_url: string;
  manual_command: string;
  actions: string[];
  tags: string[];
  meta?: Record<string, unknown>;
}

export interface EnvStatusReport {
  ok: boolean;
  readiness: 'ready' | 'degraded' | 'missing_required';
  checked_at: number;
  active_job_id: string | null;
  summary: {
    total: number;
    ok: number;
    missing_required: number;
    missing_optional: number;
    warnings: number;
    auto_deployable_missing: number;
    auto_deployable_ids: string[];
    estimated_download_mb: number;
  };
  system: {
    os: string;
    os_release: string;
    arch: string;
    python_version: string;
    python_executable: string;
    in_venv: boolean;
    venv_exists: boolean;
    mjpython_exists: boolean;
    cpu_count: number;
    ram_gb: number | null;
    disk_free_gb: number | null;
    root_dir: string;
  };
  mirror: EnvMirrorSpec;
  mirrors: EnvMirrorSpec[];
  categories: EnvCategorySummary[];
  components: EnvComponentStatus[];
}

export interface EnvDeployJob {
  job_id: string;
  component_ids: string[];
  mirror_key: string;
  mirror_url: string;
  dry_run: boolean;
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  progress: number;
  current_component: string;
  current_step: string;
  error: string;
  logs: string[];
  log_count: number;
  component_results: Record<string, { status: string; elapsed_s?: number; error?: string }>;
  post_status?: EnvStatusReport;
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
}

/* =========================================================================
 * BYOGPU Compute Backends & Sim2Real Readiness / Bundle Export
 * ========================================================================= */

export type ComputeTargetKind = 'local' | 'ssh' | 'colab' | 'custom';

export interface ComputeTarget {
  id: string;
  name: string;
  kind: ComputeTargetKind | string;
  enabled: boolean;
  description?: string;
  gpu_hint?: string;
  host?: string;
  port?: number;
  user?: string;
  identity_file?: string;
  remote_workdir?: string;
  python_bin?: string;
  conda_env?: string;
  builtin?: boolean;
}

export interface ComputeTargetsResponse {
  ok: boolean;
  default_target_id: string;
  targets: ComputeTarget[];
  providers?: string[];
}

export interface ComputeProbeGpu {
  name: string;
  vram_gb?: number | null;
  index?: number;
  utilization_pct?: number | null;
}

export interface ComputeProbeResult {
  target_id: string;
  kind: string;
  available: boolean;
  status: 'ready' | 'degraded' | 'unavailable' | string;
  accelerator: string;
  gpus: ComputeProbeGpu[];
  python_version?: string;
  jax_mjx_ready?: boolean;
  torch_ready?: boolean;
  detail?: string;
  checked_at?: number | string;
}

export interface ComputeProbeResponse {
  ok: boolean;
  results: ComputeProbeResult[];
}

export interface RLFrameworkInfo {
  id: 'mjx' | 'pytorch_mjlab' | string;
  name: string;
  description: string;
  installed: boolean;
  packages?: Record<string, boolean>;
  install_hint?: string;
}

export interface RLFrameworksResponse {
  ok?: boolean;
  default?: string;
  default_framework?: string;
  frameworks: RLFrameworkInfo[];
}

export interface LeRobotQualityReport {
  score?: number;
  quality_score?: number;
  grade?: 'A' | 'B' | 'C' | 'D' | 'F' | string;
  smoothness?: number;
  smoothness_score?: number;
  limit_saturation_pct?: number;
  joint_limit_saturation_pct?: number;
  foot_skating_mm_s?: number;
  fps?: number;
  frames?: number;
  warnings?: string[];
  summary?: string;
  [key: string]: unknown;
}

export interface LeRobotExportResponse {
  ok: boolean;
  motion_id?: string;
  format_version?: string;
  filename: string;
  path?: string;
  download_url: string;
  size_bytes?: number;
  frames?: number;
  fps?: number;
  quality?: LeRobotQualityReport;
  quality_report?: LeRobotQualityReport;
  score?: number;
  grade?: string;
}

export interface Sim2RealTargetSdk {
  id: string;
  name?: string;
  label?: string;
  description: string;
  language: string;
  transport?: string;
}

export interface Sim2RealTargetsResponse {
  ok: boolean;
  targets: Sim2RealTargetSdk[];
}

export interface Sim2RealGateCheck {
  id: string;
  name: string;
  status: 'pass' | 'warn' | 'fail' | string;
  measured: string | number | boolean | Record<string, unknown> | null;
  threshold: string | number | boolean | Record<string, unknown> | null;
  detail: string;
  measured_display?: string;
  threshold_display?: string;
  fix_action?: 'run_eval' | 'run_stress' | null;
}

export interface Sim2RealReadinessReport {
  ok?: boolean;
  run_id: string;
  ready: boolean;
  verdict?: 'ready' | 'conditional' | 'incomplete' | 'blocked';
  score: number;
  grade: 'A' | 'B' | 'C' | 'F' | string;
  model_id?: string;
  target_robot?: string;
  control_hz?: number;
  obs_dim?: number;
  action_dim?: number;
  contract?: {
    obs_dim?: number;
    action_dim?: number;
    control_hz?: number;
    [key: string]: unknown;
  };
  gates?: Sim2RealGateCheck[];
  checks?: Sim2RealGateCheck[];
  safety_envelope: Record<string, number | number[] | string | boolean>;
  recommendations: string[];
}

export interface Sim2RealExportResponse {
  ok: boolean;
  run_id: string;
  target_sdk: string;
  filename: string;
  path: string;
  download_url: string;
  size_bytes: number;
  sha256: string;
  readiness?: Sim2RealReadinessReport;
  files: string[];
}
