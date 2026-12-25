/* =========================================================================
 * System-0 RL Training & Learning Cockpit (RL Lab + Sim2Sim Policy Runner)
 * ========================================================================= */

export type RLTaskType = 'stand' | 'walk' | 'shanshenbu' | string;

export interface ColabSessionItem {
  name: string;
  gpu: string;
  raw?: string;
}

export interface ColabStatus {
  installed?: boolean;
  available?: boolean;
  cli_path?: string;
  balance: number | null;
  usage_rate: number | null;
  active_assignments?: number;
  sessions: ColabSessionItem[];
  cached?: boolean;
  error?: string;
}

export interface RLGpuStats {
  name?: string;
  gpu_name?: string;
  util_pct?: number;
  gpu_util?: number;
  gpu_util_pct?: number;
  util_gpu_pct?: number;
  mem_used_mb?: number;
  memory_used_mb?: number;
  vram_used_mb?: number;
  mem_total_mb?: number;
  memory_total_mb?: number;
  vram_total_mb?: number;
  temp_c?: number;
  temperature_c?: number;
  power_w?: number;
  driver_version?: string;
}

export interface RLTelemetryPoint {
  iter: number;
  env_steps?: number;
  fps?: number;
  ep_len?: number;
  ep_ret?: number;
  step_reward?: number;
  reward_terms?: Record<string, number>;
  r_alive?: number;
  r_lin_vel?: number;
  r_root_vel?: number;
  r_upright?: number;
  r_height?: number;
  r_gait?: number;
  r_reg?: number;
  r_q_lower?: number;
  r_q_upper?: number;
  r_dq?: number;
  r_feet_pos?: number;
  r_foot_slip?: number;
  pelvis_z?: number;
  tilt_deg?: number;
  vel_err?: number;
  joint_err?: number;
  joint_err_rad?: number;
  lower_err_rad?: number;
  upper_err_rad?: number;
  feet_err_m?: number;
  rfoot_z_max?: number;
  rfoot_z_max_cm?: number;
  v_lat_p95?: number;
  v_fwd?: number;
  foot_h_max?: number;
  slip_mps?: number;
  torque_rms?: number;
  fall_rate?: number;
  approx_kl?: number;
  entropy?: number;
  lr?: number;
  [key: string]: any;
}

export interface RLActiveJob {
  job_id?: string | null;
  run_id?: string;
  stage?: string;
  task: RLTaskType;
  policy_id: string;
  policy_name: string;
  gpu: string;
  session: string;
  status: 'idle' | 'starting' | 'running' | 'completed' | 'failed' | 'stopped';
  progress_pct: number;
  iter?: number;
  iterations?: number;
  max_iterations?: number;
  num_envs?: number;
  reward_overrides?: Record<string, number | string>;
  elapsed_sec: number;
  gpu_stats?: RLGpuStats | null;
  latest_metrics?: RLTelemetryPoint | null;
  history: RLTelemetryPoint[];
  logs: string[];
  error?: string;
}

export interface RLSim2SimPushItem {
  force_n: number;
  forward_ok: boolean;
  lateral_ok: boolean;
  both_ok: boolean;
}

export interface RLMotionFidelity {
  pelvis_lat_travel_m: number;
  ref_pelvis_lat_travel_m: number;
  lat_travel_ratio_pct: number;
  pelvis_crouch_m: number;
  ref_pelvis_crouch_m: number;
  crouch_ratio_pct: number;
  right_foot_max_lift_m: number;
  ref_right_foot_max_lift_m: number;
  foot_lift_ratio_pct: number;
  lower_span_ratio_pct: number;
  upper_span_ratio_pct: number;
  worst_joints?: Array<{ joint: string; ref_span_rad: number; actual_span_rad: number; ratio_pct: number }>;
  pass_verdict: 'PASS' | 'UNDER_AMPLITUDE' | 'FELL' | string;
}

export interface RLSim2SimEval {
  policy_id?: string;
  model_id?: string;
  cmd_vel?: { vx: number; vy: number; yaw_rate: number };
  unperturbed?: {
    survived_sec?: number;
    target_sec?: number;
    survived_full?: boolean;
    fell?: boolean;
    mean_tilt_deg?: number;
    max_tilt_deg?: number;
    mean_base_z?: number;
    mean_vel_err_mps?: number;
    mean_torque_rms_nm?: number;
    lower_joint_rmse_rad?: number;
    lower_joint_rmse_deg?: number;
    upper_joint_rmse_rad?: number;
    upper_joint_rmse_deg?: number;
  };
  max_survived_push_n?: number;
  push_sweep?: RLSim2SimPushItem[];
  motion_fidelity?: RLMotionFidelity;
  mp4?: { ok?: boolean; filename?: string; path?: string } | null;
  [key: string]: any;
}

export interface RLRunSummary {
  run_id: string;
  policy_id: string;
  family?: string;
  version?: number | null;
  is_legacy?: boolean;
  disk_bytes?: number;
  name: string;
  task: RLTaskType;
  elapsed_sec?: number;
  train_iterations?: number;
  train_total_steps?: number;
  has_onnx: boolean;
  installed_in_studio: boolean;
  final_metrics?: RLTelemetryPoint;
  sim2sim_eval?: RLSim2SimEval | null;
  reward_config?: Record<string, number | string>;
}

export interface RLRunDetailResponse {
  ok: boolean;
  run_id: string;
  policy_meta?: Record<string, any> | null;
  metrics_history?: {
    policy_id?: string;
    task?: string;
    elapsed_sec?: number;
    history?: RLTelemetryPoint[];
    reward_config?: Record<string, number | string>;
  } | null;
  sim2sim_eval?: RLSim2SimEval | null;
}

export interface RLPolicySummary {
  policy_id: string;
  name: string;
  model_id: string;
  obs_dim: number;
  action_dim: number;
  control_hz: number;
  source_repo?: string;
  license?: string;
  family?: string;
  version?: number | null;
  is_legacy?: boolean;
  disk_bytes?: number;
}

export interface RLAblationRow {
  run_id?: string;
  policy_id: string;
  label: string;
  task: RLTaskType;
  survived_sec?: number;
  survived_full?: boolean;
  mean_tilt_deg?: number;
  max_tilt_deg?: number;
  mean_vel_err_mps?: number;
  mean_torque_rms_nm?: number;
  max_survived_push_n?: number;
  motion_fidelity_verdict?: string | null;
  lower_span_ratio_pct?: number | null;
  foot_lift_ratio_pct?: number | null;
  lat_travel_ratio_pct?: number | null;
  train_steps?: number;
  elapsed_sec?: number;
  has_eval?: boolean;
  has_onnx?: boolean;
  installed_in_studio?: boolean;
  stress_score?: number | null;
  stress_verdict?: string | null;
  stress_passed_count?: number | null;
  stress_total_count?: number | null;
}

export interface RLContractResponse {
  ok?: boolean;
  version?: string;
  minimal_policy_meta?: Record<string, unknown>;
  policy_meta_schema?: Record<string, unknown>;
  onnx_io?: Record<string, unknown>;
  api_examples?: {
    upload_policy?: { curl?: string; endpoint?: string };
    start_training?: { curl?: string; endpoint?: string };
  };
  examples?: {
    curl?: string;
    python?: string;
    policy_meta?: Record<string, unknown>;
  };
  [key: string]: unknown;
}

export interface RLLegacyCandidate {
  policy_id: string;
  family: string;
  version: number;
  latest_version: number;
  paths: string[];
  disk_bytes: number;
  disk_mb: number;
}

export interface RLOverviewResponse {
  ok: boolean;
  colab: ColabStatus;
  active_job: RLActiveJob | null;
  runs: RLRunSummary[];
  policies: RLPolicySummary[];
  ablation_rows: RLAblationRow[];
  legacy_summary?: {
    legacy_count: number;
    reclaimable_bytes: number;
    reclaimable_mb: number;
    candidates: RLLegacyCandidate[];
  };
}

export interface RLRewardNote {
  key: string;
  value?: number;
  reason: string;
}

export interface RLDiagnosisIssue {
  code?: string;
  severity?: 'high' | 'medium' | 'low' | string;
  title?: string;
  detail?: string;
}

export interface RLDiagnosis {
  status?: string;
  summary_zh?: string;
  issues?: Array<string | RLDiagnosisIssue>;
  suggestions?: string[];
  metrics_summary?: Record<string, any>;
}

export interface RLNLPlanResponse {
  ok: boolean;
  source?: string;
  planner_source?: 'llm' | 'rule_fallback' | string;
  planner_model?: string;
  mode: 'train' | 'eureka_diagnose' | 'eureka_refine' | 'diagnose' | 'eureka' | 'new_task' | 'eval' | string;
  task: 'stand' | 'walk' | 'shanshenbu';
  gpu?: string;
  iterations?: number;
  num_envs?: number;
  policy_id?: string;
  policy_name?: string;
  reward_overrides?: Record<string, number>;
  reward_notes?: RLRewardNote[] | Record<string, string>;
  estimated_minutes?: number;
  estimated_compute_units?: number;
  explanation_zh?: string;
  rationale?: string;
  summary?: string;
  diagnosis?: RLDiagnosis | string[];
  train_config?: {
    task?: 'stand' | 'walk' | 'shanshenbu';
    gpu?: string;
    iterations?: number;
    num_envs?: number;
    policy_id?: string;
    policy_name?: string;
    reward_overrides?: Record<string, number>;
    keep_session?: boolean;
    session?: string;
  };
}
