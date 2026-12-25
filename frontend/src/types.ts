export type ViewTab = 'studio' | 'learn' | 'motion' | 'playground' | 'rl_lab';
export type PointerMode = 'orbit' | 'perturb' | 'ik' | 'throw';
export type RenderMode = 'webgl' | 'mujoco';
export type ControlMode = 'standing_hold' | 'pd_servo' | 'free_physics' | 'paused';
export type SurfacePreset = 'asphalt' | 'rubber' | 'wet_tile' | 'ice';
export type GravityPreset = 'earth' | 'moon' | 'mars' | 'jupiter' | 'zero_g' | 'custom';

export interface ModelSpec {
  id: string;
  name: string;
  vendor?: string;
  category: 'robotera' | 'humanoid' | 'hand_arm' | 'quadruped_fun' | string;
  robot_type?: string;
  dof?: number;
  description?: string;
  tag?: string;
  asset_ready?: boolean;
  fetch_source?: string;
  builtin?: boolean;
}

export interface PresetAction {
  id: string;
  label: string;
  description?: string;
  category?: string;
}

export interface JointInfo {
  id?: number;
  name: string;
  label?: string;
  label_zh?: string;
  part?: string;
  group?: string;
  body_id?: number;
  body_name?: string;
  qpos_adr?: number;
  value: number;
  min?: number;
  max?: number;
  lo?: number;
  hi?: number;
  torque?: number;
}

export interface SimOverlays {
  contact_points: boolean;
  contact_forces: boolean;
  com: boolean;
  joint_axes: boolean;
  collision_hulls: boolean;
  trail?: boolean;
}

export interface SimEnvironment {
  gravity_preset: GravityPreset;
  gravity_z: number;
  surface_preset: SurfacePreset;
  friction_mu: number;
  slope_deg: number;
  wind_n: number;
}

export interface SimTelemetry {
  base_z: number;
  fell: boolean;
  upright_z: number;
  tilt_deg: number;
  contacts_count: number;
  self_collision_count: number;
  left_grf_n: number;
  right_grf_n: number;
  total_grf_n?: number;
  foot_slip_mps: number;
  friction_utilization: number;
  peak_torque_nm: number;
  com_xyz: [number, number, number];
  cop_xyz?: [number, number, number] | null;
  com_margin_cm?: number;
  sim_time?: number;
  environment?: SimEnvironment;
  arena_stats?: {
    survived_s?: number;
    max_tilt_deg?: number;
    impacts_survived?: number;
    max_impulse_ns?: number;
    stability_score?: number;
    gauntlet_active?: boolean;
    wave?: number;
    gauntlet_wave?: number;
  };
}

export interface SimState {
  model_id: string;
  model_name?: string;
  robot_type?: string;
  control_mode: ControlMode;
  control_mode_label?: string;
  scene_epoch?: number;
  params: {
    gravity_preset: string;
    gravity_z: number;
    speed: number;
    kp: number;
    kd: number;
  };
  environment?: SimEnvironment;
  overlays: SimOverlays;
  presets: PresetAction[];
  joints?: JointInfo[];
  active_action?: {
    kind?: string;
    id?: string;
    action_id?: string;
    label?: string;
    t?: number;
  } | null;
  metrics?: Partial<SimTelemetry>;
  telemetry?: SimTelemetry;
  visual?: {
    visual_preset: string;
    color_scheme: string;
    camera_mode: string;
    material_override: boolean;
  };
  camera?: {
    azimuth: number;
    elevation: number;
    distance_scale: number;
    pan?: number[];
  };
  selected_body?: {
    hit?: boolean;
    body_id?: number;
    body_name?: string;
    geom_name?: string;
    mass?: number;
    pos?: [number, number, number];
    joints?: string[];
  } | null;
  using_builtin_fallback?: boolean;
  requested_model_id?: string;
  fallback_reason?: string;
  builtin_model_id?: string;
}

export interface SceneGeomSpec {
  id: number;
  name: string;
  body_id: number;
  body_name: string;
  role: 'visual' | 'collision' | 'floor' | 'prop';
  type: 'plane' | 'sphere' | 'capsule' | 'ellipsoid' | 'cylinder' | 'box' | 'mesh';
  size: [number, number, number];
  mesh_id: number;
  rgba: [number, number, number, number];
  part_class?: string;
  metalness?: number;
  roughness?: number;
  pos?: [number, number, number];
  mat?: number[];
  is_projectile?: boolean;
  is_ramp?: boolean;
}

export interface SceneMeshSpec {
  id: number;
  vert_offset: number;
  vert_count: number;
  face_offset: number;
  face_count: number;
}

export interface SceneManifest {
  ok?: boolean;
  model_id: string;
  scene_epoch?: number;
  ngeom: number;
  nbody: number;
  njnt: number;
  robot_bounds?: {
    center: [number, number, number];
    radius: number;
    min?: [number, number, number];
    max?: [number, number, number];
  };
  geoms: SceneGeomSpec[];
  meshes: SceneMeshSpec[];
  mesh_buffer?: {
    total_verts?: number;
    total_faces?: number;
    verts_byte_length?: number;
    faces_byte_offset?: number;
    faces_byte_length?: number;
    url: string;
  };
  joints: Array<{
    id: number;
    name: string;
    body_id: number;
    body_name: string;
    type: string;
    range: [number, number];
    qpos_adr: number;
  }>;
}

export interface Frame3D {
  type?: string;
  model_id?: string;
  scene_epoch?: number;
  control_mode?: ControlMode;
  geom_xpos_b64?: string;
  geom_xmat_b64?: string;
  ghost_geom_xpos_b64?: string;
  ghost_geom_xmat_b64?: string;
  frame_jpeg?: string;
  com_xyz?: [number, number, number];
  com_vel_xyz?: [number, number, number];
  cop_xyz?: [number, number, number] | null;
  contacts?: Array<{
    pos: [number, number, number];
    force: [number, number, number];
    normal_n: number;
    foot: 'left' | 'right' | 'other';
  }>;
  joint_states?: Array<{
    id: number;
    name: string;
    body_id: number;
    body_name: string;
    anchor: [number, number, number];
    axis: [number, number, number];
    q: number;
    lo: number;
    hi: number;
    torque: number;
  }>;
  perturb?: {
    active: boolean;
    pos: [number, number, number];
    force: [number, number, number];
  };
  telemetry?: SimTelemetry;
  metrics?: Partial<SimTelemetry>;
  overlays?: SimOverlays;
  params?: SimState['params'];
  environment?: SimEnvironment;
  active_action?: SimState['active_action'];
  camera?: SimState['camera'];
  selected_body?: SimState['selected_body'];
  joints?: JointInfo[];
  joint_values?: Record<string, number>;
  fps?: number;
}

export interface PickedBodyInfo {
  body_id: number;
  body_name: string;
  joint_name?: string;
  q?: number;
  lo?: number;
  hi?: number;
  torque?: number;
  point_mujoco?: [number, number, number];
}

export interface ToolCallItem {
  id?: string;
  name: string;
  arguments?: Record<string, unknown>;
  result?: Record<string, unknown>;
  status: 'running' | 'done' | 'error';
}

export interface ComparisonCardData {
  kind?: string;
  title: string;
  subtitle?: string;
  description?: string;
  label_a?: string;
  label_b?: string;
  metrics_a?: Record<string, number | string | boolean>;
  metrics_b?: Record<string, number | string | boolean>;
  rows?: Array<{
    key: string;
    label: string;
    unit?: string;
    a: number | string | boolean;
    b: number | string | boolean;
    primary?: boolean;
  }>;
  curves_a?: { t?: number[]; base_z?: number[]; tilt_deg?: number[]; torque_nm?: number[] };
  curves_b?: { t?: number[]; base_z?: number[]; tilt_deg?: number[]; torque_nm?: number[] };
  variant_a?: {
    label: string;
    metrics: Record<string, number | string | boolean>;
    curves?: { t?: number[]; base_z?: number[]; tilt_deg?: number[]; torque_nm?: number[] };
  };
  variant_b?: {
    label: string;
    metrics: Record<string, number | string | boolean>;
    curves?: { t?: number[]; base_z?: number[]; tilt_deg?: number[]; torque_nm?: number[] };
  };
  winner_note?: string;
  engineering_takeaway?: string;
  takeaway?: string;
}

export interface RichCardItem {
  id: string;
  card_type:
    | 'sim2real'
    | 'dr_sweep'
    | 'filmstrip'
    | 'rl_plan'
    | 'rl_compare'
    | 'mjcf_audit'
    | 'sim2sim_audit'
    | string;
  tool: string;
  data: any;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  mode?: string;
  streaming?: boolean;
  thinkingText?: string;
  toolCalls?: ToolCallItem[];
  comparisonCards?: ComparisonCardData[];
  richCards?: RichCardItem[];
}

export interface NLConfig {
  ok?: boolean;
  configured: boolean;
  masked_key: string;
  provider: string;
  base_url: string;
  model: string;
  use_llm: boolean;
  source?: string;
  providers?: Array<{ id: string; label?: string; base_url?: string; default_model?: string }> | string[];
}

export interface GatewayProbe {
  available: boolean;
  base_url: string;
  models: string[];
  recommended_model?: string;
}

export interface LearnExperimentSpec {
  id: string;
  title: string;
  hypothesis?: string;
  variant_a: { label: string; config?: Record<string, unknown> };
  variant_b: { label: string; config?: Record<string, unknown> };
  metrics_focus?: string[];
  takeaway?: string;
}

export interface LearnModule {
  id: string;
  index: string;
  title: string;
  subtitle: string;
  level: string;
  duration_min: number;
  target_view: string;
  interaction_mode: string;
  summary: string;
  concept_30s?: string;
  equation?: string;
  equation_note?: string;
  key_concepts: string[];
  tasks: Array<{ id?: string; text: string } | string>;
  sim_config?: Record<string, unknown>;
  experiments?: LearnExperimentSpec[];
  coach_prompts?: string[];
  interactive_sliders?: string[];
  references?: Array<{ title: string; url?: string; note?: string }>;
}

export interface MotionItem {
  motion_id: string;
  name?: string;
  model_id: string;
  duration?: number;
  fps?: number;
  frames?: number;
  source_video?: string;
  created_at?: string;
  mean_joint_err?: number;
  foot_skating_mm_s?: number;
  limit_hit_rate?: number;
  self_collision_rate?: number;
  has_skeleton?: boolean;
  has_video?: boolean;
}

export interface PoseTrackData {
  ok: boolean;
  motion_id: string;
  fps: number;
  duration: number;
  video_width: number;
  video_height: number;
  edges: Array<[number, number]>;
  landmark_names?: string[];
  timestamps: number[];
  image_xy: number[][][];
  world_xyz?: number[][][];
  visibility: number[][];
  foot_contact: number[][];
  frame_err_m?: number[];
  self_collisions?: number[];
  has_video: boolean;
  video_url?: string | null;
  calibration?: {
    height_offset_m: number;
    mirror: boolean;
    trunk_pitch_deg: number;
    smooth_strength: number;
    trim_start_s?: number | null;
    trim_end_s?: number | null;
  };
}

export interface ShowdownResult {
  ok: boolean;
  motion_id: string;
  motion_name?: string;
  model_id: string;
  scene_model_id?: string;
  ngeom?: number;
  controller: string;
  policy_id?: string | null;
  feasibility_score: number;
  joint_rmse_deg: number;
  root_drift_m: number;
  com_outside_pct: number;
  torque_saturation_pct: number;
  self_collision_frames: number;
  survival_pct: number;
  fall_time_s: number | null;
  max_tilt_deg: number;
  peak_torque_nm: number;
  left_grf_peak_n?: number;
  right_grf_peak_n?: number;
  verdict: string;
  diagnostics: string[];
  timeline: Array<{
    t: number;
    kin_base_z: number;
    phy_base_z: number;
    joint_rmse_deg: number;
    tilt_deg: number;
    grf_n: number;
    fell: boolean;
    geom_xpos_b64?: string;
    geom_xmat_b64?: string;
    ghost_geom_xpos_b64?: string;
    ghost_geom_xmat_b64?: string;
  }>;
}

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
    title?: string;
    kind?: string;
    rawInput?: Record<string, unknown>;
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
  commits_behind?: number;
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
