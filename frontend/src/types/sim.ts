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
