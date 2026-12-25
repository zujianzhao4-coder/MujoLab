export type ActivityId = 'scene' | 'motion' | 'train' | 'verify' | 'labs';

export type CenterTabId =
  | 'stage'
  | 'assets'
  | 'motion'
  | 'rl_lab'
  | 'sim2sim'
  | 'sim2real'
  | 'run_diff'
  | 'learn'
  | 'playground'
  | 'settings';

export type BottomTabId = 'terminal' | 'problems' | 'telemetry';

export interface AgentContextPill {
  id: string;
  kind: 'model' | 'run' | 'body' | 'gate' | 'motion';
  label: string;
  value: string;
  pinned?: boolean;
  payload?: Record<string, unknown>;
}

export interface ProblemItem {
  id: string;
  severity: 'error' | 'warn';
  source: 'Sim2Real' | 'MJCF' | 'Physics' | 'Env';
  title: string;
  detail: string;
  metric?: string;
  fixLabel?: string;
  onFix?: () => void;
  onAskAgent?: () => void;
}

export interface TelemetrySample {
  t: number;
  baseZ: number;
  tiltDeg: number;
  grfTotal: number;
  leftGrf: number;
  rightGrf: number;
  torqueNm: number;
}
