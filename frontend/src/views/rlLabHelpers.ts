import type { RLFrameworkInfo, RLSim2SimEval, RLTelemetryPoint } from '@/types';

export const FALLBACK_RL_FRAMEWORKS: RLFrameworkInfo[] = [
  {
    id: 'mjx',
    name: 'MuJoCo MJX (JAX)',
    description: '基于 JAX/XLA 的高并行 GPU 物理仿真，适合千级并行环境 PPO 训练',
    installed: true,
    packages: { jax: true, mujoco_mjx: true },
  },
  {
    id: 'pytorch_mjlab',
    name: 'PyTorch / mjlab',
    description: '基于 PyTorch 与 mjlab / MuJoCo Warp，便于对接 rsl_rl 与自定义网络',
    installed: false,
    packages: { torch: false, mjlab: false },
    install_hint: 'pip install torch mjlab rsl-rl-lib',
  },
];

export const RAD_TO_DEG = 180 / Math.PI;

export const QUICK_CHIPS: Array<{ label: string; prompt: string }> = [
  {
    label: '抗推站立',
    prompt: '给 RobotEra L7 训练抗 130N 推力、低打滑且骨盆稳定在 0.87m 的站立策略，L4 GPU 120 轮',
  },
  {
    label: '全向行走',
    prompt: '给 L7 训练支持前后行走与原地转向的全向步态策略，优化抬脚净空与步态节律，L4 GPU 250 轮',
  },
  {
    label: '闪身步模仿',
    prompt: '基于 163 维 BeyondMimic 目标条件观测与残差动作训练 L7 29 轴完整闪身步，重点冲高右脚抬升与侧向爆发幅度，320 轮',
  },
  {
    label: '智能诊断',
    prompt: '分析当前策略的训练曲线与真重力评测表现，诊断倾角、滑移与收敛问题并生成下一轮权重优化方案',
  },
];

export const REWARD_LABELS: Record<string, { label: string; color: string }> = {
  r_alive: { label: '存活基础', color: '#059669' },
  r_upright: { label: '躯干直立', color: '#0071E3' },
  r_height: { label: '骨盆高度', color: '#0284C7' },
  r_lin_vel: { label: '速度跟踪', color: '#4F46E5' },
  r_root_vel: { label: '根部速度', color: '#4F46E5' },
  r_gait: { label: '步态节律', color: '#0D9488' },
  r_q_lower: { label: '下肢关节跟踪', color: '#0071E3' },
  r_q_upper: { label: '上肢姿态协同', color: '#4F46E5' },
  r_dq: { label: '关节速度跟踪', color: '#0284C7' },
  r_feet_pos: { label: '足端落点轨迹', color: '#0D9488' },
  r_foot_slip: { label: '足底防打滑', color: '#EA580C' },
  r_reg: { label: '能耗与滑移惩罚', color: '#D97706' },
};

export const LEARN_CARDS: Array<{ title: string; subtitle: string; body: string; keyPoint: string }> = [
  {
    title: '控制闭环',
    subtitle: '50Hz 决策 · 500Hz 力矩执行',
    body: '策略网络每 20ms 读取关节角度、速度与机身姿态，输出平滑的目标关节偏移量；底层 500Hz PD 控制器将其转换为电机力矩，确保结果可直接迁移到真实重力物理环境。',
    keyPoint: '电机力矩均方根越平稳，动作越柔顺且不易发散。',
  },
  {
    title: '奖励与防作弊',
    subtitle: '目标收益与物理约束平衡',
    body: '若只奖励不倒地和速度跟踪，策略容易钻空子（例如碎步抖动或膝盖反折锁定）。同时约束足底滑移、动作变化率与能耗，才能学出自然稳健的真实步态。',
    keyPoint: '若存活满时长但滑移偏高，可适当加重足底滑移惩罚。',
  },
  {
    title: 'BeyondMimic 残差模仿',
    subtitle: '163 维目标条件 · 动态帧 RSI',
    body: '策略直接观测当前与 5 步前瞻参考关节误差，在参考轨迹上叠加残差力矩补偿，并对 4 段高动态爆发帧实施 3× 重点采样，避免策略退化为原地站桩。',
    keyPoint: '通过动作跟踪指标同时验证横向位移、抬脚高度与逐关节摆幅。',
  },
  {
    title: '域随机化',
    subtitle: '真重力泛化与抗扰能力',
    body: '训练过程中在随机时间施加不同方向的外力推搡，并加入观测噪声与初始姿态扰动，迫使策略在失衡前主动调整落脚点与重心。',
    keyPoint: '右侧真重力预览可直接施加 60N–150N 外力检验泛化表现。',
  },
];

export function isFiniteNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

export function formatDuration(sec?: number): string {
  if (!isFiniteNum(sec) || sec < 0) return '—';
  const total = Math.round(sec);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export function formatSci(v: number): string {
  if (!Number.isFinite(v)) return '—';
  return v === 0 ? '0' : v.toExponential(1);
}

export function friendlyTaskName(task?: string): string {
  const t = (task || '').toLowerCase();
  if (t.includes('kungfu') || t.includes('kick')) return '功夫双踢腿';
  if (t.includes('jump') || t.includes('squat')) return '深蹲纵跳';
  if (t.includes('shan') || t.includes('mimic')) return '闪身步';
  if (t.includes('walk')) return '全向行走';
  if (t.includes('stand')) return '抗推站立';
  if (t.includes('pd') || t.includes('baseline')) return '纯 PD 基线';
  return task || '自定义策略';
}

export function friendlyRunLabel(runId: string, task?: string, fallbackName?: string): string {
  const id = (runId || '').toLowerCase();
  const t = (task || '').toLowerCase();
  const verMatch = runId.match(/[_-]v(\d+)$/i);
  const verSuffix = verMatch && verMatch[1] !== '1' ? ` v${verMatch[1]}` : '';

  if (id.includes('baseline') || t.includes('baseline') || t === 'pd') return '纯 PD 基线';
  if (id.includes('kungfu') || id.includes('kick') || t.includes('kick')) return `功夫双踢腿 · 29轴${verSuffix}`;
  if (id.includes('jump') || id.includes('squat') || t.includes('jump')) return `深蹲纵跳 · 29轴${verSuffix}`;
  if (id.includes('shanshenbu') || t.includes('shan') || t.includes('mimic')) return `闪身步 · 29轴${verSuffix}`;
  if (id.includes('walk') || t.includes('walk')) return `全向行走${verSuffix}`;
  if (id.includes('stand') || t.includes('stand')) return `抗推站立${verSuffix}`;
  return fallbackName || runId;
}

export function pickLatestPolicyId(ids: string[], prefix: string): string | undefined {
  const pref = prefix.toLowerCase();
  const matches = ids.filter((id) => Boolean(id) && id.toLowerCase().startsWith(pref));
  if (!matches.length) return undefined;
  const verOf = (id: string): number => {
    const m = id.match(/[_-]v(\d+)$/i);
    return m ? parseInt(m[1], 10) : -1;
  };
  return [...matches].sort((a, b) => {
    const diff = verOf(b) - verOf(a);
    if (diff !== 0) return diff;
    return b.localeCompare(a, undefined, { numeric: true });
  })[0];
}

export function isWarmupEpLenPoint(p: RLTelemetryPoint, idx: number, arr: RLTelemetryPoint[]): boolean {
  if (!isFiniteNum(p.ep_len)) return true;
  if (p.iter === 1 && p.ep_len >= 499 && (p.fall_rate === 0 || p.fall_rate == null)) return true;
  if (p.iter <= 3 && p.ep_len >= 499 && p.fall_rate === 0) {
    return arr.slice(idx + 1, idx + 4).some((n) => isFiniteNum(n.ep_len) && n.ep_len < 300);
  }
  return false;
}

export function computeSteadyKPIs(
  history: RLTelemetryPoint[],
  latest: RLTelemetryPoint | null,
  sim2simEval: RLSim2SimEval | null,
  isMimic: boolean,
) {
  const base = history.length >= 2 ? (history[0].iter === 1 ? history[1] : history[0]) : null;

  let firstEpIdx = -1;
  let lastEpIdx = -1;
  for (let i = 0; i < history.length; i++) {
    if (!isWarmupEpLenPoint(history[i], i, history)) {
      if (firstEpIdx === -1) firstEpIdx = i;
      lastEpIdx = i;
    }
  }

  const unp = sim2simEval?.unperturbed;
  const latestEpSec =
    lastEpIdx >= 0
      ? (history[lastEpIdx].ep_len as number) / 50
      : isFiniteNum(unp?.survived_sec)
        ? unp.survived_sec
        : null;
  const epFromEval = lastEpIdx < 0 && isFiniteNum(unp?.survived_sec);
  const epDeltaSec =
    firstEpIdx >= 0 && lastEpIdx > firstEpIdx
      ? ((history[lastEpIdx].ep_len as number) - (history[firstEpIdx].ep_len as number)) / 50
      : null;

  const tiltVal = isFiniteNum(latest?.tilt_deg)
    ? latest.tilt_deg
    : isFiniteNum(unp?.mean_tilt_deg)
      ? unp.mean_tilt_deg
      : null;
  const tiltDelta =
    isFiniteNum(latest?.tilt_deg) && isFiniteNum(base?.tilt_deg) ? latest.tilt_deg - base.tilt_deg : null;

  const rawTrackLatest = isMimic ? (latest?.joint_err_rad ?? latest?.joint_err) : latest?.vel_err;
  const rawTrackBase = isMimic ? (base?.joint_err_rad ?? base?.joint_err) : base?.vel_err;
  const trackVal = isFiniteNum(rawTrackLatest)
    ? isMimic
      ? rawTrackLatest * RAD_TO_DEG
      : rawTrackLatest
    : isMimic && isFiniteNum(unp?.lower_joint_rmse_deg)
      ? unp.lower_joint_rmse_deg
      : isFiniteNum(unp?.mean_vel_err_mps)
        ? unp.mean_vel_err_mps
        : null;
  const trackDelta =
    isFiniteNum(rawTrackLatest) && isFiniteNum(rawTrackBase)
      ? isMimic
        ? (rawTrackLatest - rawTrackBase) * RAD_TO_DEG
        : rawTrackLatest - rawTrackBase
      : null;

  const tauVal = isFiniteNum(latest?.torque_rms)
    ? latest.torque_rms
    : isFiniteNum(unp?.mean_torque_rms_nm)
      ? unp.mean_torque_rms_nm
      : null;
  const tauDelta =
    isFiniteNum(latest?.torque_rms) && isFiniteNum(base?.torque_rms)
      ? latest.torque_rms - base.torque_rms
      : null;

  return { latestEpSec, epFromEval, epDeltaSec, tiltVal, tiltDelta, trackVal, trackDelta, tauVal, tauDelta };
}

export function buildRewardItems(
  latest: RLTelemetryPoint | null,
  rewardConfig: Record<string, number | string>,
  isMimic: boolean,
) {
  if (!latest) return [];
  const items: Array<{ key: string; label: string; value: number; color: string }> = [];
  const rt = latest.reward_terms || {};
  const add = (key: string, val: unknown) => {
    if (!isFiniteNum(val)) return;
    const meta = REWARD_LABELS[key] || { label: key, color: '#0071E3' };
    items.push({ key, label: meta.label, value: val, color: meta.color });
  };

  if (isFiniteNum(latest.r_alive)) add('r_alive', latest.r_alive);
  else if (isFiniteNum(rt.alive)) add('r_alive', rt.alive);
  else if (isFiniteNum(rewardConfig.w_alive) && rewardConfig.w_alive > 0) add('r_alive', rewardConfig.w_alive);

  add('r_upright', latest.r_upright ?? rt.upright);
  add('r_height', latest.r_height ?? rt.height);
  if (isMimic) {
    add('r_q_lower', latest.r_q_lower ?? rt.q_lower);
    add('r_q_upper', latest.r_q_upper ?? rt.q_upper);
    add('r_dq', latest.r_dq ?? rt.dq);
    add('r_feet_pos', latest.r_feet_pos ?? rt.feet_pos);
    add('r_root_vel', latest.r_root_vel ?? rt.root_vel);
  } else {
    add('r_dq', latest.r_dq ?? rt.dq);
  }
  if (isFiniteNum(latest.r_lin_vel) && (!isMimic || Math.abs(latest.r_lin_vel) > 1e-4)) add('r_lin_vel', latest.r_lin_vel);
  if (isFiniteNum(latest.r_gait) && Math.abs(latest.r_gait) > 1e-4) add('r_gait', latest.r_gait);
  add('r_foot_slip', latest.r_foot_slip ?? rt.foot_slip);
  add('r_reg', latest.r_reg ?? rt.reg);
  return items;
}

export function synthesizeHistoryLogs(
  runLabel: string,
  history: RLTelemetryPoint[],
  elapsedSec?: number,
): string[] {
  if (!history.length) return ['暂无运行日志。选择已完成策略或启动新训练后将在此显示记录。'];
  const hasMimicFoot = history.some(
    (pt) => isFiniteNum(pt.feet_err_m) || isFiniteNum(pt.rfoot_z_max_cm) || isFiniteNum(pt.rfoot_z_max),
  );
  const lines = [
    `# ${runLabel} · 采样 ${history.length} 轮 · 耗时 ${formatDuration(elapsedSec)}`,
    hasMimicFoot
      ? 'Iter |   Steps  |    FPS | 存活(s) |  收益  | FtErr(m) | RFZcm | 倾角(°) | 滑移(m/s) | 力矩(Nm) |   KL   |   LR'
      : 'Iter |   Steps  |    FPS | 存活(s) |  收益  | 倾角(°) | 滑移(m/s) | 力矩(Nm) |   KL   |   LR',
  ];
  const step = Math.max(1, Math.floor(history.length / 20));
  history.forEach((pt, idx) => {
    if (idx === 0 || idx === history.length - 1 || idx % step === 0) {
      const epSec = isWarmupEpLenPoint(pt, idx, history)
        ? '  —  '
        : ((pt.ep_len as number) / 50).toFixed(1).padStart(5);
      if (hasMimicFoot) {
        const ftErr = isFiniteNum(pt.feet_err_m) ? pt.feet_err_m.toFixed(3).padStart(8) : '    —   ';
        const rfzVal = isFiniteNum(pt.rfoot_z_max_cm)
          ? pt.rfoot_z_max_cm
          : isFiniteNum(pt.rfoot_z_max)
            ? pt.rfoot_z_max * 100
            : null;
        const rfz = rfzVal !== null ? rfzVal.toFixed(1).padStart(5) : '  —  ';
        lines.push(
          `${String(pt.iter).padStart(4)} | ${String(pt.env_steps ?? 0).padStart(8)} | ${String(Math.round(pt.fps ?? 0)).padStart(6)} | ${epSec.padStart(7)} | ${(pt.step_reward ?? 0).toFixed(2).padStart(6)} | ${ftErr} | ${rfz} | ${(pt.tilt_deg ?? 0).toFixed(1).padStart(7)} | ${(pt.slip_mps ?? 0).toFixed(2).padStart(9)} | ${(pt.torque_rms ?? 0).toFixed(1).padStart(8)} | ${(pt.approx_kl ?? 0).toFixed(4).padStart(6)} | ${formatSci(pt.lr ?? 0)}`,
        );
      } else {
        lines.push(
          `${String(pt.iter).padStart(4)} | ${String(pt.env_steps ?? 0).padStart(8)} | ${String(Math.round(pt.fps ?? 0)).padStart(6)} | ${epSec.padStart(7)} | ${(pt.step_reward ?? 0).toFixed(2).padStart(6)} | ${(pt.tilt_deg ?? 0).toFixed(1).padStart(7)} | ${(pt.slip_mps ?? 0).toFixed(2).padStart(9)} | ${(pt.torque_rms ?? 0).toFixed(1).padStart(8)} | ${(pt.approx_kl ?? 0).toFixed(4).padStart(6)} | ${formatSci(pt.lr ?? 0)}`,
        );
      }
    }
  });
  return lines;
}
