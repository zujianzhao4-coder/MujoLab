import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Clipboard,
  ClipboardCheck,
  Clock,
  Cpu,
  Download,
  FileCode2,
  Loader2,
  PackageCheck,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  X,
  XCircle,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type {
  Sim2RealExportResponse,
  Sim2RealGateCheck,
  Sim2RealReadinessReport,
  Sim2RealTargetSdk,
  Sim2RealTargetsResponse,
} from '@/types';

interface Sim2RealExportModalProps {
  open: boolean;
  runId: string | null;
  runLabel?: string;
  onReadinessChanged?: () => void;
  onToast: (msg: string) => void;
  onClose: () => void;
}

type ReadinessVerdict = 'ready' | 'conditional' | 'incomplete' | 'blocked';

const FALLBACK_TARGETS: Sim2RealTargetSdk[] = [
  {
    id: 'generic_onnx',
    name: '通用 ONNX',
    description: '标准 ONNX Runtime 推理脚手架与 PD 安全限幅循环',
    language: 'Python',
  },
  {
    id: 'robotera_sdk',
    name: 'Robotera SDK',
    description: '星动纪元 L7 29-DOF 关节映射与实时力控接口模板',
    language: 'Python / C++',
  },
  {
    id: 'unitree_sdk2',
    name: 'Unitree SDK2',
    description: 'DDS LowCmd / LowState 周期控制桥接脚本',
    language: 'Python / C++',
  },
  {
    id: 'ros2_control',
    name: 'ROS2 Control',
    description: 'ros2_control 控制器节点与关节话题映射配置',
    language: 'ROS2',
  },
];

const SDK_SHORT_LABELS: Record<string, string> = {
  generic_onnx: '通用 ONNX',
  robotera_sdk: 'Robotera SDK',
  unitree_sdk2: 'Unitree SDK2',
  ros2_control: 'ROS2 Control',
};

const ROBOT_DISPLAY_NAMES: Record<string, string> = {
  robotera_l7: 'Robotera L7',
  robotera_star1: 'Robotera Star1',
  robotera_xbot_l: 'Robotera XBot-L',
  unitree_g1: 'Unitree G1',
  unitree_h1_2: 'Unitree H1-2',
  booster_t1: 'Booster T1',
  agibot_x2: 'Agibot X2',
};

const ENVELOPE_LABELS: Record<string, { label: string; unit: string }> = {
  max_torque_nm: { label: '峰值力矩上限', unit: 'Nm' },
  torque_soft_limit_nm: { label: '软件力矩软限幅', unit: 'Nm' },
  max_action_clip: { label: '动作幅值限幅', unit: 'rad' },
  action_scale: { label: '动作缩放系数', unit: '' },
  soft_joint_margin_rad: { label: '关节软限位余量', unit: 'rad' },
  emergency_damping_kd: { label: '急停阻尼 Kd', unit: 'N·m·s/rad' },
  watchdog_timeout_ms: { label: '看门狗超时', unit: 'ms' },
  max_tilt_deg: { label: '倾角熔断阈值', unit: '°' },
  control_hz: { label: '控制回路频率', unit: 'Hz' },
  control_dt_ms: { label: '控制步长', unit: 'ms' },
};

function friendlyRobotName(id?: string): string {
  if (!id) return 'Robotera L7';
  return ROBOT_DISPLAY_NAMES[id] || id.replace(/_/g, ' ');
}

function getEnvelopeMeta(key: string, val: unknown): { label: string; unit: string } {
  if (key === 'emergency_damping_kds') {
    const count = Array.isArray(val) ? val.length : 0;
    return {
      label: count > 0 ? `急停阻尼 Kd (${count}轴)` : '急停阻尼 Kd (分轴)',
      unit: 'N·m·s/rad',
    };
  }
  return ENVELOPE_LABELS[key] ?? { label: key.replace(/_/g, ' '), unit: '' };
}

function formatBytes(bytes?: number): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatMetricValue(val: unknown, gateId?: string): string {
  if (val === null || val === undefined) return '未评测';
  if (typeof val === 'number') {
    return Number.isFinite(val) ? (Number.isInteger(val) ? String(val) : val.toFixed(2)) : '—';
  }
  if (typeof val === 'boolean') return val ? '是' : '否';
  if (typeof val === 'string') return val.trim() || '—';
  if (Array.isArray(val)) {
    const nums = val.filter((x): x is number => typeof x === 'number' && Number.isFinite(x));
    if (nums.length > 0 && nums.length === val.length) {
      const lo = Math.min(...nums);
      const hi = Math.max(...nums);
      return lo === hi ? String(lo) : `${lo}–${hi}`;
    }
    return val.map((x) => String(x)).join(', ');
  }
  if (typeof val === 'object') {
    const obj = val as Record<string, unknown>;

    // Gate-specific concise Chinese summaries (zero raw snake_case keys)
    if (gateId === 'onnx_integrity' || 'size_bytes' in obj) {
      const parts: string[] = [];
      if (typeof obj.size_bytes === 'number' && obj.size_bytes > 0) parts.push(formatBytes(obj.size_bytes));
      if (typeof obj.forward_latency_ms === 'number') parts.push(`${obj.forward_latency_ms.toFixed(2)}ms`);
      if (typeof obj.finite_output === 'boolean') parts.push(obj.finite_output ? '数值有限' : '含异常值');
      else if (obj.loaded === false) parts.push('未加载');
      return parts.length ? parts.join(' · ') : '未通过';
    }

    if (gateId === 'contract_alignment' || ('obs_dim' in obj && 'action_dim' in obj)) {
      const parts: string[] = [];
      if (typeof obj.obs_dim === 'number' && typeof obj.action_dim === 'number') {
        parts.push(`观测 ${obj.obs_dim} → 动作 ${obj.action_dim}`);
      }
      if (typeof obj.control_hz === 'number') parts.push(`${obj.control_hz}Hz`);
      return parts.length ? parts.join(' · ') : '契约不完整';
    }

    if (gateId === 'upright_stability' || 'fell' in obj) {
      const parts: string[] = [];
      if (typeof obj.fell === 'boolean') parts.push(obj.fell ? '已跌倒' : '未跌倒');
      if (typeof obj.max_tilt_deg === 'number') parts.push(`倾角 ${obj.max_tilt_deg.toFixed(1)}°`);
      if (typeof obj.survived_sec === 'number') parts.push(`${obj.survived_sec.toFixed(1)}s`);
      return parts.length ? parts.join(' · ') : '未评测';
    }

    if (gateId === 'velocity_tracking' || 'mean_vel_err_mps' in obj) {
      if (typeof obj.mean_vel_err_mps === 'number') {
        return `误差 ${obj.mean_vel_err_mps.toFixed(2)} m/s`;
      }
      return '未评测';
    }

    if (gateId === 'torque_margin' || 'utilization_pct' in obj || 'tau_limit_nm' in obj) {
      const parts: string[] = [];
      if (typeof obj.utilization_pct === 'number') parts.push(`利用率 ${obj.utilization_pct.toFixed(1)}%`);
      if (typeof obj.max_torque_rms_nm === 'number') parts.push(`RMS ${obj.max_torque_rms_nm.toFixed(1)}Nm`);
      if (parts.length === 0 && typeof obj.tau_limit_nm === 'number') {
        return `未评测 · 上限 ${Math.round(obj.tau_limit_nm)}Nm`;
      }
      return parts.length ? parts.join(' · ') : '未评测';
    }

    if (gateId === 'disturbance_robustness' || 'stress_test_present' in obj) {
      const parts: string[] = [];
      if (obj.stress_test_present === false) {
        parts.push('未完成 5 项鲁棒性测试');
      } else if (typeof obj.passed_count === 'number' && typeof obj.total_count === 'number') {
        parts.push(`鲁棒性测试 ${obj.passed_count}/${obj.total_count} 通过`);
      }
      if (typeof obj.max_survived_push_n === 'number') {
        parts.push(`抗推 ${Math.round(obj.max_survived_push_n)}N`);
      }
      return parts.length ? parts.join(' · ') : '未测试';
    }

    if (gateId === 'safety_envelope' || 'watchdog_timeout_ms' in obj) {
      const parts: string[] = [];
      if (typeof obj.max_torque_nm === 'number') parts.push(`限幅 ${Math.round(obj.max_torque_nm)}Nm`);
      if (typeof obj.watchdog_timeout_ms === 'number') parts.push(`看门狗 ${obj.watchdog_timeout_ms}ms`);
      if (typeof obj.emergency_damping_kd === 'number') parts.push(`Kd ${obj.emergency_damping_kd}`);
      return parts.length ? parts.join(' · ') : '已配置';
    }

    // Generic safe humanizer (never emits raw snake_case=val)
    const knownKeyMap: Record<string, (v: unknown) => string | null> = {
      forward_latency_ms: (v) => (typeof v === 'number' ? `${v.toFixed(2)}ms` : null),
      finite_output: (v) => (v ? '数值有限' : '含异常值'),
      max_tilt_deg: (v) => (typeof v === 'number' ? `倾角 ${v.toFixed(1)}°` : null),
      torque_sat_pct: (v) => (typeof v === 'number' ? `饱和 ${v.toFixed(1)}%` : null),
      peak_torque_nm: (v) => (typeof v === 'number' ? `${v.toFixed(0)}Nm` : null),
      control_hz: (v) => (typeof v === 'number' ? `${v}Hz` : null),
    };
    const humanParts: string[] = [];
    for (const [k, v] of Object.entries(obj)) {
      if (v === null || v === undefined || k === 'sha256_prefix') continue;
      if (knownKeyMap[k]) {
        const formatted = knownKeyMap[k](v);
        if (formatted) humanParts.push(formatted);
      } else if (typeof v === 'number' && Number.isFinite(v)) {
        humanParts.push(Number.isInteger(v) ? String(v) : v.toFixed(2));
      } else if (typeof v === 'boolean') {
        humanParts.push(v ? '正常' : '缺失');
      } else if (typeof v === 'string' && v.trim()) {
        humanParts.push(v.trim());
      }
      if (humanParts.length >= 2) break;
    }
    return humanParts.length ? humanParts.join(' · ') : '—';
  }
  return String(val);
}

function formatThresholdValue(val: unknown): string {
  if (val === null || val === undefined) return '—';
  if (typeof val !== 'string') return formatMetricValue(val);
  return val
    .replace(/fell\s*==\s*False/gi, '无跌倒')
    .replace(/max_tilt_deg/g, '最大倾角')
    .replace(/mean_vel_err(_mps)?/g, '速度误差')
    .replace(/tau_limit/g, '力矩上限')
    .replace(/stress_test\.json/g, '5 项鲁棒性测试')
    .replace(/control_hz\s*=\s*1\/\(sim_dt[·*]decimation\)/g, '控制频率与步长对齐')
    .replace(/action_scale\/clip_actions/g, '动作缩放与限幅')
    .replace(/\(pass\)/gi, '(通过)')
    .replace(/\(warn\)/gi, '(警告)')
    .replace(/\(fail\)/gi, '(未通过)');
}

function resolveFixAction(chk: Sim2RealGateCheck): 'run_eval' | 'run_stress' | null {
  if (chk.fix_action === 'run_eval' || chk.fix_action === 'run_stress') return chk.fix_action;
  if (chk.fix_action === null) return null;
  if (chk.status === 'pass') return null;
  if (chk.id === 'disturbance_robustness') return 'run_stress';
  if (chk.id === 'upright_stability' || chk.id === 'velocity_tracking') {
    if (chk.measured === null || chk.measured === undefined) return 'run_eval';
  }
  if (chk.id === 'torque_margin') {
    const obj = chk.measured && typeof chk.measured === 'object' ? (chk.measured as Record<string, unknown>) : null;
    if (!obj || !('utilization_pct' in obj)) return 'run_eval';
  }
  return null;
}

function resolveVerdict(report: Sim2RealReadinessReport, checks: Sim2RealGateCheck[]): ReadinessVerdict {
  const raw = report.verdict;
  if (raw === 'ready' || raw === 'conditional' || raw === 'incomplete' || raw === 'blocked') {
    return raw;
  }
  const hasFail = checks.some((c) => c.status === 'fail') || !report.ready;
  if (hasFail) return 'blocked';
  const hasMissingData = checks.some((c) => resolveFixAction(c) !== null);
  if (hasMissingData) return 'incomplete';
  const hasWarn = checks.some((c) => c.status === 'warn');
  if (hasWarn) return 'conditional';
  return 'ready';
}

function verdictStyle(verdict: ReadinessVerdict): {
  label: string;
  pill: string;
  headerBg: string;
  footerHint: string;
  Icon: React.ComponentType<{ className?: string }>;
} {
  switch (verdict) {
    case 'ready':
      return {
        label: '✓ 可部署',
        pill: 'bg-emerald-50 text-emerald-700 border-emerald-200/80',
        headerBg: 'bg-emerald-50 text-emerald-600',
        footerHint: '全部检查通过：导出包内含 ONNX 策略、关节映射、安全限幅参数与检查报告',
        Icon: ShieldCheck,
      };
    case 'conditional':
      return {
        label: '⚠ 基本通过',
        pill: 'bg-blue-50 text-[#0071E3] border-blue-200/80',
        headerBg: 'bg-blue-50 text-[#0071E3]',
        footerHint: '存在注意事项：导出包附带风险说明，首次上机请在保护架与限幅下验证',
        Icon: AlertTriangle,
      };
    case 'incomplete':
      return {
        label: '⏳ 待完成测试',
        pill: 'bg-amber-50 text-amber-800 border-amber-200/80',
        headerBg: 'bg-amber-50 text-amber-600',
        footerHint: '部分仿真评估或鲁棒性测试尚未运行，可在上方检查表中运行后导出',
        Icon: Clock,
      };
    default:
      return {
        label: '✕ 未通过',
        pill: 'bg-rose-50 text-rose-700 border-rose-200/80',
        headerBg: 'bg-rose-50 text-rose-600',
        footerHint: '存在未通过检查项：暂不建议直接上机，导出包仅限离线调试与排查',
        Icon: ShieldAlert,
      };
  }
}

function gradeStyle(grade?: string): { box: string; bar: string } {
  switch (grade) {
    case 'A':
      return {
        box: 'bg-emerald-50 text-emerald-700 border-emerald-200/90',
        bar: 'bg-emerald-500',
      };
    case 'B':
      return {
        box: 'bg-blue-50 text-[#0071E3] border-blue-200/90',
        bar: 'bg-[#0071E3]',
      };
    case 'C':
      return {
        box: 'bg-amber-50 text-amber-800 border-amber-200/90',
        bar: 'bg-amber-500',
      };
    default:
      return {
        box: 'bg-rose-50 text-rose-700 border-rose-200/90',
        bar: 'bg-rose-500',
      };
  }
}

function checkStatusStyle(status: Sim2RealGateCheck['status']): {
  label: string;
  pill: string;
  Icon: React.ComponentType<{ className?: string }>;
} {
  if (status === 'pass') {
    return {
      label: '通过',
      pill: 'bg-emerald-50 text-emerald-700 border-emerald-200/80',
      Icon: CheckCircle2,
    };
  }
  if (status === 'warn') {
    return {
      label: '待完善',
      pill: 'bg-amber-50 text-amber-800 border-amber-200/80',
      Icon: AlertTriangle,
    };
  }
  return {
    label: '未通过',
    pill: 'bg-rose-50 text-rose-700 border-rose-200/80',
    Icon: XCircle,
  };
}

export const Sim2RealExportModal: React.FC<Sim2RealExportModalProps> = ({
  open,
  runId,
  runLabel,
  onReadinessChanged,
  onToast,
  onClose,
}) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<Sim2RealReadinessReport | null>(null);
  const [targets, setTargets] = useState<Sim2RealTargetSdk[]>(FALLBACK_TARGETS);
  const [selectedSdk, setSelectedSdk] = useState<string>('robotera_sdk');
  const [exporting, setExporting] = useState(false);
  const [fixingAction, setFixingAction] = useState<'run_eval' | 'run_stress' | null>(null);
  const [exportResult, setExportResult] = useState<Sim2RealExportResponse | null>(null);
  const [copiedSha, setCopiedSha] = useState(false);

  const onCloseRef = useRef(onClose);
  const onToastRef = useRef(onToast);
  const onReadinessChangedRef = useRef(onReadinessChanged);
  onCloseRef.current = onClose;
  onToastRef.current = onToast;
  onReadinessChangedRef.current = onReadinessChanged;

  const fetchReadinessAndTargets = async (targetRunId: string) => {
    setLoading(true);
    setError(null);
    try {
      const [checkRes, targetsRes] = await Promise.all([
        apiFetch<Sim2RealReadinessReport>(`/api/sim2real/check/${encodeURIComponent(targetRunId)}`),
        apiFetch<Sim2RealTargetsResponse>('/api/sim2real/targets').catch(() => null),
      ]);
      setReport(checkRes);
      if (targetsRes?.targets && targetsRes.targets.length > 0) {
        setTargets(targetsRes.targets);
        setSelectedSdk((prev) =>
          targetsRes.targets.some((t) => t.id === prev) ? prev : targetsRes.targets[0].id,
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '获取 Sim2Real 部署检查失败');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!open || !runId) return;
    setReport(null);
    setError(null);
    setExportResult(null);
    setCopiedSha(false);
    setFixingAction(null);
    void fetchReadinessAndTargets(runId);

    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCloseRef.current();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, runId]);

  const handleQuickFix = async (action: 'run_eval' | 'run_stress') => {
    if (!runId || fixingAction) return;
    setFixingAction(action);
    try {
      if (action === 'run_eval') {
        const isWalk = runId.toLowerCase().includes('walk');
        await postJSON(`/api/rl/eval/${encodeURIComponent(runId)}`, {
          vx: isWalk ? 0.5 : 0.0,
          vy: 0.0,
          yaw_rate: 0.0,
          duration_sec: 5.0,
          export_mp4: false,
        });
        onToastRef.current('仿真评估已完成，正在刷新检查结果…');
      } else {
        await postJSON('/api/policy/stress_test', { policy_id: runId });
        onToastRef.current('5 项鲁棒性测试已完成，正在刷新检查结果…');
      }
      await fetchReadinessAndTargets(runId);
      onReadinessChangedRef.current?.();
    } catch (err) {
      onToastRef.current(
        err instanceof Error ? err.message : action === 'run_eval' ? '仿真评估执行失败' : '鲁棒性测试执行失败',
      );
    } finally {
      setFixingAction(null);
    }
  };

  const handleExport = async () => {
    if (!runId) return;
    setExporting(true);
    try {
      const res = await postJSON<Sim2RealExportResponse>(
        `/api/sim2real/export/${encodeURIComponent(runId)}`,
        { target_sdk: selectedSdk },
      );
      setExportResult(res);
      if (res.readiness) setReport(res.readiness);
      onToastRef.current(`已生成 ${SDK_SHORT_LABELS[selectedSdk] || selectedSdk} 部署包：${res.filename}`);
    } catch (err) {
      onToastRef.current(err instanceof Error ? err.message : '导出真机部署包失败');
    } finally {
      setExporting(false);
    }
  };

  const handleCopySha = () => {
    if (!exportResult?.sha256) return;
    navigator.clipboard?.writeText(exportResult.sha256).then(
      () => {
        setCopiedSha(true);
        window.setTimeout(() => setCopiedSha(false), 1800);
      },
      () => onToastRef.current('复制 SHA-256 失败'),
    );
  };

  if (!open || !runId) return null;

  const gStyle = gradeStyle(report?.grade);
  const scorePct = report ? Math.max(0, Math.min(100, Math.round(report.score))) : 0;
  const checks: Sim2RealGateCheck[] = Array.isArray(report?.checks)
    ? report.checks
    : Array.isArray(report?.gates)
      ? report.gates
      : [];
  const passCount = checks.filter((c) => c.status === 'pass').length;
  const totalChecks = checks.length;
  const verdict: ReadinessVerdict | null = report ? resolveVerdict(report, checks) : null;
  const vMeta = verdict ? verdictStyle(verdict) : null;
  const HeaderIcon = vMeta?.Icon ?? ShieldCheck;
  const targetRobotLabel = friendlyRobotName(report?.target_robot || report?.model_id);
  const controlHz = report?.control_hz ?? report?.contract?.control_hz ?? 50;
  const obsDim = report?.obs_dim ?? report?.contract?.obs_dim ?? 0;
  const actionDim = report?.action_dim ?? report?.contract?.action_dim ?? 0;
  const envelopeEntries = report?.safety_envelope ? Object.entries(report.safety_envelope) : [];
  const selectedTargetObj = targets.find((t) => t.id === selectedSdk);
  const selectedSdkLabel = SDK_SHORT_LABELS[selectedSdk] || selectedTargetObj?.name || selectedSdk;

  return (
    <div
      id="sim2real-export-modal"
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-4 bg-slate-900/25 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl max-h-[92vh] bg-[#F6F8FB] rounded-2xl shadow-2xl border border-slate-200/90 flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-5 py-3.5 bg-white border-b border-slate-200/80 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <div
              className={`w-9 h-9 rounded-xl flex items-center justify-center shrink-0 ${
                vMeta ? vMeta.headerBg : 'bg-blue-50 text-[#0071E3]'
              }`}
            >
              <HeaderIcon className="w-5 h-5" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <h2 className="text-sm font-bold text-[#1D1D1F] truncate">Sim2Real 部署检查与导出</h2>
                <span className="px-2 py-0.5 rounded-md bg-[#F5F7FA] border border-slate-200/80 text-[11px] font-mono-num text-slate-600">
                  {runId}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 truncate mt-0.5">
                {runLabel ? `${runLabel} · ` : ''}
                {report ? `目标机型 ${targetRobotLabel} · ` : ''}
                核查动力学与安全边界后打包 ONNX 与目标 SDK 脚手架
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              disabled={loading || fixingAction !== null}
              onClick={() => void fetchReadinessAndTargets(runId)}
              title="重新执行部署检查"
              className="h-8 px-2.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-[#0071E3]' : ''}`} />
              <span>重新检查</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              title="关闭"
              className="h-8 w-8 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-500 hover:text-slate-800 inline-flex items-center justify-center transition cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Prominent Above-the-Fold Target Hardware SDK Strip */}
        <div className="px-5 py-2.5 bg-white/95 border-b border-slate-200/80 shrink-0">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div className="flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-[#0071E3]" />
              <span className="text-xs font-semibold text-[#1D1D1F]">目标硬件 SDK</span>
            </div>
            <span className="text-[11px] text-slate-500 truncate">
              {selectedTargetObj?.description || '选择打包进部署包的真机运行桥接脚本'}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {targets.map((sdk) => {
              const active = selectedSdk === sdk.id;
              const shortName = SDK_SHORT_LABELS[sdk.id] || sdk.name || sdk.id;
              return (
                <button
                  key={sdk.id}
                  type="button"
                  title={sdk.description}
                  onClick={() => setSelectedSdk(sdk.id)}
                  className={`px-2.5 py-2 rounded-xl border text-left transition cursor-pointer flex items-center justify-between gap-1.5 ${
                    active
                      ? 'bg-blue-50/80 border-[#0071E3] ring-2 ring-[#0071E3]/15 text-[#0071E3]'
                      : 'bg-[#F5F7FA] border-slate-200/80 hover:bg-white hover:border-slate-300 text-[#1D1D1F]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="text-xs font-semibold truncate">{shortName}</div>
                    <div className="text-[10px] font-mono-num text-slate-400 truncate">{sdk.language}</div>
                  </div>
                  {active && <Check className="w-3.5 h-3.5 text-[#0071E3] shrink-0" />}
                </button>
              );
            })}
          </div>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-3.5">
          {loading && !report && (
            <div className="rounded-2xl bg-white border border-slate-200/80 py-14 flex flex-col items-center justify-center gap-2.5 text-xs text-slate-500">
              <Loader2 className="w-5 h-5 animate-spin text-[#0071E3]" />
              <span>正在执行 Sim2Real 部署检查…</span>
            </div>
          )}

          {error && (
            <div className="rounded-2xl bg-rose-50 border border-rose-200/80 px-4 py-3 flex items-center justify-between gap-3 text-xs text-rose-800">
              <span className="inline-flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0" />
                <span>{error}</span>
              </span>
              <button
                type="button"
                onClick={() => void fetchReadinessAndTargets(runId)}
                className="px-3 py-1 rounded-lg bg-white border border-rose-200 text-rose-700 font-medium cursor-pointer shrink-0"
              >
                重试
              </button>
            </div>
          )}

          {/* Export Result Card (placed right at top when generated so user sees download CTA immediately) */}
          {exportResult && (
            <div className="rounded-2xl bg-emerald-50/75 border border-emerald-200/90 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <PackageCheck className="w-5 h-5 text-emerald-600 shrink-0" />
                  <div className="min-w-0">
                    <div className="text-xs font-bold text-emerald-950 truncate">{exportResult.filename}</div>
                    <div className="text-[11px] font-mono-num text-emerald-700 mt-0.5">
                      SDK: {SDK_SHORT_LABELS[exportResult.target_sdk] || exportResult.target_sdk} ·{' '}
                      {formatBytes(exportResult.size_bytes)} · {exportResult.files.length} 个文件
                    </div>
                  </div>
                </div>

                <a
                  href={exportResult.download_url}
                  download={exportResult.filename}
                  className="h-9 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>下载部署包 (.zip)</span>
                </a>
              </div>

              <div className="rounded-xl bg-white/90 border border-emerald-200/70 px-3 py-2 flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="text-[10px] font-semibold text-slate-400">SHA-256 校验值</div>
                  <div className="text-[11px] font-mono-num text-slate-700 truncate">{exportResult.sha256}</div>
                </div>
                <button
                  type="button"
                  onClick={handleCopySha}
                  className="px-2.5 py-1 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer shrink-0"
                >
                  {copiedSha ? (
                    <>
                      <ClipboardCheck className="w-3.5 h-3.5 text-emerald-600" />
                      <span>已复制</span>
                    </>
                  ) : (
                    <>
                      <Clipboard className="w-3.5 h-3.5" />
                      <span>复制</span>
                    </>
                  )}
                </button>
              </div>

              {exportResult.files && exportResult.files.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold text-emerald-900">包含文件清单</div>
                  <div className="flex flex-wrap gap-1.5">
                    {exportResult.files.map((fname) => (
                      <span
                        key={fname}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white border border-emerald-200/80 text-[11px] font-mono-num text-slate-700"
                      >
                        <FileCode2 className="w-3 h-3 text-emerald-600 shrink-0" />
                        <span>{fname}</span>
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {report && vMeta && (
            <div className="rounded-2xl bg-white border border-slate-200/80 p-4 space-y-3.5">
              {/* Scorecard Header */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3 min-w-0">
                  <div
                    className={`w-13 h-13 rounded-2xl border flex flex-col items-center justify-center shrink-0 ${gStyle.box}`}
                  >
                    <span className="text-xl font-bold font-mono-num leading-none">{report.grade}</span>
                    <span className="text-[10px] font-medium opacity-80 mt-0.5">等级</span>
                  </div>

                  <div className="min-w-0 space-y-1.5">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-sm font-bold text-[#1D1D1F]">Sim2Real 部署检查</span>
                      <span
                        className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${vMeta.pill}`}
                      >
                        <span>{vMeta.label}</span>
                      </span>
                    </div>

                    <div className="flex items-center gap-2.5">
                      <div className="w-36 h-2 rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${gStyle.bar}`}
                          style={{ width: `${Math.max(3, scorePct)}%` }}
                        />
                      </div>
                      <span className="text-xs font-mono-num font-semibold text-[#1D1D1F]">
                        {scorePct} / 100
                      </span>
                      <span className="text-[11px] font-mono-num text-slate-400">
                        通过 {passCount}/{totalChecks} 项
                      </span>
                    </div>
                  </div>
                </div>

                {/* Specs pills */}
                <div className="flex items-center gap-1.5 flex-wrap text-[11px] font-mono-num">
                  <span className="px-2.5 py-1 rounded-xl bg-[#F5F7FA] border border-slate-200/70 text-slate-700">
                    机型 <b className="text-[#1D1D1F] font-sans">{targetRobotLabel}</b>
                  </span>
                  <span className="px-2.5 py-1 rounded-xl bg-[#F5F7FA] border border-slate-200/70 text-slate-700">
                    频率 <b className="text-[#1D1D1F]">{controlHz} Hz</b>
                  </span>
                  <span className="px-2.5 py-1 rounded-xl bg-[#F5F7FA] border border-slate-200/70 text-slate-700">
                    维度 <b className="text-[#1D1D1F]">观测 {obsDim} → 动作 {actionDim}</b>
                  </span>
                </div>
              </div>

              {/* Gate Checks Table */}
              <div className="rounded-xl border border-slate-200/70 overflow-hidden">
                <div className="grid grid-cols-12 bg-[#F5F7FA] px-3 py-2 text-[11px] font-medium text-slate-500">
                  <span className="col-span-4 sm:col-span-3">检查项</span>
                  <span className="col-span-2">状态</span>
                  <span className="col-span-3 text-right">实测 / 标准</span>
                  <span className="col-span-3 sm:col-span-4 pl-3">核查说明与操作</span>
                </div>
                <div className="divide-y divide-slate-100 text-xs bg-white">
                  {checks.map((chk) => {
                    const st = checkStatusStyle(chk.status);
                    const StatusIcon = st.Icon;
                    const fixAction = resolveFixAction(chk);
                    const measuredText =
                      chk.measured_display && chk.measured_display.trim()
                        ? chk.measured_display.trim()
                        : formatMetricValue(chk.measured, chk.id);
                    const thresholdText =
                      chk.threshold_display && chk.threshold_display.trim()
                        ? chk.threshold_display.trim()
                        : formatThresholdValue(chk.threshold);

                    return (
                      <div key={chk.id} className="grid grid-cols-12 items-start px-3 py-2.5 gap-1">
                        <span
                          className="col-span-4 sm:col-span-3 font-medium text-[#1D1D1F] leading-snug pt-0.5"
                          title={chk.name}
                        >
                          {chk.name}
                        </span>
                        <span className="col-span-2 pt-0.5">
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] font-semibold ${st.pill}`}
                          >
                            <StatusIcon className="w-3 h-3 shrink-0" />
                            <span>{st.label}</span>
                          </span>
                        </span>
                        <div className="col-span-3 text-right font-mono-num text-[11px] leading-snug break-words pt-0.5">
                          <div className="font-semibold text-[#1D1D1F]">{measuredText}</div>
                          <div className="text-[10px] text-slate-400 font-sans mt-0.5">{thresholdText}</div>
                        </div>
                        <div className="col-span-3 sm:col-span-4 pl-3 space-y-1.5">
                          <div className="text-[11px] text-slate-500 leading-snug">{chk.detail}</div>
                          {fixAction && (
                            <button
                              type="button"
                              disabled={fixingAction !== null || loading}
                              onClick={() => void handleQuickFix(fixAction)}
                              className="h-7 px-2.5 rounded-lg bg-blue-50 hover:bg-blue-100/90 border border-blue-200/80 disabled:opacity-50 text-[#0071E3] text-[11px] font-semibold inline-flex items-center gap-1.5 transition cursor-pointer"
                            >
                              {fixingAction === fixAction ? (
                                <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                              ) : (
                                <Play className="w-3 h-3 fill-current shrink-0" />
                              )}
                              <span>
                                {fixingAction === fixAction
                                  ? fixAction === 'run_eval'
                                    ? '正在运行仿真评估…'
                                    : '正在运行鲁棒性测试…'
                                  : fixAction === 'run_eval'
                                    ? '运行仿真评估'
                                    : '运行鲁棒性测试'}
                              </span>
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Safety Envelope Readout */}
              {envelopeEntries.length > 0 && (
                <div className="space-y-2">
                  <div className="text-[11px] font-semibold text-slate-600">安全限幅参数</div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    {envelopeEntries.map(([key, val]) => {
                      const meta = getEnvelopeMeta(key, val);
                      return (
                        <div key={key} className="rounded-xl bg-[#F5F7FA] border border-slate-200/60 px-3 py-2">
                          <div className="text-[10px] text-slate-500 truncate" title={meta.label}>
                            {meta.label}
                          </div>
                          <div className="text-sm font-mono-num font-semibold text-[#1D1D1F] mt-0.5">
                            {formatMetricValue(val)}
                            {meta.unit && (
                              <span className="text-[10px] font-normal text-slate-400 ml-1">{meta.unit}</span>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Recommendations */}
              {report.recommendations && report.recommendations.length > 0 && (
                <div className="rounded-xl bg-amber-50/70 border border-amber-200/70 px-3.5 py-2.5 space-y-1">
                  <div className="text-[11px] font-semibold text-amber-900">部署前建议</div>
                  <ul className="space-y-1 text-xs text-amber-900/90">
                    {report.recommendations.map((rec, i) => (
                      <li key={i} className="leading-snug">
                        · {rec}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Sticky Footer */}
        <div className="px-5 py-3 bg-white border-t border-slate-200/80 flex flex-wrap items-center justify-between gap-3 shrink-0">
          <div className="text-[11px] text-slate-500">
            {vMeta ? vMeta.footerHint : '导出包内含 ONNX 策略、关节映射、安全限幅参数与检查报告'}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="h-9 px-3.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium cursor-pointer"
            >
              关闭
            </button>
            <button
              type="button"
              disabled={exporting || loading || fixingAction !== null}
              onClick={() => void handleExport()}
              className="h-9 px-4 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition cursor-pointer"
            >
              {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              <span>导出 {selectedSdkLabel} 部署包 (.zip)</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
