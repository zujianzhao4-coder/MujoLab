import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bug,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FileCode2,
  Gamepad2,
  History,
  RefreshCw,
  Upload,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';

export interface GamepadTelemetry {
  connected: boolean;
  id: string;
  vx: number;
  vy: number;
  yaw: number;
}

/** Zero-dependency HTML5 Gamepad API poller for real-time locomotion / EE control. */
export function useGamepadPoller(
  enabled: boolean,
  onCommand: (vx: number, vy: number, yaw: number) => void,
  onPushTrigger?: () => void,
): GamepadTelemetry {
  const [info, setInfo] = useState<GamepadTelemetry>({ connected: false, id: '', vx: 0, vy: 0, yaw: 0 });
  const lastSendRef = useRef(0);
  const prevBtnRef = useRef(false);

  useEffect(() => {
    if (!enabled || typeof navigator === 'undefined' || !navigator.getGamepads) {
      setInfo((p) => (p.connected ? { connected: false, id: '', vx: 0, vy: 0, yaw: 0 } : p));
      return;
    }
    let raf = 0;
    const deadzone = (v: number) => (Math.abs(v) < 0.12 ? 0 : v);

    const tick = () => {
      const pads = navigator.getGamepads();
      const pad = Array.from(pads).find((p) => p && p.connected);
      const now = performance.now();
      if (pad) {
        const vx = Number((-deadzone(pad.axes[1] ?? 0) * 0.9).toFixed(2));
        const vy = Number((-deadzone(pad.axes[0] ?? 0) * 0.5).toFixed(2));
        const yaw = Number((-deadzone(pad.axes[2] ?? 0) * 1.0).toFixed(2));
        const pushBtn = Boolean(pad.buttons[5]?.pressed); // RB / R1 triggers push test
        if (pushBtn && !prevBtnRef.current && onPushTrigger) onPushTrigger();
        prevBtnRef.current = pushBtn;

        if (now - lastSendRef.current >= 50) {
          lastSendRef.current = now;
          onCommand(vx, vy, yaw);
          setInfo({ connected: true, id: pad.id.slice(0, 32), vx, vy, yaw });
        }
      } else if (now - lastSendRef.current >= 500) {
        lastSendRef.current = now;
        setInfo((prev) => (prev.connected ? { connected: false, id: '', vx: 0, vy: 0, yaw: 0 } : prev));
      }
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [enabled, onCommand, onPushTrigger]);

  return info;
}

interface PolicyDebugDrawerProps {
  policyLoaded: boolean;
  onContractApplied: () => void;
  onToast: (msg: string) => void;
}

interface RewindStatus {
  count: number;
  cursor: number;
  current_step: number;
  current_time: number;
  start_time: number;
  end_time: number;
  breakpoints: Record<string, boolean>;
  last_hit: { reason: string; step_index: number; sim_time: number } | null;
  anomaly_frames: Array<{ buffer_index: number; step_index: number; sim_time: number; kinds: string[] }>;
}

interface DebugChannelsResp {
  empty?: boolean;
  step_index?: number;
  sim_time?: number;
  anomalies?: Array<{ kind: string; severity: string; detail: string }>;
  obs_channels?: Array<{ index: number; label: string; value: number | null; flag: string; min: number | null; max: number | null }>;
  action_channels?: Array<{ index: number; action: number | null; target_q: number | null; torque_nm: number | null }>;
}

export const PolicyContractAndRewindPanel: React.FC<PolicyDebugDrawerProps> = ({
  policyLoaded,
  onContractApplied,
  onToast,
}) => {
  const [subTab, setSubTab] = useState<'rewind' | 'contract'>('rewind');
  const [rewind, setRewind] = useState<RewindStatus | null>(null);
  const [channels, setChannels] = useState<DebugChannelsResp | null>(null);
  const [contractYaml, setContractYaml] = useState('');
  const [quatOrder, setQuatOrder] = useState<'wxyz' | 'xyzw'>('wxyz');
  const [templates, setTemplates] = useState<Record<string, any>>({});
  const [applying, setApplying] = useState(false);

  const refreshDebug = useCallback(async () => {
    if (!policyLoaded) return;
    try {
      const [rw, ch] = await Promise.all([
        apiFetch<RewindStatus>('/api/policy/rewind/status'),
        apiFetch<DebugChannelsResp>('/api/policy/debug/channels'),
      ]);
      setRewind(rw);
      setChannels(ch);
    } catch {
      /* ignore */
    }
  }, [policyLoaded]);

  const loadContract = useCallback(async () => {
    try {
      const res = await apiFetch<{
        contract_yaml?: string;
        contract?: { quat_order?: 'wxyz' | 'xyzw' };
        templates?: Record<string, any>;
      }>('/api/policy/contract');
      setContractYaml(res.contract_yaml || '');
      if (res.contract?.quat_order) setQuatOrder(res.contract.quat_order);
      if (res.templates) setTemplates(res.templates);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    void loadContract();
    void refreshDebug();
  }, [loadContract, refreshDebug]);

  const handleScrub = async (idx: number) => {
    try {
      const res = await postJSON<{ rewind: RewindStatus; channels: DebugChannelsResp }>('/api/policy/rewind/scrub', {
        index: idx,
      });
      setRewind(res.rewind);
      setChannels(res.channels);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '回放定位失败');
    }
  };

  const handleStep = async (delta: number) => {
    try {
      const res = await postJSON<{ rewind: RewindStatus; channels: DebugChannelsResp }>('/api/policy/rewind/step', {
        delta,
      });
      setRewind(res.rewind);
      setChannels(res.channels);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '单步调试失败');
    }
  };

  const handleToggleBp = async (key: string) => {
    if (!rewind) return;
    const next = !rewind.breakpoints[key];
    try {
      const res = await postJSON<{ breakpoints: Record<string, boolean> }>('/api/policy/rewind/breakpoints', {
        [key]: next,
      });
      setRewind({ ...rewind, breakpoints: res.breakpoints });
    } catch {
      /* ignore */
    }
  };

  const handleApplyContract = async (overrideYaml?: string) => {
    setApplying(true);
    try {
      const text = overrideYaml ?? contractYaml;
      const res = await postJSON<{ contract_yaml?: string }>('/api/policy/contract', { yaml_text: text });
      if (res.contract_yaml) setContractYaml(res.contract_yaml);
      onContractApplied();
      onToast('已热更新策略契约并重置物理状态');
    } catch (err) {
      onToast(err instanceof Error ? err.message : '应用契约失败');
    } finally {
      setApplying(false);
    }
  };

  const handleFlipQuat = async () => {
    const nextOrder = quatOrder === 'wxyz' ? 'xyzw' : 'wxyz';
    const nextYaml = contractYaml.includes('quat_order:')
      ? contractYaml.replace(/quat_order:\s*(wxyz|xyzw)/i, `quat_order: ${nextOrder}`)
      : `${contractYaml}\nquat_order: ${nextOrder}\n`;
    setQuatOrder(nextOrder);
    setContractYaml(nextYaml);
    if (policyLoaded) {
      await handleApplyContract(nextYaml);
    }
  };

  return (
    <div className="space-y-3 text-xs">
      {/* Sub-mode switcher */}
      <div className="flex items-center justify-between gap-2">
        <div className="inline-flex bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded-md p-0.5 text-[11px]">
          <button
            type="button"
            onClick={() => setSubTab('rewind')}
            className={`px-2 py-0.5 rounded flex items-center gap-1 cursor-pointer ${
              subTab === 'rewind'
                ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                : 'text-[var(--ide-ink-muted)]'
            }`}
          >
            <History className="w-3 h-3" /> 时间轴 & 通道
          </button>
          <button
            type="button"
            onClick={() => setSubTab('contract')}
            className={`px-2 py-0.5 rounded flex items-center gap-1 cursor-pointer ${
              subTab === 'contract'
                ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                : 'text-[var(--ide-ink-muted)]'
            }`}
          >
            <FileCode2 className="w-3 h-3" /> 契约映射 YAML
          </button>
        </div>
        <button
          type="button"
          onClick={() => void (subTab === 'rewind' ? refreshDebug() : loadContract())}
          className="h-6 px-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[10px] flex items-center gap-1 cursor-pointer"
        >
          <RefreshCw className="w-3 h-3" /> 刷新
        </button>
      </div>

      {subTab === 'rewind' ? (
        <div className="space-y-2.5">
          {/* Timeline scrubber + single step */}
          <div className="p-2.5 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-semibold flex items-center gap-1">
                <Bug className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                时间旅行回放 ({rewind?.count ?? 0} 帧)
              </span>
              <span className="font-mono-num text-[var(--ide-ink-muted)]">
                t={rewind?.current_time?.toFixed(2) ?? '0.00'}s · step #{rewind?.current_step ?? 0}
              </span>
            </div>

            <input
              type="range"
              min={0}
              max={Math.max(0, (rewind?.count ?? 1) - 1)}
              value={Math.max(0, rewind?.cursor ?? 0)}
              disabled={!rewind || rewind.count <= 1}
              onChange={(e) => void handleScrub(Number(e.target.value))}
              className="w-full studio-slider"
            />

            <div className="flex items-center justify-between gap-1.5">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  disabled={!policyLoaded}
                  onClick={() => void handleStep(-5)}
                  className="h-6 px-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[10px] font-mono-num cursor-pointer disabled:opacity-40"
                >
                  -5
                </button>
                <button
                  type="button"
                  disabled={!policyLoaded}
                  onClick={() => void handleStep(-1)}
                  className="h-6 px-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[10px] flex items-center gap-0.5 cursor-pointer disabled:opacity-40"
                >
                  <ChevronLeft className="w-3 h-3" /> 上一步
                </button>
                <button
                  type="button"
                  disabled={!policyLoaded}
                  onClick={() => void handleStep(1)}
                  className="h-6 px-2 rounded bg-[var(--ide-accent)] text-white text-[10px] flex items-center gap-0.5 cursor-pointer disabled:opacity-40"
                >
                  下一步 <ChevronRight className="w-3 h-3" />
                </button>
              </div>
              {rewind?.anomaly_frames?.length ? (
                <button
                  type="button"
                  onClick={() => void handleScrub(rewind.anomaly_frames[0].buffer_index)}
                  className="h-6 px-2 rounded bg-[var(--ide-danger-soft)] text-[var(--ide-danger)] text-[10px] font-medium cursor-pointer"
                >
                  跳至首个异常 (#{rewind.anomaly_frames[0].step_index})
                </button>
              ) : null}
            </div>

            {/* Breakpoint toggles */}
            <div className="flex flex-wrap gap-1.5 pt-1 border-t border-[var(--ide-border)] text-[10px]">
              {[
                { key: 'on_fall', label: '摔倒断点' },
                { key: 'on_nan', label: 'NaN 断点' },
                { key: 'on_torque_sat', label: '力矩饱和断点' },
                { key: 'on_obs_clip', label: '观测触顶断点' },
              ].map((bp) => (
                <label key={bp.key} className="inline-flex items-center gap-1 cursor-pointer text-[var(--ide-ink-muted)]">
                  <input
                    type="checkbox"
                    checked={Boolean(rewind?.breakpoints?.[bp.key])}
                    onChange={() => void handleToggleBp(bp.key)}
                  />
                  {bp.label}
                </label>
              ))}
            </div>
          </div>

          {/* Anomalies & Live Obs Channels */}
          {channels && !channels.empty && (
            <div className="p-2.5 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-2">
              {channels.anomalies && channels.anomalies.length > 0 ? (
                <div className="space-y-1">
                  {channels.anomalies.map((a, i) => (
                    <div
                      key={i}
                      className="px-2 py-1 rounded bg-[var(--ide-danger-soft)] text-[var(--ide-danger)] text-[10.5px] flex items-center gap-1.5"
                    >
                      <AlertTriangle className="w-3 h-3 shrink-0" />
                      <span>{a.detail}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-[10.5px] text-[var(--ide-ok)] flex items-center gap-1">
                  <CheckCircle2 className="w-3 h-3" /> 当前帧观测与执行器均在安全范围内
                </div>
              )}

              <div className="text-[10px] font-semibold text-[var(--ide-ink-subtle)] uppercase">
                观测通道快照 (前 18 维)
              </div>
              <div className="grid grid-cols-2 gap-1 max-h-40 overflow-y-auto font-mono-num text-[10px]">
                {(channels.obs_channels ?? []).slice(0, 18).map((c) => (
                  <div
                    key={c.index}
                    className={`px-1.5 py-0.5 rounded flex items-center justify-between border ${
                      c.flag === 'ok'
                        ? 'bg-[var(--ide-surface)] border-[var(--ide-border)]'
                        : 'bg-[var(--ide-danger-soft)] border-[var(--ide-danger)]/40 text-[var(--ide-danger)]'
                    }`}
                  >
                    <span className="truncate mr-1">{c.label}</span>
                    <span>{c.value === null ? 'NaN' : c.value.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        /* Declarative Contract YAML + One-Click Quat Flip / Framework Template Import */
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <button
              type="button"
              onClick={() => void handleFlipQuat()}
              className="h-6 px-2 rounded bg-[var(--ide-warn-soft)] text-[var(--ide-warn)] border border-[var(--ide-warn)]/30 text-[10.5px] font-medium cursor-pointer"
            >
              一键切换四元数：{quatOrder.toUpperCase()} ↔ {quatOrder === 'wxyz' ? 'XYZW' : 'WXYZ'}
            </button>
            <select
              defaultValue=""
              onChange={(e) => {
                const tpl = templates[e.target.value];
                if (!tpl) return;
                void postJSON<{ contract_yaml: string }>('/api/policy/import_contract', {
                  yaml_text: JSON.stringify(tpl),
                }).then((r) => setContractYaml(r.contract_yaml));
              }}
              className="h-6 px-1.5 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-[10.5px]"
            >
              <option value="">套用框架模板…</option>
              <option value="isaac_lab_velocity">Isaac Lab (XYZW)</option>
              <option value="mjlab_velocity">mjlab (MuJoCo Warp)</option>
              <option value="unitree_rl_gym">unitree_rl_gym</option>
              <option value="humanoid_gym">humanoid_gym</option>
            </select>
          </div>

          <textarea
            value={contractYaml}
            onChange={(e) => setContractYaml(e.target.value)}
            rows={10}
            spellCheck={false}
            placeholder="粘贴 Isaac Lab env.yaml / unitree_rl_lab deploy.yaml / MujoLab 声明式契约 YAML…"
            className="w-full p-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] font-mono-num text-[10.5px] leading-relaxed outline-none focus:border-[var(--ide-accent)]"
          />
          <button
            type="button"
            disabled={applying || !policyLoaded}
            onClick={() => void handleApplyContract()}
            className="w-full h-7 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            <Upload className="w-3 h-3" />
            {applying ? '热更新契约中…' : '解析并热应用到当前策略'}
          </button>
        </div>
      )}
    </div>
  );
};

export const GamepadBadge: React.FC<{ pad: GamepadTelemetry }> = ({ pad }) => (
  <span
    title={pad.connected ? `已连接手柄: ${pad.id} (左摇杆移动 · 右摇杆转向 · RB 推力测试)` : '插上 Xbox / PS5 手柄即可实时遥控'}
    className={`h-6 px-2 rounded-md border text-[10.5px] inline-flex items-center gap-1 font-mono-num ${
      pad.connected
        ? 'bg-[var(--ide-ok-soft)] border-[var(--ide-ok)]/30 text-[var(--ide-ok)]'
        : 'bg-[var(--ide-panel)] border-[var(--ide-border)] text-[var(--ide-ink-subtle)]'
    }`}
  >
    <Gamepad2 className="w-3 h-3" />
    {pad.connected ? `手柄在线 (${pad.vx.toFixed(1)}, ${pad.yaw.toFixed(1)})` : '手柄待机'}
  </span>
);
