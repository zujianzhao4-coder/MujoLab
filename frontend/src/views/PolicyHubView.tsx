import React, { useState } from 'react';
import { Activity, Globe, SlidersHorizontal } from 'lucide-react';
import { Sim2SimPolicyPlayer } from '@/components/Sim2SimPolicyPlayer';
import { SysIDPanel } from '@/components/SysIDPanel';
import { VLAEvalPanel } from '@/components/VLAEvalPanel';
import type { ModelSpec, PolicyStressReport, RLPolicySummary } from '@/types';

export type PolicyHubMode = 'sim2sim' | 'vla' | 'sysid';

interface PolicyHubViewProps {
  initialMode?: PolicyHubMode;
  models: ModelSpec[];
  activeModelId: string;
  externalPolicies?: RLPolicySummary[];
  preferredPolicyId?: string | null;
  onSelectModelInStage: (modelId: string) => void;
  onPoliciesChanged?: () => void;
  onRequestSim2RealExport?: (policyId: string) => void;
  onOptimizeFromStress?: (report: PolicyStressReport) => void;
  onToast: (msg: string) => void;
}

export const PolicyHubView: React.FC<PolicyHubViewProps> = ({
  initialMode = 'sim2sim',
  models,
  activeModelId,
  externalPolicies,
  preferredPolicyId,
  onSelectModelInStage,
  onPoliciesChanged,
  onRequestSim2RealExport,
  onOptimizeFromStress,
  onToast,
}) => {
  const [mode, setMode] = useState<PolicyHubMode>(initialMode);

  return (
    <div className="h-full w-full flex flex-col bg-[var(--ide-bg)] overflow-hidden">
      {/* Clean Single Sub-Navigation Bar */}
      <div className="h-[40px] px-4 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex items-center justify-between gap-3 shrink-0">
        <div className="inline-flex items-center bg-[var(--ide-rail)] border border-[var(--ide-border)] rounded-md p-0.5 text-[11.5px]">
          <button
            type="button"
            onClick={() => setMode('sim2sim')}
            className={`px-2.5 py-1 rounded flex items-center gap-1.5 transition cursor-pointer ${
              mode === 'sim2sim'
                ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            Sim2Sim 契约与时间轴调试
          </button>
          <button
            type="button"
            onClick={() => setMode('vla')}
            className={`px-2.5 py-1 rounded flex items-center gap-1.5 transition cursor-pointer ${
              mode === 'vla'
                ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
            }`}
          >
            <Globe className="w-3.5 h-3.5" />
            远程 VLA 评测 (OpenPi / SmolVLA)
          </button>
          <button
            type="button"
            onClick={() => setMode('sysid')}
            className={`px-2.5 py-1 rounded flex items-center gap-1.5 transition cursor-pointer ${
              mode === 'sysid'
                ? 'bg-[var(--ide-surface)] text-[var(--ide-accent)] font-semibold shadow-2xs'
                : 'text-[var(--ide-ink-muted)] hover:text-[var(--ide-ink)]'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Real2Sim 动力学辨识 (SysID)
          </button>
        </div>

        <span className="hidden lg:inline text-[11px] text-[var(--ide-ink-subtle)]">
          {mode === 'sim2sim'
            ? '跨框架 ONNX 契约映射 · 倒带单步断点 · Xbox/PS5 手柄直连'
            : mode === 'vla'
              ? 'OpenPi WebSocket (msgpack-numpy) / LeRobot HTTP 随机化多回合评测'
              : '真机日志残差对比 · 阻尼/惯量/干摩擦/延迟拟合 · 自动导出 ±2σ DR 区间'}
        </span>
      </div>

      {/* Active Policy Sub-Workspace */}
      <div className="flex-1 min-h-0 overflow-hidden">
        {mode === 'sim2sim' && (
          <div className="h-full overflow-y-auto p-3 max-w-6xl mx-auto">
            <Sim2SimPolicyPlayer
              externalPolicies={externalPolicies}
              preferredPolicyId={preferredPolicyId}
              defaultControlTab="debug"
              onPoliciesChanged={onPoliciesChanged}
              onRequestSim2RealExport={onRequestSim2RealExport}
              onOptimizeFromStress={onOptimizeFromStress}
              onToast={onToast}
            />
          </div>
        )}
        {mode === 'vla' && (
          <VLAEvalPanel onLoadSceneInStage={onSelectModelInStage} onToast={onToast} />
        )}
        {mode === 'sysid' && (
          <SysIDPanel models={models} activeModelId={activeModelId} onToast={onToast} />
        )}
      </div>
    </div>
  );
};
