import React, { useEffect, useMemo, useState } from 'react';
import { Check, Copy, Loader2, X } from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type { PolicyRunnerState, RLContractResponse } from '@/types';

const FALLBACK_POLICY_META = {
  policy_id: 'my_custom_policy',
  name: 'Custom Humanoid Policy',
  model_id: 'robotera_l7',
  obs_adapter: 'unitree_rl_gym',
  obs_dim: 141,
  single_obs_dim: 47,
  frame_stack: 3,
  action_dim: 12,
  control_hz: 50.0,
  sim_dt: 0.002,
  action_scale: 0.25,
  joint_names: ['left_hip_roll_joint', '...'],
  default_dof_pos: [0.0, '...'],
  kps: [200.0, '...'],
  kds: [10.0, '...'],
  base_body: 'pelvis',
};

interface PolicyUploadModalProps {
  open: boolean;
  onClose: () => void;
  onUploaded: (state: PolicyRunnerState, policyId: string) => Promise<void> | void;
  onToast: (msg: string) => void;
}

export const PolicyUploadModal: React.FC<PolicyUploadModalProps> = ({
  open,
  onClose,
  onUploaded,
  onToast,
}) => {
  const [onnxFile, setOnnxFile] = useState<File | null>(null);
  const [metaFile, setMetaFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!onnxFile) {
      onToast('请选择 .onnx 策略文件');
      return;
    }
    setUploading(true);
    try {
      const form = new FormData();
      form.append('onnx_file', onnxFile);
      if (metaFile) form.append('meta_file', metaFile);
      const uploadedState = await apiFetch<PolicyRunnerState>('/api/policy/upload', {
        method: 'POST',
        body: form,
      });
      const pid = uploadedState.policy_id || onnxFile.name.replace(/\.onnx$/i, '');
      setOnnxFile(null);
      setMetaFile(null);
      let finalState = uploadedState;
      try {
        finalState = await postJSON<PolicyRunnerState>('/api/policy/start');
      } catch {
        /* uploaded & loaded; user can start manually */
      }
      await onUploaded(finalState, pid);
      onClose();
      onToast(`已导入策略：${pid}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '导入策略失败');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-900/25 backdrop-blur-xs flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-2xl bg-white border border-slate-200/80 shadow-2xl p-5 space-y-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between">
          <div>
            <h4 className="text-[15px] font-semibold text-[#1D1D1F]">导入自定义 ONNX 策略</h4>
            <p className="text-xs text-slate-400 mt-0.5">上传 .onnx 权重及可选的 policy_meta.json 配置</p>
          </div>
          <button
            type="button"
            aria-label="关闭"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3">
          <label className="block rounded-xl border border-dashed border-slate-300 bg-[#F5F7FA] hover:border-[#0071E3] p-3.5 cursor-pointer transition">
            <div className="text-xs font-medium text-[#1D1D1F]">策略模型 (.onnx) *</div>
            <div className="text-[11px] text-slate-500 mt-0.5 truncate">
              {onnxFile ? onnxFile.name : '点击选择本地 .onnx 文件'}
            </div>
            <input
              type="file"
              accept=".onnx"
              className="hidden"
              onChange={(e) => setOnnxFile(e.target.files?.[0] ?? null)}
            />
          </label>

          <label className="block rounded-xl border border-dashed border-slate-200 bg-[#FAFBFD] hover:border-slate-300 p-3.5 cursor-pointer transition">
            <div className="text-xs font-medium text-[#1D1D1F]">策略元数据 (policy_meta.json，可选)</div>
            <div className="text-[11px] text-slate-500 mt-0.5 truncate">
              {metaFile ? metaFile.name : '留空将使用默认机器人观测与 PD 参数'}
            </div>
            <input
              type="file"
              accept=".json,application/json"
              className="hidden"
              onChange={(e) => setMetaFile(e.target.files?.[0] ?? null)}
            />
          </label>

          <div className="flex items-center justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={onClose}
              className="h-9 px-3.5 rounded-xl bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium cursor-pointer"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={!onnxFile || uploading}
              className="h-9 px-4 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:bg-slate-300 text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              {uploading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              <span>上传并预览</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};

interface RLContractModalProps {
  open: boolean;
  onClose: () => void;
  onToast: (msg: string) => void;
}

export const RLContractModal: React.FC<RLContractModalProps> = ({ open, onClose, onToast }) => {
  const [tab, setTab] = useState<'schema' | 'curl' | 'python'>('schema');
  const [contract, setContract] = useState<RLContractResponse | null>(null);
  const [copied, setCopied] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  useEffect(() => {
    if (!open || contract) return;
    apiFetch<RLContractResponse>('/api/rl/contract')
      .then((res) => setContract(res))
      .catch(() => setContract(null));
  }, [open, contract]);

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8000';

  const snippets = useMemo(() => {
    const schemaObj =
      contract?.minimal_policy_meta ??
      contract?.examples?.policy_meta ??
      contract?.policy_meta_schema ??
      FALLBACK_POLICY_META;
    const schema = JSON.stringify(schemaObj, null, 2);
    const uploadCurl =
      contract?.api_examples?.upload_policy?.curl?.replace('http://127.0.0.1:8765', origin) ||
      `curl -X POST ${origin}/api/policy/upload \\\n  -F "onnx_file=@policy.onnx" \\\n  -F "meta_file=@policy_meta.json"`;
    const trainCurl = contract?.api_examples?.start_training?.curl?.replace('http://127.0.0.1:8765', origin);
    const curl =
      contract?.examples?.curl ||
      [
        '# 上传并持久化自定义 ONNX 策略',
        uploadCurl,
        '',
        '# 启动实时真重力闭环',
        `curl -X POST ${origin}/api/policy/start`,
        ...(trainCurl ? ['', '# 发起云端 RL 训练作业', trainCurl] : []),
      ].join('\n');
    const python =
      contract?.examples?.python ||
      [
        'import requests',
        '',
        `base = "${origin}"`,
        'with open("policy.onnx", "rb") as onnx, open("policy_meta.json", "rb") as meta:',
        '    r = requests.post(f"{base}/api/policy/upload", files={"onnx_file": onnx, "meta_file": meta})',
        'r.raise_for_status()',
        'requests.post(f"{base}/api/policy/start").raise_for_status()',
      ].join('\n');
    return { schema, curl, python };
  }, [contract, origin]);

  if (!open) return null;

  const activeText = snippets[tab];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeText);
      setCopied(tab);
      window.setTimeout(() => setCopied((c) => (c === tab ? null : c)), 1800);
    } catch {
      onToast('复制失败');
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-900/25 backdrop-blur-xs flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-2xl bg-white border border-slate-200/80 shadow-2xl p-5 space-y-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between">
          <div>
            <h4 className="text-[15px] font-semibold text-[#1D1D1F]">开源接入接口</h4>
            <p className="text-xs text-slate-400 mt-0.5">标准 policy_meta.json 契约与 HTTP 调用示例</p>
          </div>
          <button
            type="button"
            aria-label="关闭"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex items-center bg-[#F5F7FA] p-0.5 rounded-lg border border-slate-200/70">
            {(
              [
                { id: 'schema', label: 'policy_meta.json' },
                { id: 'curl', label: 'cURL' },
                { id: 'python', label: 'Python' },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`px-3 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
                  tab === t.id ? 'bg-white text-[#1D1D1F] shadow-2xs' : 'text-slate-500 hover:text-[#1D1D1F]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => void handleCopy()}
            className="h-8 px-3 rounded-lg bg-[#F5F7FA] hover:bg-slate-200/70 text-slate-700 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
          >
            {copied === tab ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600" />
                <span>已复制</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5 text-slate-500" />
                <span>复制代码</span>
              </>
            )}
          </button>
        </div>

        <pre className="rounded-xl bg-[#161B22] text-slate-200 p-4 text-[11px] font-mono-num leading-relaxed max-h-[340px] overflow-auto">
          {activeText}
        </pre>
      </div>
    </div>
  );
};
