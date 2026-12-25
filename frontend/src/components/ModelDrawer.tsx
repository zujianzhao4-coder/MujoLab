import React, { useEffect, useMemo, useState } from 'react';
import { Check, Plus, Search, X } from 'lucide-react';
import type { ModelSpec } from '@/types';

interface ModelDrawerProps {
  open: boolean;
  models: ModelSpec[];
  activeModelId: string;
  onSelect: (modelId: string) => void;
  onOpenByor?: () => void;
  onClose: () => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  all: '全部模型',
  custom: '自定义 BYOR',
  robotera: '星动纪元自研',
  humanoid: '主流人形',
  hand_arm: '灵巧手与机械臂',
  quadruped_fun: '四足与趣玩',
};

export const ModelDrawer: React.FC<ModelDrawerProps> = ({
  open,
  models,
  activeModelId,
  onSelect,
  onOpenByor,
  onClose,
}) => {
  const [cat, setCat] = useState('all');
  const [q, setQ] = useState('');

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const filtered = useMemo(() => {
    return models.filter((m) => {
      if (cat !== 'all' && m.category !== cat) return false;
      if (q.trim()) {
        const hay = `${m.name} ${m.id} ${m.vendor ?? ''} ${m.description ?? ''}`.toLowerCase();
        return hay.includes(q.trim().toLowerCase());
      }
      return true;
    });
  }, [models, cat, q]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/25 backdrop-blur-[2px]" onClick={onClose}>
      <div
        className="w-full max-w-lg h-full bg-[var(--ide-surface)] text-[var(--ide-ink)] shadow-2xl border-l border-[var(--ide-border)] flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 border-b border-[var(--ide-border)] flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold">MuJoCo 机器人模型库 ({models.length})</h2>
            <p className="text-xs text-[var(--ide-ink-muted)]">支持内置资产与自定义导入 URDF / XML / USD</p>
          </div>
          <div className="flex items-center gap-1.5">
            {onOpenByor && (
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onOpenByor();
                }}
                className="h-7 px-2.5 rounded-md bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3 h-3" />
                导入 BYOR
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="w-8 h-8 rounded-lg hover:bg-[var(--ide-surface-hover)] flex items-center justify-center text-[var(--ide-ink-muted)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 border-b border-slate-100 space-y-3">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="搜索型号（L7 / G1 / XBot / Go2 / XHand…）"
              className="w-full pl-8 pr-3 py-2 rounded-xl bg-slate-100/80 text-xs outline-none focus:bg-white border border-transparent focus:border-blue-400"
            />
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(CATEGORY_LABELS).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setCat(k)}
                className={`px-2.5 py-1 rounded-full text-[11px] font-medium transition cursor-pointer ${
                  cat === k
                    ? 'bg-blue-600 text-white'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200/80'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 grid grid-cols-1 sm:grid-cols-2 gap-2.5 content-start">
          {filtered.map((m) => {
            const active = m.id === activeModelId;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  onSelect(m.id);
                  onClose();
                }}
                className={`text-left p-3.5 rounded-2xl border transition cursor-pointer ${
                  active
                    ? 'border-blue-500 bg-blue-50/50 ring-2 ring-blue-500/15'
                    : 'border-slate-200/80 bg-white hover:border-blue-300 hover:shadow-xs'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="font-bold text-xs text-slate-900">{m.name}</div>
                  {active && <Check className="w-4 h-4 text-blue-600 shrink-0" />}
                </div>
                <div className="text-[10px] font-mono-num text-slate-400 mt-0.5">
                  {m.id} {m.dof ? `· ${m.dof} DoF` : ''}
                </div>
                {m.description && (
                  <p className="text-[11px] text-slate-500 mt-1.5 line-clamp-2 leading-relaxed">
                    {m.description}
                  </p>
                )}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
