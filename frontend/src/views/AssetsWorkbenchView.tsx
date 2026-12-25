import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Cpu,
  Download,
  FileUp,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wrench,
  XCircle,
} from 'lucide-react';
import { apiFetch, postJSON } from '@/api/client';
import type { ModelSpec } from '@/types';

interface AssetAuditCheck {
  id: string;
  name: string;
  status: 'pass' | 'warn' | 'fail';
  detail: string;
}

interface AssetInspectReport {
  ok: boolean;
  model_id: string;
  xml_path?: string;
  score: number;
  grade: string;
  stats?: {
    nbody: number;
    njnt: number;
    nv: number;
    nu: number;
    ngeom: number;
    total_mass_kg: number;
    sim_dt: number;
  };
  checks: AssetAuditCheck[];
  rest_self_contact_count: number;
  self_contact_markers?: Array<{
    body1: string;
    body2: string;
    geom1: string;
    geom2: string;
    pos: number[];
    depth_mm: number;
  }>;
  unactuated_joints?: string[];
  suspect_inertia_count?: number;
  has_floor?: boolean;
  has_keyframe?: boolean;
  coacd_available?: boolean;
}

interface CustomAssetRecord {
  slug: string;
  model_id: string;
  name: string;
  vendor?: string;
  notes?: string;
  fixes_applied?: string[];
  audit_summary?: {
    score?: number;
    grade?: string;
    rest_self_contact_count?: number;
  };
}

interface AssetsWorkbenchViewProps {
  models: ModelSpec[];
  activeModelId: string;
  onSelectModelInStage: (modelId: string) => void;
  onModelsChanged: () => void;
  onAskAgent: (prompt: string, extraCtx?: Record<string, unknown>) => void;
  onToast: (msg: string) => void;
}

const SAMPLE_BROKEN_URDF = `<?xml version="1.0"?>
<robot name="demo_byor_arm">
  <link name="base_link">
    <visual><geometry><cylinder radius="0.06" length="0.08"/></geometry></visual>
    <collision><geometry><cylinder radius="0.06" length="0.08"/></geometry></collision>
  </link>
  <link name="link_1">
    <inertial><mass value="0.0"/><inertia ixx="0" iyy="0" izz="0" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.14"/><geometry><box size="0.05 0.05 0.28"/></geometry></visual>
    <collision><origin xyz="0 0 0.14"/><geometry><box size="0.05 0.05 0.28"/></geometry></collision>
  </link>
  <joint name="shoulder_pitch" type="revolute">
    <parent link="base_link"/><child link="link_1"/>
    <origin xyz="0 0 0.04"/><axis xyz="0 1 0"/>
    <limit lower="-1.8" upper="1.8" effort="40" velocity="6"/>
  </joint>
  <link name="link_2">
    <inertial><mass value="0.6"/><inertia ixx="0.002" iyy="0.002" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.12"/><geometry><box size="0.04 0.04 0.24"/></geometry></visual>
    <collision><origin xyz="0 0 0.12"/><geometry><box size="0.04 0.04 0.24"/></geometry></collision>
  </link>
  <joint name="elbow_pitch" type="revolute">
    <parent link="link_1"/><child link="link_2"/>
    <origin xyz="0 0 0.26"/><axis xyz="0 1 0"/>
    <limit lower="-2.1" upper="2.1" effort="30" velocity="8"/>
  </joint>
</robot>`;

export const AssetsWorkbenchView: React.FC<AssetsWorkbenchViewProps> = ({
  models,
  activeModelId,
  onSelectModelInStage,
  onModelsChanged,
  onAskAgent,
  onToast,
}) => {
  const [customAssets, setCustomAssets] = useState<CustomAssetRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string>(activeModelId || 'mujolab_sandbox_biped');
  const [report, setReport] = useState<AssetInspectReport | null>(null);
  const [loadingInspect, setLoadingInspect] = useState(false);

  // Import & Auto-Fix controls
  const [importName, setImportName] = useState('');
  const [collisionMode, setCollisionMode] = useState<'primitive_capsule' | 'coacd' | 'keep'>('primitive_capsule');
  const [actuatorType, setActuatorType] = useState<'position' | 'motor'>('position');
  const [scaleFactor, setScaleFactor] = useState('1.0');
  const [autoFixOnImport, setAutoFixOnImport] = useState(true);
  const [importing, setImporting] = useState(false);
  const [fixing, setFixing] = useState(false);
  const [lastFixes, setLastFixes] = useState<string[]>([]);
  const [beforeAfter, setBeforeAfter] = useState<{ before: number; after: number; modelId: string } | null>(null);
  const [scaffolding, setScaffolding] = useState(false);
  const [exportLink, setExportLink] = useState<{ label: string; url: string } | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadCustomList = useCallback(async () => {
    try {
      const res = await apiFetch<{ assets?: CustomAssetRecord[] }>('/api/assets/custom');
      setCustomAssets(res.assets ?? []);
    } catch {
      /* ignore */
    }
  }, []);

  const runInspect = useCallback(
    async (mid: string) => {
      if (!mid) return;
      setLoadingInspect(true);
      try {
        const res = await apiFetch<AssetInspectReport>(`/api/assets/inspect/${encodeURIComponent(mid)}`);
        setReport(res);
      } catch (err) {
        onToast(err instanceof Error ? err.message : '资产检查失败');
        setReport(null);
      } finally {
        setLoadingInspect(false);
      }
    },
    [onToast],
  );

  useEffect(() => {
    void loadCustomList();
  }, [loadCustomList]);

  useEffect(() => {
    if (selectedId) {
      void runInspect(selectedId);
    }
  }, [selectedId, runInspect]);

  const handleFileUpload = async (file: File) => {
    setImporting(true);
    setExportLink(null);
    try {
      const form = new FormData();
      form.append('file', file);
      if (importName.trim()) form.append('name', importName.trim());
      form.append('auto_fix', String(autoFixOnImport));
      form.append('collision_mode', collisionMode);
      form.append('actuator_type', actuatorType);
      form.append('scale_factor', scaleFactor || '1.0');

      const resp = await fetch('/api/assets/import', { method: 'POST', body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.detail || `导入失败 (${resp.status})`);

      setLastFixes(data.fixes_applied ?? []);
      setBeforeAfter({
        before: Number(data.before_audit?.score ?? 0),
        after: Number(data.after_audit?.score ?? 0),
        modelId: data.model_id,
      });
      setSelectedId(data.model_id);
      setImportName('');
      await loadCustomList();
      onModelsChanged();
      onToast(`已导入并编译 ${data.model_id}（评分 ${data.after_audit?.score ?? 0}/100）`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '资产导入失败');
    } finally {
      setImporting(false);
    }
  };

  const handleImportSampleUrdf = async () => {
    setImporting(true);
    setExportLink(null);
    try {
      const data = await postJSON<any>('/api/assets/import_json', {
        name: 'demo_byor_arm',
        filename: 'demo_byor_arm.urdf',
        xml_text: SAMPLE_BROKEN_URDF,
        auto_fix: true,
        fix_options: { collision_mode: collisionMode, actuator_type: actuatorType },
      });
      setLastFixes(data.fixes_applied ?? []);
      setBeforeAfter({
        before: Number(data.before_audit?.score ?? 0),
        after: Number(data.after_audit?.score ?? 0),
        modelId: data.model_id,
      });
      setSelectedId(data.model_id);
      await loadCustomList();
      onModelsChanged();
      onToast(`示例破损 URDF 已通过 MjSpec 自动修复为 ${data.model_id}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '示例 URDF 编译失败');
    } finally {
      setImporting(false);
    }
  };

  const handleAutoFixCurrent = async () => {
    if (!selectedId || fixing) return;
    setFixing(true);
    setExportLink(null);
    try {
      const res = await postJSON<any>(`/api/assets/autofix/${encodeURIComponent(selectedId)}`, {
        collision_mode: collisionMode,
        actuator_type: actuatorType,
        scale_factor: Number(scaleFactor) || 1.0,
      });
      setLastFixes(res.fixes_applied ?? []);
      setBeforeAfter({
        before: Number(res.before_audit?.score ?? report?.score ?? 0),
        after: Number(res.after_audit?.score ?? 0),
        modelId: res.model_id,
      });
      setSelectedId(res.model_id);
      await loadCustomList();
      onModelsChanged();
      onToast(`MjSpec 洁净编译完成：${res.model_id} (${res.after_audit?.score ?? 0}/100)`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '自动修复失败');
    } finally {
      setFixing(false);
    }
  };

  const handleExportAsset = async (asMjz: boolean) => {
    if (!selectedId) return;
    try {
      const res = await postJSON<{ filename: string; download_url: string }>(
        `/api/assets/export/${encodeURIComponent(selectedId)}`,
        { as_mjz: asMjz },
      );
      setExportLink({ label: res.filename, url: res.download_url });
      onToast(`已打包 ${asMjz ? 'live.mujoco.org .mjz' : '洁净资产 .zip'}：${res.filename}`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '资产导出失败');
    }
  };

  const handleGenerateMjlab = async () => {
    if (!selectedId || scaffolding) return;
    setScaffolding(true);
    try {
      const res = await postJSON<{ task_id: string; filename: string; download_url: string; joint_count: number }>(
        '/api/rl/scaffold_mjlab',
        { model_id: selectedId, task_type: 'velocity_flat', num_envs: 4096 },
      );
      setExportLink({ label: `${res.task_id} (${res.filename})`, url: res.download_url });
      onToast(`已生成跨机型 mjlab 任务包：${res.task_id} (${res.joint_count} 关节)`);
    } catch (err) {
      onToast(err instanceof Error ? err.message : '生成 mjlab 任务包失败');
    } finally {
      setScaffolding(false);
    }
  };

  const handleDeleteCustom = async (slug: string) => {
    try {
      await fetch(`/api/assets/custom/${encodeURIComponent(slug)}`, { method: 'DELETE' });
      await loadCustomList();
      onModelsChanged();
      if (selectedId === `custom:${slug}`) setSelectedId('mujolab_sandbox_biped');
      onToast(`已删除自定义资产 custom:${slug}`);
    } catch {
      onToast('删除失败');
    }
  };

  const scoreColor = (s: number) =>
    s >= 85 ? 'text-[var(--ide-ok)]' : s >= 65 ? 'text-[var(--ide-warn)]' : 'text-[var(--ide-danger)]';

  return (
    <div className="h-full w-full flex flex-col bg-[var(--ide-bg)] text-[var(--ide-ink)] overflow-hidden">
      {/* Clear Top Header Bar */}
      <div className="min-h-[44px] px-4 py-1.5 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2.5">
          <Wrench className="w-4 h-4 text-[var(--ide-accent)]" />
          <span className="text-[13px] font-semibold">BYOR 资产编译与检查台</span>
          <span className="text-[11px] text-[var(--ide-ink-subtle)] hidden md:inline">
            URDF / XML / MJZ / USD → MjSpec 洁净 MJCF（视觉碰撞分流 · 惯量修复 · 自碰清零）
          </span>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            className="h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs font-mono-num text-[var(--ide-ink)] outline-none min-w-[240px] max-w-[340px]"
          >
            <option value="mujolab_sandbox_biped">mujolab_sandbox_biped (内置双足)</option>
            {customAssets.map((a) => (
              <option key={a.model_id} value={a.model_id}>
                [BYOR] {a.name} ({a.model_id})
              </option>
            ))}
            {models
              .filter((m) => !m.id.startsWith('custom:') && m.asset_ready !== false)
              .map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.id})
                </option>
              ))}
          </select>
          <button
            type="button"
            onClick={() => void runInspect(selectedId)}
            disabled={loadingInspect}
            className="h-7 px-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] flex items-center gap-1 cursor-pointer"
          >
            <RefreshCw className={`w-3 h-3 ${loadingInspect ? 'animate-spin' : ''}`} />
            重新检查
          </button>
          <button
            type="button"
            onClick={() => onSelectModelInStage(selectedId)}
            className="h-7 px-3 rounded bg-[var(--ide-accent)] hover:bg-[var(--ide-accent-hover)] text-white text-[11px] font-medium flex items-center gap-1 cursor-pointer"
          >
            <Play className="w-3 h-3" />
            载入 3D 舞台
          </button>
        </div>
      </div>

      {/* Main 2-Column Clean Layout */}
      <div className="flex-1 min-h-0 overflow-y-auto p-4 grid grid-cols-1 lg:grid-cols-12 gap-4 content-start">
        {/* Left Column (5 cols): Drag-Drop Importer + MjSpec Auto-Fix Options + Custom Library */}
        <div className="lg:col-span-5 space-y-4">
          {/* Dropzone Card */}
          <div className="studio-card rounded-lg p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold flex items-center gap-1.5">
                <FileUp className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                导入自有机器人 (BYOR)
              </div>
              <button
                type="button"
                disabled={importing}
                onClick={() => void handleImportSampleUrdf()}
                className="text-[11px] text-[var(--ide-accent)] hover:underline cursor-pointer"
              >
                用破损 URDF 示例试用
              </button>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void handleFileUpload(f);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`border-2 border-dashed rounded-lg p-5 text-center transition cursor-pointer ${
                dragOver
                  ? 'border-[var(--ide-accent)] bg-[var(--ide-accent-soft)]'
                  : 'border-[var(--ide-border-strong)] bg-[var(--ide-panel)] hover:border-[var(--ide-accent)]'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".xml,.mjcf,.urdf,.zip,.mjz,.usd,.usda,.usdc"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleFileUpload(f);
                  e.target.value = '';
                }}
              />
              {importing ? (
                <div className="flex flex-col items-center gap-2 text-xs text-[var(--ide-accent)]">
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>正在运行 MjSpec 归一化与物理编译…</span>
                </div>
              ) : (
                <div className="space-y-1">
                  <div className="text-xs font-medium text-[var(--ide-ink)]">
                    拖入 .urdf / .xml / 网格 .zip / .mjz / .usd，或点击选择文件
                  </div>
                  <div className="text-[11px] text-[var(--ide-ink-subtle)]">
                    自动解析 ROS package:// · 转换 DAE/GLB · 修复零惯量
                  </div>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2.5 text-[11px]">
              <label className="space-y-1">
                <span className="text-[var(--ide-ink-muted)]">显示名称（可选）</span>
                <input
                  value={importName}
                  onChange={(e) => setImportName(e.target.value)}
                  placeholder="如 my_g1_custom"
                  className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs outline-none focus:border-[var(--ide-accent)]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ide-ink-muted)]">碰撞体净化模式</span>
                <select
                  value={collisionMode}
                  onChange={(e) => setCollisionMode(e.target.value as any)}
                  className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs outline-none"
                >
                  <option value="primitive_capsule">精简碰撞基元 (最快)</option>
                  <option value="coacd">CoACD 凸分解 ({report?.coacd_available ? '可用' : '需扩展'})</option>
                  <option value="keep">保留原凸包分流</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ide-ink-muted)]">自动补全执行器</span>
                <select
                  value={actuatorType}
                  onChange={(e) => setActuatorType(e.target.value as any)}
                  className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs outline-none"
                >
                  <option value="position">Position PD 位置伺服</option>
                  <option value="motor">Motor 原始力矩驱动</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[var(--ide-ink-muted)]">网格单位缩放</span>
                <select
                  value={scaleFactor}
                  onChange={(e) => setScaleFactor(e.target.value)}
                  className="w-full h-7 px-2 rounded bg-[var(--ide-input)] border border-[var(--ide-border)] text-xs outline-none font-mono-num"
                >
                  <option value="1.0">1.0 (标准米制 m)</option>
                  <option value="0.001">0.001 (毫米 mm → m)</option>
                  <option value="0.01">0.01 (厘米 cm → m)</option>
                </select>
              </label>
            </div>

            <div className="flex items-center justify-between pt-1">
              <label className="flex items-center gap-1.5 text-[11px] text-[var(--ide-ink-muted)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoFixOnImport}
                  onChange={(e) => setAutoFixOnImport(e.target.checked)}
                />
                导入时自动执行 MjSpec 一键修复
              </label>
              <button
                type="button"
                disabled={fixing || !selectedId}
                onClick={() => void handleAutoFixCurrent()}
                className="h-7 px-3 rounded bg-[var(--ide-ok-soft)] hover:bg-[var(--ide-ok)]/20 text-[var(--ide-ok)] border border-[var(--ide-ok)]/30 text-[11px] font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                {fixing ? <Loader2 className="w-3 h-3 animate-spin" /> : <Wrench className="w-3 h-3" />}
                对当前模型一键修复
              </button>
            </div>
          </div>

          {/* Custom Imported Library */}
          <div className="studio-card rounded-lg p-4 space-y-2.5">
            <div className="text-xs font-semibold flex items-center justify-between">
              <span className="flex items-center gap-1.5">
                <Box className="w-3.5 h-3.5 text-[var(--ide-accent)]" />
                我的自定义资产库 ({customAssets.length})
              </span>
              <span className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)]">models/custom/</span>
            </div>
            {customAssets.length === 0 ? (
              <div className="text-xs text-[var(--ide-ink-subtle)] py-4 text-center bg-[var(--ide-panel)] rounded border border-[var(--ide-border)]">
                暂无导入资产。拖入 URDF/XML 或点击上方“用破损 URDF 示例试用”。
              </div>
            ) : (
              <div className="space-y-1.5 max-h-[240px] overflow-y-auto">
                {customAssets.map((a) => {
                  const active = selectedId === a.model_id;
                  return (
                    <div
                      key={a.model_id}
                      onClick={() => setSelectedId(a.model_id)}
                      className={`p-2.5 rounded-md border flex items-center justify-between gap-2 cursor-pointer transition ${
                        active
                          ? 'border-[var(--ide-accent)] bg-[var(--ide-accent-soft)]'
                          : 'border-[var(--ide-border)] bg-[var(--ide-panel)] hover:bg-[var(--ide-surface-hover)]'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-medium truncate">{a.name}</div>
                        <div className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)] truncate">
                          {a.model_id} ·{' '}
                          {a.audit_summary?.score != null
                            ? `${a.audit_summary.score}/100 (${a.audit_summary.grade ?? '-'})`
                            : '待审计'}
                        </div>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectModelInStage(a.model_id);
                          }}
                          className="h-6 px-2 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[10px] hover:border-[var(--ide-accent)] cursor-pointer"
                        >
                          加载
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDeleteCustom(a.slug);
                          }}
                          title="删除"
                          className="h-6 w-6 rounded hover:bg-[var(--ide-danger-soft)] text-[var(--ide-ink-muted)] hover:text-[var(--ide-danger)] flex items-center justify-center cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Right Column (7 cols): Live Audit Score, Before/After Delta, Self-Contacts, Export & mjlab */}
        <div className="lg:col-span-7 space-y-4">
          {beforeAfter && (
            <div className="p-3 rounded-lg bg-[var(--ide-ok-soft)] border border-[var(--ide-ok)]/30 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="space-y-0.5">
                <div className="font-semibold text-[var(--ide-ok)]">
                  MjSpec 自动编译完成：{beforeAfter.modelId}（评分 {beforeAfter.before} → {beforeAfter.after}/100）
                </div>
                {lastFixes.length > 0 && (
                  <div className="text-[11px] text-[var(--ide-ink-muted)]">
                    {lastFixes.slice(0, 4).join(' · ')}
                  </div>
                )}
              </div>
              <button
                type="button"
                onClick={() => onSelectModelInStage(beforeAfter.modelId)}
                className="h-7 px-2.5 rounded bg-[var(--ide-ok)] text-white text-[11px] font-medium cursor-pointer"
              >
                在 3D 舞台查看
              </button>
            </div>
          )}

          {exportLink && (
            <div className="p-3 rounded-lg bg-[var(--ide-accent-soft)] border border-[var(--ide-accent)]/30 flex items-center justify-between gap-2 text-xs">
              <span className="truncate font-mono-num">{exportLink.label}</span>
              <a
                href={exportLink.url}
                download
                className="h-7 px-3 rounded bg-[var(--ide-accent)] text-white text-[11px] font-medium inline-flex items-center gap-1 shrink-0"
              >
                <Download className="w-3 h-3" />
                下载产物
              </a>
            </div>
          )}

          {/* Score & Quick Action Strip */}
          <div className="studio-card rounded-lg p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <div className="w-12 h-12 rounded-lg bg-[var(--ide-panel)] border border-[var(--ide-border)] flex flex-col items-center justify-center">
                  <span className={`text-lg font-bold font-mono-num leading-none ${scoreColor(report?.score ?? 0)}`}>
                    {report ? Math.round(report.score) : '—'}
                  </span>
                  <span className="text-[10px] font-mono-num text-[var(--ide-ink-subtle)] mt-0.5">
                    {report?.grade ?? '--'} 级
                  </span>
                </div>
                <div>
                  <div className="text-sm font-semibold font-mono-num">{selectedId}</div>
                  <div className="text-[11px] text-[var(--ide-ink-muted)] font-mono-num mt-0.5">
                    {report?.stats
                      ? `${report.stats.nbody} 刚体 · ${report.stats.nv} DoF · ${report.stats.nu} 执行器 · ${report.stats.total_mass_kg} kg · dt=${report.stats.sim_dt}s`
                      : '正在检查物理属性…'}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void handleGenerateMjlab()}
                  disabled={scaffolding}
                  className="h-7 px-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] font-medium flex items-center gap-1 cursor-pointer"
                >
                  {scaffolding ? <Loader2 className="w-3 h-3 animate-spin" /> : <Cpu className="w-3 h-3 text-[var(--ide-accent)]" />}
                  生成 mjlab 训练包
                </button>
                <button
                  type="button"
                  onClick={() => void handleExportAsset(true)}
                  className="h-7 px-2.5 rounded bg-[var(--ide-surface)] hover:bg-[var(--ide-surface-hover)] border border-[var(--ide-border)] text-[11px] flex items-center gap-1 cursor-pointer"
                >
                  <Download className="w-3 h-3" />
                  导出 .mjz (MuJoCo Live)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onAskAgent(
                      `请分析模型 ${selectedId} 的 MJCF 物理资产检查结果（当前评分 ${report?.score ?? 0}/100，静置自碰 ${report?.rest_self_contact_count ?? 0} 处），并给出针对性修复建议。`,
                      { model_id: selectedId, audit_score: report?.score },
                    )
                  }
                  className="h-7 px-2.5 rounded bg-[var(--ide-accent-soft)] text-[var(--ide-accent)] text-[11px] font-medium flex items-center gap-1 cursor-pointer"
                >
                  <Sparkles className="w-3 h-3" />
                  问 Agent
                </button>
              </div>
            </div>

            {/* 5 Core Checks Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {(report?.checks ?? []).map((chk, idx, arr) => (
                <div
                  key={chk.id}
                  className={`p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-1 ${
                    idx === arr.length - 1 && arr.length % 2 === 1 ? 'md:col-span-2' : ''
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium">{chk.name}</span>
                    {chk.status === 'pass' ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-[var(--ide-ok)] shrink-0" />
                    ) : chk.status === 'warn' ? (
                      <AlertTriangle className="w-3.5 h-3.5 text-[var(--ide-warn)] shrink-0" />
                    ) : (
                      <XCircle className="w-3.5 h-3.5 text-[var(--ide-danger)] shrink-0" />
                    )}
                  </div>
                  <p className="text-[11px] text-[var(--ide-ink-muted)] leading-relaxed">{chk.detail}</p>
                </div>
              ))}
            </div>

            {/* Resting Self-Contacts & Unactuated Joints Summary */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
              <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-1.5">
                <div className="text-[11px] font-semibold flex items-center justify-between">
                  <span className="flex items-center gap-1">
                    <Layers className="w-3 h-3 text-[var(--ide-danger)]" />
                    静置自碰撞接触对
                  </span>
                  <span className="font-mono-num">{report?.rest_self_contact_count ?? 0}</span>
                </div>
                {(report?.self_contact_markers?.length ?? 0) === 0 ? (
                  <div className="text-[11px] text-[var(--ide-ok)] flex items-center gap-1">
                    <ShieldCheck className="w-3.5 h-3.5" /> 零静置自碰，物理接触洁净
                  </div>
                ) : (
                  <div className="space-y-1 max-h-28 overflow-y-auto text-[11px] font-mono-num">
                    {report!.self_contact_markers!.slice(0, 8).map((c, idx) => (
                      <div key={idx} className="flex items-center justify-between text-[var(--ide-danger)]">
                        <span className="truncate">
                          {c.body1} ↔ {c.body2}
                        </span>
                        <span>{c.depth_mm} mm</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="p-3 rounded-md bg-[var(--ide-panel)] border border-[var(--ide-border)] space-y-1.5">
                <div className="text-[11px] font-semibold flex items-center justify-between">
                  <span>未配置执行器的关节 & 惯量异常</span>
                  <span className="font-mono-num">
                    {report?.unactuated_joints?.length ?? 0} / {report?.suspect_inertia_count ?? 0}
                  </span>
                </div>
                <div className="text-[11px] text-[var(--ide-ink-muted)] leading-relaxed">
                  {report?.unactuated_joints?.length
                    ? `缺失执行器: ${report.unactuated_joints.slice(0, 5).join(', ')}${report.unactuated_joints.length > 5 ? '…' : ''}`
                    : '全部铰链/滑动关节均已绑定执行器。'}
                  <br />
                  {(report?.suspect_inertia_count ?? 0) > 0
                    ? `检测到 ${report?.suspect_inertia_count} 处疑似异常惯量椭球，建议执行“一键修复”。`
                    : '全部刚体质量与主惯量椭球物理一致。'}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
