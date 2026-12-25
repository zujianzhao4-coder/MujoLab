import { normalizeCardType, normalizeToolName } from '@/components/CopilotCards';
import type {
  ACPConfigOption,
  ACPPermissionOption,
  ACPSessionInfo,
  CLIAgentProvidersResponse,
  RichCardItem,
} from '@/types';
import type { ACPAgentsResponse, ACPConfigControl, UnifiedAgentItem } from './types';

export function cardFingerprint(card: RichCardItem): string {
  const d = card.data && typeof card.data === 'object' ? card.data : {};
  const runIds = Array.isArray(d.run_ids) ? d.run_ids.join(',') : '';
  const target = [d.run_id ?? d.policy_id ?? d.model_id ?? '', d.mode ?? '', d.url ?? d.filename ?? '', runIds]
    .map((v) => String(v || ''))
    .filter(Boolean)
    .join('|');
  return `${normalizeCardType(card.card_type)}::${normalizeToolName(card.tool)}::${target}`;
}

export function upsertRichCard(existing: RichCardItem[] | undefined, incoming: RichCardItem): RichCardItem[] {
  const list = existing ? [...existing] : [];
  const fp = cardFingerprint(incoming);
  const idx = list.findIndex((c) => c.id === incoming.id || cardFingerprint(c) === fp);
  if (idx >= 0) {
    list[idx] = { ...list[idx], ...incoming };
    return list;
  }
  return [...list, incoming];
}

export function parseCommandArgs(raw: string): string[] {
  const args: string[] = [];
  let current = '';
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (/\s/.test(ch)) {
      if (current) {
        args.push(current);
        current = '';
      }
    } else {
      current += ch;
    }
  }
  if (current) args.push(current);
  return args;
}

export function mergeAgentCatalog(
  cli: CLIAgentProvidersResponse | null,
  acpRes: ACPAgentsResponse | null,
): UnifiedAgentItem[] {
  const acpMap = new Map((acpRes?.agents ?? []).map((a) => [a.id, a]));
  const seen = new Set<string>();
  const out: UnifiedAgentItem[] = [];

  for (const p of cli?.providers ?? []) {
    const acp = acpMap.get(p.id);
    seen.add(p.id);
    const acpSupported = Boolean(acp?.acp_supported || p.acp_supported);
    const deprecated = Boolean(p.deprecated || acp?.deprecated);
    const usable = p.usable !== undefined ? Boolean(p.usable) : acp?.usable !== undefined ? Boolean(acp.usable) : !deprecated;
    const statusReason = p.status_reason || acp?.status_reason || '';
    const installed = Boolean(p.installed || acp?.installed);
    const cliSupported = Boolean(p.installed) && usable && !deprecated;
    out.push({
      id: p.id,
      name: p.name || acp?.name || p.id,
      binary: p.binary || acp?.binary || p.id,
      description:
        deprecated && statusReason
          ? statusReason
          : acpSupported && acp?.description
            ? acp.description
            : p.description || acp?.description || '',
      installed,
      acp_supported: acpSupported && usable && !deprecated,
      cli_supported: cliSupported,
      custom: false,
      version: p.version || acp?.version || '',
      install_hint: p.install_hint || acp?.install_hint || '',
      command: acp?.acp_command || acp?.command || p.acp_command,
      protocol: acpSupported ? 'acp' : p.protocol || 'cli',
      usable,
      deprecated,
      status_reason: statusReason,
    });
  }

  for (const a of acpRes?.agents ?? []) {
    if (seen.has(a.id)) continue;
    seen.add(a.id);
    out.push({
      id: a.id,
      name: a.name || a.id,
      binary: a.binary || a.command?.[0] || a.id,
      description: a.description || '',
      installed: Boolean(a.installed),
      acp_supported: Boolean(a.acp_supported),
      cli_supported: false,
      custom: Boolean(a.custom || a.id.startsWith('custom:')),
      version: a.version || '',
      install_hint: a.install_hint || '',
      command: a.command || a.acp_command,
      protocol: 'acp',
    });
  }

  return out;
}

export function pickAutoApproveOptionId(options: ACPPermissionOption[]): string | null {
  for (const preferredKind of ['allow_always', 'allow_once']) {
    const hit = options.find((o) => String(o.kind || '').toLowerCase() === preferredKind && o.optionId);
    if (hit) return hit.optionId;
  }
  const byName = options.find((o) => {
    const k = `${o.optionId || ''} ${o.name || ''}`.toLowerCase();
    return o.optionId && (k.includes('allow') || k.includes('approve') || k.includes('允许'));
  });
  if (byName) return byName.optionId;
  const nonReject = options.find(
    (o) => o.optionId && !String(o.kind || '').toLowerCase().includes('reject'),
  );
  if (nonReject) return nonReject.optionId;
  return options[0]?.optionId ?? null;
}

export function formatConfigLabel(opt: ACPConfigOption): string {
  const key = (opt.category || opt.id || '').toLowerCase();
  if (key === 'mode') return '模式';
  if (key === 'model') return '模型';
  if (key === 'thought_level' || key === 'reasoning_effort') return '思考强度';
  return opt.name || opt.id;
}

export function extractAcpConfigControls(session: ACPSessionInfo | null): ACPConfigControl[] {
  if (!session) return [];
  const controls: ACPConfigControl[] = [];
  const seenKeys = new Set<string>();

  const pushFromOption = (opt: ACPConfigOption) => {
    if (!opt || !opt.id || !Array.isArray(opt.options) || opt.options.length === 0) return;
    const canonical = (opt.category || opt.id).toLowerCase();
    if (seenKeys.has(opt.id) || seenKeys.has(canonical)) return;
    seenKeys.add(opt.id);
    seenKeys.add(canonical);
    const mappedOptions = opt.options.map((c) => ({
      value: c.value,
      name: c.name || c.value,
      description: c.description,
    }));
    const currentValue = opt.currentValue ?? mappedOptions[0]?.value ?? '';
    if (currentValue && !mappedOptions.some((o) => o.value === currentValue)) {
      mappedOptions.unshift({ value: currentValue, name: currentValue, description: undefined });
    }
    controls.push({
      id: opt.id,
      label: formatConfigLabel(opt),
      currentValue,
      options: mappedOptions,
    });
  };

  const rawOpts = Array.isArray(session.config_options) ? session.config_options : [];
  for (const priority of ['mode', 'model', 'thought_level', 'reasoning_effort']) {
    const match = rawOpts.find(
      (o) => o.id.toLowerCase() === priority || (o.category || '').toLowerCase() === priority,
    );
    if (match) pushFromOption(match);
  }
  for (const opt of rawOpts) {
    pushFromOption(opt);
  }

  if (!seenKeys.has('mode') && session.modes?.availableModes && session.modes.availableModes.length > 0) {
    seenKeys.add('mode');
    controls.unshift({
      id: 'mode',
      label: '模式',
      currentValue: session.modes.currentModeId ?? session.modes.availableModes[0]?.id ?? '',
      options: session.modes.availableModes.map((m) => ({
        value: m.id,
        name: m.name || m.id,
        description: m.description,
      })),
    });
  }

  if (!seenKeys.has('model') && session.models?.availableModels && session.models.availableModels.length > 0) {
    seenKeys.add('model');
    const modeIdx = controls.findIndex((c) => c.id === 'mode');
    const modelCtrl: ACPConfigControl = {
      id: 'model',
      label: '模型',
      currentValue: session.models.currentModelId ?? session.models.availableModels[0]?.modelId ?? '',
      options: session.models.availableModels.map((m) => ({
        value: m.modelId,
        name: m.name || m.modelId,
      })),
    };
    if (modeIdx >= 0) {
      controls.splice(modeIdx + 1, 0, modelCtrl);
    } else {
      controls.unshift(modelCtrl);
    }
  }

  return controls;
}
