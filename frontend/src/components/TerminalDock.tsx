import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FitAddon } from '@xterm/addon-fit';
import { WebLinksAddon } from '@xterm/addon-web-links';
import { Terminal as XTerm, type ITheme } from '@xterm/xterm';
import '@xterm/xterm/css/xterm.css';
import {
  AlertTriangle,
  Bot,
  ChevronDown,
  Eraser,
  Loader2,
  Maximize2,
  Minimize2,
  Moon,
  Plus,
  RefreshCw,
  RotateCcw,
  Server,
  Sun,
  Terminal as TerminalIcon,
  X,
} from 'lucide-react';
import { wsUrl } from '@/api/client';
import type { TerminalPreset, TerminalSessionInfo, TerminalStatus } from '@/types';

const TERMINAL_TOKEN_HEADER = 'X-MujoLab-Terminal-Token';
const MIN_HEIGHT = 200;
const MAX_HEIGHT = 560;
const DEFAULT_HEIGHT = 300;

export interface TerminalLaunchRequest {
  id?: number;
  preset?: string;
  title?: string;
  cwd?: string;
  command?: string[];
  initial_command?: string;
  agent_id?: string;
}

export interface TerminalDockProps {
  open: boolean;
  onClose: () => void;
  pendingPreset: TerminalLaunchRequest | null;
  onConsumedPreset: () => void;
  onToast?: (text: string) => void;
  onActiveCountChange?: (aliveCount: number) => void;
  embedded?: boolean;
}

type TerminalThemeMode = 'dark' | 'light';

interface NormalizedPreset {
  id: string;
  category: 'shell' | 'agent_tui' | 'ssh_compute' | 'custom';
  title: string;
  description: string;
  commandPreview: string;
  available: boolean;
  gpuHint?: string;
}

interface TerminalTab {
  sessionId: string;
  title: string;
  preset: string;
  alive: boolean;
  exitCode: number | null;
  wsState: 'connecting' | 'open' | 'closed';
  cwd?: string;
}

interface StatusWithHint extends TerminalStatus {
  install_hint?: string;
  remote_enabled?: boolean;
}

interface PaneHandle {
  clear: () => void;
  fit: () => void;
  focus: () => void;
}

const DARK_THEME: ITheme = {
  background: '#14161A',
  foreground: '#E6EDF3',
  cursor: '#58A6FF',
  cursorAccent: '#14161A',
  selectionBackground: 'rgba(88, 166, 255, 0.28)',
  black: '#1F242C',
  red: '#F85149',
  green: '#3FB950',
  yellow: '#D29922',
  blue: '#58A6FF',
  magenta: '#BC8CFF',
  cyan: '#39C5CF',
  white: '#D0D7DE',
  brightBlack: '#6E7681',
  brightRed: '#FF7B72',
  brightGreen: '#56D364',
  brightYellow: '#E3B341',
  brightBlue: '#79C0FF',
  brightMagenta: '#D2A8FF',
  brightCyan: '#56D4DD',
  brightWhite: '#F0F6FC',
};

const LIGHT_THEME: ITheme = {
  background: '#FAFBFC',
  foreground: '#1D1D1F',
  cursor: '#0071E3',
  cursorAccent: '#FAFBFC',
  selectionBackground: 'rgba(0, 113, 227, 0.18)',
  black: '#1D1D1F',
  red: '#CF222E',
  green: '#1A7F37',
  yellow: '#9A6700',
  blue: '#0969DA',
  magenta: '#8250DF',
  cyan: '#1B7C83',
  white: '#57606A',
  brightBlack: '#6E7781',
  brightRed: '#A40E26',
  brightGreen: '#116329',
  brightYellow: '#7D4E00',
  brightBlue: '#0550AE',
  brightMagenta: '#6639BA',
  brightCyan: '#136066',
  brightWhite: '#24292F',
};

function extractErrorMessage(data: unknown, fallback: string): string {
  if (!data || typeof data !== 'object') return fallback;
  const obj = data as Record<string, unknown>;
  const raw = obj.detail ?? obj.error ?? obj.message;
  if (typeof raw === 'string' && raw.trim()) return raw.trim();
  if (raw && typeof raw === 'object') {
    const nested = (raw as Record<string, unknown>).message;
    if (typeof nested === 'string' && nested.trim()) return nested.trim();
  }
  return fallback;
}

function normalizePreset(raw: TerminalPreset & Record<string, unknown>): NormalizedPreset {
  const id = String(raw.id || '').trim();
  const rawCat = String(raw.category ?? raw.kind ?? '').trim().toLowerCase();
  let category: NormalizedPreset['category'] = 'custom';
  if (rawCat === 'shell' || id === 'shell') {
    category = 'shell';
  } else if (rawCat === 'agent_tui' || id.startsWith('agent_tui:')) {
    category = 'agent_tui';
  } else if (rawCat === 'ssh_compute' || rawCat === 'ssh' || id.startsWith('ssh:')) {
    category = 'ssh_compute';
  }
  const title = String(raw.title ?? raw.label ?? id);
  const description = String(raw.description ?? '');
  const cmdArr = Array.isArray(raw.command) ? raw.command.filter((x) => typeof x === 'string') : [];
  const commandPreview =
    typeof raw.command_preview === 'string' && raw.command_preview
      ? raw.command_preview
      : cmdArr.join(' ');
  const gpuHint = typeof raw.gpu_hint === 'string' && raw.gpu_hint.trim() ? raw.gpu_hint.trim() : undefined;
  return {
    id,
    category,
    title,
    description,
    commandPreview,
    available: raw.available !== false,
    gpuHint,
  };
}

interface TerminalPaneProps {
  sessionId: string;
  token: string;
  active: boolean;
  dockOpen: boolean;
  themeMode: TerminalThemeMode;
  registerHandle: (sessionId: string, handle: PaneHandle | null) => void;
  onWsStateChange: (sessionId: string, state: 'connecting' | 'open' | 'closed') => void;
  onSessionExit: (sessionId: string, exitCode: number | null) => void;
}

const TerminalPane: React.FC<TerminalPaneProps> = ({
  sessionId,
  token,
  active,
  dockOpen,
  themeMode,
  registerHandle,
  onWsStateChange,
  onSessionExit,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const lastSizeRef = useRef<{ cols: number; rows: number }>({ cols: 0, rows: 0 });
  const callbacksRef = useRef({ onWsStateChange, onSessionExit });
  callbacksRef.current = { onWsStateChange, onSessionExit };

  const themeModeRef = useRef<TerminalThemeMode>(themeMode);
  themeModeRef.current = themeMode;

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !token) return;

    const term = new XTerm({
      cursorBlink: true,
      cursorStyle: 'bar',
      fontSize: 12.5,
      lineHeight: 1.28,
      scrollback: 5000,
      fontFamily: '"JetBrains Mono", "SF Mono", Menlo, Monaco, Consolas, monospace',
      theme: themeModeRef.current === 'dark' ? DARK_THEME : LIGHT_THEME,
      allowProposedApi: false,
    });

    const fitAddon = new FitAddon();
    const webLinksAddon = new WebLinksAddon((_event, uri) => {
      try {
        const parsed = new URL(uri);
        if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
          window.open(uri, '_blank', 'noopener,noreferrer');
        }
      } catch {
        /* ignore invalid URL */
      }
    });

    term.loadAddon(fitAddon);
    term.loadAddon(webLinksAddon);
    term.open(el);

    // Let global IDE shortcuts (Ctrl+`, Cmd/Ctrl+J, Cmd/Ctrl+K) bubble up to App.tsx
    term.attachCustomKeyEventHandler((ev: KeyboardEvent) => {
      const key = ev.key.toLowerCase();
      if (ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.code === 'Backquote' || ev.key === '`')) {
        return false;
      }
      if ((ev.metaKey || ev.ctrlKey) && !ev.altKey && !ev.shiftKey && (key === 'j' || key === 'k')) {
        return false;
      }
      if (ev.metaKey && !ev.ctrlKey && !ev.altKey && key === 'c' && term.hasSelection()) {
        return false;
      }
      if (ev.metaKey && !ev.ctrlKey && !ev.altKey && key === 'v') {
        return false;
      }
      return true;
    });

    termRef.current = term;
    fitRef.current = fitAddon;

    const sendResize = (force = false) => {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      const cols = term.cols;
      const rows = term.rows;
      if (cols <= 0 || rows <= 0) return;
      if (!force && lastSizeRef.current.cols === cols && lastSizeRef.current.rows === rows) return;
      lastSizeRef.current = { cols, rows };
      try {
        ws.send(JSON.stringify({ type: 'resize', cols, rows }));
      } catch {
        /* ignore transient */
      }
    };

    const fitNow = (forceResize = false) => {
      if (!el.offsetWidth || !el.offsetHeight) return;
      try {
        fitAddon.fit();
        sendResize(forceResize);
      } catch {
        /* ignore layout timing hiccup */
      }
    };

    registerHandle(sessionId, {
      clear: () => term.clear(),
      fit: () => fitNow(false),
      focus: () => term.focus(),
    });

    const dataDisposable = term.onData((data) => {
      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: 'input', data }));
        } catch {
          /* ignore */
        }
      }
    });

    callbacksRef.current.onWsStateChange(sessionId, 'connecting');
    const url = wsUrl(
      `/ws/terminal/${encodeURIComponent(sessionId)}?token=${encodeURIComponent(token)}`,
    );
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
      callbacksRef.current.onWsStateChange(sessionId, 'open');
      fitNow(true);
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data !== 'string') return;
      try {
        const msg = JSON.parse(ev.data) as {
          type?: string;
          data?: string;
          exit_code?: number | null;
        };
        if (msg.type === 'output' && typeof msg.data === 'string') {
          term.write(msg.data);
        } else if (msg.type === 'exit') {
          const code = typeof msg.exit_code === 'number' ? msg.exit_code : null;
          callbacksRef.current.onSessionExit(sessionId, code);
        }
      } catch {
        /* ignore malformed packet */
      }
    };

    ws.onclose = (ev) => {
      callbacksRef.current.onWsStateChange(sessionId, 'closed');
      if (ev.code === 4404) {
        callbacksRef.current.onSessionExit(sessionId, null);
      }
    };

    ws.onerror = () => {
      /* handled by onclose */
    };

    let rafId = 0;
    const ro = new ResizeObserver(() => {
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        fitNow(false);
      });
    });
    ro.observe(el);

    const initRaf = window.requestAnimationFrame(() => fitNow(false));

    return () => {
      window.cancelAnimationFrame(initRaf);
      if (rafId) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      registerHandle(sessionId, null);
      dataDisposable.dispose();
      wsRef.current = null;
      try {
        ws.close();
      } catch {
        /* ignore */
      }
      termRef.current = null;
      fitRef.current = null;
      try {
        term.dispose();
      } catch {
        /* ignore */
      }
    };
  }, [sessionId, token, registerHandle]);

  // Live theme switching without resetting terminal session
  useEffect(() => {
    if (termRef.current) {
      termRef.current.options.theme = themeMode === 'dark' ? DARK_THEME : LIGHT_THEME;
    }
  }, [themeMode]);

  // Refit and focus when this pane becomes visible
  useEffect(() => {
    if (!active || !dockOpen) return;
    const raf = window.requestAnimationFrame(() => {
      const el = containerRef.current;
      if (el && el.offsetWidth > 0 && el.offsetHeight > 0 && fitRef.current && termRef.current) {
        try {
          fitRef.current.fit();
          const ws = wsRef.current;
          if (ws && ws.readyState === WebSocket.OPEN) {
            const cols = termRef.current.cols;
            const rows = termRef.current.rows;
            if (cols > 0 && rows > 0) {
              lastSizeRef.current = { cols, rows };
              ws.send(JSON.stringify({ type: 'resize', cols, rows }));
            }
          }
          termRef.current.focus();
        } catch {
          /* ignore */
        }
      }
    });
    return () => window.cancelAnimationFrame(raf);
  }, [active, dockOpen]);

  return (
    <div
      className={`w-full h-full px-2.5 py-2 overflow-hidden ${active ? 'block' : 'hidden'}`}
      style={{ backgroundColor: themeMode === 'dark' ? '#14161A' : '#FAFBFC' }}
      onMouseDown={() => {
        termRef.current?.focus();
      }}
    >
      <div ref={containerRef} className="w-full h-full" />
    </div>
  );
};

export const TerminalDock: React.FC<TerminalDockProps> = ({
  open,
  onClose,
  pendingPreset,
  onConsumedPreset,
  onToast,
  onActiveCountChange,
  embedded = false,
}) => {
  const [height, setHeight] = useState(DEFAULT_HEIGHT);
  const [maximized, setMaximized] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [themeMode, setThemeMode] = useState<TerminalThemeMode>('light');

  const [status, setStatus] = useState<StatusWithHint | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [presets, setPresets] = useState<NormalizedPreset[]>([]);
  const [tabs, setTabs] = useState<TerminalTab[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [creatingTab, setCreatingTab] = useState(false);
  const [newMenuOpen, setNewMenuOpen] = useState(false);

  const tokenRef = useRef<string>('');
  const tabsRef = useRef<TerminalTab[]>([]);
  tabsRef.current = tabs;
  const activeSessionIdRef = useRef<string | null>(null);
  activeSessionIdRef.current = activeSessionId;
  const pendingPresetRef = useRef<TerminalLaunchRequest | null>(pendingPreset);
  pendingPresetRef.current = pendingPreset;

  const paneHandlesRef = useRef<Map<string, PaneHandle>>(new Map());
  const newMenuRef = useRef<HTMLDivElement | null>(null);
  const bootstrapInFlightRef = useRef<Promise<boolean> | null>(null);
  const bootstrappedRef = useRef(false);
  const lastConsumedReqIdRef = useRef<number | null>(null);
  const pendingLaunchCountRef = useRef(0);

  const registerHandle = useCallback((sessionId: string, handle: PaneHandle | null) => {
    if (handle) {
      paneHandlesRef.current.set(sessionId, handle);
    } else {
      paneHandlesRef.current.delete(sessionId);
    }
  }, []);

  // Report alive tab count upward to App.tsx navbar badge
  useEffect(() => {
    const alive = tabs.filter((t) => t.alive).length;
    onActiveCountChange?.(alive);
  }, [tabs, onActiveCountChange]);

  // Close "+ 新建" popover on outside click or Escape
  useEffect(() => {
    if (!newMenuOpen) return;
    const onDocDown = (e: MouseEvent) => {
      if (newMenuRef.current && !newMenuRef.current.contains(e.target as Node)) {
        setNewMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setNewMenuOpen(false);
    };
    document.addEventListener('mousedown', onDocDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [newMenuOpen]);

  // Drag resize from top edge
  const handleResizePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const measured = e.currentTarget.parentElement?.getBoundingClientRect().height;
    const startHeight = maximized
      ? Math.max(MIN_HEIGHT, Math.min(MAX_HEIGHT, Math.round(measured ?? height)))
      : height;
    setMaximized(false);
    setDragging(true);
    const startY = e.clientY;

    const onMove = (ev: PointerEvent) => {
      const delta = startY - ev.clientY;
      const next = Math.max(MIN_HEIGHT, Math.min(MAX_HEIGHT, Math.round(startHeight + delta)));
      setHeight(next);
    };

    const onUp = () => {
      setDragging(false);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      window.requestAnimationFrame(() => {
        const sid = activeSessionIdRef.current;
        if (sid) paneHandlesRef.current.get(sid)?.fit();
      });
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  };

  // Refit active terminal when maximized toggles
  useEffect(() => {
    if (!open || !activeSessionId) return;
    const raf = window.requestAnimationFrame(() => {
      paneHandlesRef.current.get(activeSessionId)?.fit();
    });
    return () => window.cancelAnimationFrame(raf);
  }, [maximized, open, activeSessionId]);

  const fetchStatus = useCallback(async (): Promise<StatusWithHint | null> => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const res = await fetch('/api/terminal/status', { cache: 'no-store' });
      const data = (await res.json().catch(() => ({}))) as StatusWithHint & { detail?: unknown };
      if (!res.ok) {
        const msg = extractErrorMessage(data, `终端服务暂不可用 (HTTP ${res.status})`);
        setStatusError(msg);
        setStatus({
          ok: false,
          enabled: false,
          pty_supported: false,
          active_sessions: 0,
          max_sessions: 8,
          reason: msg,
        });
        tokenRef.current = '';
        return null;
      }
      setStatus(data);
      tokenRef.current = data.token || '';
      return data;
    } catch (err) {
      const msg = err instanceof Error ? err.message : '无法连接终端后端接口';
      setStatusError(msg);
      return null;
    } finally {
      setStatusLoading(false);
    }
  }, []);

  const fetchPresets = useCallback(async () => {
    try {
      const res = await fetch('/api/terminal/presets', { cache: 'no-store' });
      if (!res.ok) return;
      const data = (await res.json()) as {
        presets?: Array<TerminalPreset & Record<string, unknown>>;
      };
      const items = (data.presets || []).map(normalizePreset);
      setPresets(items);
    } catch {
      /* ignore transient */
    }
  }, []);

  const createSession = useCallback(
    async (
      req: TerminalLaunchRequest,
      options?: { replaceSessionId?: string; silentToast?: boolean },
    ): Promise<TerminalTab | null> => {
      let token = tokenRef.current;
      if (!token) {
        const st = await fetchStatus();
        if (!st || !st.enabled || !st.pty_supported || !st.token) {
          return null;
        }
        token = st.token;
      }

      const resolvedPreset =
        (req.preset && req.preset.trim()) ||
        (req.agent_id && req.agent_id.trim() ? `agent_tui:${req.agent_id.trim()}` : 'shell');

      const body: Record<string, unknown> = {
        preset: resolvedPreset,
        cols: 120,
        rows: 26,
      };
      if (req.title && req.title.trim()) body.title = req.title.trim();
      if (req.cwd && req.cwd.trim()) body.cwd = req.cwd.trim();
      if (Array.isArray(req.command) && req.command.length > 0) body.command = req.command;
      if (req.initial_command && req.initial_command.trim()) {
        body.initial_command = req.initial_command.trim();
      }

      const doPost = async (tok: string) =>
        fetch('/api/terminal/sessions', {
          method: 'POST',
          cache: 'no-store',
          headers: {
            'Content-Type': 'application/json',
            [TERMINAL_TOKEN_HEADER]: tok,
          },
          body: JSON.stringify(body),
        });

      setCreatingTab(true);
      try {
        let res = await doPost(token);
        // Retry once if backend restarted and rotated its per-process terminal token
        if (res.status === 403) {
          const refreshed = await fetchStatus();
          if (refreshed?.token && refreshed.token !== token) {
            token = refreshed.token;
            res = await doPost(token);
          }
        }
        const data = (await res.json().catch(() => ({}))) as {
          session_id?: string;
          session?: TerminalSessionInfo & { exit_code?: number | null; cwd?: string };
          detail?: unknown;
        };
        if (!res.ok || !data.session_id) {
          const msg = extractErrorMessage(data, `创建终端会话失败 (HTTP ${res.status})`);
          onToast?.(msg);
          return null;
        }

        const info = data.session;
        const nextTab: TerminalTab = {
          sessionId: data.session_id,
          title: info?.title || req.title || (resolvedPreset === 'shell' ? 'Shell (.venv)' : resolvedPreset),
          preset: info?.preset || resolvedPreset,
          alive: info?.alive !== false,
          exitCode: typeof info?.exit_code === 'number' ? info.exit_code : null,
          wsState: 'connecting',
          cwd: info?.cwd,
        };

        setTabs((prev) => {
          if (options?.replaceSessionId) {
            const idx = prev.findIndex((t) => t.sessionId === options.replaceSessionId);
            if (idx >= 0) {
              const copy = [...prev];
              copy[idx] = nextTab;
              return copy;
            }
          }
          if (prev.some((t) => t.sessionId === nextTab.sessionId)) return prev;
          return [...prev, nextTab];
        });
        setActiveSessionId(nextTab.sessionId);
        return nextTab;
      } catch (err) {
        onToast?.(err instanceof Error ? err.message : '无法启动终端会话');
        return null;
      } finally {
        setCreatingTab(false);
      }
    },
    [fetchStatus, onToast],
  );

  const deleteBackendSession = useCallback(async (sessionId: string) => {
    const token = tokenRef.current;
    if (!token) return;
    try {
      await fetch(`/api/terminal/sessions/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        cache: 'no-store',
        headers: { [TERMINAL_TOKEN_HEADER]: token },
      });
    } catch {
      /* best-effort cleanup */
    }
  }, []);

  const closeTab = useCallback(
    (sessionId: string) => {
      void deleteBackendSession(sessionId);
      setTabs((prev) => {
        const idx = prev.findIndex((t) => t.sessionId === sessionId);
        const next = prev.filter((t) => t.sessionId !== sessionId);
        if (activeSessionIdRef.current === sessionId) {
          const fallback = next[Math.min(idx, next.length - 1)] ?? null;
          setActiveSessionId(fallback ? fallback.sessionId : null);
        }
        return next;
      });
    },
    [deleteBackendSession],
  );

  const reopenTab = useCallback(
    async (tab: TerminalTab) => {
      void deleteBackendSession(tab.sessionId);
      await createSession(
        { preset: tab.preset, title: tab.title, cwd: tab.cwd },
        { replaceSessionId: tab.sessionId },
      );
    },
    [createSession, deleteBackendSession],
  );

  const handleWsStateChange = useCallback(
    (sessionId: string, wsState: 'connecting' | 'open' | 'closed') => {
      setTabs((prev) =>
        prev.map((t) => (t.sessionId === sessionId ? { ...t, wsState } : t)),
      );
    },
    [],
  );

  const handleSessionExit = useCallback((sessionId: string, exitCode: number | null) => {
    setTabs((prev) =>
      prev.map((t) =>
        t.sessionId === sessionId ? { ...t, alive: false, exitCode } : t,
      ),
    );
  }, []);

  const bootstrap = useCallback(async (): Promise<boolean> => {
    if (bootstrapInFlightRef.current) return bootstrapInFlightRef.current;
    const task = (async () => {
      const st = await fetchStatus();
      if (!st || !st.enabled || !st.pty_supported) {
        return false;
      }
      await fetchPresets();

      // Adopt existing alive sessions on reload so scrollback & running TUIs persist
      let adoptedCount = 0;
      try {
        const res = await fetch('/api/terminal/sessions', { cache: 'no-store' });
        if (res.ok) {
          const data = (await res.json()) as {
            sessions?: Array<TerminalSessionInfo & { exit_code?: number | null; cwd?: string }>;
          };
          const existing = (data.sessions || []).filter((s) => s.alive);
          if (existing.length > 0 && tabsRef.current.length === 0) {
            const adopted: TerminalTab[] = existing.map((s) => ({
              sessionId: s.session_id,
              title: s.title || s.preset || 'Shell (.venv)',
              preset: s.preset || 'shell',
              alive: Boolean(s.alive),
              exitCode: typeof s.exit_code === 'number' ? s.exit_code : null,
              wsState: 'connecting',
              cwd: s.cwd,
            }));
            adoptedCount = adopted.length;
            setTabs(adopted);
            setActiveSessionId(adopted[adopted.length - 1].sessionId);
          }
        }
      } catch {
        /* ignore */
      }

      bootstrappedRef.current = true;

      // Auto-create default Shell (.venv) on first open if none exists & no explicit preset requested
      if (
        adoptedCount === 0 &&
        tabsRef.current.length === 0 &&
        !pendingPresetRef.current &&
        pendingLaunchCountRef.current === 0
      ) {
        await createSession({ preset: 'shell', title: 'Shell (.venv)' }, { silentToast: true });
      }
      return true;
    })();

    bootstrapInFlightRef.current = task;
    try {
      return await task;
    } finally {
      bootstrapInFlightRef.current = null;
    }
  }, [fetchStatus, fetchPresets, createSession]);

  // Bootstrap when opened for the first time (or auto-spawn default shell if all tabs were closed)
  useEffect(() => {
    if (!open) return;
    if (!bootstrappedRef.current) {
      void bootstrap();
      return;
    }
    if (
      status?.enabled &&
      status?.pty_supported &&
      tabsRef.current.length === 0 &&
      !pendingPresetRef.current &&
      pendingLaunchCountRef.current === 0 &&
      !creatingTab
    ) {
      void createSession({ preset: 'shell', title: 'Shell (.venv)' }, { silentToast: true });
    }
  }, [open, bootstrap, status?.enabled, status?.pty_supported, creatingTab, createSession]);

  // Handle external launch request (e.g., "在终端打开原生 TUI" from ACP Agent Drawer)
  useEffect(() => {
    if (!open || !pendingPreset) return;
    const reqId = pendingPreset.id ?? -1;
    if (reqId !== -1 && lastConsumedReqIdRef.current === reqId) return;
    lastConsumedReqIdRef.current = reqId;

    const captured = { ...pendingPreset };
    pendingLaunchCountRef.current += 1;
    onConsumedPreset();

    (async () => {
      try {
        if (!bootstrappedRef.current) {
          const ok = await bootstrap();
          if (!ok) return;
        }
        await createSession(captured);
      } finally {
        pendingLaunchCountRef.current = Math.max(0, pendingLaunchCountRef.current - 1);
      }
    })();
  }, [open, pendingPreset, onConsumedPreset, bootstrap, createSession]);

  const groupedPresets = useMemo(() => {
    const shell = presets.filter((p) => p.category === 'shell' && p.available);
    const agentTui = presets.filter((p) => p.category === 'agent_tui' && p.available);
    const ssh = presets.filter((p) => p.category === 'ssh_compute' && p.available);
    return { shell, agentTui, ssh };
  }, [presets]);

  const activeTab = useMemo(
    () => tabs.find((t) => t.sessionId === activeSessionId) ?? null,
    [tabs, activeSessionId],
  );

  const unavailable = Boolean(
    statusError || (status && (!status.enabled || !status.pty_supported)),
  );
  const unavailableReason =
    status?.reason ||
    status?.install_hint ||
    statusError ||
    '当前环境暂不支持内置 PTY 终端，请安装依赖：pip install mujolab[terminal]';

  const panelHeightStyle: React.CSSProperties | undefined = embedded
    ? undefined
    : maximized
      ? { height: 'min(calc(100vh - 64px), 78vh)' }
      : { height: `${height}px` };

  const activeToken = tokenRef.current || status?.token || '';

  return (
    <section
      id="mujolab-terminal-dock"
      aria-label="MujoLab 终端工作台"
      aria-hidden={!open}
      style={panelHeightStyle}
      className={
        embedded
          ? `w-full h-full flex-col bg-[var(--ide-surface)] ${open ? 'flex' : 'hidden'}`
          : `fixed left-0 right-0 bottom-0 z-[35] flex flex-col bg-[#F5F7FA] shadow-[0_-12px_36px_-10px_rgba(15,23,42,0.18)] border-t border-slate-200/90 ${
              open ? 'flex' : 'hidden'
            } ${dragging ? 'select-none' : ''}`
      }
    >
      {/* Top Drag Resize Handle (standalone only; embedded dock uses IDE BottomPanel sash) */}
      {!embedded && (
        <div
          role="separator"
          aria-orientation="horizontal"
          aria-label="拖动调整终端面板高度"
          onPointerDown={handleResizePointerDown}
          onDoubleClick={() => setMaximized((m) => !m)}
          className="h-1.5 w-full cursor-ns-resize flex items-center justify-center group bg-[#F5F7FA] hover:bg-blue-50/70 transition shrink-0"
        >
          <div
            className={`w-10 h-1 rounded-full transition ${
              dragging ? 'bg-[#0071E3] w-14' : 'bg-slate-300/90 group-hover:bg-[#0071E3]/80'
            }`}
          />
        </div>
      )}

      {/* Chrome Tab & Action Bar */}
      <div className="h-8 px-2.5 bg-[var(--ide-panel)] border-b border-[var(--ide-border)] flex items-center justify-between gap-2 shrink-0">
        {/* Left: Tabs + "+ 新建" Menu */}
        <div className="flex items-center gap-1.5 min-w-0 flex-1">
          <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-slate-700 pr-1.5 border-r border-slate-200/90 shrink-0">
            <TerminalIcon className="w-3.5 h-3.5 text-[#0071E3]" />
            <span className="hidden sm:inline">终端</span>
          </div>

          {/* Scrollable Tab Pills */}
          <div className="flex items-center gap-1 overflow-x-auto min-w-0 py-0.5">
            {tabs.map((tab) => {
              const isActive = tab.sessionId === activeSessionId;
              return (
                <div
                  key={tab.sessionId}
                  onClick={() => setActiveSessionId(tab.sessionId)}
                  role="tab"
                  aria-selected={isActive}
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setActiveSessionId(tab.sessionId);
                    }
                  }}
                  className={`group flex items-center gap-1.5 pl-2.5 pr-1.5 py-1 rounded-lg text-[11.5px] font-medium transition cursor-pointer shrink-0 max-w-[200px] border ${
                    isActive
                      ? 'bg-white text-slate-900 border-slate-200/90 shadow-2xs'
                      : 'bg-transparent text-slate-600 border-transparent hover:bg-white/60 hover:text-slate-900'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      tab.alive ? 'bg-emerald-500' : 'bg-slate-400'
                    }`}
                    title={tab.alive ? '运行中' : '进程已退出'}
                  />
                  <span className="truncate">{tab.title}</span>
                  {!tab.alive && (
                    <span className="text-[9.5px] px-1 py-0.2 rounded bg-slate-200/80 text-slate-600 shrink-0">
                      已退出
                    </span>
                  )}
                  <button
                    type="button"
                    aria-label={`关闭 ${tab.title}`}
                    title="关闭终端标签页"
                    onClick={(e) => {
                      e.stopPropagation();
                      closeTab(tab.sessionId);
                    }}
                    className="w-4 h-4 rounded hover:bg-slate-200/80 text-slate-400 hover:text-slate-700 flex items-center justify-center transition cursor-pointer shrink-0"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              );
            })}
          </div>

          {/* "+ 新建" Grouped Preset Popover */}
          <div ref={newMenuRef} className="relative shrink-0">
            <button
              type="button"
              disabled={unavailable || creatingTab}
              onClick={() => {
                setNewMenuOpen((v) => {
                  const next = !v;
                  if (next) void fetchPresets();
                  return next;
                });
              }}
              className="px-2 py-1 rounded-lg text-[11.5px] font-medium text-slate-700 hover:text-slate-900 bg-white/80 hover:bg-white border border-slate-200/90 disabled:opacity-50 flex items-center gap-1 transition cursor-pointer"
              title="新建终端标签页（本地 Shell / 原生 Agent TUI / 云算力 SSH）"
            >
              {creatingTab ? (
                <Loader2 className="w-3 h-3 animate-spin text-[#0071E3]" />
              ) : (
                <Plus className="w-3 h-3 text-[#0071E3]" />
              )}
              <span>新建</span>
            </button>

            {newMenuOpen && (
              <div className="absolute left-0 bottom-full mb-1.5 z-50 w-72 rounded-2xl bg-white border border-slate-200/90 shadow-xl py-1.5 text-slate-800">
                {/* Group 1: 本地 Shell */}
                <div className="px-3 pt-1 pb-0.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  本地 Shell
                </div>
                {(groupedPresets.shell.length > 0
                  ? groupedPresets.shell
                  : [
                      {
                        id: 'shell',
                        category: 'shell' as const,
                        title: 'Shell (.venv)',
                        description: '交互式本地终端（已激活项目环境）',
                        commandPreview: '',
                        available: true,
                      },
                    ]
                ).map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      setNewMenuOpen(false);
                      void createSession({ preset: p.id, title: p.id === 'shell' ? 'Shell (.venv)' : p.title });
                    }}
                    className="w-full px-3 py-1.5 text-left hover:bg-blue-50/70 flex items-start gap-2 transition cursor-pointer"
                  >
                    <TerminalIcon className="w-3.5 h-3.5 text-[#0071E3] mt-0.5 shrink-0" />
                    <div className="min-w-0">
                      <div className="text-[11.5px] font-semibold text-slate-800 truncate">
                        {p.title}
                      </div>
                      {p.description && (
                        <div className="text-[10.5px] text-slate-500 truncate">{p.description}</div>
                      )}
                    </div>
                  </button>
                ))}

                <div className="my-1 border-t border-slate-100" />

                {/* Group 2: 原生 Agent TUI */}
                <div className="px-3 pt-1 pb-0.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  原生 Agent TUI
                </div>
                {groupedPresets.agentTui.length > 0 ? (
                  groupedPresets.agentTui.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => {
                        setNewMenuOpen(false);
                        void createSession({ preset: p.id, title: p.title });
                      }}
                      className="w-full px-3 py-1.5 text-left hover:bg-blue-50/70 flex items-start gap-2 transition cursor-pointer"
                    >
                      <Bot className="w-3.5 h-3.5 text-indigo-600 mt-0.5 shrink-0" />
                      <div className="min-w-0">
                        <div className="text-[11.5px] font-semibold text-slate-800 truncate">
                          {p.title}
                        </div>
                        {p.description && (
                          <div className="text-[10.5px] text-slate-500 truncate">
                            {p.description}
                          </div>
                        )}
                      </div>
                    </button>
                  ))
                ) : (
                  <div className="px-3 py-1.5 text-[11px] text-slate-400">
                    未检测到本机 CLI Agent（claude / agy / gemini / codex / opencode）
                  </div>
                )}

                <div className="my-1 border-t border-slate-100" />

                {/* Group 3: 云算力 SSH 节点 */}
                <div className="px-3 pt-1 pb-0.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  云算力 SSH 节点
                </div>
                {groupedPresets.ssh.length > 0 ? (
                  groupedPresets.ssh.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => {
                        setNewMenuOpen(false);
                        void createSession({ preset: p.id, title: p.title });
                      }}
                      className="w-full px-3 py-1.5 text-left hover:bg-blue-50/70 flex items-start gap-2 transition cursor-pointer"
                    >
                      <Server className="w-3.5 h-3.5 text-emerald-600 mt-0.5 shrink-0" />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="text-[11.5px] font-semibold text-slate-800 truncate">
                            {p.title}
                          </span>
                          {p.gpuHint && (
                            <span className="text-[9.5px] font-mono-num px-1.5 py-0.2 rounded bg-emerald-50 text-emerald-700 border border-emerald-200/80 shrink-0">
                              {p.gpuHint}
                            </span>
                          )}
                        </div>
                        {p.description && (
                          <div className="text-[10.5px] text-slate-500 truncate">
                            {p.description}
                          </div>
                        )}
                      </div>
                    </button>
                  ))
                ) : (
                  <div className="px-3 py-1.5 text-[11px] text-slate-400">
                    暂无已保存 SSH 算力节点（可在 RL 训练台配置）
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right: Exited Indicator + Theme + Clear + Maximize + Collapse */}
        <div className="flex items-center gap-1 shrink-0">
          {activeTab && !activeTab.alive && (
            <div className="flex items-center gap-1.5 mr-1 px-2 py-0.5 rounded-lg bg-amber-50 border border-amber-200/90 text-[11px] text-amber-800">
              <span className="font-medium">
                [进程已退出{activeTab.exitCode !== null ? ` · ${activeTab.exitCode}` : ''}]
              </span>
              <button
                type="button"
                disabled={creatingTab}
                onClick={() => void reopenTab(activeTab)}
                className="px-1.5 py-0.5 rounded-md bg-[#0071E3] hover:bg-[#0062C4] text-white text-[10.5px] font-semibold flex items-center gap-1 transition cursor-pointer"
              >
                <RotateCcw className="w-2.5 h-2.5" />
                <span>重新打开</span>
              </button>
            </div>
          )}

          <button
            type="button"
            onClick={() => setThemeMode((m) => (m === 'dark' ? 'light' : 'dark'))}
            title={
              themeMode === 'dark'
                ? '切换至亮色瓷白终端主题 (Porcelain IDE)'
                : '切换至深色午夜终端主题 (Xcode Midnight)'
            }
            className="px-2 py-1 rounded-lg text-[11px] font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-200/70 flex items-center gap-1 transition cursor-pointer"
          >
            {themeMode === 'dark' ? (
              <Moon className="w-3.5 h-3.5 text-indigo-600" />
            ) : (
              <Sun className="w-3.5 h-3.5 text-amber-500" />
            )}
            <span className="hidden md:inline">
              {themeMode === 'dark' ? '深色' : '瓷白'}
            </span>
          </button>

          <button
            type="button"
            disabled={!activeTab}
            onClick={() => {
              if (activeTab) {
                paneHandlesRef.current.get(activeTab.sessionId)?.clear();
                paneHandlesRef.current.get(activeTab.sessionId)?.focus();
              }
            }}
            title="清空当前终端输出"
            className="px-2 py-1 rounded-lg text-[11px] font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-200/70 disabled:opacity-40 flex items-center gap-1 transition cursor-pointer"
          >
            <Eraser className="w-3.5 h-3.5" />
            <span className="hidden md:inline">清空</span>
          </button>

          {!embedded && (
            <>
              <button
                type="button"
                onClick={() => setMaximized((m) => !m)}
                title={maximized ? '还原终端高度' : '最大化终端面板'}
                className="p-1.5 rounded-lg text-slate-600 hover:text-slate-900 hover:bg-slate-200/70 transition cursor-pointer"
              >
                {maximized ? (
                  <Minimize2 className="w-3.5 h-3.5" />
                ) : (
                  <Maximize2 className="w-3.5 h-3.5" />
                )}
              </button>

              <button
                type="button"
                onClick={onClose}
                title="收起终端面板 (⌘J / Ctrl+`)"
                className="px-2 py-1 rounded-lg text-[11px] font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-200/70 flex items-center gap-1 transition cursor-pointer"
              >
                <ChevronDown className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">收起</span>
              </button>
            </>
          )}
        </div>
      </div>

      {/* Terminal Body */}
      <div
        className="flex-1 min-h-0 relative overflow-hidden"
        style={{ backgroundColor: unavailable ? '#F8FAFC' : themeMode === 'dark' ? '#14161A' : '#FAFBFC' }}
      >
        {unavailable ? (
          <div className="w-full h-full flex items-center justify-center p-6">
            <div className="max-w-lg rounded-2xl bg-white border border-slate-200/90 shadow-xs p-5 space-y-3">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="w-4 h-4 text-amber-500 mt-0.5 shrink-0" />
                <div className="space-y-1">
                  <div className="text-xs font-bold text-slate-900">内置 PTY 终端当前不可用</div>
                  <p className="text-[11.5px] text-slate-600 leading-relaxed">
                    {unavailableReason}
                  </p>
                </div>
              </div>
              <div className="rounded-xl bg-slate-100/90 border border-slate-200/80 px-3 py-2 font-mono-num text-[11px] text-slate-800 select-all">
                pip install mujolab[terminal]
              </div>
              <div className="flex justify-end">
                <button
                  type="button"
                  disabled={statusLoading}
                  onClick={() => {
                    bootstrappedRef.current = false;
                    void bootstrap();
                  }}
                  className="px-3 py-1.5 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] disabled:opacity-60 text-white text-[11.5px] font-semibold flex items-center gap-1.5 transition cursor-pointer"
                >
                  <RefreshCw className={`w-3 h-3 ${statusLoading ? 'animate-spin' : ''}`} />
                  <span>重新检测</span>
                </button>
              </div>
            </div>
          </div>
        ) : tabs.length === 0 ? (
          <div className="w-full h-full flex flex-col items-center justify-center gap-2.5 text-slate-400">
            {statusLoading || creatingTab ? (
              <div className="flex items-center gap-2 text-xs">
                <Loader2 className="w-4 h-4 animate-spin text-[#0071E3]" />
                <span>正在启动终端会话…</span>
              </div>
            ) : (
              <>
                <div className="text-xs">暂无打开的终端标签页</div>
                <button
                  type="button"
                  onClick={() => void createSession({ preset: 'shell', title: 'Shell (.venv)' })}
                  className="px-3 py-1.5 rounded-xl bg-[#0071E3] hover:bg-[#0062C4] text-white text-xs font-semibold flex items-center gap-1.5 transition cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>新建 Shell (.venv)</span>
                </button>
              </>
            )}
          </div>
        ) : (
          tabs.map((tab) => (
            <TerminalPane
              key={tab.sessionId}
              sessionId={tab.sessionId}
              token={activeToken}
              active={tab.sessionId === activeSessionId}
              dockOpen={open}
              themeMode={themeMode}
              registerHandle={registerHandle}
              onWsStateChange={handleWsStateChange}
              onSessionExit={handleSessionExit}
            />
          ))
        )}
      </div>
    </section>
  );
};
