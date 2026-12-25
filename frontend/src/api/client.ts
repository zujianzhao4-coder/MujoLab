import type { Frame3D, RenderMode } from '@/types';

export async function apiFetch<T = any>(path: string, opts?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    cache: 'no-store',
    ...opts,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || data.error || data.message || detail;
    } catch {
      const text = await res.text().catch(() => '');
      if (text) detail = text.slice(0, 180);
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function postJSON<T = any>(path: string, body: Record<string, unknown> = {}): Promise<T> {
  return apiFetch<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export async function patchJSON<T = any>(path: string, body: Record<string, unknown> = {}): Promise<T> {
  return apiFetch<T>(path, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export async function putJSON<T = any>(path: string, body: Record<string, unknown> = {}): Promise<T> {
  return apiFetch<T>(path, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export async function fetchBinary(path: string): Promise<ArrayBuffer> {
  const res = await fetch(path, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Binary fetch failed (${res.status}): ${path}`);
  return await res.arrayBuffer();
}

export function wsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}

export interface SSEEvent {
  event: string;
  data: any;
}

export async function streamSSE(
  path: string,
  body: Record<string, unknown>,
  onEvent: (ev: SSEEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    let errText = `HTTP ${res.status}`;
    try {
      const j = await res.json();
      errText = j.detail || j.error || errText;
    } catch {
      /* ignore */
    }
    throw new Error(errText);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const dispatchBlock = (block: string) => {
    if (!block.trim()) return;
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    const raw = dataLines.join('\n');
    if (raw === '[DONE]') {
      onEvent({ event: 'done', data: {} });
      return;
    }
    try {
      onEvent({ event: eventName, data: JSON.parse(raw) });
    } catch {
      onEvent({ event: eventName, data: { text: raw } });
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      buffer += decoder.decode().replace(/\r\n/g, '\n');
      for (const block of buffer.split('\n\n')) {
        dispatchBlock(block);
      }
      break;
    }
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
    const blocks = buffer.split('\n\n');
    buffer = blocks.pop() ?? '';
    for (const block of blocks) {
      dispatchBlock(block);
    }
  }
}

export class SimSocket {
  private ws: WebSocket | null = null;
  private closed = false;
  private reconnectTimer: number | null = null;
  private renderMode: RenderMode = 'webgl';
  private onFrame: (frame: Frame3D) => void;
  private onStatus: (connected: boolean) => void;

  constructor(
    onFrame: (frame: Frame3D) => void,
    onStatus: (connected: boolean) => void,
    initialMode: RenderMode = 'webgl',
  ) {
    this.onFrame = onFrame;
    this.onStatus = onStatus;
    this.renderMode = initialMode;
  }

  connect(): void {
    this.closed = false;
    this.open();
  }

  setRenderMode(mode: RenderMode): void {
    this.renderMode = mode;
    this.send({ kind: 'render_mode', render_mode: mode });
  }

  send(payload: Record<string, unknown>): boolean {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  close(): void {
    this.closed = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        /* ignore */
      }
      this.ws = null;
    }
    this.onStatus(false);
  }

  private open(): void {
    if (this.closed) return;
    const sock = new WebSocket(wsUrl('/ws/sim'));
    this.ws = sock;

    sock.onopen = () => {
      this.onStatus(true);
      sock.send(JSON.stringify({ kind: 'render_mode', render_mode: this.renderMode }));
    };

    sock.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as Frame3D;
        this.onFrame(msg);
      } catch {
        /* ignore malformed packet */
      }
    };

    sock.onclose = () => {
      this.onStatus(false);
      if (!this.closed) {
        this.reconnectTimer = window.setTimeout(() => this.open(), 900);
      }
    };

    sock.onerror = () => {
      try {
        sock.close();
      } catch {
        /* ignore */
      }
    };
  }
}
