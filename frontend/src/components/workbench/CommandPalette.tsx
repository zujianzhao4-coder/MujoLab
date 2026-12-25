import React, { useEffect, useMemo, useRef, useState } from 'react';
import { CornerDownLeft, Search } from 'lucide-react';

export interface PaletteCommand {
  id: string;
  group: string;
  label: string;
  detail?: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  commands: PaletteCommand[];
  onClose: () => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({ open, commands, onClose }) => {
  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setSelectedIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands.slice(0, 30);
    return commands
      .filter((c) => `${c.group} ${c.label} ${c.detail ?? ''}`.toLowerCase().includes(q))
      .slice(0, 30);
  }, [commands, query]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/45 backdrop-blur-[1px] flex items-start justify-center pt-[12vh] px-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[540px] rounded-lg bg-[var(--ide-panel)] border border-[var(--ide-border-strong)] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-3 py-2 border-b border-[var(--ide-border)] flex items-center gap-2">
          <Search className="w-4 h-4 text-[var(--ide-ink-subtle)] shrink-0" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                onClose();
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIdx((i) => Math.min(filtered.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIdx((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter' && filtered[selectedIdx]) {
                e.preventDefault();
                filtered[selectedIdx].run();
                onClose();
              }
            }}
            placeholder="输入命令、机器人模型 ID 或 RL Run 名称…"
            className="flex-1 bg-transparent text-[13px] text-[var(--ide-ink)] placeholder:text-[var(--ide-ink-subtle)] outline-none"
          />
          <kbd className="px-1.5 py-0.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[10px] font-mono-num text-[var(--ide-ink-subtle)]">
            ESC
          </kbd>
        </div>

        <div className="max-h-[340px] overflow-y-auto py-1">
          {filtered.length === 0 ? (
            <div className="px-4 py-6 text-center text-xs text-[var(--ide-ink-subtle)]">未找到匹配项</div>
          ) : (
            filtered.map((cmd, idx) => {
              const active = idx === selectedIdx;
              return (
                <button
                  key={cmd.id}
                  type="button"
                  onMouseEnter={() => setSelectedIdx(idx)}
                  onClick={() => {
                    cmd.run();
                    onClose();
                  }}
                  className={`w-full px-3 py-1.5 text-left flex items-center justify-between gap-3 text-[12px] cursor-pointer ${
                    active
                      ? 'bg-[var(--ide-accent-soft)] text-[var(--ide-ink)]'
                      : 'text-[var(--ide-ink-muted)] hover:bg-[var(--ide-surface-hover)]'
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="px-1.5 py-0.5 rounded bg-[var(--ide-surface)] border border-[var(--ide-border)] text-[9.5px] font-mono-num text-[var(--ide-ink-subtle)] shrink-0">
                      {cmd.group}
                    </span>
                    <span className="font-medium truncate">{cmd.label}</span>
                    {cmd.detail && (
                      <span className="text-[11px] font-mono-num text-[var(--ide-ink-subtle)] truncate">
                        {cmd.detail}
                      </span>
                    )}
                  </div>
                  {active && <CornerDownLeft className="w-3.5 h-3.5 text-[var(--ide-accent)] shrink-0" />}
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
