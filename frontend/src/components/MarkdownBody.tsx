import React from 'react';

interface MarkdownBodyProps {
  text: string;
}

function renderInline(line: string, keyPrefix: string): React.ReactNode[] {
  const tokens = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return tokens.map((tok, i) => {
    const key = `${keyPrefix}-${i}`;
    if (tok.startsWith('**') && tok.endsWith('**') && tok.length > 4) {
      return (
        <strong key={key} className="font-bold text-slate-900">
          {tok.slice(2, -2)}
        </strong>
      );
    }
    if (tok.startsWith('`') && tok.endsWith('`') && tok.length > 2) {
      return (
        <code
          key={key}
          className="px-1 py-0.5 mx-0.5 rounded-md bg-blue-50/90 text-blue-800 border border-blue-200/70 font-mono-num text-[10.5px]"
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={key}>{tok}</React.Fragment>;
  });
}

function isTableRow(line: string): boolean {
  const t = line.trim();
  return t.startsWith('|') && t.endsWith('|') && t.split('|').length >= 3;
}

function isTableSep(line: string): boolean {
  const t = line.trim();
  return /^\|(?:\s*:?-+:?\s*\|)+$/.test(t);
}

function parseCells(line: string): string[] {
  return line
    .trim()
    .slice(1, -1)
    .split('|')
    .map((c) => c.trim());
}

export const MarkdownBody: React.FC<MarkdownBodyProps> = ({ text }) => {
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Markdown Table block
    if (isTableRow(trimmed) && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const headers = parseCells(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && isTableRow(lines[i])) {
        rows.push(parseCells(lines[i]));
        i++;
      }
      blocks.push(
        <div key={`tbl-${i}`} className="my-2 overflow-x-auto rounded-xl border border-slate-200/80 bg-white">
          <table className="w-full text-left border-collapse text-[11px]">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200/80">
                {headers.map((h, hi) => (
                  <th key={hi} className="px-2.5 py-1.5 font-bold text-slate-700 whitespace-nowrap">
                    {renderInline(h, `th-${i}-${hi}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri} className="border-t border-slate-100 odd:bg-white even:bg-slate-50/40">
                  {r.map((cell, ci) => (
                    <td key={ci} className="px-2.5 py-1.5 text-slate-700 font-mono-num">
                      {renderInline(cell, `td-${i}-${ri}-${ci}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Headings
    const hMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (hMatch) {
      blocks.push(
        <div key={`h-${i}`} className="font-bold text-slate-900 text-xs mt-2 mb-1 tracking-tight">
          {renderInline(hMatch[2], `h-${i}`)}
        </div>,
      );
      i++;
      continue;
    }

    // Bullet list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ''));
        i++;
      }
      blocks.push(
        <ul key={`ul-${i}`} className="space-y-1 my-1 pl-3.5 list-disc marker:text-blue-500">
          {items.map((item, li) => (
            <li key={li} className="leading-relaxed">
              {renderInline(item, `li-${i}-${li}`)}
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    // Numbered list (preserves explicit start index & groups items separated by single blank lines)
    const numStart = /^(\d+)[.)]\s+/.exec(trimmed);
    if (numStart) {
      const startNum = parseInt(numStart[1], 10) || 1;
      const items: string[] = [];
      while (i < lines.length) {
        const cur = lines[i].trim();
        if (/^\d+[.)]\s+/.test(cur)) {
          items.push(cur.replace(/^\d+[.)]\s+/, ''));
          i++;
        } else if (!cur && i + 1 < lines.length && /^\d+[.)]\s+/.test(lines[i + 1].trim())) {
          i++;
        } else {
          break;
        }
      }
      blocks.push(
        <ol
          key={`ol-${i}`}
          start={startNum}
          className="space-y-1 my-1 pl-4 list-decimal marker:text-blue-600 marker:font-semibold"
        >
          {items.map((item, li) => (
            <li key={li} className="leading-relaxed">
              {renderInline(item, `oli-${i}-${li}`)}
            </li>
          ))}
        </ol>,
      );
      continue;
    }

    // Normal paragraph
    blocks.push(
      <p key={`p-${i}`} className="leading-relaxed my-1 first:mt-0 last:mb-0">
        {renderInline(trimmed, `p-${i}`)}
      </p>,
    );
    i++;
  }

  return <div className="space-y-1">{blocks}</div>;
};
