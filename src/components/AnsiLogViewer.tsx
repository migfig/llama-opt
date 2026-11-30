import React, {useEffect, useMemo, useRef, useState} from 'react';

interface AnsiSpan {
  text: string;
  className: string;
}

const ANSI_COLOR_MAP: Record<string, string> = {
  '31': 'text-rose-700 dark:text-rose-400',
  '31;1': 'text-rose-700 dark:text-rose-400 font-semibold',
  '32': 'text-emerald-700 dark:text-emerald-400',
  '32;1': 'text-emerald-700 dark:text-emerald-400 font-semibold',
  '33': 'text-amber-700 dark:text-amber-300',
  '33;1': 'text-amber-700 dark:text-amber-300 font-semibold',
  '34': 'text-sky-700 dark:text-sky-400',
  '34;1': 'text-sky-700 dark:text-sky-400 font-semibold',
  '35': 'text-fuchsia-700 dark:text-fuchsia-400',
  '36': 'text-cyan-700 dark:text-cyan-300',
  '36;1': 'text-cyan-700 dark:text-cyan-300 font-semibold',
  '90': 'text-slate-500 dark:text-slate-400',
};

const DEFAULT_TEXT_CLASS = 'text-slate-800 dark:text-slate-200';

function stripAnsi(str: string): string {
  return str.replace(/\x1b\[[0-9;]*[A-Za-z]/g, '');
}

function parseAnsiLine(line: string): AnsiSpan[] {
  const cleaned = line.replace(/\r/g, '').replace(/\x1b\[2K/g, '');
  const spans: AnsiSpan[] = [];
  const regex = /\x1b\[([0-9;]*)m/g;
  let lastIndex = 0;
  let currentClass = DEFAULT_TEXT_CLASS;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(cleaned)) !== null) {
    if (match.index > lastIndex) {
      spans.push({
        text: cleaned.slice(lastIndex, match.index),
        className: currentClass,
      });
    }
    const code = match[1];
    if (code === '' || code === '0') {
      currentClass = DEFAULT_TEXT_CLASS;
    } else if (ANSI_COLOR_MAP[code]) {
      currentClass = ANSI_COLOR_MAP[code];
    }
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < cleaned.length) {
    spans.push({
      text: cleaned.slice(lastIndex),
      className: currentClass,
    });
  }
  return spans;
}

interface ParsedProgress {
  pct: number;
  summary: string;
}

function extractLatestProgress(lines: string[]): ParsedProgress | null {
  for (let i = lines.length - 1; i >= 0; i--) {
    const plain = stripAnsi(lines[i]);
    const match = plain.match(/PROGRESS\s+\[[#-]+\]\s+(\d+)%\s*\|\s*(.+)$/);
    if (match) {
      return {
        pct: Math.max(0, Math.min(100, Number(match[1]) || 0)),
        summary: match[2].trim(),
      };
    }
  }
  return null;
}

export const AnsiLogViewer: React.FC<{
  output: string;
  command?: string;
  isRunning?: boolean;
}> = ({output, command, isRunning = false}) => {
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef<boolean>(true);
  const [autoScrollPaused, setAutoScrollPaused] = useState<boolean>(false);

  const lines = useMemo(() => {
    if (!output) return [];
    const raw = output.split(/\r?\n/);
    if (raw.length > 0 && raw[raw.length - 1] === '') {
      raw.pop();
    }
    return raw;
  }, [output]);

  const latestProgress = useMemo(() => extractLatestProgress(lines), [lines]);

  // Re-engage auto-scroll whenever a new run begins
  useEffect(() => {
    if (isRunning) {
      stickToBottomRef.current = true;
      setAutoScrollPaused(false);
    }
  }, [isRunning, command]);

  // Auto-scroll to latest line as chunks stream in
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el || !stickToBottomRef.current) return;
    const raf = requestAnimationFrame(() => {
      el.scrollTop = el.scrollHeight;
    });
    return () => cancelAnimationFrame(raf);
  }, [output]);

  const handleScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = distanceFromBottom < 48;
    stickToBottomRef.current = atBottom;
    setAutoScrollPaused(!atBottom);
  };

  const jumpToBottom = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    stickToBottomRef.current = true;
    setAutoScrollPaused(false);
    el.scrollTop = el.scrollHeight;
  };

  return (
    <div className="bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
      <div className="flex items-center justify-between gap-3 px-4 py-2.5 border-b border-slate-200 dark:border-slate-800 bg-slate-100 dark:bg-slate-900">
        <span className="font-mono text-xs text-slate-700 dark:text-slate-300 truncate">
          {command ? `$ ${command}` : '$ ./cli/llama-opt'}
        </span>
        <div className="flex items-center gap-3 shrink-0">
          {isRunning && (
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-emerald-700 dark:text-emerald-400">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
              Streaming live
            </span>
          )}
          {autoScrollPaused && lines.length > 0 && (
            <button
              type="button"
              onClick={jumpToBottom}
              className="font-mono text-[11px] text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap"
            >
              Jump to latest
            </button>
          )}
          <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
            {lines.length} lines
          </span>
        </div>
      </div>

      {isRunning && latestProgress && (
        <div className="px-4 py-2 border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/60 space-y-1.5">
          <div className="flex items-center justify-between gap-3 text-[11px] font-mono text-slate-700 dark:text-slate-300">
            <span className="truncate">{latestProgress.summary}</span>
            <span className="font-semibold tabular-nums shrink-0">{latestProgress.pct}%</span>
          </div>
          <div className="h-1.5 w-full bg-slate-200 dark:bg-slate-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-blue-600 dark:bg-blue-500 transition-all duration-300"
              style={{width: `${latestProgress.pct}%`}}
            />
          </div>
        </div>
      )}

      <div
        ref={scrollContainerRef}
        onScroll={handleScroll}
        className="p-4 max-h-[460px] overflow-y-auto font-mono text-xs leading-6 space-y-0.5"
      >
        {lines.length === 0 ? (
          <div className="text-slate-500 dark:text-slate-400">
            {isRunning
              ? 'Launching llama-opt and waiting for first output...'
              : 'No output captured yet. Click Run Dry-Run or Run Live to stream C++20 CLI output.'}
          </div>
        ) : (
          lines.map((line, idx) => (
            <div key={idx} className="whitespace-pre-wrap break-all">
              {parseAnsiLine(line).map((span, sIdx) => (
                <span key={sIdx} className={span.className}>
                  {span.text}
                </span>
              ))}
            </div>
          ))
        )}
      </div>
    </div>
  );
};
