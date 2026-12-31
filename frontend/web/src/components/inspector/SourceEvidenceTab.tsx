import { useEffect, useRef } from 'react';
import { BookOpen, FileText } from 'lucide-react';
import type { SourceItem } from '../../types/api';
import {
  formatTextbookSource,
  type SourceFormattingContext,
} from '../../utils/textbookSourceMeta';

interface SourceEvidenceTabProps {
  sources?: SourceItem[];
  highlightedIndex: number | null;
  sourceContext?: SourceFormattingContext;
}

export function SourceEvidenceTab({
  sources = [],
  highlightedIndex,
  sourceContext,
}: SourceEvidenceTabProps) {
  const itemRefs = useRef<Array<HTMLLIElement | null>>([]);

  useEffect(() => {
    const target =
      highlightedIndex !== null ? itemRefs.current[highlightedIndex] : null;
    if (target && typeof target.scrollIntoView === 'function') {
      target.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
      });
    }
  }, [highlightedIndex]);

  if (sources.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
        <BookOpen
          className="mb-3 h-8 w-8"
          style={{ color: 'var(--text-tertiary)' }}
          strokeWidth={1.5}
        />
        <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
          暂无教材溯源片段
        </p>
        <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
          该条回答未引用教材片段，或尚未完成检索。
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3 p-4">
      <div className="flex items-center justify-between text-xs">
        <span style={{ color: 'var(--text-secondary)' }}>
          共引用 <strong className="tabular-nums">{sources.length}</strong> 条教材原文
        </span>
      </div>

      <ol className="space-y-3">
        {sources.map((src, idx) => {
          const isHighlighted = highlightedIndex === idx;
          const scorePct = Math.round((src.score ?? 0) * 100);
          const formatted = formatTextbookSource(src.source, src.text, sourceContext);
          return (
            <li
              key={`evidence-${idx}`}
              ref={(el) => {
                itemRefs.current[idx] = el;
              }}
              className="rounded-[var(--radius-lg)] border p-3.5 transition-colors"
              style={{
                backgroundColor: isHighlighted
                  ? 'var(--accent-soft)'
                  : 'var(--bg-elevated)',
                borderColor: isHighlighted
                  ? 'var(--accent-primary)'
                  : 'var(--border-subtle)',
              }}
            >
              <div className="mb-2 flex items-start justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span
                    className="inline-flex h-5 min-w-[20px] shrink-0 items-center justify-center rounded-[var(--radius-full)] px-1.5 text-[11px] font-semibold tabular-nums"
                    style={{
                      backgroundColor: isHighlighted
                        ? 'var(--accent-primary)'
                        : 'var(--accent-soft)',
                      color: isHighlighted
                        ? 'var(--text-on-accent)'
                        : 'var(--accent-primary)',
                    }}
                  >
                    {src.citation_index ?? idx + 1}
                  </span>
                  <div className="flex min-w-0 items-center gap-1.5">
                    <FileText
                      className="h-3.5 w-3.5 shrink-0"
                      style={{ color: 'var(--text-tertiary)' }}
                    />
                    <span
                      className="truncate text-[13px] font-semibold"
                      style={{ color: 'var(--text-primary)' }}
                      title={formatted.fullLabel}
                    >
                      {formatted.fullLabel}
                    </span>
                  </div>
                </div>
                <span
                  className="shrink-0 rounded-[var(--radius-full)] border px-2 py-0.5 text-[11px] font-medium tabular-nums"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-subtle)',
                    color: 'var(--text-secondary)',
                  }}
                >
                  相关度 {scorePct}%
                </span>
              </div>

              <p
                className="text-[13.5px] leading-relaxed"
                style={{ color: 'var(--text-secondary)' }}
              >
                {src.text}
              </p>

              {(typeof src.vector_score === 'number' ||
                typeof src.graph_score === 'number') ? (
                <div
                  className="mt-2.5 flex flex-wrap gap-3 border-t pt-2 text-[11.5px] tabular-nums"
                  style={{
                    borderColor: 'var(--border-subtle)',
                    color: 'var(--text-tertiary)',
                  }}
                >
                  {typeof src.vector_score === 'number' ? (
                    <span>语义匹配 {src.vector_score.toFixed(2)}</span>
                  ) : null}
                  {typeof src.graph_score === 'number' ? (
                    <span>图谱桥接 {src.graph_score.toFixed(2)}</span>
                  ) : null}
                </div>
              ) : null}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
