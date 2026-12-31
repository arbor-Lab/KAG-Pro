import { useState } from 'react';
import { BookOpen, ChevronDown, ChevronRight, ExternalLink } from 'lucide-react';
import type { UnifiedReferenceItem } from '../../utils/studyFormatter';

interface CitationSourceListProps {
  references: UnifiedReferenceItem[];
  activeReferenceIndex: number | null;
  onSelectReference: (sourceArrayIndex: number) => void;
}

/**
 * Visually layered end-of-message source list, separated from main body prose
 * by a subtle divider, muted surface, and smaller editorial metadata scale.
 */
export function CitationSourceList({
  references,
  activeReferenceIndex,
  onSelectReference,
}: CitationSourceListProps) {
  const [expanded, setExpanded] = useState(true);

  if (references.length === 0) return null;

  return (
    <section
      aria-label="参考来源"
      className="mt-5 border-t pt-3.5"
      style={{ borderColor: 'var(--border-subtle)' }}
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="inline-flex items-center gap-1.5 rounded-[var(--radius-xs)] px-1 py-0.5 text-[12.5px] font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
          style={{ color: 'var(--text-secondary)' }}
        >
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5" style={{ color: 'var(--text-tertiary)' }} />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" style={{ color: 'var(--text-tertiary)' }} />
          )}
          <BookOpen className="h-3.5 w-3.5" style={{ color: 'var(--text-tertiary)' }} />
          <span>参考来源</span>
          <span
            className="tabular-nums text-[11.5px]"
            style={{ color: 'var(--text-tertiary)' }}
          >
            ({references.length})
          </span>
        </button>

        <button
          type="button"
          onClick={() => onSelectReference(0)}
          className="inline-flex items-center gap-1 rounded-[var(--radius-xs)] px-1.5 py-0.5 text-[12px] transition-colors hover:bg-[var(--bg-surface-hover)] hover:text-[var(--accent-primary)]"
          style={{ color: 'var(--text-tertiary)' }}
        >
          <span>查看原文</span>
          <ExternalLink className="h-3 w-3" />
        </button>
      </div>

      {expanded ? (
        <ol
          className="space-y-1.5 rounded-[var(--radius-md)] border p-2.5"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          {references.map((ref) => {
            const isHighlighted = activeReferenceIndex === ref.index;
            const scorePct = Math.round((ref.score ?? 0) * 100);
            return (
              <li key={`ref-${ref.index}-${ref.sourceArrayIndex}`}>
                <button
                  type="button"
                  onClick={() => onSelectReference(ref.sourceArrayIndex)}
                  className="group flex w-full items-start gap-2.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 text-left transition-colors hover:bg-[var(--bg-surface-hover)]"
                  style={
                    isHighlighted
                      ? {
                          backgroundColor: 'var(--accent-soft)',
                          boxShadow: 'inset 0 0 0 1px var(--accent-border)',
                        }
                      : undefined
                  }
                >
                  <span
                    className="mt-0.5 inline-flex h-[18px] min-w-[18px] shrink-0 items-center justify-center rounded-[4px] border px-1 text-[11px] font-medium tabular-nums"
                    style={
                      isHighlighted
                        ? {
                            backgroundColor: 'var(--accent-primary)',
                            borderColor: 'var(--accent-primary)',
                            color: 'var(--text-on-accent)',
                          }
                        : {
                            backgroundColor: 'var(--bg-elevated)',
                            borderColor: 'var(--border-subtle)',
                            color: 'var(--text-tertiary)',
                          }
                    }
                  >
                    {ref.index}
                  </span>

                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="truncate text-[13px] font-medium group-hover:text-[var(--accent-primary)]"
                        style={{ color: 'var(--text-secondary)' }}
                        title={ref.displayName}
                      >
                        {ref.displayName}
                      </span>
                      {scorePct > 0 ? (
                        <span
                          className="shrink-0 text-[11.5px] tabular-nums"
                          style={{ color: 'var(--text-tertiary)' }}
                        >
                          {scorePct}%
                        </span>
                      ) : null}
                    </div>
                    {ref.text ? (
                      <p
                        className="mt-0.5 line-clamp-1 text-[12px] leading-snug"
                        style={{ color: 'var(--text-tertiary)' }}
                      >
                        {ref.text}
                      </p>
                    ) : null}
                  </div>
                </button>
              </li>
            );
          })}
        </ol>
      ) : null}
    </section>
  );
}
