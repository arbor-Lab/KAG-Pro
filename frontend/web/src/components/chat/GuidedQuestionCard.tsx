import { BookOpenCheck, HelpCircle } from 'lucide-react';
import type { CitationItem, SourceItem } from '../../types/api';
import type { SourceFormattingContext } from '../../utils/textbookSourceMeta';
import { MarkdownRenderer } from './MarkdownRenderer';

interface GuidedQuestionCardProps {
  question: string;
  sources?: SourceItem[];
  citations?: CitationItem[];
  sourceContext?: SourceFormattingContext;
  isStreaming?: boolean;
  canRevealFullExplanation: boolean;
  isBusy?: boolean;
  onCitationClick?: (sourceIndex: number) => void;
  onCitationHover?: (refIndex: number | null) => void;
  onRequestFullExplanation?: () => void;
}

/**
 * Elevated follow-up question card for guided mode.
 * Clearly separates the single prompt from scaffolding prose so the student
 * knows immediately it is their turn to answer.
 *
 * The "查看完整解析" entry is strictly gated on 2+ consecutive stalls.
 */
export function GuidedQuestionCard({
  question,
  sources,
  citations,
  sourceContext,
  isStreaming = false,
  canRevealFullExplanation,
  isBusy = false,
  onCitationClick,
  onCitationHover,
  onRequestFullExplanation,
}: GuidedQuestionCardProps) {
  return (
    <section
      aria-label="下一步追问"
      className="study-question-card"
    >
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <div
          className="inline-flex items-center gap-1.5 text-[12px] font-semibold tracking-wide"
          style={{ color: 'var(--accent-primary)' }}
        >
          <HelpCircle className="h-3.5 w-3.5 shrink-0" strokeWidth={2} />
          <span>轮到你思考</span>
        </div>

        <span
          className="text-[11.5px]"
          style={{ color: 'var(--text-tertiary)' }}
        >
          在下方输入框写下你的思路
        </span>
      </div>

      <MarkdownRenderer
        content={question}
        sources={sources}
        citations={citations}
        sourceContext={sourceContext}
        isStreaming={isStreaming}
        onCitationClick={onCitationClick}
        onCitationHover={onCitationHover}
      />

      {canRevealFullExplanation && onRequestFullExplanation && !isStreaming ? (
        <div
          className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t pt-2.5"
          style={{ borderColor: 'var(--study-prompt-border)' }}
        >
          <span className="text-[12px]" style={{ color: 'var(--text-secondary)' }}>
            已连续卡住 2 次，可切换查看完整分步解析
          </span>
          <button
            type="button"
            disabled={isBusy}
            onClick={onRequestFullExplanation}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border px-2.5 py-1 text-[12.5px] font-medium transition-colors hover:bg-[var(--accent-soft)] disabled:opacity-50"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--accent-border)',
              color: 'var(--accent-primary)',
            }}
          >
            <BookOpenCheck className="h-3.5 w-3.5" strokeWidth={1.85} />
            <span>查看完整解析</span>
          </button>
        </div>
      ) : null}
    </section>
  );
}
