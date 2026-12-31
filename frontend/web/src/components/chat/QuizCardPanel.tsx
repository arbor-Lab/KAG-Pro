import { useRef, useState } from 'react';
import {
  BookOpenCheck,
  CheckCircle2,
  ClipboardCheck,
  Lightbulb,
  XCircle,
} from 'lucide-react';
import type { QuizCard } from '../../types/api';
import {
  extractFirstStepHint,
  isQuizOptionCorrect,
  parseQuizOptionKey,
  stripQuizOptionPrefix,
} from '../../utils/studyFormatter';
import { MarkdownRenderer } from './MarkdownRenderer';

interface QuizCardPanelProps {
  quizCard: QuizCard;
  selectedOption?: string | null;
  wrongAttempts?: number;
  baseStuckCount?: number;
  fallbackUnlocked?: boolean;
  isBusy?: boolean;
  onSelectOption: (option: string, isCorrect: boolean) => void;
  onRequestFullExplanation?: () => void;
  onContinueGuided?: (prompt: string) => void;
}

/**
 * Interactive, keyboard-accessible knowledge check card for guided mode.
 *
 * Behavior:
 * - Options are keyboard-navigable (Arrow keys + Enter/Space) via radiogroup.
 * - Selecting the correct option shows confirmation + explanation.
 * - Selecting a wrong option shows ONLY a first-step hint without spoiling
 *   the final answer; retrying is allowed.
 * - The "查看完整解析" entry appears ONLY after 2 consecutive stalls/misses.
 */
export function QuizCardPanel({
  quizCard,
  selectedOption = null,
  wrongAttempts = 0,
  baseStuckCount = 0,
  fallbackUnlocked = false,
  isBusy = false,
  onSelectOption,
  onRequestFullExplanation,
  onContinueGuided,
}: QuizCardPanelProps) {
  const [localSelected, setLocalSelected] = useState<string | null>(selectedOption);
  const [localWrongCount, setLocalWrongCount] = useState<number>(wrongAttempts);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const activeSelected = selectedOption ?? localSelected;
  const totalWrong = Math.max(wrongAttempts, localWrongCount);
  const effectiveStuckCount = baseStuckCount + totalWrong;
  const canRevealFull = fallbackUnlocked || effectiveStuckCount >= 2;

  const selectedIdx = activeSelected
    ? quizCard.options.findIndex((opt) => opt === activeSelected)
    : -1;
  const isAnswered = selectedIdx !== -1;
  const isCorrect =
    isAnswered &&
    isQuizOptionCorrect(quizCard.options[selectedIdx], selectedIdx, quizCard.answer);

  const handleChoose = (option: string, idx: number) => {
    // Once answered correctly, keep result stable
    if (isCorrect) return;
    const correct = isQuizOptionCorrect(option, idx, quizCard.answer);
    setLocalSelected(option);
    if (!correct) {
      setLocalWrongCount((n) => n + 1);
    }
    onSelectOption(option, correct);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const count = quizCard.options.length;
    if (count === 0) return;

    let nextIdx: number | null = null;
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
      nextIdx = (idx + 1) % count;
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
      nextIdx = (idx - 1 + count) % count;
    } else if (e.key === 'Home') {
      nextIdx = 0;
    } else if (e.key === 'End') {
      nextIdx = count - 1;
    }

    if (nextIdx !== null) {
      e.preventDefault();
      optionRefs.current[nextIdx]?.focus();
    }
  };

  const firstStepHint = extractFirstStepHint(
    quizCard.explanation,
    quizCard.answer,
    quizCard.kp_id,
  );

  return (
    <section
      aria-label="快速自检小测"
      className="mt-4 overflow-hidden rounded-[var(--radius-lg)] border"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        borderColor: 'var(--border-default)',
      }}
    >
      {/* Header */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-1.5">
          <ClipboardCheck
            className="h-4 w-4 shrink-0"
            style={{ color: 'var(--accent-primary)' }}
            strokeWidth={1.85}
          />
          <span
            className="text-[13px] font-semibold"
            style={{ color: 'var(--text-primary)' }}
          >
            快速自检
          </span>
        </div>

        {quizCard.kp_id ? (
          <span
            className="rounded-[var(--radius-full)] border px-2 py-0.5 text-[11.5px]"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            {quizCard.kp_id}
          </span>
        ) : null}
      </div>

      {/* Question stem */}
      <div className="px-4 pt-3.5 pb-3">
        <div className="text-[15.5px] font-medium leading-[1.65]" style={{ color: 'var(--text-primary)' }}>
          <MarkdownRenderer content={quizCard.question} />
        </div>

        {/* Selectable option cards */}
        {quizCard.options.length > 0 ? (
          <div
            role="radiogroup"
            aria-label={quizCard.question}
            className="mt-3 space-y-2"
          >
            {quizCard.options.map((opt, idx) => {
              const keyLabel = parseQuizOptionKey(opt, idx);
              const bodyText = stripQuizOptionPrefix(opt);
              const isSelected = activeSelected === opt;
              const isThisCorrect = isSelected && isCorrect;
              const isThisWrong = isSelected && !isCorrect;

              let borderColor = 'var(--border-default)';
              let backgroundColor = 'var(--bg-canvas)';
              let badgeBg = 'var(--bg-surface)';
              let badgeColor = 'var(--text-secondary)';
              let badgeBorder = 'var(--border-subtle)';

              if (isThisCorrect) {
                borderColor = 'var(--status-success-border)';
                backgroundColor = 'var(--status-success-soft)';
                badgeBg = 'var(--status-success)';
                badgeColor = 'var(--text-on-accent)';
                badgeBorder = 'var(--status-success)';
              } else if (isThisWrong) {
                borderColor = 'var(--status-danger-border)';
                backgroundColor = 'var(--status-danger-soft)';
                badgeBg = 'var(--status-danger)';
                badgeColor = 'var(--text-on-accent)';
                badgeBorder = 'var(--status-danger)';
              }

              return (
                <button
                  key={`${keyLabel}-${idx}`}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  type="button"
                  role="radio"
                  aria-checked={isSelected}
                  disabled={isCorrect && !isSelected}
                  onClick={() => handleChoose(opt, idx)}
                  onKeyDown={(e) => handleKeyDown(e, idx)}
                  className="flex w-full items-center justify-between gap-3 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-left text-[15px] leading-[1.55] transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--bg-surface)] disabled:opacity-65"
                  style={{
                    borderColor,
                    backgroundColor,
                    color: 'var(--text-primary)',
                  }}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span
                      className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[var(--radius-xs)] border text-[12px] font-semibold tabular-nums"
                      style={{
                        backgroundColor: badgeBg,
                        borderColor: badgeBorder,
                        color: badgeColor,
                      }}
                    >
                      {keyLabel}
                    </span>
                    <span className="min-w-0 break-words">{bodyText}</span>
                  </div>

                  {isThisCorrect ? (
                    <CheckCircle2
                      className="h-4 w-4 shrink-0"
                      style={{ color: 'var(--status-success)' }}
                      aria-hidden="true"
                    />
                  ) : isThisWrong ? (
                    <XCircle
                      className="h-4 w-4 shrink-0"
                      style={{ color: 'var(--status-danger)' }}
                      aria-hidden="true"
                    />
                  ) : null}
                </button>
              );
            })}
          </div>
        ) : (
          <p className="mt-2 text-[13px]" style={{ color: 'var(--text-secondary)' }}>
            这是一道开放式自检题，请直接在下方输入框回复你的想法。
          </p>
        )}

        {/* Feedback area */}
        {isAnswered ? (
          <div
            role="status"
            aria-live="polite"
            className="mt-3.5 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-[14px] leading-[1.65]"
            style={
              isCorrect
                ? {
                    backgroundColor: 'var(--status-success-soft)',
                    borderColor: 'var(--status-success-border)',
                    color: 'var(--text-primary)',
                  }
                : {
                    backgroundColor: 'var(--status-warning-soft)',
                    borderColor: 'var(--status-warning-border)',
                    color: 'var(--text-primary)',
                  }
            }
          >
            {isCorrect ? (
              <div className="space-y-1.5">
                <div
                  className="flex items-center gap-1.5 text-[13.5px] font-semibold"
                  style={{ color: 'var(--status-success)' }}
                >
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                  <span>回答正确</span>
                </div>
                {quizCard.explanation ? (
                  <p className="text-[14px]" style={{ color: 'var(--text-primary)' }}>
                    {quizCard.explanation}
                  </p>
                ) : null}
                {onContinueGuided ? (
                  <div className="pt-1">
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() =>
                        onContinueGuided(
                          `我选了 ${activeSelected}，回答正确，请带我继续下一步。`,
                        )
                      }
                      className="inline-flex items-center gap-1 rounded-[var(--radius-sm)] border px-2.5 py-1 text-[12.5px] font-medium transition-colors hover:bg-[var(--bg-elevated)] disabled:opacity-50"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--status-success-border)',
                        color: 'var(--status-success)',
                      }}
                    >
                      <span>继续下一步</span>
                    </button>
                  </div>
                ) : null}
              </div>
            ) : (
              <div className="space-y-2">
                <div
                  className="flex items-center gap-1.5 text-[13.5px] font-semibold"
                  style={{ color: 'var(--status-warning)' }}
                >
                  <Lightbulb className="h-4 w-4 shrink-0" />
                  <span>先别急，看看第一步思路</span>
                </div>
                <p className="text-[14px]" style={{ color: 'var(--text-primary)' }}>
                  {firstStepHint}
                </p>

                {canRevealFull ? (
                  <div
                    className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t pt-2"
                    style={{ borderColor: 'var(--status-warning-border)' }}
                  >
                    <span
                      className="text-[12.5px]"
                      style={{ color: 'var(--text-secondary)' }}
                    >
                      已连续尝试 2 次，可以查看完整解析
                    </span>
                    {onRequestFullExplanation ? (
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
                    ) : null}
                  </div>
                ) : null}
              </div>
            )}
          </div>
        ) : null}
      </div>
    </section>
  );
}
