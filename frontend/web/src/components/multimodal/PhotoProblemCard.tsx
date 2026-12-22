import { ArrowRight, BookOpen, ScanText } from 'lucide-react';
import type { PhotoProblemData } from '../../types/api';
import { MarkdownRenderer } from '../chat/MarkdownRenderer';

interface PhotoProblemCardProps {
  problem: PhotoProblemData;
  isBusy: boolean;
  onSolveProblem: (prompt: string) => void;
}

const TYPE_LABELS: Record<string, string> = {
  choice: '选择题',
  fill: '填空题',
  calculation: '计算/解答题',
  unknown: '综合题',
};

export function PhotoProblemCard({
  problem,
  isBusy,
  onSolveProblem,
}: PhotoProblemCardProps) {
  const options = Array.isArray(problem.options) ? problem.options.filter(Boolean) : [];
  const conditions = Array.isArray(problem.conditions)
    ? problem.conditions.filter(Boolean)
    : [];
  const typeLabel = problem.type ? TYPE_LABELS[problem.type] || problem.type : '';

  const buildSolvePrompt = () => {
    const parts = [problem.question.trim()];
    if (options.length > 0) {
      parts.push(options.join('\n'));
    }
    if (conditions.length > 0) {
      parts.push(`已知条件：${conditions.join('；')}`);
    }
    return `请结合教材知识点逐步解析以下题目，并给出关键思路与易错提醒：\n\n${parts.join('\n\n')}`;
  };

  return (
    <section
      aria-label="拍题识别结果"
      className="mt-2 overflow-hidden rounded-[var(--radius-lg)] border"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        borderColor: 'var(--border-default)',
      }}
    >
      {/* Header */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2">
          <ScanText
            className="h-4 w-4 shrink-0"
            style={{ color: 'var(--accent-primary)' }}
            strokeWidth={1.85}
          />
          <span
            className="text-sm font-semibold"
            style={{ color: 'var(--text-primary)' }}
          >
            拍题识别结果
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {problem.stage ? (
            <span
              className="rounded-[var(--radius-full)] border px-2 py-0.5 font-medium"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              {problem.stage}
            </span>
          ) : null}
          {problem.subject ? (
            <span
              className="rounded-[var(--radius-full)] border px-2 py-0.5 font-medium"
              style={{
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent-border)',
                color: 'var(--accent-primary)',
              }}
            >
              {problem.subject}
            </span>
          ) : null}
          {typeLabel ? (
            <span
              className="rounded-[var(--radius-full)] border px-2 py-0.5"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              {typeLabel}
            </span>
          ) : null}
        </div>
      </div>

      {/* Problem stem + options + conditions */}
      <div className="space-y-3 p-4">
        {problem.question ? (
          <div>
            <div
              className="mb-1.5 text-xs font-medium"
              style={{ color: 'var(--text-tertiary)' }}
            >
              识别题干
            </div>
            <MarkdownRenderer content={problem.question} />
          </div>
        ) : (
          <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>
            未能提取清晰题干，建议重新拍摄更清晰的正视图。
          </p>
        )}

        {options.length > 0 ? (
          <div
            className="rounded-[var(--radius-md)] border p-3"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            <div
              className="mb-1.5 text-xs font-medium"
              style={{ color: 'var(--text-tertiary)' }}
            >
              选项
            </div>
            <ul className="space-y-1.5 text-sm">
              {options.map((opt, idx) => (
                <li key={idx}>
                  <MarkdownRenderer content={opt} />
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        {conditions.length > 0 ? (
          <div>
            <div
              className="mb-1.5 text-xs font-medium"
              style={{ color: 'var(--text-tertiary)' }}
            >
              提取已知条件
            </div>
            <ul className="list-disc space-y-1 pl-5 text-sm" style={{ color: 'var(--text-secondary)' }}>
              {conditions.map((cond, idx) => (
                <li key={idx}>{cond}</li>
              ))}
            </ul>
          </div>
        ) : null}
      </div>

      {/* Footer CTA */}
      {problem.question ? (
        <div
          className="flex flex-wrap items-center justify-between gap-2 border-t px-4 py-3"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <span
            className="inline-flex items-center gap-1.5 text-xs"
            style={{ color: 'var(--text-secondary)' }}
          >
            <BookOpen className="h-3.5 w-3.5" style={{ color: 'var(--accent-primary)' }} />
            <span>将题干送入知识图谱与事实核验深度解答</span>
          </span>
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onSolveProblem(buildSolvePrompt())}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-md)] px-3.5 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
            style={{
              backgroundColor: 'var(--accent-primary)',
              color: 'var(--text-on-accent)',
            }}
          >
            <span>一键解析此题</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : null}
    </section>
  );
}
