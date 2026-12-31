import { useEffect, useState } from 'react';
import {
  BookOpen,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  GitBranch,
  HelpCircle,
  RefreshCw,
  Search,
  ShieldCheck,
  Zap,
} from 'lucide-react';
import type {
  NormalizedVerification,
  PipelineTimings,
  SourceItem,
  ThoughtStepType,
} from '../../types/api';
import type { ThoughtStep } from '../../types/chat';
import { formatDurationSeconds, formatMs } from '../../utils/dateGroups';
import {
  sanitizeReasoningDetail,
  type SourceFormattingContext,
} from '../../utils/textbookSourceMeta';

interface ReasoningTraceAccordionProps {
  thoughts: ThoughtStep[];
  reasoningText: string;
  isStreaming: boolean;
  aborted?: boolean;
  durationMs?: number;
  sources?: SourceItem[];
  sourceContext?: SourceFormattingContext;
  verification?: NormalizedVerification | null;
  timings?: PipelineTimings;
}

function getStepIcon(step: ThoughtStepType) {
  switch (step) {
    case 'analysis':
      return Search;
    case 'retrieval':
      return BookOpen;
    case 'kg_enrichment':
      return GitBranch;
    case 'clarification':
      return HelpCircle;
    case 'cache_hit':
      return Zap;
    case 'reasoning':
      return Brain;
    case 'verification':
      return ShieldCheck;
    case 'answer_revision':
      return RefreshCw;
    default:
      return CheckCircle2;
  }
}

function getTimingForStep(step: ThoughtStepType, timings?: PipelineTimings): number | undefined {
  if (!timings) return undefined;
  switch (step) {
    case 'analysis':
      return timings.analysis_ms;
    case 'retrieval':
      return timings.retrieval_ms;
    case 'kg_enrichment':
      return timings.kg_ms;
    case 'verification':
      return timings.verifier_ms;
    default:
      return undefined;
  }
}

function getLivePhaseLabel(thoughts: ThoughtStep[], reasoningText: string): string {
  const latest = thoughts[thoughts.length - 1];
  if (reasoningText && (!latest || latest.step !== 'verification')) {
    return '正在进行深度推理…';
  }
  if (!latest) {
    return '正在分析学段与知识点…';
  }
  switch (latest.step) {
    case 'analysis':
      return `已完成问题分析 · 正在检索相关教材…`;
    case 'retrieval':
      return `${latest.description} · 正在关联知识图谱…`;
    case 'kg_enrichment':
      return `已补充图谱上下文 · 正在组织讲解…`;
    case 'reasoning':
      return '已完成思路推演 · 正在生成回答…';
    case 'verification':
      return '正在完成教材事实核验…';
    case 'answer_revision':
      return '正在依据教材修正回答…';
    case 'cache_hit':
      return '已命中已核验知识缓存…';
    case 'clarification':
      return '检索相关度较低，正在生成澄清引导…';
    default:
      return latest.description || '正在思考…';
  }
}

function getSummaryLabel(
  thoughts: ThoughtStep[],
  durationMs: number | undefined,
  sources: SourceItem[] | undefined,
  verification: NormalizedVerification | null | undefined,
  aborted: boolean | undefined,
): string {
  const parts: string[] = [];
  if (aborted) {
    parts.push('已停止生成');
  } else {
    parts.push(`已思考 ${formatDurationSeconds(durationMs)}`);
  }

  const srcCount = sources?.length ?? 0;
  if (srcCount > 0) {
    parts.push(`检索 ${srcCount} 条教材证据`);
  }

  if (thoughts.some((t) => t.step === 'cache_hit')) {
    parts.push('命中核验缓存');
  } else if (thoughts.some((t) => t.step === 'answer_revision') || verification?.revised) {
    parts.push('已基于教材修正');
  } else if (verification) {
    const verdictMap: Record<string, string> = {
      HIGH: '事实核验通过',
      MEDIUM: '核验基本可信',
      LOW: '核验存疑',
    };
    parts.push(verdictMap[verification.verdict] || `核验 ${verification.verdict}`);
  }

  return parts.join(' · ');
}

export function ReasoningTraceAccordion({
  thoughts,
  reasoningText,
  isStreaming,
  aborted,
  durationMs,
  sources,
  sourceContext,
  verification,
  timings,
}: ReasoningTraceAccordionProps) {
  const [expanded, setExpanded] = useState<boolean>(isStreaming);
  const [liveElapsedMs, setLiveElapsedMs] = useState<number>(0);

  // Auto-expand while streaming, auto-collapse on completion
  useEffect(() => {
    if (isStreaming) {
      setExpanded(true);
      const start = Date.now();
      const timer = window.setInterval(() => {
        setLiveElapsedMs(Date.now() - start);
      }, 100);
      return () => window.clearInterval(timer);
    } else {
      setExpanded(false);
    }
  }, [isStreaming]);

  const hasTraceContent = thoughts.length > 0 || reasoningText.trim().length > 0;
  if (!isStreaming && !hasTraceContent) {
    return null;
  }

  const liveLabel = getLivePhaseLabel(thoughts, reasoningText);
  const summaryLabel = getSummaryLabel(
    thoughts,
    durationMs,
    sources,
    verification,
    aborted,
  );

  return (
    <div
      className="mb-3 rounded-[var(--radius-lg)] border transition-colors"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left text-[13px] transition-colors hover:bg-[var(--bg-surface-hover)] rounded-[var(--radius-lg)]"
      >
        <div className="flex min-w-0 items-center gap-2.5">
          {isStreaming ? (
            <span className="reasoning-pulse-dot shrink-0" aria-hidden="true" />
          ) : (
            <Brain
              className="h-4 w-4 shrink-0"
              style={{ color: 'var(--accent-primary)' }}
              strokeWidth={1.75}
            />
          )}
          <span
            className="truncate font-medium"
            style={{
              color: isStreaming ? 'var(--text-primary)' : 'var(--text-secondary)',
            }}
          >
            {isStreaming ? liveLabel : summaryLabel}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {isStreaming ? (
            <span
              className="text-xs tabular-nums"
              style={{ color: 'var(--text-tertiary)' }}
            >
              {(liveElapsedMs / 1000).toFixed(1)}s
            </span>
          ) : null}
          {expanded ? (
            <ChevronDown className="h-4 w-4" style={{ color: 'var(--text-tertiary)' }} />
          ) : (
            <ChevronRight className="h-4 w-4" style={{ color: 'var(--text-tertiary)' }} />
          )}
        </div>
      </button>

      {expanded && hasTraceContent ? (
        <div
          className="border-t px-4 py-3 text-[13px]"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          {thoughts.length > 0 ? (
            <ol className="relative space-y-2.5">
              {thoughts.map((step) => {
                const Icon = getStepIcon(step.step);
                const stepMs = getTimingForStep(step.step, timings);
                const isRevision = step.step === 'answer_revision';
                return (
                  <li key={step.id} className="flex items-start gap-2.5">
                    <div
                      className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-[var(--radius-full)]"
                      style={{
                        backgroundColor: isRevision
                          ? 'var(--status-warning-soft)'
                          : 'var(--accent-soft)',
                        color: isRevision
                          ? 'var(--status-warning)'
                          : 'var(--accent-primary)',
                      }}
                    >
                      <Icon className="h-3 w-3" strokeWidth={1.9} />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <span
                          className="font-medium"
                          style={{ color: 'var(--text-primary)' }}
                        >
                          {step.title}
                        </span>
                        {typeof stepMs === 'number' && stepMs > 0 ? (
                          <span
                            className="text-[11.5px] tabular-nums"
                            style={{ color: 'var(--text-tertiary)' }}
                          >
                            {formatMs(stepMs)}
                          </span>
                        ) : null}
                      </div>
                      {step.description && step.step !== 'reasoning' ? (
                        <p
                          className="mt-0.5 leading-relaxed"
                          style={{ color: 'var(--text-secondary)' }}
                        >
                          {step.description}
                        </p>
                      ) : null}
                      {step.detail ? (
                        <p
                          className="mt-0.5 text-xs leading-relaxed"
                          style={{ color: 'var(--text-tertiary)' }}
                        >
                          {sanitizeReasoningDetail(step.detail, sources, sourceContext)}
                        </p>
                      ) : null}
                    </div>
                  </li>
                );
              })}
            </ol>
          ) : null}

          {reasoningText.trim().length > 0 ? (
            <div
              className={thoughts.length > 0 ? 'mt-3 border-t pt-3' : ''}
              style={{ borderColor: 'var(--border-subtle)' }}
            >
              <div
                className="mb-1.5 flex items-center gap-1.5 text-xs font-medium"
                style={{ color: 'var(--text-tertiary)' }}
              >
                <Brain className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span>推理过程</span>
              </div>
              <div
                className="whitespace-pre-wrap rounded-[var(--radius-md)] border px-3 py-2.5 text-[13px] leading-relaxed"
                style={{
                  backgroundColor: 'var(--bg-canvas)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                {reasoningText.trim()}
              </div>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
