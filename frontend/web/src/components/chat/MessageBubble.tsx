import { useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  Check,
  Copy,
  GitBranch,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Star,
} from 'lucide-react';
import type {
  ChatMessage,
  LightboxImageItem,
  SupportingPaneTab,
} from '../../types/chat';
import { PhotoProblemCard } from '../multimodal/PhotoProblemCard';
import { ProactiveImageStrip } from '../multimodal/ProactiveImageStrip';
import { DiagnosisCard } from './DiagnosisCard';
import { MarkdownRenderer } from './MarkdownRenderer';
import { ReasoningTraceAccordion } from './ReasoningTraceAccordion';

interface MessageBubbleProps {
  message: ChatMessage;
  isBusy: boolean;
  onRegenerate: (messageId: string) => void;
  onOpenInspector: (
    messageId: string,
    tab: SupportingPaneTab,
    sourceIndex?: number | null,
  ) => void;
  onRecordDiagnosisAnswer: (
    messageId: string,
    knowledgePoint: string,
    correct: boolean,
  ) => void;
  onOpenLightbox: (images: LightboxImageItem[], startIndex?: number) => void;
  onSolveProblem: (prompt: string) => void;
  onFavoriteMessage: (message: ChatMessage) => Promise<void>;
}

export function MessageBubble({
  message,
  isBusy,
  onRegenerate,
  onOpenInspector,
  onRecordDiagnosisAnswer,
  onOpenLightbox,
  onSolveProblem,
  onFavoriteMessage,
}: MessageBubbleProps) {
  const [copied, setCopied] = useState(false);
  const [favoriting, setFavoriting] = useState(false);
  const [favoriteHint, setFavoriteHint] = useState<string | null>(null);

  if (message.role === 'user') {
    const attachments = message.attachments ?? [];
    const lightboxList: LightboxImageItem[] = attachments.map((att) => ({
      url: att.url,
      caption: att.filename,
      source: '已上传图片',
    }));

    return (
      <div className="flex flex-col items-end gap-2 py-2">
        {attachments.length > 0 ? (
          <div className="flex flex-wrap justify-end gap-2">
            {attachments.map((att, idx) => (
              <button
                key={`${att.imageId}-${idx}`}
                type="button"
                onClick={() => onOpenLightbox(lightboxList, idx)}
                className="overflow-hidden rounded-[var(--radius-md)] border transition-opacity hover:opacity-90"
                style={{
                  borderColor: 'var(--border-subtle)',
                  backgroundColor: 'var(--bg-surface)',
                }}
                aria-label={`预览上传图片 ${att.filename}`}
              >
                <img
                  src={att.url}
                  alt={att.filename}
                  className="h-28 max-w-[220px] object-cover"
                />
              </button>
            ))}
          </div>
        ) : null}

        {message.content ? (
          <div
            className="max-w-[85%] rounded-[var(--radius-xl)] rounded-br-[var(--radius-xs)] px-4 py-2.5 text-[15.5px] leading-[1.65] whitespace-pre-wrap break-words sm:max-w-[78%]"
            style={{
              backgroundColor: 'var(--bg-user-bubble)',
              color: 'var(--text-primary)',
            }}
          >
            {message.content}
          </div>
        ) : null}
      </div>
    );
  }

  const handleCopy = async () => {
    if (!message.content) return;
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleFavorite = async () => {
    if (favoriting || message.favorited) return;
    setFavoriting(true);
    setFavoriteHint(null);
    try {
      await onFavoriteMessage(message);
      setFavoriteHint('已加入收藏');
      window.setTimeout(() => setFavoriteHint(null), 2200);
    } catch {
      setFavoriteHint('收藏失败');
      window.setTimeout(() => setFavoriteHint(null), 2200);
    } finally {
      setFavoriting(false);
    }
  };

  const sourcesCount = message.sources?.length ?? 0;
  const kgCount =
    (message.kgEnrichment?.prerequisites?.length ?? 0) +
    (message.kgEnrichment?.related?.length ?? 0) +
    (message.kgEnrichment?.mistakes?.length ?? 0);
  const verification = message.verification;
  const verdict = verification?.verdict;
  const faithPct = verification ? Math.round(verification.faith_score * 100) : null;

  const verificationStyle =
    verdict === 'HIGH'
      ? {
          bg: 'var(--status-success-soft)',
          border: 'var(--status-success-border)',
          color: 'var(--status-success)',
          label: `事实核验 ${faithPct}%`,
        }
      : verdict === 'MEDIUM'
        ? {
            bg: 'var(--status-warning-soft)',
            border: 'var(--status-warning-border)',
            color: 'var(--status-warning)',
            label: `核验中等 ${faithPct}%`,
          }
        : {
            bg: 'var(--status-danger-soft)',
            border: 'var(--status-danger-border)',
            color: 'var(--status-danger)',
            label: `核验偏低 ${faithPct}%`,
          };

  return (
    <article className="py-4" aria-label="助教回答">
      {/* Assistant header meta */}
      <div className="mb-2 flex items-center gap-2">
        <div
          className="flex h-6 w-6 items-center justify-center rounded-[var(--radius-full)] border"
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent-primary)',
          }}
        >
          <Sparkles className="h-3.5 w-3.5" strokeWidth={1.85} />
        </div>
        <span
          className="text-[13px] font-semibold"
          style={{ color: 'var(--text-primary)' }}
        >
          KAG-Pro
        </span>
        {message.stage ? (
          <span
            className="rounded-[var(--radius-full)] border px-2 py-0.5 text-[11.5px] font-medium"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            {message.stage}
          </span>
        ) : null}
        {message.wasRevised ? (
          <span
            className="inline-flex items-center gap-1 rounded-[var(--radius-full)] border px-2 py-0.5 text-[11.5px] font-medium"
            style={{
              backgroundColor: 'var(--status-success-soft)',
              borderColor: 'var(--status-success-border)',
              color: 'var(--status-success)',
            }}
          >
            <ShieldCheck className="h-3 w-3" strokeWidth={1.9} />
            已基于教材自动修正
          </span>
        ) : null}
      </div>

      {/* Reasoning trace accordion */}
      <ReasoningTraceAccordion
        thoughts={message.thoughts ?? []}
        reasoningText={message.reasoningText ?? ''}
        isStreaming={Boolean(message.isStreaming)}
        aborted={message.aborted}
        durationMs={message.durationMs}
        sources={message.sources}
        verification={verification}
        timings={message.timings}
      />

      {/* Answer editorial body */}
      {message.content ? (
        <MarkdownRenderer
          content={message.content}
          sources={message.sources}
          isStreaming={Boolean(message.isStreaming)}
          onCitationClick={(idx) => onOpenInspector(message.id, 'sources', idx)}
        />
      ) : message.isStreaming ? null : message.error ? null : (
        <p className="text-sm" style={{ color: 'var(--text-tertiary)' }}>
          {message.aborted ? '已停止本次生成。' : '暂无回复内容。'}
        </p>
      )}

      {/* Photo problem extraction card */}
      {message.photoProblem ? (
        <PhotoProblemCard
          problem={message.photoProblem}
          isBusy={isBusy}
          onSolveProblem={onSolveProblem}
        />
      ) : null}

      {/* Aborted note when partial text exists */}
      {message.aborted && message.content ? (
        <p className="mt-2 text-xs" style={{ color: 'var(--text-tertiary)' }}>
          已按你的要求停止生成，以上为已输出内容。
        </p>
      ) : null}

      {/* Structured diagnosis card */}
      {message.isDiagnosis && message.diagnosisInfo ? (
        <DiagnosisCard
          diagnosis={message.diagnosisInfo}
          status={message.diagnosisRecordStatus}
          onRecordAnswer={(kp, correct) =>
            onRecordDiagnosisAnswer(message.id, kp, correct)
          }
        />
      ) : null}

      {/* Proactive / VQA related images strip (above action bar; silent when empty) */}
      {!message.isStreaming ? (
        <ProactiveImageStrip
          images={message.relatedImages}
          onOpenLightbox={onOpenLightbox}
        />
      ) : null}

      {/* Error alert with retry */}
      {message.error ? (
        <div
          role="alert"
          className="mt-3 flex items-start justify-between gap-3 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-sm"
          style={{
            backgroundColor: 'var(--status-danger-soft)',
            borderColor: 'var(--status-danger-border)',
            color: 'var(--status-danger)',
          }}
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{message.error}</span>
          </div>
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onRegenerate(message.id)}
            className="shrink-0 rounded-[var(--radius-xs)] border px-2.5 py-1 text-xs font-medium transition-colors hover:bg-[var(--bg-elevated)]"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--status-danger-border)',
              color: 'var(--status-danger)',
            }}
          >
            重试
          </button>
        </div>
      ) : null}

      {/* Compact editorial action bar */}
      {!message.isStreaming ? (
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          {message.content ? (
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 text-xs transition-colors hover:bg-[var(--bg-surface-hover)]"
              style={{ color: 'var(--text-secondary)' }}
              aria-label="复制回答"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5" style={{ color: 'var(--status-success)' }} />
                  <span style={{ color: 'var(--status-success)' }}>已复制</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" strokeWidth={1.75} />
                  <span>复制</span>
                </>
              )}
            </button>
          ) : null}

          {message.content ? (
            <button
              type="button"
              disabled={favoriting}
              onClick={() => void handleFavorite()}
              aria-label={message.favorited ? '已收藏' : '收藏回答'}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 text-xs transition-colors hover:bg-[var(--bg-surface-hover)] disabled:opacity-60"
              style={{
                color: message.favorited
                  ? 'var(--status-warning)'
                  : 'var(--text-secondary)',
              }}
            >
              <Star
                className="h-3.5 w-3.5"
                strokeWidth={1.75}
                fill={message.favorited ? 'currentColor' : 'none'}
              />
              <span>
                {favoriteHint || (message.favorited ? '已收藏' : '收藏')}
              </span>
            </button>
          ) : null}

          {!message.isVisualQuery ? (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => onRegenerate(message.id)}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 text-xs transition-colors hover:bg-[var(--bg-surface-hover)] disabled:opacity-50"
              style={{ color: 'var(--text-secondary)' }}
              aria-label="重新生成"
            >
              <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>重新生成</span>
            </button>
          ) : null}

          {sourcesCount > 0 || kgCount > 0 || verification || message.timings ? (
            <span
              className="mx-1 h-3.5 w-px"
              style={{ backgroundColor: 'var(--border-default)' }}
              aria-hidden="true"
            />
          ) : null}

          {sourcesCount > 0 ? (
            <button
              type="button"
              onClick={() => onOpenInspector(message.id, 'sources', null)}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-full)] border px-2.5 py-1 text-xs font-medium transition-colors hover:bg-[var(--accent-soft)]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <BookOpen
                className="h-3.5 w-3.5"
                style={{ color: 'var(--accent-primary)' }}
                strokeWidth={1.75}
              />
              <span className="tabular-nums">教材溯源 ({sourcesCount})</span>
            </button>
          ) : null}

          {kgCount > 0 ? (
            <button
              type="button"
              onClick={() => onOpenInspector(message.id, 'kg', null)}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-full)] border px-2.5 py-1 text-xs font-medium transition-colors hover:bg-[var(--accent-soft)]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <GitBranch
                className="h-3.5 w-3.5"
                style={{ color: 'var(--accent-primary)' }}
                strokeWidth={1.75}
              />
              <span className="tabular-nums">知识图谱 ({kgCount})</span>
            </button>
          ) : null}

          {verification ? (
            <button
              type="button"
              onClick={() => onOpenInspector(message.id, 'verification', null)}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-full)] border px-2.5 py-1 text-xs font-medium tabular-nums transition-opacity hover:opacity-85"
              style={{
                backgroundColor: verificationStyle.bg,
                borderColor: verificationStyle.border,
                color: verificationStyle.color,
              }}
            >
              {verdict === 'LOW' ? (
                <ShieldAlert className="h-3.5 w-3.5" strokeWidth={1.85} />
              ) : (
                <ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.85} />
              )}
              <span>{verificationStyle.label}</span>
            </button>
          ) : message.timings ? (
            <button
              type="button"
              onClick={() => onOpenInspector(message.id, 'verification', null)}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-full)] border px-2.5 py-1 text-xs font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>耗时与核验</span>
            </button>
          ) : null}
        </div>
      ) : null}
    </article>
  );
}
