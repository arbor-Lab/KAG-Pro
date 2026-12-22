import { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Brain,
  ImagePlus,
  ShieldCheck,
  Square,
} from 'lucide-react';

interface ComposerBarProps {
  isStreaming: boolean;
  showReasoning: boolean;
  onToggleReasoning: () => void;
  onSend: (text: string) => void;
  onStop: () => void;
  draftText?: string;
  onClearDraft?: () => void;
}

export function ComposerBar({
  isStreaming,
  showReasoning,
  onToggleReasoning,
  onSend,
  onStop,
  draftText,
  onClearDraft,
}: ComposerBarProps) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (draftText) {
      setValue(draftText);
      onClearDraft?.();
      window.requestAnimationFrame(() => {
        textareaRef.current?.focus();
      });
    }
  }, [draftText, onClearDraft]);

  // Auto-resize textarea up to 180px
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const canSend = value.trim().length > 0 && !isStreaming;

  const handleSubmit = () => {
    const trimmed = value.trim();
    if (!trimmed || isStreaming) return;
    onSend(trimmed);
    setValue('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="mx-auto w-full max-w-[var(--chat-max-width)] px-3 pb-3 pt-2 sm:px-5 sm:pb-5">
      <div
        className="rounded-[var(--radius-composer)] border transition-colors focus-within:border-[var(--accent-primary)]"
        style={{
          backgroundColor: 'var(--bg-elevated)',
          borderColor: 'var(--border-default)',
          boxShadow: 'var(--shadow-composer)',
        }}
      >
        <div className="px-4 pt-3.5 pb-2">
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="输入学科问题、前置知识追问，或粘贴你的错题作答进行诊断…"
            aria-label="输入问题"
            className="w-full resize-none border-0 bg-transparent text-[15.5px] leading-[1.6] outline-none placeholder:text-[var(--text-tertiary)]"
            style={{
              color: 'var(--text-primary)',
              maxHeight: '180px',
            }}
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 px-3 pb-3 pt-1">
          {/* Left controls: PR-2 image upload slot + reasoning toggle + verify indicator */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled
              title="拍照搜题与图片上传将在下一阶段（PR-2）开放"
              aria-label="上传图片（即将支持）"
              className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-full)] border opacity-55"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <ImagePlus className="h-4 w-4" strokeWidth={1.75} />
            </button>

            <button
              type="button"
              onClick={onToggleReasoning}
              aria-pressed={showReasoning}
              className="inline-flex h-8 items-center gap-1.5 rounded-[var(--radius-full)] border px-3 text-xs font-medium transition-colors"
              style={
                showReasoning
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-primary)',
                    }
                  : {
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }
              }
            >
              <Brain className="h-3.5 w-3.5" strokeWidth={1.8} />
              <span>深度思考</span>
            </button>

            <span
              className="hidden h-8 items-center gap-1.5 rounded-[var(--radius-full)] border px-3 text-xs sm:inline-flex"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
              title="流式问答默认开启教材事实核验"
            >
              <ShieldCheck
                className="h-3.5 w-3.5"
                style={{ color: 'var(--status-success)' }}
                strokeWidth={1.8}
              />
              <span>事实核验</span>
            </span>
          </div>

          {/* Right action: Send or Stop Generation */}
          <div>
            {isStreaming ? (
              <button
                type="button"
                onClick={onStop}
                aria-label="停止生成"
                className="inline-flex h-9 items-center gap-1.5 rounded-[var(--radius-full)] border px-3.5 text-xs font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: 'var(--status-danger-soft)',
                  borderColor: 'var(--status-danger-border)',
                  color: 'var(--status-danger)',
                }}
              >
                <Square className="h-3 w-3 fill-current" />
                <span>停止生成</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleSubmit}
                disabled={!canSend}
                aria-label="发送问题"
                className="inline-flex h-9 w-9 items-center justify-center rounded-[var(--radius-full)] transition-colors disabled:opacity-40"
                style={{
                  backgroundColor: canSend
                    ? 'var(--accent-primary)'
                    : 'var(--bg-surface-active)',
                  color: canSend
                    ? 'var(--text-on-accent)'
                    : 'var(--text-tertiary)',
                }}
              >
                <ArrowUp className="h-4 w-4" strokeWidth={2.2} />
              </button>
            )}
          </div>
        </div>
      </div>

      <p
        className="mt-2 text-center text-[12px]"
        style={{ color: 'var(--text-tertiary)' }}
      >
        KAG-Pro 基于中小学教材知识图谱生成讲解并自动核验，关键结论可点击溯源徽标查验原文。
      </p>
    </div>
  );
}
