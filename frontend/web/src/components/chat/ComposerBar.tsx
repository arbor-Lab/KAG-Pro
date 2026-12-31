import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowUp,
  Brain,
  Compass,
  ImagePlus,
  Loader2,
  ScanText,
  Settings,
  ShieldCheck,
  Sparkles,
  Square,
  X,
  Zap,
} from 'lucide-react';
import { api } from '../../api/endpoints';
import type { TutorMode } from '../../types/api';
import type { AttachmentMode, UploadedImageAttachment } from '../../types/chat';

export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);
const ALLOWED_EXT_REGEX = /\.(png|jpe?g|webp)$/i;

/**
 * Validate an image file prior to upload.
 * Returns a localized error string if invalid, or null if valid.
 */
export function validateImageFile(file: Pick<File, 'name' | 'type' | 'size'>): string | null {
  const mimeOk = file.type ? ALLOWED_MIME_TYPES.has(file.type.toLowerCase()) : false;
  const extOk = ALLOWED_EXT_REGEX.test(file.name || '');
  if (!mimeOk && !extOk) {
    return '仅支持 PNG、JPG、JPEG 或 WEBP 格式图片';
  }
  if (file.size <= 0) {
    return '所选图片文件为空，请重新选择';
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return '图片大小不能超过 10MB，请压缩后再上传';
  }
  return null;
}

export interface ComposerVisualSubmit {
  image: UploadedImageAttachment;
  mode: AttachmentMode;
  question: string;
  studentAnswer: string;
}

interface ComposerBarProps {
  isStreaming: boolean;
  showReasoning: boolean;
  tutorMode: TutorMode;
  needsApiKey?: boolean;
  onOpenSettings?: () => void;
  onToggleReasoning: () => void;
  onChangeTutorMode: (mode: TutorMode) => void;
  onSend: (text: string) => void;
  onSendVisual: (payload: ComposerVisualSubmit) => void;
  onStop: () => void;
  draftText?: string;
  onClearDraft?: () => void;
}

export function ComposerBar({
  isStreaming,
  showReasoning,
  tutorMode,
  needsApiKey = false,
  onOpenSettings,
  onToggleReasoning,
  onChangeTutorMode,
  onSend,
  onSendVisual,
  onStop,
  draftText,
  onClearDraft,
}: ComposerBarProps) {
  const [value, setValue] = useState('');
  const [studentAnswer, setStudentAnswer] = useState('');
  const [attachment, setAttachment] = useState<UploadedImageAttachment | null>(null);
  const [uploadingFile, setUploadingFile] = useState<{ name: string; previewUrl: string } | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [attachmentMode, setAttachmentMode] = useState<AttachmentMode>('vqa');
  const [isDragOver, setIsDragOver] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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

  // Revoke object URL on unmount
  useEffect(() => {
    return () => {
      if (attachment?.previewUrl) URL.revokeObjectURL(attachment.previewUrl);
      if (uploadingFile?.previewUrl) URL.revokeObjectURL(uploadingFile.previewUrl);
    };
  }, [attachment, uploadingFile]);

  const handleFileUpload = async (file: File) => {
    setUploadError(null);
    const validationError = validateImageFile(file);
    if (validationError) {
      setUploadError(validationError);
      return;
    }

    const previewUrl = URL.createObjectURL(file);
    if (attachment?.previewUrl) {
      URL.revokeObjectURL(attachment.previewUrl);
    }
    setAttachment(null);
    setUploadingFile({ name: file.name, previewUrl });

    try {
      const res = await api.uploadImage(file);
      if (!res.success || !res.image_id) {
        throw new Error(res.message || '图片上传失败');
      }
      setAttachment({
        imageId: res.image_id,
        url: api.getImageFileUrl(res.image_id),
        filename: file.name,
        previewUrl,
      });
      setUploadingFile(null);
    } catch (err) {
      URL.revokeObjectURL(previewUrl);
      setUploadingFile(null);
      setUploadError(err instanceof Error ? err.message : '图片上传失败，请重试');
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) {
      void handleFileUpload(file);
    }
  };

  const handleRemoveAttachment = () => {
    if (attachment?.previewUrl) {
      URL.revokeObjectURL(attachment.previewUrl);
    }
    setAttachment(null);
    setStudentAnswer('');
    setUploadError(null);
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of Array.from(items)) {
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          e.preventDefault();
          void handleFileUpload(file);
          return;
        }
      }
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      void handleFileUpload(file);
    }
  };

  const isUploading = uploadingFile !== null;
  const canSend =
    !needsApiKey &&
    !isStreaming &&
    !isUploading &&
    (value.trim().length > 0 || attachment !== null);

  const handleSubmit = () => {
    if (needsApiKey) {
      onOpenSettings?.();
      return;
    }
    if (!canSend) return;

    if (attachment) {
      onSendVisual({
        image: attachment,
        mode: attachmentMode,
        question: value.trim(),
        studentAnswer: attachmentMode === 'vqa' ? studentAnswer.trim() : '',
      });
      setAttachment(null);
      setValue('');
      setStudentAnswer('');
      setUploadError(null);
      if (textareaRef.current) {
        textareaRef.current.style.height = 'auto';
      }
      return;
    }

    const trimmed = value.trim();
    if (!trimmed) return;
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
    <div className="mx-auto w-full min-w-0 max-w-[var(--chat-max-width)] px-3 pb-3 pt-2 sm:px-5 sm:pb-5">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!isDragOver) setIsDragOver(true);
        }}
        onDragLeave={() => setIsDragOver(false)}
        onDrop={handleDrop}
        className="min-w-0 overflow-hidden rounded-[var(--radius-composer)] border transition-colors focus-within:border-[var(--accent-primary)]"
        style={{
          backgroundColor: 'var(--bg-elevated)',
          borderColor: isDragOver ? 'var(--accent-primary)' : 'var(--border-default)',
          boxShadow: 'var(--shadow-composer)',
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp"
          onChange={handleFileInputChange}
          className="hidden"
          aria-hidden="true"
        />

        {/* Upload error notice */}
        {uploadError ? (
          <div
            role="alert"
            className="mx-3 mt-3 flex items-center justify-between gap-2 rounded-[var(--radius-md)] border px-3 py-2 text-xs"
            style={{
              backgroundColor: 'var(--status-danger-soft)',
              borderColor: 'var(--status-danger-border)',
              color: 'var(--status-danger)',
            }}
          >
            <span className="flex items-center gap-1.5">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              <span>{uploadError}</span>
            </span>
            <button
              type="button"
              onClick={() => setUploadError(null)}
              aria-label="关闭上传错误提示"
              className="p-0.5"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : null}

        {/* Uploading or Uploaded attachment preview strip */}
        {uploadingFile ? (
          <div className="px-4 pt-3">
            <div
              className="inline-flex items-center gap-2.5 rounded-[var(--radius-md)] border px-2.5 py-2 text-xs"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <img
                src={uploadingFile.previewUrl}
                alt={uploadingFile.name}
                className="h-10 w-10 rounded-[var(--radius-xs)] object-cover opacity-70"
              />
              <div className="flex items-center gap-1.5 pr-1">
                <Loader2
                  className="h-3.5 w-3.5 animate-spin"
                  style={{ color: 'var(--accent-primary)' }}
                />
                <span className="max-w-[180px] truncate">正在上传 {uploadingFile.name}…</span>
              </div>
            </div>
          </div>
        ) : null}

        {attachment ? (
          <div className="space-y-2.5 px-4 pt-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div
                className="inline-flex items-center gap-2.5 rounded-[var(--radius-md)] border p-1.5 pr-2.5"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <img
                  src={attachment.previewUrl || attachment.url}
                  alt={attachment.filename}
                  className="h-10 w-10 rounded-[var(--radius-xs)] object-cover"
                />
                <div className="min-w-0">
                  <div
                    className="max-w-[180px] truncate text-xs font-medium"
                    style={{ color: 'var(--text-primary)' }}
                    title={attachment.filename}
                  >
                    {attachment.filename}
                  </div>
                  <div
                    className="text-[11px]"
                    style={{ color: 'var(--text-tertiary)' }}
                  >
                    已上传，可选择解析模式
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleRemoveAttachment}
                  aria-label="移除图片附件"
                  className="ml-1 inline-flex h-6 w-6 items-center justify-center rounded-[var(--radius-full)] transition-colors hover:bg-[var(--bg-surface-hover)]"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>

              {/* Mode toggle pills: VQA vs Photo Problem */}
              <div
                className="inline-flex items-center gap-1 rounded-[var(--radius-full)] border p-0.5 text-xs"
                role="radiogroup"
                aria-label="图片解析模式"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <button
                  type="button"
                  role="radio"
                  aria-checked={attachmentMode === 'vqa'}
                  onClick={() => setAttachmentMode('vqa')}
                  className="inline-flex items-center gap-1 rounded-[var(--radius-full)] px-2.5 py-1 font-medium transition-colors"
                  style={
                    attachmentMode === 'vqa'
                      ? {
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent-primary)',
                        }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  <Sparkles className="h-3 w-3" />
                  <span>图解问答 (VQA)</span>
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={attachmentMode === 'photo-problem'}
                  onClick={() => setAttachmentMode('photo-problem')}
                  className="inline-flex items-center gap-1 rounded-[var(--radius-full)] px-2.5 py-1 font-medium transition-colors"
                  style={
                    attachmentMode === 'photo-problem'
                      ? {
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent-primary)',
                        }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  <ScanText className="h-3 w-3" />
                  <span>拍题识别</span>
                </button>
              </div>
            </div>

            {attachmentMode === 'vqa' ? (
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={studentAnswer}
                  onChange={(e) => setStudentAnswer(e.target.value)}
                  placeholder="可选：填写你的作答（填写后自动联动错题诊断与知识追踪）"
                  aria-label="我的作答（可选）"
                  className="w-full rounded-[var(--radius-md)] border px-3 py-1.5 text-xs outline-none focus:border-[var(--accent-primary)] placeholder:text-[var(--text-tertiary)]"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-subtle)',
                    color: 'var(--text-primary)',
                  }}
                />
              </div>
            ) : null}
          </div>
        ) : null}

        {/* Active tutor mode banner inside input card (ChatGPT Study Mode style pill) */}
        <div
          className="flex flex-nowrap items-center justify-between gap-2 border-b px-3.5 py-2 text-[12px] sm:px-4"
          style={{
            borderColor: 'var(--border-subtle)',
            backgroundColor:
              tutorMode === 'guided' ? 'var(--study-prompt-bg)' : 'transparent',
            borderTopLeftRadius: 'var(--radius-composer)',
            borderTopRightRadius: 'var(--radius-composer)',
          }}
        >
          <div className="flex min-w-0 flex-1 items-center gap-2">
            <span
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-[var(--radius-full)] border px-2 py-0.5 text-[11.5px] font-medium"
              style={
                tutorMode === 'guided'
                  ? {
                      backgroundColor: 'var(--bg-elevated)',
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
              {tutorMode === 'guided' ? (
                <>
                  <Compass className="h-3 w-3 shrink-0" strokeWidth={2} />
                  <span>引导学习</span>
                </>
              ) : (
                <>
                  <Zap className="h-3 w-3 shrink-0" strokeWidth={2} />
                  <span>速答模式</span>
                </>
              )}
            </span>
            <span
              className="min-w-0 flex-1 truncate text-[12px]"
              style={{ color: 'var(--text-tertiary)' }}
            >
              <span className="sm:hidden">
                {tutorMode === 'guided' ? '分步启发不剧透' : '结论先行附溯源'}
              </span>
              <span className="hidden sm:inline">
                {tutorMode === 'guided'
                  ? '分步启发提问，先帮你理清思路、不直接剧透答案'
                  : '结论先行、短步展开，附轻量教材角标溯源'}
              </span>
            </span>
          </div>

          {tutorMode === 'guided' ? (
            <button
              type="button"
              onClick={() => onChangeTutorMode('direct')}
              className="shrink-0 whitespace-nowrap rounded-[var(--radius-xs)] px-1.5 py-0.5 text-[11.5px] font-medium transition-colors hover:bg-[var(--bg-elevated)]"
              style={{ color: 'var(--text-secondary)' }}
            >
              切回速答
            </button>
          ) : null}
        </div>

        {/* API key required inline gate strip (neutral styling, no demo banner) */}
        {needsApiKey ? (
          <div
            role="status"
            className="flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-2 text-[12.5px] sm:px-4"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <span className="min-w-0 flex-1">
              请先在左下角「设置」中填写 API Key、接口地址和模型名称后再开始提问。
            </span>
            <button
              type="button"
              onClick={onOpenSettings}
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-[var(--radius-sm)] border px-2.5 py-1 text-[12px] font-medium transition-colors hover:opacity-90"
              style={{
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent-border)',
                color: 'var(--accent-primary)',
              }}
            >
              <Settings className="h-3.5 w-3.5" strokeWidth={1.85} />
              <span>打开设置</span>
            </button>
          </div>
        ) : null}

        {/* Main textarea */}
        <div className="px-4 pt-3 pb-2">
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            disabled={needsApiKey}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={handleKeyDown}
            onPaste={handlePaste}
            placeholder={
              needsApiKey
                ? '请先在左下角「设置」填写 API Key 后开始提问…'
                : attachment
                  ? attachmentMode === 'photo-problem'
                    ? '可直接发送识别图片题干，或补充说明…'
                    : '针对这张图片提问（可留空直接解析）…'
                  : tutorMode === 'guided'
                    ? '引导模式：输入题目、你的想法或卡住的地方…'
                    : '速答模式：输入学科问题、粘贴题目图片（Ctrl/Cmd+V）或提交错题…'
            }
            aria-label="输入问题"
            className="w-full resize-none border-0 bg-transparent text-[15.5px] leading-[1.6] outline-none placeholder:text-[var(--text-tertiary)] disabled:cursor-not-allowed disabled:opacity-65"
            style={{
              color: 'var(--text-primary)',
              maxHeight: '180px',
            }}
          />
        </div>

        {/* Bottom action row */}
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 pb-3 pt-1">
          <div className="flex flex-wrap items-center gap-1.5">
            {/* Direct / Guided segmented mode switcher */}
            <div
              role="radiogroup"
              aria-label="教学模式切换"
              className="inline-flex h-8 items-center rounded-[var(--radius-full)] border p-0.5 text-xs"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <button
                type="button"
                role="radio"
                aria-checked={tutorMode === 'direct'}
                onClick={() => onChangeTutorMode('direct')}
                className="inline-flex h-full items-center gap-1 rounded-[var(--radius-full)] px-2.5 font-medium transition-colors"
                style={
                  tutorMode === 'direct'
                    ? {
                        backgroundColor: 'var(--bg-elevated)',
                        color: 'var(--text-primary)',
                        boxShadow: 'var(--shadow-xs)',
                      }
                    : { color: 'var(--text-secondary)' }
                }
              >
                <Zap className="h-3 w-3" strokeWidth={1.9} />
                <span>速答</span>
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={tutorMode === 'guided'}
                onClick={() => onChangeTutorMode('guided')}
                className="inline-flex h-full items-center gap-1 rounded-[var(--radius-full)] px-2.5 font-medium transition-colors"
                style={
                  tutorMode === 'guided'
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent-primary)',
                        boxShadow: 'var(--shadow-xs)',
                      }
                    : { color: 'var(--text-secondary)' }
                }
              >
                <Compass className="h-3 w-3" strokeWidth={1.9} />
                <span>引导</span>
              </button>
            </div>

            <button
              type="button"
              disabled={needsApiKey || isStreaming || isUploading}
              onClick={() => fileInputRef.current?.click()}
              title="上传题目图片或示意图（支持拖拽或 Ctrl/Cmd+V 粘贴，≤10MB）"
              aria-label="上传图片"
              className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-full)] border transition-colors hover:bg-[var(--accent-soft)] hover:text-[var(--accent-primary)] disabled:opacity-50"
              style={{
                backgroundColor: attachment
                  ? 'var(--accent-soft)'
                  : 'var(--bg-surface)',
                borderColor: attachment
                  ? 'var(--accent-border)'
                  : 'var(--border-subtle)',
                color: attachment
                  ? 'var(--accent-primary)'
                  : 'var(--text-secondary)',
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
              title="问答默认开启教材事实核验"
            >
              <ShieldCheck
                className="h-3.5 w-3.5"
                style={{ color: 'var(--status-success)' }}
                strokeWidth={1.8}
              />
              <span>事实核验</span>
            </span>
          </div>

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
        KAG-Pro 基于中小学教材知识图谱生成讲解并自动核验，支持拖拽/粘贴题目图片识图解析。
      </p>
    </div>
  );
}
