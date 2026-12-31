import { useEffect, useState } from 'react';
import { CheckCircle2, KeyRound, ShieldCheck, Trash2, X } from 'lucide-react';
import { useApiConfigStatus } from '../../hooks/useApiConfigStatus';
import { useUiStore } from '../../stores/uiStore';
import {
  clearApiKey,
  DEFAULT_API_BASE_URL,
  DEFAULT_API_MODEL,
  saveApiSettings,
} from '../../utils/apiSettings';

/**
 * Global Settings modal opened from the bottom-left Sidebar entry.
 * Manages user-supplied API Key, Base URL, and Model Name in browser sessionStorage only.
 */
export function SettingsModal() {
  const settingsOpen = useUiStore((s) => s.settingsOpen);
  const closeSettings = useUiStore((s) => s.closeSettings);
  const editionRegion = useUiStore((s) => s.editionRegion);

  const { serverApiConfigured, hasUserKey, needsApiKey, settings } =
    useApiConfigStatus();

  const [keyInput, setKeyInput] = useState('');
  const [baseUrlInput, setBaseUrlInput] = useState(settings.baseUrl);
  const [modelInput, setModelInput] = useState(settings.model);
  const [feedback, setFeedback] = useState<{
    kind: 'ok' | 'err';
    text: string;
  } | null>(null);

  useEffect(() => {
    if (!settingsOpen) return;
    setKeyInput('');
    setBaseUrlInput(settings.baseUrl);
    setModelInput(settings.model);
    setFeedback(null);
  }, [settingsOpen, settings.baseUrl, settings.model]);

  useEffect(() => {
    if (!settingsOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        closeSettings();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [settingsOpen, closeSettings]);

  if (!settingsOpen) {
    return null;
  }

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    const effectiveKey = keyInput.trim() || settings.apiKey;
    if (!serverApiConfigured && !effectiveKey) {
      setFeedback({ kind: 'err', text: '请先填写有效的 API Key。' });
      return;
    }

    const cleanBase = baseUrlInput.trim() || DEFAULT_API_BASE_URL;
    if (!/^https:\/\/[^\s]+$/i.test(cleanBase)) {
      setFeedback({ kind: 'err', text: '接口地址需以 https:// 开头。' });
      return;
    }

    const cleanModel = modelInput.trim() || DEFAULT_API_MODEL;
    saveApiSettings({
      apiKey: effectiveKey,
      baseUrl: cleanBase,
      model: cleanModel,
    });
    setKeyInput('');
    setFeedback({
      kind: 'ok',
      text: effectiveKey
        ? '已保存至当前浏览器 sessionStorage，可立即开始提问。'
        : '配置已更新。',
    });
    window.setTimeout(() => {
      closeSettings();
    }, 450);
  };

  const handleClear = () => {
    clearApiKey();
    setKeyInput('');
    setFeedback({
      kind: 'ok',
      text: serverApiConfigured
        ? '已清除自定义 Key，恢复使用服务端默认配置。'
        : '已清除 API Key。重新填写后方可继续提问。',
    });
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      role="presentation"
    >
      <div
        className="glass-backdrop absolute inset-0"
        onClick={closeSettings}
        aria-hidden="true"
      />

      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        className="relative z-10 w-full max-w-[480px] overflow-hidden rounded-[var(--radius-xl)] border"
        style={{
          backgroundColor: 'var(--bg-elevated)',
          borderColor: 'var(--border-default)',
          boxShadow: 'var(--shadow-drawer)',
          color: 'var(--text-primary)',
        }}
      >
        {/* Header */}
        <div
          className="flex items-center justify-between border-b px-5 py-4"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <div className="flex items-center gap-2">
            <KeyRound
              className="h-4 w-4"
              style={{ color: 'var(--accent-primary)' }}
              strokeWidth={1.9}
            />
            <h2
              id="settings-modal-title"
              className="text-[15.5px] font-semibold tracking-tight"
            >
              设置
            </h2>
          </div>

          <button
            type="button"
            onClick={closeSettings}
            aria-label="关闭设置"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-sm)] transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{ color: 'var(--text-secondary)' }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <form onSubmit={handleSave} className="space-y-4 px-5 py-4">
          {/* Connection status */}
          <div
            className="flex items-start gap-2.5 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-[12.5px] leading-relaxed"
            style={
              needsApiKey
                ? {
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--accent-border)',
                    color: 'var(--text-primary)',
                  }
                : {
                    backgroundColor: 'var(--status-success-soft)',
                    borderColor: 'var(--status-success-border)',
                    color: 'var(--status-success)',
                  }
            }
          >
            {needsApiKey ? (
              <KeyRound
                className="mt-0.5 h-4 w-4 shrink-0"
                style={{ color: 'var(--accent-primary)' }}
              />
            ) : (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
            )}
            <div className="min-w-0 flex-1">
              {needsApiKey ? (
                <span>
                  尚未配置 API Key。请填写你的 API Key、接口地址和模型名称，保存后即可开始提问。
                </span>
              ) : hasUserKey ? (
                <span>
                  已启用自定义 API 配置（模型：{settings.model}），仅保存于当前标签页{' '}
                  <code className="font-mono">sessionStorage</code>。
                </span>
              ) : (
                <span>
                  当前服务端已通过本地 <code className="font-mono">.env</code>{' '}
                  配置默认 API，无需额外填写即可直接提问。
                </span>
              )}
            </div>
          </div>

          {/* API Key */}
          <label className="block space-y-1.5">
            <span
              className="block text-[12.5px] font-medium"
              style={{ color: 'var(--text-secondary)' }}
            >
              API Key
            </span>
            <input
              type="password"
              value={keyInput}
              onChange={(e) => setKeyInput(e.target.value)}
              autoComplete="off"
              spellCheck={false}
              placeholder={
                hasUserKey
                  ? '已保存（留空沿用当前 Key，或输入新 Key 替换）'
                  : serverApiConfigured
                    ? '可选：留空则继续使用本地 .env 配置'
                    : 'sk-...'
              }
              className="w-full rounded-[var(--radius-md)] border px-3 py-2 text-[13.5px] outline-none transition-colors focus:border-[var(--accent-primary)] placeholder:text-[var(--text-tertiary)]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-default)',
                color: 'var(--text-primary)',
              }}
            />
          </label>

          {/* Base URL */}
          <label className="block space-y-1.5">
            <span
              className="block text-[12.5px] font-medium"
              style={{ color: 'var(--text-secondary)' }}
            >
              接口地址（Base URL）
            </span>
            <input
              type="url"
              value={baseUrlInput}
              onChange={(e) => setBaseUrlInput(e.target.value)}
              autoComplete="off"
              spellCheck={false}
              placeholder={DEFAULT_API_BASE_URL}
              className="w-full rounded-[var(--radius-md)] border px-3 py-2 text-[13.5px] outline-none transition-colors focus:border-[var(--accent-primary)] placeholder:text-[var(--text-tertiary)]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-default)',
                color: 'var(--text-primary)',
              }}
            />
          </label>

          {/* Model */}
          <label className="block space-y-1.5">
            <span
              className="block text-[12.5px] font-medium"
              style={{ color: 'var(--text-secondary)' }}
            >
              模型名称（Model）
            </span>
            <input
              type="text"
              value={modelInput}
              onChange={(e) => setModelInput(e.target.value)}
              autoComplete="off"
              spellCheck={false}
              placeholder={DEFAULT_API_MODEL}
              className="w-full rounded-[var(--radius-md)] border px-3 py-2 text-[13.5px] outline-none transition-colors focus:border-[var(--accent-primary)] placeholder:text-[var(--text-tertiary)]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-default)',
                color: 'var(--text-primary)',
              }}
            />
          </label>

          {/* Privacy & Edition info */}
          <div
            className="space-y-1.5 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-[12px] leading-relaxed"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <div className="flex items-start gap-2">
              <ShieldCheck
                className="mt-0.5 h-3.5 w-3.5 shrink-0"
                style={{ color: 'var(--accent-primary)' }}
              />
              <span>
                隐私说明：API Key 仅保存在当前浏览器{' '}
                <code className="font-mono">sessionStorage</code>
                ，关闭标签页自动清除；服务端绝不落盘、不写入日志，仅单次请求临时转发。
              </span>
            </div>
            {editionRegion ? (
              <div
                className="pl-5.5 text-[11.5px]"
                style={{ color: 'var(--text-tertiary)' }}
              >
                当前教材版本口径：{editionRegion}
              </div>
            ) : null}
          </div>

          {feedback ? (
            <p
              role="status"
              className="text-[12.5px] font-medium"
              style={{
                color:
                  feedback.kind === 'ok'
                    ? 'var(--status-success)'
                    : 'var(--status-danger)',
              }}
            >
              {feedback.text}
            </p>
          ) : null}

          {/* Footer actions */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div>
              {hasUserKey ? (
                <button
                  type="button"
                  onClick={handleClear}
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border px-3 py-1.5 text-[12.5px] font-medium transition-colors hover:opacity-90"
                  style={{
                    backgroundColor: 'var(--status-danger-soft)',
                    borderColor: 'var(--status-danger-border)',
                    color: 'var(--status-danger)',
                  }}
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>清除 Key</span>
                </button>
              ) : null}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={closeSettings}
                className="rounded-[var(--radius-sm)] border px-3.5 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-default)',
                  color: 'var(--text-secondary)',
                }}
              >
                取消
              </button>
              <button
                type="submit"
                className="rounded-[var(--radius-sm)] px-4 py-1.5 text-[13px] font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: 'var(--accent-primary)',
                  color: 'var(--text-on-accent)',
                }}
              >
                保存设置
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
