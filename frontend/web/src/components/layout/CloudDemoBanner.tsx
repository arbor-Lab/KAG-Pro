import { useEffect, useState } from 'react';
import { KeyRound, ShieldCheck, Trash2, X } from 'lucide-react';
import { api } from '../../api/endpoints';
import {
  clearByokConfig,
  DEFAULT_BYOK_BASE_URL,
  DEFAULT_BYOK_MODEL,
  getByokConfig,
  saveByokConfig,
  subscribeByokChange,
} from '../../utils/cloudByok';

interface DemoServerInfo {
  demoMode: boolean;
  editionRegion: string;
  documentCount: number;
}

/**
 * Compact Cloud Run Demo Mode & BYOK (sessionStorage) banner.
 * Renders only when the backend health endpoint indicates Cloud Demo / BYOK mode.
 */
export function CloudDemoBanner() {
  const [serverInfo, setServerInfo] = useState<DemoServerInfo | null>(null);
  const [byok, setByok] = useState(() => getByokConfig());
  const [panelOpen, setPanelOpen] = useState(false);

  const [keyInput, setKeyInput] = useState('');
  const [baseUrlInput, setBaseUrlInput] = useState(byok.baseUrl);
  const [modelInput, setModelInput] = useState(byok.model);
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  useEffect(() => {
    let alive = true;
    void api
      .healthV2()
      .then((res) => {
        if (!alive) return;
        const raw = res as unknown as Record<string, unknown>;
        const isDemo = Boolean(raw.demo_mode || raw.byok_supported);
        if (isDemo) {
          setServerInfo({
            demoMode: true,
            editionRegion: String(raw.edition_region || '浙江温州'),
            documentCount: Number(raw.document_count || 0),
          });
        }
      })
      .catch(() => {
        // Silent when local full server doesn't advertise demo_mode
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    return subscribeByokChange(() => {
      const next = getByokConfig();
      setByok(next);
      setBaseUrlInput(next.baseUrl);
      setModelInput(next.model);
    });
  }, []);

  if (!serverInfo?.demoMode) {
    return null;
  }

  const hasKey = byok.apiKey.length > 0;

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    const effectiveKey = keyInput.trim() || byok.apiKey;
    if (!effectiveKey) {
      setFeedback({ kind: 'err', text: '请先输入有效的 API Key。' });
      return;
    }
    const cleanBase = baseUrlInput.trim() || DEFAULT_BYOK_BASE_URL;
    if (!/^https:\/\/[^\s]+$/i.test(cleanBase)) {
      setFeedback({ kind: 'err', text: '接口地址需以 https:// 开头。' });
      return;
    }
    const cleanModel = modelInput.trim() || DEFAULT_BYOK_MODEL;
    saveByokConfig({
      apiKey: effectiveKey,
      baseUrl: cleanBase,
      model: cleanModel,
    });
    setKeyInput('');
    setFeedback({ kind: 'ok', text: '已保存至当前浏览器 sessionStorage，真实问答已启用。' });
    window.setTimeout(() => {
      setPanelOpen(false);
      setFeedback(null);
    }, 600);
  };

  const handleClear = () => {
    clearByokConfig();
    setKeyInput('');
    setFeedback({ kind: 'ok', text: '已清除 API Key，切回离线演示模式。' });
  };

  return (
    <div
      className="shrink-0 border-b"
      style={{
        backgroundColor: hasKey
          ? 'var(--status-success-soft)'
          : 'var(--status-warning-soft)',
        borderColor: hasKey
          ? 'var(--status-success-border)'
          : 'var(--status-warning-border)',
      }}
    >
      {/* Compact status strip */}
      <div className="mx-auto flex max-w-[1120px] flex-wrap items-center justify-between gap-2 px-3 py-2 text-[12.5px] sm:px-5">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <span
            className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-[var(--radius-full)] px-2 py-0.5 text-[11px] font-semibold"
            style={
              hasKey
                ? {
                    backgroundColor: 'var(--status-success)',
                    color: 'var(--text-on-accent)',
                  }
                : {
                    backgroundColor: 'var(--status-warning)',
                    color: 'var(--text-on-accent)',
                  }
            }
          >
            {hasKey ? (
              <>
                <ShieldCheck className="h-3 w-3" />
                <span>真实问答</span>
              </>
            ) : (
              <span>演示模式</span>
            )}
          </span>
          <span
            className="min-w-0 flex-1 truncate"
            style={{
              color: hasKey ? 'var(--status-success)' : 'var(--status-warning)',
            }}
          >
            {hasKey
              ? `已启用自带 API Key（${byok.model} · 仅存浏览器 sessionStorage，不落服务端）`
              : `免 Key 离线演示（BM25 教材检索 · ${serverInfo.editionRegion}口径），填入个人 API Key 可切换真实问答`}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setFeedback(null);
              setPanelOpen((v) => !v);
            }}
            aria-expanded={panelOpen}
            className="inline-flex items-center gap-1 whitespace-nowrap rounded-[var(--radius-sm)] border px-2.5 py-1 text-[12px] font-medium transition-colors hover:opacity-90"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: hasKey
                ? 'var(--status-success-border)'
                : 'var(--status-warning-border)',
              color: 'var(--text-primary)',
            }}
          >
            <KeyRound className="h-3.5 w-3.5" strokeWidth={1.85} />
            <span>{hasKey ? '修改 API Key' : '配置 API Key'}</span>
          </button>

          {hasKey ? (
            <button
              type="button"
              onClick={handleClear}
              aria-label="清除 API Key"
              className="inline-flex items-center gap-1 whitespace-nowrap rounded-[var(--radius-sm)] border px-2 py-1 text-[12px] font-medium transition-colors hover:opacity-90"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                borderColor: 'var(--status-danger-border)',
                color: 'var(--status-danger)',
              }}
            >
              <Trash2 className="h-3 w-3" />
              <span className="hidden sm:inline">清除 Key</span>
            </button>
          ) : null}
        </div>
      </div>

      {/* Expandable BYOK configuration form */}
      {panelOpen ? (
        <form
          onSubmit={handleSave}
          aria-label="配置个人 API Key"
          className="border-t px-3 py-3 text-[12.5px] sm:px-5"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
            color: 'var(--text-primary)',
          }}
        >
          <div className="mx-auto max-w-[1120px] space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold">
                自带 API Key 真实问答配置（DeepSeek / OpenAI 兼容接口）
              </span>
              <button
                type="button"
                onClick={() => setPanelOpen(false)}
                aria-label="关闭 API Key 配置"
                className="inline-flex h-6 w-6 items-center justify-center rounded-[var(--radius-xs)] hover:bg-[var(--bg-surface-hover)]"
                style={{ color: 'var(--text-secondary)' }}
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="grid gap-2 sm:grid-cols-3">
              <label className="flex flex-col gap-1">
                <span className="text-[11.5px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  API Key（密码输入）
                </span>
                <input
                  type="password"
                  value={keyInput}
                  onChange={(e) => setKeyInput(e.target.value)}
                  autoComplete="off"
                  spellCheck={false}
                  placeholder={hasKey ? '已保存（留空沿用当前 Key，或输入新 Key 替换）' : 'sk-...'}
                  className="w-full rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-[13px] outline-none focus:border-[var(--accent-primary)]"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                />
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[11.5px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  接口地址（HTTPS）
                </span>
                <input
                  type="url"
                  value={baseUrlInput}
                  onChange={(e) => setBaseUrlInput(e.target.value)}
                  autoComplete="off"
                  spellCheck={false}
                  placeholder={DEFAULT_BYOK_BASE_URL}
                  className="w-full rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-[13px] outline-none focus:border-[var(--accent-primary)]"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                />
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[11.5px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                  模型名称
                </span>
                <input
                  type="text"
                  value={modelInput}
                  onChange={(e) => setModelInput(e.target.value)}
                  autoComplete="off"
                  spellCheck={false}
                  placeholder={DEFAULT_BYOK_MODEL}
                  className="w-full rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-[13px] outline-none focus:border-[var(--accent-primary)]"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
              <p className="text-[11.5px]" style={{ color: 'var(--text-secondary)' }}>
                隐私说明：API Key 仅保存在当前浏览器 <code className="font-mono">sessionStorage</code>，关闭标签页自动清除；服务端绝不落盘、不写入日志，仅单次请求临时转发。
              </p>

              <div className="flex items-center gap-2">
                {feedback ? (
                  <span
                    className="text-[12px] font-medium"
                    style={{
                      color:
                        feedback.kind === 'ok'
                          ? 'var(--status-success)'
                          : 'var(--status-danger)',
                    }}
                  >
                    {feedback.text}
                  </span>
                ) : null}
                <button
                  type="submit"
                  className="rounded-[var(--radius-sm)] px-3 py-1.5 text-[12px] font-semibold transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: 'var(--accent-primary)',
                    color: 'var(--text-on-accent)',
                  }}
                >
                  保存并启用
                </button>
              </div>
            </div>
          </div>
        </form>
      ) : null}
    </div>
  );
}
