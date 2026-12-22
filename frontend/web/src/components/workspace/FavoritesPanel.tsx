import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  RefreshCw,
  Star,
  Trash2,
} from 'lucide-react';
import { api } from '../../api/endpoints';
import type { FavoriteDetail, FavoriteSummary } from '../../types/api';
import { MarkdownRenderer } from '../chat/MarkdownRenderer';

const TYPE_FILTERS: Array<{ value: string; label: string }> = [
  { value: '', label: '全部类型' },
  { value: 'qa', label: '问答讲解' },
  { value: 'diagnosis', label: '错题诊断' },
  { value: 'paper', label: '试卷' },
];

const TYPE_BADGES: Record<string, string> = {
  qa: '问答讲解',
  diagnosis: '错题诊断',
  paper: '试卷',
};

export function FavoritesPanel() {
  const [items, setItems] = useState<FavoriteSummary[]>([]);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [typeFilter, setTypeFilter] = useState('');
  const [subjectFilter, setSubjectFilter] = useState('');
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [detailsCache, setDetailsCache] = useState<Record<string, FavoriteDetail>>({});
  const [loadingDetailId, setLoadingDetailId] = useState<string | null>(null);

  const loadFavorites = useCallback(async () => {
    setStatus('loading');
    setErrorMsg(null);
    try {
      const list = await api.listFavorites({
        type: typeFilter || undefined,
        subject: subjectFilter.trim() || undefined,
      });
      setItems(Array.isArray(list) ? list : []);
      setStatus('ready');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '加载收藏列表失败');
      setStatus('error');
    }
  }, [typeFilter, subjectFilter]);

  useEffect(() => {
    void loadFavorites();
  }, [loadFavorites]);

  const handleToggleExpand = async (itemId: string) => {
    if (expandedId === itemId) {
      setExpandedId(null);
      return;
    }
    setExpandedId(itemId);
    if (detailsCache[itemId]) return;

    setLoadingDetailId(itemId);
    try {
      const detail = await api.getFavorite(itemId);
      setDetailsCache((prev) => ({ ...prev, [itemId]: detail }));
    } catch {
      // Keep collapsed error fallback minimal
    } finally {
      setLoadingDetailId(null);
    }
  };

  const handleDelete = async (itemId: string) => {
    try {
      await api.deleteFavorite(itemId);
      setItems((prev) => prev.filter((it) => it.id !== itemId));
      if (expandedId === itemId) setExpandedId(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '删除收藏失败');
    }
  };

  return (
    <div className="space-y-4">
      {/* Filter controls */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {TYPE_FILTERS.map((opt) => {
            const active = typeFilter === opt.value;
            return (
              <button
                key={opt.value || 'all'}
                type="button"
                onClick={() => setTypeFilter(opt.value)}
                className="rounded-[var(--radius-full)] border px-3 py-1 text-xs font-medium transition-colors"
                style={
                  active
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent-primary)',
                      }
                    : {
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }
                }
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <input
            type="text"
            value={subjectFilter}
            onChange={(e) => setSubjectFilter(e.target.value)}
            placeholder="按学科筛选…"
            aria-label="按学科筛选收藏"
            className="w-36 rounded-[var(--radius-md)] border px-2.5 py-1 text-xs outline-none focus:border-[var(--accent-primary)] placeholder:text-[var(--text-tertiary)]"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-primary)',
            }}
          />
          <button
            type="button"
            onClick={() => void loadFavorites()}
            className="inline-flex items-center gap-1 rounded-[var(--radius-sm)] border px-2.5 py-1 text-xs hover:bg-[var(--bg-surface-hover)]"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <RefreshCw className="h-3 w-3" />
            <span>刷新</span>
          </button>
        </div>
      </div>

      {/* Loading */}
      {status === 'loading' ? (
        <div className="space-y-2.5">
          {[1, 2, 3].map((n) => (
            <div
              key={n}
              className="h-16 animate-pulse rounded-[var(--radius-md)] border"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            />
          ))}
        </div>
      ) : null}

      {/* Error */}
      {status === 'error' ? (
        <div
          role="alert"
          className="flex items-center justify-between gap-3 rounded-[var(--radius-md)] border px-4 py-3 text-sm"
          style={{
            backgroundColor: 'var(--status-danger-soft)',
            borderColor: 'var(--status-danger-border)',
            color: 'var(--status-danger)',
          }}
        >
          <span className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{errorMsg}</span>
          </span>
          <button
            type="button"
            onClick={() => void loadFavorites()}
            className="rounded-[var(--radius-xs)] border px-2.5 py-1 text-xs font-medium"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--status-danger-border)',
            }}
          >
            重试
          </button>
        </div>
      ) : null}

      {/* Empty */}
      {status === 'ready' && items.length === 0 ? (
        <div
          className="rounded-[var(--radius-lg)] border py-12 text-center"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <Star
            className="mx-auto mb-2.5 h-8 w-8"
            style={{ color: 'var(--text-tertiary)' }}
            strokeWidth={1.5}
          />
          <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
            暂无收藏内容
          </p>
          <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
            在对话中点击 AI 回答底部的「收藏」按钮，即可沉淀高频重点讲解与错题解析。
          </p>
        </div>
      ) : null}

      {/* List */}
      {status === 'ready' && items.length > 0 ? (
        <ul className="space-y-2.5">
          {items.map((item) => {
            const isExpanded = expandedId === item.id;
            const detail = detailsCache[item.id];
            const answerText = detail?.content
              ? String(
                  detail.content.answer ||
                    detail.content.summary ||
                    JSON.stringify(detail.content, null, 2),
                )
              : '';
            const questionText = detail?.content?.question
              ? String(detail.content.question)
              : '';

            return (
              <li
                key={item.id}
                className="overflow-hidden rounded-[var(--radius-md)] border"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <div className="flex items-center justify-between gap-2 px-3.5 py-3">
                  <button
                    type="button"
                    onClick={() => void handleToggleExpand(item.id)}
                    aria-expanded={isExpanded}
                    className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
                  >
                    {isExpanded ? (
                      <ChevronDown className="h-4 w-4 shrink-0" style={{ color: 'var(--text-tertiary)' }} />
                    ) : (
                      <ChevronRight className="h-4 w-4 shrink-0" style={{ color: 'var(--text-tertiary)' }} />
                    )}
                    <div className="min-w-0 flex-1">
                      <div
                        className="truncate text-sm font-semibold"
                        style={{ color: 'var(--text-primary)' }}
                      >
                        {item.title || '未命名收藏'}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11.5px]">
                        <span
                          className="rounded-[var(--radius-full)] border px-2 py-0.5 font-medium"
                          style={{
                            backgroundColor: 'var(--accent-soft)',
                            borderColor: 'var(--accent-border)',
                            color: 'var(--accent-primary)',
                          }}
                        >
                          {TYPE_BADGES[item.type] || item.type || '收藏'}
                        </span>
                        {item.stage ? (
                          <span style={{ color: 'var(--text-secondary)' }}>{item.stage}</span>
                        ) : null}
                        {item.subject ? (
                          <span style={{ color: 'var(--text-secondary)' }}>{item.subject}</span>
                        ) : null}
                        {item.knowledge_point ? (
                          <span style={{ color: 'var(--text-tertiary)' }}>
                            · {item.knowledge_point}
                          </span>
                        ) : null}
                      </div>
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => void handleDelete(item.id)}
                    aria-label={`删除收藏 ${item.title}`}
                    className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-[var(--radius-sm)] border transition-colors hover:bg-[var(--status-danger-soft)] hover:text-[var(--status-danger)]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>

                {isExpanded ? (
                  <div
                    className="border-t px-4 py-3.5"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                    }}
                  >
                    {loadingDetailId === item.id ? (
                      <div
                        className="h-16 animate-pulse rounded-[var(--radius-sm)]"
                        style={{ backgroundColor: 'var(--bg-elevated)' }}
                      />
                    ) : detail ? (
                      <div className="space-y-3">
                        {questionText ? (
                          <div
                            className="rounded-[var(--radius-sm)] border px-3 py-2 text-xs font-medium"
                            style={{
                              backgroundColor: 'var(--bg-elevated)',
                              borderColor: 'var(--border-subtle)',
                              color: 'var(--text-secondary)',
                            }}
                          >
                            原问题：{questionText}
                          </div>
                        ) : null}
                        <MarkdownRenderer content={answerText} />
                      </div>
                    ) : (
                      <p className="text-xs" style={{ color: 'var(--text-tertiary)' }}>
                        未能加载该收藏的详细内容。
                      </p>
                    )}
                  </div>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : null}
    </div>
  );
}
