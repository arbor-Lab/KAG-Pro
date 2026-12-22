import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  ChevronRight,
  GitBranch,
  Layers,
  Loader2,
  RefreshCw,
  Search,
} from 'lucide-react';
import { api } from '../../api/endpoints';
import type { KgSearchResultItem, KnowledgeTreeData } from '../../types/api';

interface KnowledgeGraphViewProps {
  onAskQuestion: (prompt: string) => void;
}

export function KnowledgeGraphView({ onAskQuestion }: KnowledgeGraphViewProps) {
  // KG entity search state
  const [query, setQuery] = useState('');
  const [searchResults, setSearchResults] = useState<KgSearchResultItem[]>([]);
  const [searchStatus, setSearchStatus] = useState<'idle' | 'loading' | 'done' | 'error'>('idle');
  const [searchError, setSearchError] = useState<string | null>(null);

  // Knowledge tree state
  const [tree, setTree] = useState<KnowledgeTreeData>({});
  const [treeStatus, setTreeStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [treeError, setTreeError] = useState<string | null>(null);
  const [selectedStage, setSelectedStage] = useState<string>('全部');
  const [selectedSubject, setSelectedSubject] = useState<string>('全部');
  const [expandedNodes, setExpandedNodes] = useState<Record<string, boolean>>({});

  const loadTree = useCallback(async () => {
    setTreeStatus('loading');
    setTreeError(null);
    try {
      const data = await api.knowledgeTree();
      setTree(data || {});
      setTreeStatus('ready');
    } catch (err) {
      setTreeError(err instanceof Error ? err.message : '加载教材知识树失败');
      setTreeStatus('error');
    }
  }, []);

  useEffect(() => {
    void loadTree();
  }, [loadTree]);

  const handleSearch = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) {
      setSearchResults([]);
      setSearchStatus('idle');
      setSearchError(null);
      return;
    }

    setSearchStatus('loading');
    setSearchError(null);
    try {
      const res = await api.kgSearch(trimmed);
      setSearchResults(res.results ?? []);
      setSearchStatus('done');
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : '知识图谱检索失败');
      setSearchStatus('error');
    }
  };

  const stages = useMemo(() => Object.keys(tree), [tree]);

  const availableSubjects = useMemo(() => {
    const subjectSet = new Set<string>();
    const targetStages = selectedStage === '全部' ? stages : [selectedStage];
    for (const st of targetStages) {
      for (const subj of Object.keys(tree[st] || {})) {
        subjectSet.add(subj);
      }
    }
    return Array.from(subjectSet);
  }, [tree, stages, selectedStage]);

  const filteredEntries = useMemo(() => {
    const out: Array<{ stage: string; subject: string; topics: string[] }> = [];
    const targetStages = selectedStage === '全部' ? stages : [selectedStage];
    for (const st of targetStages) {
      const subjMap = tree[st] || {};
      for (const [subj, topics] of Object.entries(subjMap)) {
        if (selectedSubject !== '全部' && subj !== selectedSubject) continue;
        out.push({ stage: st, subject: subj, topics: topics || [] });
      }
    }
    return out;
  }, [tree, stages, selectedStage, selectedSubject]);

  const toggleNode = (key: string) => {
    setExpandedNodes((prev) => ({ ...prev, [key]: !(prev[key] ?? true) }));
  };

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-[960px] space-y-8 px-4 py-6 sm:px-6">
        {/* Header & Search */}
        <section>
          <div className="mb-4">
            <h1
              className="text-xl font-bold tracking-tight sm:text-2xl"
              style={{ color: 'var(--text-primary)' }}
            >
              知识图谱与教材目录
            </h1>
            <p className="mt-1 text-sm" style={{ color: 'var(--text-secondary)' }}>
              检索学科概念的前置知识链与高频易错点，或按学段浏览教材知识点一键发起讲解。
            </p>
          </div>

          <form onSubmit={(e) => void handleSearch(e)} className="flex gap-2">
            <div
              className="flex flex-1 items-center gap-2 rounded-[var(--radius-md)] border px-3.5 py-2 focus-within:border-[var(--accent-primary)]"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-default)',
              }}
            >
              <Search className="h-4 w-4 shrink-0" style={{ color: 'var(--text-tertiary)' }} />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="输入知识点名称，如：导数、牛顿第二定律、氧化还原反应…"
                aria-label="搜索知识图谱实体"
                className="w-full border-0 bg-transparent text-sm outline-none placeholder:text-[var(--text-tertiary)]"
                style={{ color: 'var(--text-primary)' }}
              />
            </div>
            <button
              type="submit"
              disabled={searchStatus === 'loading'}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-[var(--radius-md)] px-4 py-2 text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
              style={{
                backgroundColor: 'var(--accent-primary)',
                color: 'var(--text-on-accent)',
              }}
            >
              {searchStatus === 'loading' ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Search className="h-4 w-4" />
              )}
              <span>检索图谱</span>
            </button>
          </form>

          {/* Search results: Loading / Error / Empty / Cards */}
          {searchStatus === 'loading' ? (
            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              {[1, 2].map((n) => (
                <div
                  key={n}
                  className="h-32 animate-pulse rounded-[var(--radius-lg)] border"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-subtle)',
                  }}
                />
              ))}
            </div>
          ) : null}

          {searchStatus === 'error' ? (
            <div
              role="alert"
              className="mt-4 flex items-center justify-between gap-3 rounded-[var(--radius-md)] border px-4 py-3 text-sm"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                borderColor: 'var(--status-danger-border)',
                color: 'var(--status-danger)',
              }}
            >
              <span className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{searchError}</span>
              </span>
              <button
                type="button"
                onClick={() => void handleSearch()}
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

          {searchStatus === 'done' && searchResults.length === 0 ? (
            <div
              className="mt-4 rounded-[var(--radius-lg)] border px-5 py-8 text-center"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <GitBranch
                className="mx-auto mb-2 h-7 w-7"
                style={{ color: 'var(--text-tertiary)' }}
                strokeWidth={1.5}
              />
              <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
                未找到与「{query.trim()}」匹配的图谱实体
              </p>
              <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
                试试更简短的核心概念词，或直接点击下方按钮向助教提问。
              </p>
              <button
                type="button"
                onClick={() =>
                  onAskQuestion(`请结合教材系统讲解「${query.trim()}」的核心概念与常见题型。`)
                }
                className="mt-3 inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--accent-soft)]"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--accent-border)',
                  color: 'var(--accent-primary)',
                }}
              >
                <span>去对话直接提问</span>
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </div>
          ) : null}

          {searchStatus === 'done' && searchResults.length > 0 ? (
            <div className="mt-4 space-y-3">
              <div className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                命中 <strong className="tabular-nums">{searchResults.length}</strong> 个图谱实体
              </div>
              <div className="grid gap-3 md:grid-cols-2">
                {searchResults.map((item) => (
                  <article
                    key={item.entity.id || item.entity.name}
                    className="flex flex-col justify-between gap-3 rounded-[var(--radius-lg)] border p-4"
                    style={{
                      backgroundColor: 'var(--bg-elevated)',
                      borderColor: 'var(--border-subtle)',
                    }}
                  >
                    <div className="space-y-2.5">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <h3
                            className="text-[15px] font-semibold"
                            style={{ color: 'var(--text-primary)' }}
                          >
                            {item.entity.name}
                          </h3>
                          <div className="mt-1 flex flex-wrap gap-1.5 text-[11.5px]">
                            {item.entity.stage ? (
                              <span
                                className="rounded-[var(--radius-full)] border px-2 py-0.5"
                                style={{
                                  backgroundColor: 'var(--bg-surface)',
                                  borderColor: 'var(--border-subtle)',
                                  color: 'var(--text-secondary)',
                                }}
                              >
                                {item.entity.stage}
                              </span>
                            ) : null}
                            {item.entity.subject ? (
                              <span
                                className="rounded-[var(--radius-full)] border px-2 py-0.5"
                                style={{
                                  backgroundColor: 'var(--accent-soft)',
                                  borderColor: 'var(--accent-border)',
                                  color: 'var(--accent-primary)',
                                }}
                              >
                                {item.entity.subject}
                              </span>
                            ) : null}
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() =>
                            onAskQuestion(
                              `请详细讲解「${item.entity.name}」的核心定义、前置知识链以及典型易错点。`,
                            )
                          }
                          className="inline-flex shrink-0 items-center gap-1 rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors hover:bg-[var(--accent-soft)]"
                          style={{
                            backgroundColor: 'var(--bg-surface)',
                            borderColor: 'var(--accent-border)',
                            color: 'var(--accent-primary)',
                          }}
                        >
                          <span>去对话讲解</span>
                          <ArrowUpRight className="h-3.5 w-3.5" />
                        </button>
                      </div>

                      {item.entity.description ? (
                        <p className="text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                          {item.entity.description}
                        </p>
                      ) : null}

                      {item.prerequisites.length > 0 ? (
                        <div>
                          <div
                            className="mb-1 flex items-center gap-1 text-[11.5px] font-medium"
                            style={{ color: 'var(--text-tertiary)' }}
                          >
                            <Layers className="h-3 w-3" style={{ color: 'var(--accent-primary)' }} />
                            <span>前置知识</span>
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {item.prerequisites.map((pre) => (
                              <button
                                key={pre}
                                type="button"
                                onClick={() =>
                                  onAskQuestion(`请讲解前置知识点「${pre}」与「${item.entity.name}」的联系。`)
                                }
                                className="rounded-[var(--radius-full)] border px-2.5 py-0.5 text-xs transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)]"
                                style={{
                                  backgroundColor: 'var(--bg-surface)',
                                  borderColor: 'var(--border-subtle)',
                                  color: 'var(--text-primary)',
                                }}
                              >
                                {pre}
                              </button>
                            ))}
                          </div>
                        </div>
                      ) : null}

                      {item.common_mistakes.length > 0 ? (
                        <div>
                          <div
                            className="mb-1 flex items-center gap-1 text-[11.5px] font-medium"
                            style={{ color: 'var(--status-warning)' }}
                          >
                            <AlertTriangle className="h-3 w-3" />
                            <span>常见易错点</span>
                          </div>
                          <ul className="space-y-1">
                            {item.common_mistakes.map((m) => (
                              <li
                                key={m}
                                className="rounded-[var(--radius-xs)] border px-2.5 py-1 text-xs"
                                style={{
                                  backgroundColor: 'var(--status-warning-soft)',
                                  borderColor: 'var(--status-warning-border)',
                                  color: 'var(--text-primary)',
                                }}
                              >
                                {m}
                              </li>
                            ))}
                          </ul>
                        </div>
                      ) : null}
                    </div>
                  </article>
                ))}
              </div>
            </div>
          ) : null}
        </section>

        {/* Knowledge Tree Browser */}
        <section
          className="rounded-[var(--radius-lg)] border p-4 sm:p-5"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BookOpen
                className="h-4 w-4"
                style={{ color: 'var(--accent-primary)' }}
                strokeWidth={1.85}
              />
              <h2 className="text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
                教材知识点目录树
              </h2>
            </div>

            <button
              type="button"
              onClick={() => void loadTree()}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border px-2.5 py-1 text-xs transition-colors hover:bg-[var(--bg-surface-hover)]"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              <RefreshCw className="h-3 w-3" />
              <span>刷新目录</span>
            </button>
          </div>

          {treeStatus === 'loading' ? (
            <div className="space-y-2.5">
              {[1, 2, 3].map((n) => (
                <div
                  key={n}
                  className="h-14 animate-pulse rounded-[var(--radius-md)] border"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-subtle)',
                  }}
                />
              ))}
            </div>
          ) : treeStatus === 'error' ? (
            <div
              role="alert"
              className="flex items-center justify-between gap-3 rounded-[var(--radius-md)] border px-4 py-3 text-sm"
              style={{
                backgroundColor: 'var(--status-danger-soft)',
                borderColor: 'var(--status-danger-border)',
                color: 'var(--status-danger)',
              }}
            >
              <span>{treeError}</span>
              <button
                type="button"
                onClick={() => void loadTree()}
                className="rounded-[var(--radius-xs)] border px-2.5 py-1 text-xs font-medium"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--status-danger-border)',
                }}
              >
                重试
              </button>
            </div>
          ) : stages.length === 0 ? (
            <div className="py-10 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
              当前暂无已索引的教材知识树数据。
            </div>
          ) : (
            <div className="space-y-4">
              {/* Stage & Subject filter pills */}
              <div className="flex flex-wrap items-center gap-2">
                {['全部', ...stages].map((st) => {
                  const active = selectedStage === st;
                  return (
                    <button
                      key={st}
                      type="button"
                      onClick={() => {
                        setSelectedStage(st);
                        setSelectedSubject('全部');
                      }}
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
                      {st}
                    </button>
                  );
                })}
              </div>

              {availableSubjects.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1.5">
                  {['全部', ...availableSubjects].map((subj) => {
                    const active = selectedSubject === subj;
                    return (
                      <button
                        key={subj}
                        type="button"
                        onClick={() => setSelectedSubject(subj)}
                        className="rounded-[var(--radius-sm)] border px-2.5 py-1 text-xs transition-colors"
                        style={
                          active
                            ? {
                                backgroundColor: 'var(--bg-surface-active)',
                                borderColor: 'var(--border-default)',
                                color: 'var(--text-primary)',
                                fontWeight: 600,
                              }
                            : {
                                backgroundColor: 'var(--bg-elevated)',
                                borderColor: 'var(--border-subtle)',
                                color: 'var(--text-secondary)',
                              }
                        }
                      >
                        {subj}
                      </button>
                    );
                  })}
                </div>
              ) : null}

              {/* Collapsible Stage-Subject groups */}
              <div className="space-y-2.5">
                {filteredEntries.map(({ stage, subject, topics }) => {
                  const key = `${stage}-${subject}`;
                  const isOpen = expandedNodes[key] ?? true;
                  return (
                    <div
                      key={key}
                      className="overflow-hidden rounded-[var(--radius-md)] border"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => toggleNode(key)}
                        aria-expanded={isOpen}
                        className="flex w-full items-center justify-between px-3.5 py-2.5 text-left transition-colors hover:bg-[var(--bg-surface-hover)]"
                      >
                        <div className="flex items-center gap-2">
                          {isOpen ? (
                            <ChevronDown className="h-4 w-4" style={{ color: 'var(--text-tertiary)' }} />
                          ) : (
                            <ChevronRight className="h-4 w-4" style={{ color: 'var(--text-tertiary)' }} />
                          )}
                          <span className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                            {stage} · {subject}
                          </span>
                        </div>
                        <span
                          className="text-xs tabular-nums"
                          style={{ color: 'var(--text-tertiary)' }}
                        >
                          {topics.length} 个知识点
                        </span>
                      </button>

                      {isOpen ? (
                        <div
                          className="flex flex-wrap gap-2 border-t px-3.5 py-3"
                          style={{ borderColor: 'var(--border-subtle)' }}
                        >
                          {topics.map((topic) => (
                            <button
                              key={topic}
                              type="button"
                              onClick={() =>
                                onAskQuestion(
                                  `请为我系统讲解${stage}${subject}的「${topic}」，包含核心概念、典型例题与易错点。`,
                                )
                              }
                              className="group inline-flex items-center gap-1 rounded-[var(--radius-full)] border px-3 py-1 text-xs transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)]"
                              style={{
                                backgroundColor: 'var(--bg-surface)',
                                borderColor: 'var(--border-subtle)',
                                color: 'var(--text-primary)',
                              }}
                            >
                              <span>{topic}</span>
                              <ArrowUpRight
                                className="h-3 w-3 opacity-60 group-hover:opacity-100"
                                style={{ color: 'var(--accent-primary)' }}
                              />
                            </button>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
