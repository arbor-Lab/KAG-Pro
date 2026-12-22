import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  BookmarkCheck,
  Check,
  Eye,
  EyeOff,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from '../../api/endpoints';
import type {
  ExamPaper,
  KnowledgeTreeData,
  PaperSummary,
  QuestionTypeItem,
} from '../../types/api';
import { MarkdownRenderer } from '../chat/MarkdownRenderer';

const DIFFICULTIES = ['基础', '中等', '提高', '混合'] as const;
const QUESTION_TYPE_OPTIONS = ['选择题', '填空题', '简答题', '计算题'] as const;

interface PaperGeneratorPanelProps {
  mode: 'generate' | 'saved';
  onSavedSuccess?: () => void;
}

export function PaperGeneratorPanel({ mode, onSavedSuccess }: PaperGeneratorPanelProps) {
  // Knowledge tree for selector
  const [tree, setTree] = useState<KnowledgeTreeData>({});
  const [treeStatus, setTreeStatus] = useState<'loading' | 'ready' | 'error'>('loading');

  // Form state
  const [stage, setStage] = useState('');
  const [subject, setSubject] = useState('');
  const [selectedTopics, setSelectedTopics] = useState<string[]>([]);
  const [count, setCount] = useState(5);
  const [difficulty, setDifficulty] = useState<string>('中等');
  const [typeCounts, setTypeCounts] = useState<Record<string, number>>({
    选择题: 2,
    填空题: 2,
    简答题: 1,
    计算题: 0,
  });

  // Generation & preview state
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);
  const [activePaper, setActivePaper] = useState<ExamPaper | null>(null);
  const [showAnswers, setShowAnswers] = useState(true);
  const [saving, setSaving] = useState(false);
  const [savedFlag, setSavedFlag] = useState(false);

  // Saved papers state
  const [savedPapers, setSavedPapers] = useState<PaperSummary[]>([]);
  const [savedStatus, setSavedStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [savedError, setSavedError] = useState<string | null>(null);
  const [loadingPaperId, setLoadingPaperId] = useState<string | null>(null);

  const loadTree = useCallback(async () => {
    setTreeStatus('loading');
    try {
      const data = await api.knowledgeTree();
      setTree(data || {});
      const firstStage = Object.keys(data || {})[0] || '';
      const firstSubject = firstStage ? Object.keys(data[firstStage] || {})[0] || '' : '';
      const initialTopics =
        firstStage && firstSubject ? (data[firstStage][firstSubject] || []).slice(0, 2) : [];
      setStage((prev) => prev || firstStage);
      setSubject((prev) => prev || firstSubject);
      setSelectedTopics((prev) => (prev.length > 0 ? prev : initialTopics));
      setTreeStatus('ready');
    } catch {
      setTreeStatus('error');
    }
  }, []);

  const loadSavedPapers = useCallback(async () => {
    setSavedStatus('loading');
    setSavedError(null);
    try {
      const list = await api.listPapers();
      setSavedPapers(Array.isArray(list) ? list : []);
      setSavedStatus('ready');
    } catch (err) {
      setSavedError(err instanceof Error ? err.message : '加载已保存试卷失败');
      setSavedStatus('error');
    }
  }, []);

  useEffect(() => {
    void loadTree();
  }, [loadTree]);

  useEffect(() => {
    if (mode === 'saved') {
      void loadSavedPapers();
    }
  }, [mode, loadSavedPapers]);

  const stages = useMemo(() => Object.keys(tree), [tree]);
  const subjects = useMemo(() => (stage ? Object.keys(tree[stage] || {}) : []), [tree, stage]);
  const topics = useMemo(
    () => (stage && subject ? tree[stage]?.[subject] || [] : []),
    [tree, stage, subject],
  );

  const handleStageChange = (nextStage: string) => {
    setStage(nextStage);
    const nextSubjects = Object.keys(tree[nextStage] || {});
    const nextSubject = nextSubjects[0] || '';
    setSubject(nextSubject);
    setSelectedTopics(nextSubject ? (tree[nextStage][nextSubject] || []).slice(0, 2) : []);
  };

  const handleSubjectChange = (nextSubject: string) => {
    setSubject(nextSubject);
    setSelectedTopics(stage ? (tree[stage]?.[nextSubject] || []).slice(0, 2) : []);
  };

  const toggleTopic = (topic: string) => {
    setSelectedTopics((prev) =>
      prev.includes(topic) ? prev.filter((t) => t !== topic) : [...prev, topic],
    );
  };

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!stage || !subject || selectedTopics.length === 0) {
      setGenError('请至少选择学段、学科和 1 个知识点');
      return;
    }

    const questionTypes: QuestionTypeItem[] = Object.entries(typeCounts)
      .filter(([, cnt]) => cnt > 0)
      .map(([type, cnt]) => ({ type, count: cnt }));

    const effectiveCount =
      questionTypes.length > 0
        ? questionTypes.reduce((sum, qt) => sum + qt.count, 0)
        : count;

    setGenerating(true);
    setGenError(null);
    setSavedFlag(false);
    try {
      const paper = await api.generatePaper({
        stage,
        subject,
        topics: selectedTopics,
        count: effectiveCount,
        difficulty,
        question_types: questionTypes,
      });
      setActivePaper(paper);
    } catch (err) {
      setGenError(err instanceof Error ? err.message : '生成试卷失败，请重试');
    } finally {
      setGenerating(false);
    }
  };

  const handleSavePaper = async () => {
    if (!activePaper || saving) return;
    setSaving(true);
    try {
      const saved = await api.savePaper(activePaper);
      setActivePaper(saved);
      setSavedFlag(true);
      onSavedSuccess?.();
    } catch (err) {
      setGenError(err instanceof Error ? err.message : '保存试卷失败');
    } finally {
      setSaving(false);
    }
  };

  const handleOpenSavedPaper = async (paperId: string) => {
    setLoadingPaperId(paperId);
    try {
      const full = await api.getPaper(paperId);
      setActivePaper(full);
      setSavedFlag(true);
    } catch (err) {
      setSavedError(err instanceof Error ? err.message : '加载试卷详情失败');
    } finally {
      setLoadingPaperId(null);
    }
  };

  const handleDeletePaper = async (paperId: string) => {
    try {
      await api.deletePaper(paperId);
      setSavedPapers((prev) => prev.filter((p) => p.id !== paperId));
      if (activePaper?.id === paperId) {
        setActivePaper(null);
      }
    } catch (err) {
      setSavedError(err instanceof Error ? err.message : '删除试卷失败');
    }
  };

  const renderPaperPreview = (paper: ExamPaper) => (
    <section
      aria-label="试卷预览"
      className="rounded-[var(--radius-lg)] border p-4 sm:p-5"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        borderColor: 'var(--border-default)',
      }}
    >
      <div
        className="flex flex-wrap items-start justify-between gap-3 border-b pb-4"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div>
          <h3 className="text-base font-bold" style={{ color: 'var(--text-primary)' }}>
            {paper.title}
          </h3>
          <div
            className="mt-1 flex flex-wrap gap-2 text-xs tabular-nums"
            style={{ color: 'var(--text-secondary)' }}
          >
            <span>{paper.stage}</span>
            <span>·</span>
            <span>{paper.subject}</span>
            <span>·</span>
            <span>难度：{paper.difficulty}</span>
            <span>·</span>
            <span>共 {paper.questions?.length ?? paper.count} 题</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowAnswers((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            {showAnswers ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            <span>{showAnswers ? '隐藏答案解析' : '显示答案解析'}</span>
          </button>

          {mode === 'generate' ? (
            <button
              type="button"
              disabled={saving || savedFlag}
              onClick={() => void handleSavePaper()}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-md)] px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90 disabled:opacity-60"
              style={{
                backgroundColor: savedFlag
                  ? 'var(--status-success-soft)'
                  : 'var(--accent-primary)',
                color: savedFlag ? 'var(--status-success)' : 'var(--text-on-accent)',
              }}
            >
              {savedFlag ? (
                <>
                  <Check className="h-3.5 w-3.5" />
                  <span>已保存到试卷库</span>
                </>
              ) : (
                <>
                  <BookmarkCheck className="h-3.5 w-3.5" />
                  <span>{saving ? '保存中…' : '保存到试卷库'}</span>
                </>
              )}
            </button>
          ) : null}
        </div>
      </div>

      <ol className="mt-4 space-y-5">
        {(paper.questions || []).map((q, idx) => (
          <li
            key={q.id ?? idx}
            className="rounded-[var(--radius-md)] border p-4"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
              <span
                className="inline-flex h-5 min-w-[20px] items-center justify-center rounded-[var(--radius-full)] px-1.5 font-semibold tabular-nums"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent-primary)',
                }}
              >
                {idx + 1}
              </span>
              <span
                className="rounded-[var(--radius-xs)] border px-2 py-0.5 font-medium"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                {q.type}
              </span>
              {q.difficulty ? (
                <span style={{ color: 'var(--text-tertiary)' }}>难度：{q.difficulty}</span>
              ) : null}
            </div>

            <MarkdownRenderer content={q.question} />

            {showAnswers ? (
              <div
                className="mt-3 space-y-2 border-t pt-3 text-sm"
                style={{ borderColor: 'var(--border-subtle)' }}
              >
                <div>
                  <span
                    className="text-xs font-semibold"
                    style={{ color: 'var(--status-success)' }}
                  >
                    参考答案：
                  </span>
                  <div className="mt-1">
                    <MarkdownRenderer content={q.answer || '—'} />
                  </div>
                </div>
                {q.analysis ? (
                  <div>
                    <span
                      className="text-xs font-semibold"
                      style={{ color: 'var(--accent-primary)' }}
                    >
                      题目解析：
                    </span>
                    <div className="mt-1">
                      <MarkdownRenderer content={q.analysis} />
                    </div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </li>
        ))}
      </ol>
    </section>
  );

  if (mode === 'saved') {
    return (
      <div className="space-y-5">
        <div className="flex items-center justify-between">
          <span className="text-xs tabular-nums" style={{ color: 'var(--text-secondary)' }}>
            共 {savedPapers.length} 份已保存试卷
          </span>
          <button
            type="button"
            onClick={() => void loadSavedPapers()}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border px-2.5 py-1 text-xs hover:bg-[var(--bg-surface-hover)]"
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

        {savedStatus === 'loading' ? (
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
        ) : savedStatus === 'error' ? (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 rounded-[var(--radius-md)] border px-4 py-3 text-sm"
            style={{
              backgroundColor: 'var(--status-danger-soft)',
              borderColor: 'var(--status-danger-border)',
              color: 'var(--status-danger)',
            }}
          >
            <span>{savedError}</span>
            <button
              type="button"
              onClick={() => void loadSavedPapers()}
              className="rounded-[var(--radius-xs)] border px-2.5 py-1 text-xs font-medium"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--status-danger-border)',
              }}
            >
              重试
            </button>
          </div>
        ) : savedPapers.length === 0 ? (
          <div
            className="rounded-[var(--radius-lg)] border py-12 text-center"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            <FileSpreadsheet
              className="mx-auto mb-2.5 h-8 w-8"
              style={{ color: 'var(--text-tertiary)' }}
              strokeWidth={1.5}
            />
            <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
              暂未保存任何试卷
            </p>
            <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
              前往「智能组卷」生成专项练习后点击保存，即可在这里随时查阅。
            </p>
          </div>
        ) : (
          <ul className="space-y-2.5">
            {savedPapers.map((item) => (
              <li
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-md)] border p-3.5"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor:
                    activePaper?.id === item.id
                      ? 'var(--accent-primary)'
                      : 'var(--border-subtle)',
                }}
              >
                <div className="min-w-0 flex-1">
                  <div
                    className="truncate text-sm font-semibold"
                    style={{ color: 'var(--text-primary)' }}
                  >
                    {item.title}
                  </div>
                  <div
                    className="mt-0.5 flex flex-wrap gap-2 text-xs tabular-nums"
                    style={{ color: 'var(--text-secondary)' }}
                  >
                    <span>{item.stage}</span>
                    <span>·</span>
                    <span>{item.subject}</span>
                    <span>·</span>
                    <span>{item.difficulty}</span>
                    <span>·</span>
                    <span>{item.count} 题</span>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={loadingPaperId === item.id}
                    onClick={() => void handleOpenSavedPaper(item.id)}
                    className="rounded-[var(--radius-sm)] border px-3 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--accent-soft)]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-primary)',
                    }}
                  >
                    {loadingPaperId === item.id ? '加载中…' : '查看试卷'}
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDeletePaper(item.id)}
                    aria-label={`删除试卷 ${item.title}`}
                    className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-sm)] border transition-colors hover:bg-[var(--status-danger-soft)] hover:text-[var(--status-danger)]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}

        {activePaper ? renderPaperPreview(activePaper) : null}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <form
        onSubmit={(e) => void handleGenerate(e)}
        className="space-y-5 rounded-[var(--radius-lg)] border p-4 sm:p-5"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        {treeStatus === 'loading' ? (
          <div className="h-28 animate-pulse rounded-[var(--radius-md)]" style={{ backgroundColor: 'var(--bg-elevated)' }} />
        ) : treeStatus === 'error' ? (
          <div
            role="alert"
            className="flex items-center justify-between rounded-[var(--radius-md)] border px-3.5 py-2.5 text-xs"
            style={{
              backgroundColor: 'var(--status-danger-soft)',
              borderColor: 'var(--status-danger-border)',
              color: 'var(--status-danger)',
            }}
          >
            <span>教材知识树加载失败，无法选择知识点</span>
            <button
              type="button"
              onClick={() => void loadTree()}
              className="rounded border px-2 py-0.5"
              style={{ borderColor: 'var(--status-danger-border)' }}
            >
              重试
            </button>
          </div>
        ) : (
          <>
            <div className="grid gap-4 sm:grid-cols-3">
              <label className="block space-y-1.5 text-xs">
                <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                  学段
                </span>
                <select
                  value={stage}
                  onChange={(e) => handleStageChange(e.target.value)}
                  className="w-full rounded-[var(--radius-md)] border px-3 py-2 text-sm outline-none focus:border-[var(--accent-primary)]"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                >
                  {stages.map((st) => (
                    <option key={st} value={st}>
                      {st}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                  学科
                </span>
                <select
                  value={subject}
                  onChange={(e) => handleSubjectChange(e.target.value)}
                  className="w-full rounded-[var(--radius-md)] border px-3 py-2 text-sm outline-none focus:border-[var(--accent-primary)]"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                >
                  {subjects.map((sub) => (
                    <option key={sub} value={sub}>
                      {sub}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                  难度偏好
                </span>
                <select
                  value={difficulty}
                  onChange={(e) => setDifficulty(e.target.value)}
                  className="w-full rounded-[var(--radius-md)] border px-3 py-2 text-sm outline-none focus:border-[var(--accent-primary)]"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                >
                  {DIFFICULTIES.map((diff) => (
                    <option key={diff} value={diff}>
                      {diff}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {/* Topics multi-select */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                  选择考察知识点（已选 <strong className="tabular-nums">{selectedTopics.length}</strong> 项）
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {topics.map((topic) => {
                  const selected = selectedTopics.includes(topic);
                  return (
                    <button
                      key={topic}
                      type="button"
                      onClick={() => toggleTopic(topic)}
                      aria-pressed={selected}
                      className="rounded-[var(--radius-full)] border px-3 py-1 text-xs font-medium transition-colors"
                      style={
                        selected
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
                      {topic}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Question types distribution & fallback total count */}
            <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-5">
              {QUESTION_TYPE_OPTIONS.map((qtype) => (
                <label
                  key={qtype}
                  className="flex flex-col gap-1 rounded-[var(--radius-md)] border p-2.5 text-xs"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-subtle)',
                  }}
                >
                  <span style={{ color: 'var(--text-secondary)' }}>{qtype}</span>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={typeCounts[qtype] ?? 0}
                    onChange={(e) =>
                      setTypeCounts((prev) => ({
                        ...prev,
                        [qtype]: Math.max(0, Math.min(10, Number(e.target.value) || 0)),
                      }))
                    }
                    className="w-full rounded-[var(--radius-xs)] border px-2 py-1 text-sm tabular-nums outline-none focus:border-[var(--accent-primary)]"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>
              ))}

              <label
                className="flex flex-col gap-1 rounded-[var(--radius-md)] border p-2.5 text-xs"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <span style={{ color: 'var(--text-secondary)' }}>不限题型总题数</span>
                <input
                  type="number"
                  min={1}
                  max={15}
                  value={count}
                  onChange={(e) =>
                    setCount(Math.max(1, Math.min(15, Number(e.target.value) || 5)))
                  }
                  className="w-full rounded-[var(--radius-xs)] border px-2 py-1 text-sm tabular-nums outline-none focus:border-[var(--accent-primary)]"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-subtle)',
                    color: 'var(--text-primary)',
                  }}
                />
              </label>
            </div>
          </>
        )}

        {genError ? (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-xs"
            style={{
              backgroundColor: 'var(--status-danger-soft)',
              borderColor: 'var(--status-danger-border)',
              color: 'var(--status-danger)',
            }}
          >
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{genError}</span>
          </div>
        ) : null}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={generating || treeStatus !== 'ready'}
            className="inline-flex items-center gap-2 rounded-[var(--radius-md)] px-4 py-2 text-sm font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
            style={{
              backgroundColor: 'var(--accent-primary)',
              color: 'var(--text-on-accent)',
            }}
          >
            {generating ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            <span>{generating ? '正在智能组卷…' : '一键生成专项试卷'}</span>
          </button>
        </div>
      </form>

      {activePaper ? renderPaperPreview(activePaper) : null}
    </div>
  );
}
