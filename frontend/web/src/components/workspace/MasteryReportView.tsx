import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowDownUp,
  ArrowUpRight,
  CheckCircle2,
  GraduationCap,
  RefreshCw,
  RotateCcw,
  Target,
} from 'lucide-react';
import { api } from '../../api/endpoints';
import type { ErrorHistoryItem, MasteryEntry } from '../../types/api';

interface MasteryReportViewProps {
  onAskQuestion: (prompt: string) => void;
}

export function MasteryReportView({ onAskQuestion }: MasteryReportViewProps) {
  const [knowledge, setKnowledge] = useState<Record<string, MasteryEntry>>({});
  const [errors, setErrors] = useState<ErrorHistoryItem[]>([]);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [updatingKp, setUpdatingKp] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setStatus('loading');
    setErrorMsg(null);
    try {
      const [masteryRes, errorRes] = await Promise.all([
        api.mastery(),
        api.errorHistory(),
      ]);
      setKnowledge(masteryRes.knowledge || {});
      setErrors(errorRes.errors || []);
      setStatus('ready');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '加载学情报告失败');
      setStatus('error');
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const masteryItems = useMemo(() => {
    const list = Object.entries(knowledge).map(([kp, entry]) => ({
      knowledgePoint: kp,
      pKnow: typeof entry?.p_know === 'number' ? entry.p_know : 0,
      mastery: entry?.mastery || '',
    }));
    list.sort((a, b) => (sortAsc ? a.pKnow - b.pKnow : b.pKnow - a.pKnow));
    return list;
  }, [knowledge, sortAsc]);

  const kpi = useMemo(() => {
    const total = masteryItems.length;
    const avg =
      total > 0
        ? masteryItems.reduce((acc, item) => acc + item.pKnow, 0) / total
        : 0;
    const weakCount = masteryItems.filter((item) => item.pKnow < 0.5).length;
    return {
      total,
      avgPct: Math.round(avg * 100),
      weakOrErrorCount: weakCount + errors.length,
      weakCount,
    };
  }, [masteryItems, errors.length]);

  const handleRecord = async (kp: string, correct: boolean) => {
    setUpdatingKp(kp);
    try {
      await api.recordAnswer({ knowledge_point: kp, correct });
      const masteryRes = await api.mastery();
      setKnowledge(masteryRes.knowledge || {});
    } catch {
      // Keep existing state if request fails
    } finally {
      setUpdatingKp(null);
    }
  };

  const getScoreTheme = (p: number) => {
    if (p >= 0.8) {
      return {
        color: 'var(--status-success)',
        bg: 'var(--status-success-soft)',
        border: 'var(--status-success-border)',
        label: '已掌握',
      };
    }
    if (p >= 0.5) {
      return {
        color: 'var(--status-warning)',
        bg: 'var(--status-warning-soft)',
        border: 'var(--status-warning-border)',
        label: '巩固中',
      };
    }
    return {
      color: 'var(--status-danger)',
      bg: 'var(--status-danger-soft)',
      border: 'var(--status-danger-border)',
      label: '薄弱项',
    };
  };

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-[960px] space-y-6 px-4 py-6 sm:px-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1
              className="text-xl font-bold tracking-tight sm:text-2xl"
              style={{ color: 'var(--text-primary)' }}
            >
              学习报告与错题本
            </h1>
            <p className="mt-1 text-sm" style={{ color: 'var(--text-secondary)' }}>
              基于 BKT 知识追踪动态评估各知识点掌握度，随时巩固薄弱错题。
            </p>
          </div>
          <button
            type="button"
            onClick={() => void loadData()}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>刷新数据</span>
          </button>
        </div>

        {/* Loading skeleton */}
        {status === 'loading' ? (
          <div className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-3">
              {[1, 2, 3].map((n) => (
                <div
                  key={n}
                  className="h-24 animate-pulse rounded-[var(--radius-lg)] border"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-subtle)',
                  }}
                />
              ))}
            </div>
            <div
              className="h-56 animate-pulse rounded-[var(--radius-lg)] border"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            />
          </div>
        ) : null}

        {/* Error state */}
        {status === 'error' ? (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 rounded-[var(--radius-lg)] border px-4 py-4 text-sm"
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
              onClick={() => void loadData()}
              className="rounded-[var(--radius-sm)] border px-3 py-1 text-xs font-medium"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--status-danger-border)',
              }}
            >
              重试
            </button>
          </div>
        ) : null}

        {/* Ready content */}
        {status === 'ready' ? (
          <>
            {/* 3 KPI Summary Cards */}
            <section className="grid gap-3 sm:grid-cols-3" aria-label="学情核心指标">
              <div
                className="rounded-[var(--radius-lg)] border p-4"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <div className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                  已追踪知识点
                </div>
                <div
                  className="mt-2 text-2xl font-bold tabular-nums"
                  style={{ color: 'var(--text-primary)' }}
                >
                  {kpi.total}
                </div>
              </div>

              <div
                className="rounded-[var(--radius-lg)] border p-4"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <div className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                  平均掌握度
                </div>
                <div
                  className="mt-2 text-2xl font-bold tabular-nums"
                  style={{ color: 'var(--accent-primary)' }}
                >
                  {kpi.avgPct}%
                </div>
              </div>

              <div
                className="rounded-[var(--radius-lg)] border p-4"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <div className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                  薄弱点 / 错题记录
                </div>
                <div
                  className="mt-2 flex items-baseline gap-2 text-2xl font-bold tabular-nums"
                  style={{
                    color:
                      kpi.weakOrErrorCount > 0
                        ? 'var(--status-warning)'
                        : 'var(--status-success)',
                  }}
                >
                  <span>{kpi.weakCount}</span>
                  <span className="text-xs font-normal" style={{ color: 'var(--text-tertiary)' }}>
                    薄弱 · {errors.length} 条错题
                  </span>
                </div>
              </div>
            </section>

            {/* Mastery List */}
            <section
              className="rounded-[var(--radius-lg)] border p-4 sm:p-5"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Target
                    className="h-4 w-4"
                    style={{ color: 'var(--accent-primary)' }}
                    strokeWidth={1.85}
                  />
                  <h2 className="text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
                    知识点掌握度追踪
                  </h2>
                </div>

                {masteryItems.length > 1 ? (
                  <button
                    type="button"
                    onClick={() => setSortAsc((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border px-2.5 py-1 text-xs font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
                    style={{
                      backgroundColor: 'var(--bg-elevated)',
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <ArrowDownUp className="h-3.5 w-3.5" />
                    <span>{sortAsc ? '薄弱优先（升序）' : '熟练优先（降序）'}</span>
                  </button>
                ) : null}
              </div>

              {masteryItems.length === 0 ? (
                <div className="py-10 text-center">
                  <GraduationCap
                    className="mx-auto mb-2.5 h-8 w-8"
                    style={{ color: 'var(--text-tertiary)' }}
                    strokeWidth={1.5}
                  />
                  <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
                    尚无知识掌握度记录
                  </p>
                  <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
                    在智能问答中提交错题诊断或标记掌握情况后，这里会自动绘制你的知识雷达。
                  </p>
                </div>
              ) : (
                <ul className="space-y-2.5">
                  {masteryItems.map((item) => {
                    const theme = getScoreTheme(item.pKnow);
                    const pct = Math.round(item.pKnow * 100);
                    const busy = updatingKp === item.knowledgePoint;

                    return (
                      <li
                        key={item.knowledgePoint}
                        className="rounded-[var(--radius-md)] border p-3.5"
                        style={{
                          backgroundColor: 'var(--bg-elevated)',
                          borderColor: 'var(--border-subtle)',
                        }}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span
                              className="text-sm font-semibold"
                              style={{ color: 'var(--text-primary)' }}
                            >
                              {item.knowledgePoint}
                            </span>
                            <span
                              className="rounded-[var(--radius-full)] border px-2 py-0.5 text-[11px] font-medium"
                              style={{
                                backgroundColor: theme.bg,
                                borderColor: theme.border,
                                color: theme.color,
                              }}
                            >
                              {item.mastery || theme.label}
                            </span>
                          </div>

                          <div className="flex items-center gap-1.5">
                            <span
                              className="mr-1 text-sm font-semibold tabular-nums"
                              style={{ color: theme.color }}
                            >
                              {pct}%
                            </span>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => void handleRecord(item.knowledgePoint, true)}
                              className="inline-flex items-center gap-1 rounded-[var(--radius-xs)] border px-2 py-1 text-xs font-medium transition-colors hover:bg-[var(--status-success-soft)] disabled:opacity-50"
                              style={{
                                backgroundColor: 'var(--bg-surface)',
                                borderColor: 'var(--border-subtle)',
                                color: 'var(--status-success)',
                              }}
                            >
                              <CheckCircle2 className="h-3 w-3" />
                              <span>标记掌握</span>
                            </button>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => void handleRecord(item.knowledgePoint, false)}
                              className="inline-flex items-center gap-1 rounded-[var(--radius-xs)] border px-2 py-1 text-xs font-medium transition-colors hover:bg-[var(--status-warning-soft)] disabled:opacity-50"
                              style={{
                                backgroundColor: 'var(--bg-surface)',
                                borderColor: 'var(--border-subtle)',
                                color: 'var(--status-warning)',
                              }}
                            >
                              <RotateCcw className="h-3 w-3" />
                              <span>仍需复习</span>
                            </button>
                          </div>
                        </div>

                        <div
                          className="mt-2.5 h-2 w-full overflow-hidden rounded-[var(--radius-full)]"
                          style={{ backgroundColor: 'var(--bg-surface-active)' }}
                        >
                          <div
                            className="h-full rounded-[var(--radius-full)] transition-all"
                            style={{
                              width: `${Math.min(100, Math.max(0, pct))}%`,
                              backgroundColor: theme.color,
                            }}
                          />
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>

            {/* Error History Notebook */}
            <section
              className="rounded-[var(--radius-lg)] border p-4 sm:p-5"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="mb-4 flex items-center gap-2">
                <AlertTriangle
                  className="h-4 w-4"
                  style={{ color: 'var(--status-warning)' }}
                  strokeWidth={1.85}
                />
                <h2 className="text-base font-semibold" style={{ color: 'var(--text-primary)' }}>
                  历史错题本
                </h2>
              </div>

              {errors.length === 0 ? (
                <div className="py-10 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
                  暂无错题档案。遇到拿不准的题目，在对话中输入题目与你的作答即可自动归档。
                </div>
              ) : (
                <div className="space-y-3">
                  {errors.map((errItem, idx) => (
                    <article
                      key={`${errItem.knowledge_point}-${idx}`}
                      className="rounded-[var(--radius-md)] border p-4"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                      }}
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5 text-xs">
                          <span
                            className="rounded-[var(--radius-full)] border px-2.5 py-0.5 font-medium"
                            style={{
                              backgroundColor: 'var(--status-warning-soft)',
                              borderColor: 'var(--status-warning-border)',
                              color: 'var(--status-warning)',
                            }}
                          >
                            {errItem.error_type || '错因记录'}
                          </span>
                          {errItem.knowledge_point ? (
                            <span
                              className="rounded-[var(--radius-full)] border px-2.5 py-0.5 font-medium"
                              style={{
                                backgroundColor: 'var(--accent-soft)',
                                borderColor: 'var(--accent-border)',
                                color: 'var(--accent-primary)',
                              }}
                            >
                              {errItem.knowledge_point}
                            </span>
                          ) : null}
                        </div>

                        <button
                          type="button"
                          onClick={() =>
                            onAskQuestion(
                              `请帮我重新梳理并巩固这道错题（知识点：${errItem.knowledge_point || '综合'}）：\n${errItem.question}`,
                            )
                          }
                          className="inline-flex items-center gap-1 rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors hover:bg-[var(--accent-soft)]"
                          style={{
                            backgroundColor: 'var(--bg-surface)',
                            borderColor: 'var(--accent-border)',
                            color: 'var(--accent-primary)',
                          }}
                        >
                          <span>重新提问巩固</span>
                          <ArrowUpRight className="h-3.5 w-3.5" />
                        </button>
                      </div>

                      <p
                        className="mt-2.5 text-sm leading-relaxed"
                        style={{ color: 'var(--text-primary)' }}
                      >
                        {errItem.question}
                      </p>

                      {(errItem.student_answer || errItem.hint || errItem.feedback) ? (
                        <div
                          className="mt-2.5 space-y-1 border-t pt-2.5 text-xs"
                          style={{
                            borderColor: 'var(--border-subtle)',
                            color: 'var(--text-secondary)',
                          }}
                        >
                          {errItem.student_answer ? (
                            <div>当时作答：{errItem.student_answer}</div>
                          ) : null}
                          {errItem.hint ? <div>巩固建议：{errItem.hint}</div> : null}
                          {errItem.feedback ? <div>诊断说明：{errItem.feedback}</div> : null}
                        </div>
                      ) : null}
                    </article>
                  ))}
                </div>
              )}
            </section>
          </>
        ) : null}
      </div>
    </div>
  );
}
