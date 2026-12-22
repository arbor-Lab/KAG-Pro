import { AlertCircle, CheckCircle2, Clock, ShieldAlert, ShieldCheck } from 'lucide-react';
import type { NormalizedVerification, PipelineTimings } from '../../types/api';
import { formatMs } from '../../utils/dateGroups';

interface VerificationTabProps {
  verification?: NormalizedVerification | null;
  timings?: PipelineTimings;
}

const TIMING_ROWS: Array<{ key: keyof PipelineTimings; label: string }> = [
  { key: 'analysis_ms', label: '学段与问题分析' },
  { key: 'retrieval_ms', label: '教材向量检索' },
  { key: 'kg_ms', label: '知识图谱增强' },
  { key: 'llm_ms', label: '讲解文本生成' },
  { key: 'verifier_ms', label: '教材事实核验' },
  { key: 'total_ms', label: '总计耗时' },
];

export function VerificationTab({
  verification,
  timings,
}: VerificationTabProps) {
  const hasTimings = Boolean(
    timings && Object.values(timings).some((v) => typeof v === 'number' && v > 0),
  );

  if (!verification && !hasTimings) {
    return (
      <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
        <ShieldCheck
          className="mb-3 h-8 w-8"
          style={{ color: 'var(--text-tertiary)' }}
          strokeWidth={1.5}
        />
        <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
          暂无核验与耗时记录
        </p>
        <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
          回答生成完成后，将在此展示教材一致度评分与分阶段耗时明细。
        </p>
      </div>
    );
  }

  const faithPct = verification ? Math.round(verification.faith_score * 100) : 0;
  const verdict = verification?.verdict ?? 'HIGH';

  const verdictTheme =
    verdict === 'HIGH'
      ? {
          color: 'var(--status-success)',
          bg: 'var(--status-success-soft)',
          border: 'var(--status-success-border)',
          label: '高可信（与教材一致）',
        }
      : verdict === 'MEDIUM'
        ? {
            color: 'var(--status-warning)',
            bg: 'var(--status-warning-soft)',
            border: 'var(--status-warning-border)',
            label: '中等可信（建议对照教材）',
          }
        : {
            color: 'var(--status-danger)',
            bg: 'var(--status-danger-soft)',
            border: 'var(--status-danger-border)',
            label: '低可信（存在存疑表述）',
          };

  return (
    <div className="space-y-5 p-4">
      {verification ? (
        <section
          className="rounded-[var(--radius-lg)] border p-4"
          style={{
            backgroundColor: 'var(--bg-elevated)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <div className="flex items-start justify-between gap-2">
            <div>
              <div
                className="text-xs font-medium"
                style={{ color: 'var(--text-secondary)' }}
              >
                教材一致度评分
              </div>
              <div
                className="mt-1 text-2xl font-bold tabular-nums"
                style={{ color: verdictTheme.color }}
              >
                {faithPct}%
              </div>
            </div>
            <span
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-full)] border px-2.5 py-1 text-xs font-medium"
              style={{
                backgroundColor: verdictTheme.bg,
                borderColor: verdictTheme.border,
                color: verdictTheme.color,
              }}
            >
              {verdict === 'LOW' ? (
                <ShieldAlert className="h-3.5 w-3.5" />
              ) : (
                <ShieldCheck className="h-3.5 w-3.5" />
              )}
              <span>{verdict}</span>
            </span>
          </div>

          <p
            className="mt-1.5 text-xs"
            style={{ color: 'var(--text-secondary)' }}
          >
            {verdictTheme.label}
          </p>

          {/* Progress meter */}
          <div
            className="mt-3 h-2 w-full overflow-hidden rounded-[var(--radius-full)]"
            style={{ backgroundColor: 'var(--bg-surface-active)' }}
          >
            <div
              className="h-full rounded-[var(--radius-full)] transition-all"
              style={{
                width: `${Math.min(100, Math.max(0, faithPct))}%`,
                backgroundColor: verdictTheme.color,
              }}
            />
          </div>

          {/* Claim counts */}
          <div className="mt-4 grid grid-cols-3 gap-2 text-center">
            <div
              className="rounded-[var(--radius-md)] border p-2.5"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div
                className="text-base font-semibold tabular-nums"
                style={{ color: 'var(--status-success)' }}
              >
                {verification.supported_count}
              </div>
              <div className="text-[11.5px]" style={{ color: 'var(--text-secondary)' }}>
                教材支持
              </div>
            </div>
            <div
              className="rounded-[var(--radius-md)] border p-2.5"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div
                className="text-base font-semibold tabular-nums"
                style={{ color: 'var(--status-danger)' }}
              >
                {verification.contradicted_count}
              </div>
              <div className="text-[11.5px]" style={{ color: 'var(--text-secondary)' }}>
                存在冲突
              </div>
            </div>
            <div
              className="rounded-[var(--radius-md)] border p-2.5"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div
                className="text-base font-semibold tabular-nums"
                style={{ color: 'var(--text-primary)' }}
              >
                {verification.total_claims}
              </div>
              <div className="text-[11.5px]" style={{ color: 'var(--text-secondary)' }}>
                总核验条数
              </div>
            </div>
          </div>

          {verification.revised ? (
            <div
              className="mt-3 flex items-start gap-2 rounded-[var(--radius-md)] border px-3 py-2 text-xs"
              style={{
                backgroundColor: 'var(--status-success-soft)',
                borderColor: 'var(--status-success-border)',
                color: 'var(--status-success)',
              }}
            >
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>
                初版回答可信度偏低
                {typeof verification.previous_faith_score === 'number'
                  ? `（${Math.round(verification.previous_faith_score * 100)}%）`
                  : ''}
                ，已依据教材原文自动重写修正。
              </span>
            </div>
          ) : null}

          {verification.details ? (
            <p
              className="mt-3 text-xs leading-relaxed"
              style={{ color: 'var(--text-secondary)' }}
            >
              {verification.details}
            </p>
          ) : null}

          {verification.contradicted_claims.length > 0 ? (
            <div className="mt-4">
              <div
                className="mb-2 flex items-center gap-1.5 text-xs font-semibold"
                style={{ color: 'var(--status-danger)' }}
              >
                <AlertCircle className="h-3.5 w-3.5" />
                <span>与教材冲突的表述</span>
              </div>
              <ul className="space-y-1.5">
                {verification.contradicted_claims.map((claim, idx) => (
                  <li
                    key={idx}
                    className="rounded-[var(--radius-sm)] border px-3 py-2 text-xs leading-relaxed"
                    style={{
                      backgroundColor: 'var(--status-danger-soft)',
                      borderColor: 'var(--status-danger-border)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    {claim}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>
      ) : null}

      {/* Timings breakdown */}
      {hasTimings && timings ? (
        <section
          className="rounded-[var(--radius-lg)] border p-4"
          style={{
            backgroundColor: 'var(--bg-elevated)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <div className="mb-3 flex items-center gap-2">
            <Clock
              className="h-4 w-4"
              style={{ color: 'var(--accent-primary)' }}
              strokeWidth={1.75}
            />
            <h3
              className="text-[13px] font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              各阶段耗时明细
            </h3>
          </div>

          <dl className="space-y-2">
            {TIMING_ROWS.map(({ key, label }) => {
              const value = timings[key];
              if (typeof value !== 'number') return null;
              const isTotal = key === 'total_ms';
              return (
                <div
                  key={key}
                  className={`flex items-center justify-between text-[13px] ${
                    isTotal ? 'border-t pt-2 font-semibold' : ''
                  }`}
                  style={{
                    borderColor: isTotal ? 'var(--border-subtle)' : undefined,
                  }}
                >
                  <dt
                    style={{
                      color: isTotal ? 'var(--text-primary)' : 'var(--text-secondary)',
                    }}
                  >
                    {label}
                  </dt>
                  <dd
                    className="font-mono text-xs tabular-nums"
                    style={{
                      color: isTotal ? 'var(--accent-primary)' : 'var(--text-primary)',
                    }}
                  >
                    {formatMs(value)}
                  </dd>
                </div>
              );
            })}
          </dl>
        </section>
      ) : null}
    </div>
  );
}
