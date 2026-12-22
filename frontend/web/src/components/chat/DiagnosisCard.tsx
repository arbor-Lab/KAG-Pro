import { AlertTriangle, CheckCircle2, Lightbulb, RotateCcw, Target } from 'lucide-react';
import type { DiagnosisInfo } from '../../types/api';
import type { DiagnosisRecordStatus } from '../../types/chat';

interface DiagnosisCardProps {
  diagnosis: DiagnosisInfo;
  status?: DiagnosisRecordStatus;
  onRecordAnswer: (knowledgePoint: string, correct: boolean) => void;
}

export function DiagnosisCard({
  diagnosis,
  status = 'idle',
  onRecordAnswer,
}: DiagnosisCardProps) {
  const isSubmitting = status === 'submitting';
  const confidencePct = Math.round((diagnosis.confidence ?? 0) * 100);

  return (
    <section
      aria-label="错题诊断分析"
      className="mt-3 overflow-hidden rounded-[var(--radius-lg)] border"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        borderColor: 'var(--border-default)',
      }}
    >
      {/* Card Header */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3"
        style={{
          backgroundColor: 'var(--status-warning-soft)',
          borderColor: 'var(--status-warning-border)',
        }}
      >
        <div className="flex items-center gap-2">
          <AlertTriangle
            className="h-4 w-4 shrink-0"
            style={{ color: 'var(--status-warning)' }}
            strokeWidth={1.9}
          />
          <span
            className="text-sm font-semibold"
            style={{ color: 'var(--status-warning)' }}
          >
            错题诊断 · {diagnosis.error_type || '概念偏差'}
          </span>
        </div>
        <div className="flex items-center gap-2 text-xs">
          {diagnosis.knowledge_point ? (
            <span
              className="inline-flex items-center gap-1 rounded-[var(--radius-full)] border px-2.5 py-0.5 font-medium"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-primary)',
              }}
            >
              <Target className="h-3 w-3" style={{ color: 'var(--accent-primary)' }} />
              {diagnosis.knowledge_point}
            </span>
          ) : null}
          {confidencePct > 0 ? (
            <span
              className="tabular-nums font-medium"
              style={{ color: 'var(--text-secondary)' }}
            >
              置信度 {confidencePct}%
            </span>
          ) : null}
        </div>
      </div>

      {/* Comparison */}
      <div className="grid gap-3 p-4 sm:grid-cols-2">
        <div
          className="rounded-[var(--radius-md)] border p-3"
          style={{
            backgroundColor: 'var(--status-danger-soft)',
            borderColor: 'var(--status-danger-border)',
          }}
        >
          <div
            className="mb-1 text-xs font-medium"
            style={{ color: 'var(--status-danger)' }}
          >
            你的作答
          </div>
          <div
            className="text-sm leading-relaxed"
            style={{ color: 'var(--text-primary)' }}
          >
            {diagnosis.student_answer || '—'}
          </div>
        </div>

        <div
          className="rounded-[var(--radius-md)] border p-3"
          style={{
            backgroundColor: 'var(--status-success-soft)',
            borderColor: 'var(--status-success-border)',
          }}
        >
          <div
            className="mb-1 text-xs font-medium"
            style={{ color: 'var(--status-success)' }}
          >
            参考答案
          </div>
          <div
            className="text-sm leading-relaxed"
            style={{ color: 'var(--text-primary)' }}
          >
            {diagnosis.correct_answer || '—'}
          </div>
        </div>
      </div>

      {/* Guided hint */}
      {diagnosis.hint ? (
        <div
          className="mx-4 mb-4 flex items-start gap-2.5 rounded-[var(--radius-md)] border px-3.5 py-2.5 text-[13.5px]"
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--text-primary)',
          }}
        >
          <Lightbulb
            className="mt-0.5 h-4 w-4 shrink-0"
            style={{ color: 'var(--accent-primary)' }}
            strokeWidth={1.75}
          />
          <div>
            <span className="font-medium" style={{ color: 'var(--accent-primary)' }}>
              思路引导：
            </span>
            <span>{diagnosis.hint}</span>
          </div>
        </div>
      ) : null}

      {/* Mastery recording action bar */}
      {diagnosis.knowledge_point ? (
        <div
          className="flex flex-wrap items-center justify-between gap-2 border-t px-4 py-3"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>
            {status === 'mastered'
              ? '已记录「已掌握」，知识掌握度已更新'
              : status === 'needs_review'
                ? '已标记「仍需巩固」，将优先安排同类复习'
                : status === 'error'
                  ? '记录失败，请稍后重试'
                  : '记录本次掌握情况，更新学习追踪档案：'}
          </span>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => onRecordAnswer(diagnosis.knowledge_point, true)}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--status-success-soft)]"
              style={{
                backgroundColor:
                  status === 'mastered'
                    ? 'var(--status-success-soft)'
                    : 'var(--bg-elevated)',
                borderColor:
                  status === 'mastered'
                    ? 'var(--status-success-border)'
                    : 'var(--border-default)',
                color: 'var(--status-success)',
              }}
            >
              <CheckCircle2 className="h-3.5 w-3.5" strokeWidth={1.9} />
              <span>记录已掌握</span>
            </button>
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => onRecordAnswer(diagnosis.knowledge_point, false)}
              className="inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--status-warning-soft)]"
              style={{
                backgroundColor:
                  status === 'needs_review'
                    ? 'var(--status-warning-soft)'
                    : 'var(--bg-elevated)',
                borderColor:
                  status === 'needs_review'
                    ? 'var(--status-warning-border)'
                    : 'var(--border-default)',
                color: 'var(--status-warning)',
              }}
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.9} />
              <span>仍需巩固</span>
            </button>
          </div>
        </div>
      ) : null}
    </section>
  );
}
