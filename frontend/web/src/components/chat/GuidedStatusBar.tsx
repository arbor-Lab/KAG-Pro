import type { GuidedState } from '../../types/api';

interface GuidedStatusBarProps {
  guidedState: GuidedState;
  effectiveStuckCount?: number;
}

interface ActionMeta {
  label: string;
  step: 1 | 2 | 3;
}

function getActionMeta(action: string, fallbackFull: boolean): ActionMeta {
  if (fallbackFull || action === 'fallback_full') {
    return { label: '完整解析已解锁', step: 3 };
  }
  switch (action) {
    case 'probe':
      return { label: '摸底定位', step: 1 };
    case 'hint_first_step':
      return { label: '第一步提示', step: 2 };
    case 'advance':
      return { label: '思路推进', step: 2 };
    case 'evaluate_attempt':
      return { label: '分步诊断', step: 2 };
    default:
      return { label: '引导思考', step: 1 };
  }
}

/**
 * Low-key status & 3-dot progress bar for guided tutoring turns.
 * Uses restrained neutral styling so attention stays on the prose and question.
 */
export function GuidedStatusBar({
  guidedState,
  effectiveStuckCount,
}: GuidedStatusBarProps) {
  const stuckCount = effectiveStuckCount ?? guidedState.stuck_count ?? 0;
  const { label, step } = getActionMeta(
    guidedState.action,
    guidedState.fallback_full_explanation,
  );

  return (
    <div
      className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px]"
      style={{ color: 'var(--text-tertiary)' }}
      aria-label={`引导进度：${label}`}
    >
      <div className="inline-flex items-center gap-2">
        <span className="inline-flex items-center gap-1" aria-hidden="true">
          {[1, 2, 3].map((idx) => (
            <span
              key={idx}
              className="h-1.5 w-1.5 rounded-[var(--radius-full)]"
              style={{
                backgroundColor:
                  idx <= step ? 'var(--accent-primary)' : 'var(--border-default)',
                opacity: idx === step ? 1 : idx < step ? 0.55 : 0.7,
              }}
            />
          ))}
        </span>
        <span
          className="font-medium"
          style={{ color: 'var(--text-secondary)' }}
        >
          {label}
        </span>
      </div>

      {guidedState.kp_id ? (
        <span
          className="rounded-[var(--radius-full)] border px-2 py-0.5 text-[11.5px]"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-subtle)',
            color: 'var(--text-secondary)',
          }}
        >
          {guidedState.kp_id}
        </span>
      ) : null}

      {stuckCount === 1 && !guidedState.fallback_full_explanation ? (
        <span className="tabular-nums" style={{ color: 'var(--text-tertiary)' }}>
          轻提示 1/2
        </span>
      ) : null}
    </div>
  );
}
