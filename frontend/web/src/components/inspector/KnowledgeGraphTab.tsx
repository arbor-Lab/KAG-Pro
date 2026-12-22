import { AlertTriangle, ArrowUpRight, GitBranch, Layers, Network } from 'lucide-react';
import type { KgEnrichment } from '../../types/api';

interface KnowledgeGraphTabProps {
  enrichment?: KgEnrichment;
  onAskEntity: (entityName: string) => void;
}

export function KnowledgeGraphTab({
  enrichment,
  onAskEntity,
}: KnowledgeGraphTabProps) {
  const prerequisites = enrichment?.prerequisites ?? [];
  const related = enrichment?.related ?? [];
  const mistakes = enrichment?.mistakes ?? [];

  const isEmpty =
    prerequisites.length === 0 && related.length === 0 && mistakes.length === 0;

  if (isEmpty) {
    return (
      <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
        <GitBranch
          className="mb-3 h-8 w-8"
          style={{ color: 'var(--text-tertiary)' }}
          strokeWidth={1.5}
        />
        <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
          未触发图谱关联实体
        </p>
        <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
          提问涉及具体学科概念时，此处将展示前置知识、图谱关联概念与高频易错点。
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-5 p-4">
      {/* Prerequisites */}
      {prerequisites.length > 0 ? (
        <section>
          <div className="mb-2.5 flex items-center gap-2">
            <Layers
              className="h-4 w-4"
              style={{ color: 'var(--accent-primary)' }}
              strokeWidth={1.75}
            />
            <h3
              className="text-[13px] font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              前置概念 ({prerequisites.length})
            </h3>
          </div>
          <div className="space-y-2">
            {prerequisites.map((item, idx) => (
              <button
                key={`${item.name}-${idx}`}
                type="button"
                onClick={() => onAskEntity(item.name)}
                className="group flex w-full items-center justify-between gap-2 rounded-[var(--radius-md)] border px-3 py-2.5 text-left transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)]"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                }}
              >
                <div className="min-w-0">
                  <div
                    className="truncate text-[13.5px] font-medium"
                    style={{ color: 'var(--text-primary)' }}
                  >
                    {item.name}
                  </div>
                  {item.for ? (
                    <div
                      className="mt-0.5 truncate text-[12px]"
                      style={{ color: 'var(--text-secondary)' }}
                    >
                      用于理解：{item.for}
                    </div>
                  ) : null}
                </div>
                <ArrowUpRight
                  className="h-4 w-4 shrink-0 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5"
                  style={{ color: 'var(--accent-primary)' }}
                />
              </button>
            ))}
          </div>
        </section>
      ) : null}

      {/* PPR Related concepts */}
      {related.length > 0 ? (
        <section>
          <div className="mb-2.5 flex items-center gap-2">
            <Network
              className="h-4 w-4"
              style={{ color: 'var(--accent-primary)' }}
              strokeWidth={1.75}
            />
            <h3
              className="text-[13px] font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              关联知识（点击追问）
            </h3>
          </div>
          <div className="flex flex-wrap gap-2">
            {related.map((item, idx) => (
              <button
                key={`${item.name}-${idx}`}
                type="button"
                onClick={() => onAskEntity(item.name)}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-full)] border px-3 py-1.5 text-xs font-medium transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--accent-soft)]"
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-primary)',
                }}
              >
                <span>{item.name}</span>
                {typeof item.ppr_score === 'number' ? (
                  <span
                    className="tabular-nums text-[11px]"
                    style={{ color: 'var(--text-tertiary)' }}
                  >
                    {(item.ppr_score * 100).toFixed(0)}%
                  </span>
                ) : null}
              </button>
            ))}
          </div>
        </section>
      ) : null}

      {/* Common mistakes */}
      {mistakes.length > 0 ? (
        <section>
          <div className="mb-2.5 flex items-center gap-2">
            <AlertTriangle
              className="h-4 w-4"
              style={{ color: 'var(--status-warning)' }}
              strokeWidth={1.75}
            />
            <h3
              className="text-[13px] font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              常见易错点 ({mistakes.length})
            </h3>
          </div>
          <ul className="space-y-2">
            {mistakes.map((item, idx) => (
              <li
                key={`${item.name}-${idx}`}
                className="rounded-[var(--radius-md)] border px-3 py-2.5"
                style={{
                  backgroundColor: 'var(--status-warning-soft)',
                  borderColor: 'var(--status-warning-border)',
                }}
              >
                <div
                  className="text-[13px] font-medium"
                  style={{ color: 'var(--text-primary)' }}
                >
                  {item.name}
                </div>
                {item.for ? (
                  <div
                    className="mt-0.5 text-xs"
                    style={{ color: 'var(--text-secondary)' }}
                  >
                    相关知识点：{item.for}
                  </div>
                ) : null}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}
