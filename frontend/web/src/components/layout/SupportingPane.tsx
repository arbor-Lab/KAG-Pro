import { BookOpen, GitBranch, ShieldCheck, X } from 'lucide-react';
import type { ChatMessage, SupportingPaneTab } from '../../types/chat';
import { KnowledgeGraphTab } from '../inspector/KnowledgeGraphTab';
import { SourceEvidenceTab } from '../inspector/SourceEvidenceTab';
import { VerificationTab } from '../inspector/VerificationTab';

interface SupportingPaneProps {
  open: boolean;
  activeTab: SupportingPaneTab;
  message: ChatMessage | null;
  highlightedSourceIndex: number | null;
  onChangeTab: (tab: SupportingPaneTab) => void;
  onClose: () => void;
  onAskEntity: (entityName: string) => void;
}

const TABS: Array<{
  id: SupportingPaneTab;
  label: string;
  icon: typeof BookOpen;
}> = [
  { id: 'sources', label: '教材溯源', icon: BookOpen },
  { id: 'kg', label: '知识图谱', icon: GitBranch },
  { id: 'verification', label: '事实核验', icon: ShieldCheck },
];

export function SupportingPane({
  open,
  activeTab,
  message,
  highlightedSourceIndex,
  onChangeTab,
  onClose,
  onAskEntity,
}: SupportingPaneProps) {
  if (!open) return null;

  const paneContent = (
    <div
      className="flex h-full flex-col"
      style={{ backgroundColor: 'var(--bg-surface)' }}
    >
      {/* Header */}
      <div
        className="flex items-center justify-between border-b px-4 py-3"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div className="flex items-center gap-1" role="tablist" aria-label="溯源与核验面板">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                onClick={() => onChangeTab(tab.id)}
                className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 py-1.5 text-[13px] font-medium transition-colors"
                style={
                  isActive
                    ? {
                        backgroundColor: 'var(--bg-elevated)',
                        color: 'var(--accent-primary)',
                        boxShadow: 'var(--shadow-xs)',
                      }
                    : {
                        color: 'var(--text-secondary)',
                      }
                }
              >
                <Icon className="h-3.5 w-3.5" strokeWidth={1.8} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="关闭辅助面板"
          className="inline-flex h-7 w-7 items-center justify-center rounded-[var(--radius-sm)] transition-colors hover:bg-[var(--bg-surface-hover)]"
          style={{ color: 'var(--text-secondary)' }}
        >
          <X className="h-4 w-4" strokeWidth={1.85} />
        </button>
      </div>

      {/* Tab body — strictly solid surface, no blur */}
      <div className="min-h-0 flex-1 overflow-y-auto">
        {activeTab === 'sources' ? (
          <SourceEvidenceTab
            sources={message?.sources}
            highlightedIndex={highlightedSourceIndex}
            sourceContext={
              message
                ? {
                    stage: message.stage,
                    analysis: message.analysis,
                    kgEnrichment: message.kgEnrichment,
                    kpId: message.guidedState?.kp_id,
                  }
                : undefined
            }
          />
        ) : null}
        {activeTab === 'kg' ? (
          <KnowledgeGraphTab
            enrichment={message?.kgEnrichment}
            onAskEntity={onAskEntity}
          />
        ) : null}
        {activeTab === 'verification' ? (
          <VerificationTab
            verification={message?.verification}
            timings={message?.timings}
          />
        ) : null}
      </div>
    </div>
  );

  return (
    <>
      {/* Large+ (>= 1280px) docked Supporting Pane */}
      <aside
        aria-label="辅助检查面板"
        className="hidden h-full shrink-0 border-l xl:block"
        style={{
          width: 'var(--supporting-pane-width)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        {paneContent}
      </aside>

      {/* Medium & Expanded (640px – 1279px) slide-over drawer */}
      <div className="fixed inset-0 z-40 hidden sm:block xl:hidden">
        <div
          className="glass-backdrop absolute inset-0"
          onClick={onClose}
          aria-hidden="true"
        />
        <aside
          aria-label="辅助检查面板"
          className="absolute top-0 right-0 h-full max-w-full border-l"
          style={{
            width: 'var(--supporting-pane-width)',
            borderColor: 'var(--border-subtle)',
            boxShadow: 'var(--shadow-drawer)',
          }}
        >
          {paneContent}
        </aside>
      </div>

      {/* Compact (< 640px) Bottom Sheet */}
      <div className="fixed inset-0 z-40 sm:hidden">
        <div
          className="glass-backdrop absolute inset-0"
          onClick={onClose}
          aria-hidden="true"
        />
        <aside
          aria-label="辅助检查面板"
          className="absolute right-0 bottom-0 left-0 flex h-[78vh] flex-col overflow-hidden rounded-t-[var(--radius-xl)] border-t"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-default)',
            boxShadow: 'var(--shadow-sheet)',
          }}
        >
          <div className="flex justify-center py-2">
            <span
              className="h-1 w-10 rounded-[var(--radius-full)]"
              style={{ backgroundColor: 'var(--border-strong)' }}
              aria-hidden="true"
            />
          </div>
          <div className="min-h-0 flex-1">{paneContent}</div>
        </aside>
      </div>
    </>
  );
}
