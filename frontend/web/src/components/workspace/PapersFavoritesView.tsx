import { useState } from 'react';
import { Bookmark, FileSpreadsheet, Sparkles } from 'lucide-react';
import { FavoritesPanel } from './FavoritesPanel';
import { PaperGeneratorPanel } from './PaperGeneratorPanel';

type SubTab = 'generate' | 'saved' | 'favorites';

const SUB_TABS: Array<{ id: SubTab; label: string; icon: typeof Sparkles }> = [
  { id: 'generate', label: '智能组卷', icon: Sparkles },
  { id: 'saved', label: '已保存试卷', icon: FileSpreadsheet },
  { id: 'favorites', label: '我的收藏', icon: Bookmark },
];

export function PapersFavoritesView() {
  const [subTab, setSubTab] = useState<SubTab>('generate');

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-[960px] space-y-6 px-4 py-6 sm:px-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1
              className="text-xl font-bold tracking-tight sm:text-2xl"
              style={{ color: 'var(--text-primary)' }}
            >
              智能组卷与收藏夹
            </h1>
            <p className="mt-1 text-sm" style={{ color: 'var(--text-secondary)' }}>
              按教材知识点与难度生成专项练习卷，统一管理已存试卷与对话精华收藏。
            </p>
          </div>

          <div
            role="tablist"
            aria-label="组卷与收藏分区"
            className="inline-flex items-center gap-1 rounded-[var(--radius-md)] border p-1"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            {SUB_TABS.map((tab) => {
              const Icon = tab.icon;
              const active = subTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setSubTab(tab.id)}
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-xs font-medium transition-colors"
                  style={
                    active
                      ? {
                          backgroundColor: 'var(--bg-elevated)',
                          color: 'var(--accent-primary)',
                          boxShadow: 'var(--shadow-xs)',
                        }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  <Icon className="h-3.5 w-3.5" strokeWidth={1.8} />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        {subTab === 'favorites' ? (
          <FavoritesPanel />
        ) : (
          <PaperGeneratorPanel
            mode={subTab}
            onSavedSuccess={() => {
              // Keep user on preview after saving; they can switch to Saved anytime
            }}
          />
        )}
      </div>
    </div>
  );
}
