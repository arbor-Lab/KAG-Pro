import { BookOpen, Menu, PanelRightClose, PanelRightOpen } from 'lucide-react';
import { useChatStore } from '../../stores/chatStore';
import { useUiStore } from '../../stores/uiStore';
import type { ChatMessage, WorkspaceView } from '../../types/chat';

const VIEW_TITLES: Record<WorkspaceView, string> = {
  chat: '智能问答',
  'knowledge-graph': '知识图谱检索',
  mastery: '学情与错题本',
  'papers-favorites': '智能组卷与收藏',
};

interface TopBarProps {
  latestInspectableMessage: ChatMessage | null;
}

export function TopBar({ latestInspectableMessage }: TopBarProps) {
  const sessions = useChatStore((s) => s.sessions);
  const activeSessionId = useChatStore((s) => s.activeSessionId);

  const activeView = useUiStore((s) => s.activeView);
  const setMobileSidebarOpen = useUiStore((s) => s.setMobileSidebarOpen);
  const supportingPaneOpen = useUiStore((s) => s.supportingPaneOpen);
  const openSupportingPane = useUiStore((s) => s.openSupportingPane);
  const closeSupportingPane = useUiStore((s) => s.closeSupportingPane);

  const activeSession = sessions.find((s) => s.id === activeSessionId);
  const title =
    activeView === 'chat'
      ? activeSession?.title || '新对话'
      : VIEW_TITLES[activeView];

  const handleTogglePane = () => {
    if (supportingPaneOpen) {
      closeSupportingPane();
    } else if (latestInspectableMessage) {
      openSupportingPane(latestInspectableMessage.id, 'sources', null);
    }
  };

  return (
    <header
      className="glass-topbar sticky top-0 z-20 flex h-[var(--topbar-height)] shrink-0 items-center justify-between border-b px-3 sm:px-5"
      style={{ borderColor: 'var(--border-subtle)' }}
    >
      <div className="flex min-w-0 items-center gap-2.5">
        <button
          type="button"
          onClick={() => setMobileSidebarOpen(true)}
          aria-label="打开导航菜单"
          className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-sm)] transition-colors hover:bg-[var(--bg-surface-hover)] sm:hidden"
          style={{ color: 'var(--text-secondary)' }}
        >
          <Menu className="h-4 w-4" strokeWidth={1.9} />
        </button>

        <h2
          className="truncate text-[14.5px] font-semibold"
          style={{ color: 'var(--text-primary)' }}
        >
          {title}
        </h2>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        {activeView === 'chat' && latestInspectableMessage ? (
          <button
            type="button"
            onClick={handleTogglePane}
            aria-pressed={supportingPaneOpen}
            className="inline-flex items-center gap-1.5 rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-xs font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{
              backgroundColor: supportingPaneOpen
                ? 'var(--accent-soft)'
                : 'var(--bg-elevated)',
              borderColor: supportingPaneOpen
                ? 'var(--accent-border)'
                : 'var(--border-subtle)',
              color: supportingPaneOpen
                ? 'var(--accent-primary)'
                : 'var(--text-secondary)',
            }}
          >
            {supportingPaneOpen ? (
              <PanelRightClose className="h-3.5 w-3.5" strokeWidth={1.75} />
            ) : (
              <PanelRightOpen className="h-3.5 w-3.5" strokeWidth={1.75} />
            )}
            <span className="hidden sm:inline">溯源与核验</span>
            <BookOpen className="h-3.5 w-3.5 sm:hidden" />
          </button>
        ) : null}
      </div>
    </header>
  );
}
