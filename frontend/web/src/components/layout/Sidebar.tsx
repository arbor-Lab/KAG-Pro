import { useEffect, useState } from 'react';
import {
  BookMarked,
  BookOpen,
  Check,
  FileSpreadsheet,
  GitBranch,
  GraduationCap,
  MessageSquare,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  Settings,
  Sun,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '../../api/endpoints';
import { useApiConfigStatus } from '../../hooks/useApiConfigStatus';
import { useChatStore } from '../../stores/chatStore';
import { useUiStore } from '../../stores/uiStore';
import type { HealthV2Response } from '../../types/api';
import type { WorkspaceView } from '../../types/chat';
import { groupSessionsByTime } from '../../utils/dateGroups';

const NAV_VIEWS: Array<{
  id: WorkspaceView;
  label: string;
  icon: typeof MessageSquare;
}> = [
  { id: 'chat', label: '智能问答', icon: MessageSquare },
  { id: 'knowledge-graph', label: '知识图谱', icon: GitBranch },
  { id: 'mastery', label: '学情与错题本', icon: GraduationCap },
  { id: 'papers-favorites', label: '组卷与收藏', icon: FileSpreadsheet },
];

export function Sidebar() {
  const sessions = useChatStore((s) => s.sessions);
  const activeSessionId = useChatStore((s) => s.activeSessionId);
  const createSession = useChatStore((s) => s.createSession);
  const selectSession = useChatStore((s) => s.selectSession);
  const renameSession = useChatStore((s) => s.renameSession);
  const deleteSession = useChatStore((s) => s.deleteSession);

  const theme = useUiStore((s) => s.theme);
  const toggleTheme = useUiStore((s) => s.toggleTheme);
  const sidebarCollapsed = useUiStore((s) => s.sidebarCollapsed);
  const toggleSidebarCollapsed = useUiStore((s) => s.toggleSidebarCollapsed);
  const mobileSidebarOpen = useUiStore((s) => s.mobileSidebarOpen);
  const setMobileSidebarOpen = useUiStore((s) => s.setMobileSidebarOpen);
  const activeView = useUiStore((s) => s.activeView);
  const setActiveView = useUiStore((s) => s.setActiveView);
  const openSettings = useUiStore((s) => s.openSettings);
  const setServerHealth = useUiStore((s) => s.setServerHealth);
  const { needsApiKey } = useApiConfigStatus();

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState('');
  const [health, setHealth] = useState<HealthV2Response | null>(null);
  const [healthState, setHealthState] = useState<'loading' | 'ok' | 'offline'>('loading');

  useEffect(() => {
    let active = true;
    const fetchHealth = async () => {
      try {
        const res = await api.healthV2();
        if (!active) return;
        setHealth(res);
        setHealthState(res.status === 'ok' ? 'ok' : 'offline');
        setServerHealth({
          apiConfigured: res.api_configured !== false,
          editionRegion: res.edition_region,
        });
      } catch {
        if (!active) return;
        setHealthState('offline');
      }
    };
    void fetchHealth();
    return () => {
      active = false;
    };
  }, []);

  const groups = groupSessionsByTime(sessions);

  const handleNewChat = () => {
    createSession();
    setActiveView('chat');
    setMobileSidebarOpen(false);
  };

  const handleSelectSession = (id: string) => {
    selectSession(id);
    setActiveView('chat');
    setMobileSidebarOpen(false);
  };

  const startRename = (id: string, currentTitle: string) => {
    setEditingId(id);
    setEditTitle(currentTitle);
  };

  const commitRename = () => {
    if (editingId && editTitle.trim()) {
      renameSession(editingId, editTitle);
    }
    setEditingId(null);
    setEditTitle('');
  };

  const renderSidebarBody = (collapsed: boolean, isMobileDrawer: boolean) => (
    <div
      className="flex h-full flex-col border-r"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      {/* Top brand + collapse */}
      <div className="flex h-[var(--topbar-height)] items-center justify-between px-3">
        {!collapsed ? (
          <div className="flex items-center gap-2 overflow-hidden">
            <div
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[var(--radius-sm)]"
              style={{
                backgroundColor: 'var(--accent-primary)',
                color: 'var(--text-on-accent)',
              }}
            >
              <BookOpen className="h-4 w-4" strokeWidth={2} />
            </div>
            <span
              className="truncate text-[15px] font-bold tracking-tight"
              style={{ color: 'var(--text-primary)' }}
            >
              KAG-Pro
            </span>
          </div>
        ) : null}

        {isMobileDrawer ? (
          <button
            type="button"
            onClick={() => setMobileSidebarOpen(false)}
            aria-label="关闭侧边栏"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-sm)] transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{ color: 'var(--text-secondary)' }}
          >
            <X className="h-4 w-4" />
          </button>
        ) : (
          <button
            type="button"
            onClick={toggleSidebarCollapsed}
            aria-label={collapsed ? '展开侧边栏' : '折叠侧边栏'}
            title={collapsed ? '展开侧边栏' : '折叠侧边栏'}
            className={`inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-sm)] transition-colors hover:bg-[var(--bg-surface-hover)] ${
              collapsed ? 'mx-auto' : ''
            }`}
            style={{ color: 'var(--text-secondary)' }}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" strokeWidth={1.75} />
            ) : (
              <PanelLeftClose className="h-4 w-4" strokeWidth={1.75} />
            )}
          </button>
        )}
      </div>

      {/* Primary action: New Chat */}
      <div className="px-3 pb-3">
        <button
          type="button"
          onClick={handleNewChat}
          title="新建对话"
          className={`flex w-full items-center justify-center gap-2 rounded-[var(--radius-md)] border px-3 py-2 text-[13.5px] font-medium transition-colors hover:bg-[var(--accent-soft-hover)] ${
            collapsed ? 'px-0' : ''
          }`}
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent-primary)',
          }}
        >
          <Plus className="h-4 w-4 shrink-0" strokeWidth={2} />
          {!collapsed ? <span>新建对话</span> : null}
        </button>
      </div>

      {/* Session history list (hidden when collapsed rail) */}
      {!collapsed ? (
        <div className="min-h-0 flex-1 overflow-y-auto px-2.5">
          {groups.length === 0 ? (
            <div
              className="px-2.5 py-6 text-center text-xs"
              style={{ color: 'var(--text-tertiary)' }}
            >
              暂无历史对话，开始你的第一个问题吧
            </div>
          ) : (
            <div className="space-y-4 pb-3">
              {groups.map((group) => (
                <div key={group.label}>
                  <div
                    className="mb-1 px-2 text-[11.5px] font-medium"
                    style={{ color: 'var(--text-tertiary)' }}
                  >
                    {group.label}
                  </div>
                  <ul className="space-y-0.5">
                    {group.sessions.map((session) => {
                      const isActive =
                        activeView === 'chat' && session.id === activeSessionId;
                      const isEditing = editingId === session.id;

                      return (
                        <li key={session.id}>
                          {isEditing ? (
                            <div
                              className="flex items-center gap-1 rounded-[var(--radius-sm)] border px-2 py-1"
                              style={{
                                backgroundColor: 'var(--bg-elevated)',
                                borderColor: 'var(--accent-primary)',
                              }}
                            >
                              <input
                                type="text"
                                value={editTitle}
                                autoFocus
                                onChange={(e) => setEditTitle(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === 'Enter') commitRename();
                                  if (e.key === 'Escape') setEditingId(null);
                                }}
                                className="min-w-0 flex-1 border-0 bg-transparent text-[13px] outline-none"
                                aria-label="重命名对话"
                              />
                              <button
                                type="button"
                                onClick={commitRename}
                                aria-label="确认重命名"
                                className="p-0.5"
                                style={{ color: 'var(--status-success)' }}
                              >
                                <Check className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() => setEditingId(null)}
                                aria-label="取消重命名"
                                className="p-0.5"
                                style={{ color: 'var(--text-tertiary)' }}
                              >
                                <X className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          ) : (
                            <div
                              className="group flex items-center gap-1 rounded-[var(--radius-sm)] px-2 py-1.5 transition-colors hover:bg-[var(--bg-surface-hover)]"
                              style={
                                isActive
                                  ? {
                                      backgroundColor: 'var(--bg-surface-active)',
                                      color: 'var(--text-primary)',
                                    }
                                  : { color: 'var(--text-secondary)' }
                              }
                            >
                              <button
                                type="button"
                                onClick={() => handleSelectSession(session.id)}
                                className="min-w-0 flex-1 truncate text-left text-[13.5px]"
                                title={session.title}
                              >
                                {session.title}
                              </button>
                              <div className="flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100">
                                <button
                                  type="button"
                                  onClick={() => startRename(session.id, session.title)}
                                  aria-label="重命名对话"
                                  className="rounded p-1 hover:bg-[var(--bg-elevated)]"
                                  style={{ color: 'var(--text-tertiary)' }}
                                >
                                  <Pencil className="h-3 w-3" />
                                </button>
                                <button
                                  type="button"
                                  onClick={() => deleteSession(session.id)}
                                  aria-label="删除对话"
                                  className="rounded p-1 hover:bg-[var(--status-danger-soft)] hover:text-[var(--status-danger)]"
                                  style={{ color: 'var(--text-tertiary)' }}
                                >
                                  <Trash2 className="h-3 w-3" />
                                </button>
                              </div>
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : (
        <div className="flex-1" />
      )}

      {/* Workspace view switcher */}
      <nav
        aria-label="学习工作台导航"
        className="border-t px-2.5 py-2.5"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <ul className="space-y-0.5">
          {NAV_VIEWS.map((item) => {
            const Icon = item.icon;
            const isActive = activeView === item.id;
            return (
              <li key={item.id}>
                <button
                  type="button"
                  onClick={() => setActiveView(item.id)}
                  title={item.label}
                  className={`flex w-full items-center rounded-[var(--radius-sm)] py-2 text-[13.5px] font-medium transition-colors hover:bg-[var(--bg-surface-hover)] ${
                    collapsed ? 'justify-center px-0' : 'justify-between px-2.5'
                  }`}
                  style={
                    isActive
                      ? {
                          backgroundColor: 'var(--bg-surface-active)',
                          color: 'var(--accent-primary)',
                        }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  <span className="flex items-center gap-2.5 truncate">
                    <Icon className="h-4 w-4 shrink-0" strokeWidth={1.75} />
                    {!collapsed ? <span className="truncate">{item.label}</span> : null}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      {/* Bottom controls: Settings entry + backend health + Light/Dark switch */}
      <div
        className="border-t px-2.5 py-2.5"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <button
          type="button"
          onClick={openSettings}
          title="设置"
          aria-label="设置"
          className={`mb-2 flex w-full items-center rounded-[var(--radius-sm)] py-2 text-[13.5px] font-medium transition-colors hover:bg-[var(--bg-surface-hover)] ${
            collapsed ? 'justify-center px-0' : 'justify-between px-2.5'
          }`}
          style={{
            color: needsApiKey ? 'var(--accent-primary)' : 'var(--text-secondary)',
            backgroundColor: needsApiKey ? 'var(--accent-soft)' : 'transparent',
          }}
        >
          <span className="flex items-center gap-2.5 truncate">
            <Settings className="h-4 w-4 shrink-0" strokeWidth={1.75} />
            {!collapsed ? <span className="truncate">设置</span> : null}
          </span>
          {!collapsed && needsApiKey ? (
            <span
              className="shrink-0 rounded-[var(--radius-full)] px-1.5 py-0.5 text-[10.5px] font-semibold"
              style={{
                backgroundColor: 'var(--accent-primary)',
                color: 'var(--text-on-accent)',
              }}
            >
              待配置
            </span>
          ) : null}
        </button>

        <div
          className={`flex items-center ${
            collapsed ? 'flex-col gap-2' : 'justify-between gap-2'
          }`}
        >
          <div
            className="flex min-w-0 items-center gap-2 text-xs"
            title={
              healthState === 'ok'
                ? `服务正常 · 已索引 ${health?.document_count ?? 0} 条教材片段`
                : healthState === 'loading'
                  ? '正在检测后端服务状态…'
                  : '未连接后端服务'
            }
          >
            <span
              className="h-2 w-2 shrink-0 rounded-[var(--radius-full)]"
              style={{
                backgroundColor:
                  healthState === 'ok'
                    ? 'var(--status-success)'
                    : healthState === 'loading'
                      ? 'var(--status-warning)'
                      : 'var(--status-danger)',
              }}
            />
            {!collapsed ? (
              <span
                className="truncate tabular-nums"
                style={{ color: 'var(--text-secondary)' }}
              >
                {healthState === 'ok'
                  ? `已索引 ${health?.document_count ?? 0} 块`
                  : healthState === 'loading'
                    ? '检测服务中…'
                    : '后端未连接'}
              </span>
            ) : null}
          </div>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === 'light' ? '切换到深色模式' : '切换到浅色模式'}
            title={theme === 'light' ? '切换到深色模式' : '切换到浅色模式'}
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-[var(--radius-sm)] transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{ color: 'var(--text-secondary)' }}
          >
            {theme === 'light' ? (
              <Moon className="h-4 w-4" strokeWidth={1.75} />
            ) : (
              <Sun className="h-4 w-4" strokeWidth={1.75} />
            )}
          </button>
        </div>

        {!collapsed && health?.error_history_count ? (
          <div
            className="mt-1.5 flex items-center gap-1.5 text-[11.5px] tabular-nums"
            style={{ color: 'var(--text-tertiary)' }}
          >
            <BookMarked className="h-3 w-3 shrink-0" />
            <span>累计错题档案 {health.error_history_count} 条</span>
          </div>
        ) : null}
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop & Tablet sidebar (Medium shows rail or collapsible, Expanded/Large+ shows full/collapsed) */}
      <aside
        aria-label="主导航栏"
        className="hidden h-full shrink-0 transition-[width] duration-200 sm:block"
        style={{
          width: sidebarCollapsed
            ? 'var(--sidebar-collapsed-width)'
            : 'var(--sidebar-width)',
        }}
      >
        {renderSidebarBody(sidebarCollapsed, false)}
      </aside>

      {/* Compact (< 640px) slide-over drawer */}
      {mobileSidebarOpen ? (
        <div className="fixed inset-0 z-50 sm:hidden">
          <div
            className="glass-backdrop absolute inset-0"
            onClick={() => setMobileSidebarOpen(false)}
            aria-hidden="true"
          />
          <aside
            aria-label="主导航抽屉"
            className="absolute top-0 bottom-0 left-0 max-w-[82vw]"
            style={{
              width: 'var(--sidebar-width)',
              boxShadow: 'var(--shadow-drawer)',
            }}
          >
            {renderSidebarBody(false, true)}
          </aside>
        </div>
      ) : null}
    </>
  );
}
