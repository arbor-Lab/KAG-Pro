import { useEffect, useMemo, useRef, useState } from 'react';
import { useApiConfigStatus } from '../../hooks/useApiConfigStatus';
import { useChatStore } from '../../stores/chatStore';
import { useUiStore } from '../../stores/uiStore';
import { ChatCanvas } from '../chat/ChatCanvas';
import { ImageLightbox } from '../multimodal/ImageLightbox';
import { KnowledgeGraphView } from '../workspace/KnowledgeGraphView';
import { MasteryReportView } from '../workspace/MasteryReportView';
import { PapersFavoritesView } from '../workspace/PapersFavoritesView';
import { SettingsModal } from './SettingsModal';
import { Sidebar } from './Sidebar';
import { SupportingPane } from './SupportingPane';
import { TopBar } from './TopBar';

export function AppShell() {
  const sessions = useChatStore((s) => s.sessions);
  const activeSessionId = useChatStore((s) => s.activeSessionId);
  const sendMessage = useChatStore((s) => s.sendMessage);

  const activeView = useUiStore((s) => s.activeView);
  const setActiveView = useUiStore((s) => s.setActiveView);
  const showReasoning = useUiStore((s) => s.showReasoning);
  const tutorMode = useUiStore((s) => s.tutorMode);
  const supportingPaneOpen = useUiStore((s) => s.supportingPaneOpen);
  const supportingPaneTab = useUiStore((s) => s.supportingPaneTab);
  const inspectedMessageId = useUiStore((s) => s.inspectedMessageId);
  const highlightedSourceIndex = useUiStore((s) => s.highlightedSourceIndex);
  const setSupportingPaneTab = useUiStore((s) => s.setSupportingPaneTab);
  const syncInspectedMessage = useUiStore((s) => s.syncInspectedMessage);
  const closeSupportingPane = useUiStore((s) => s.closeSupportingPane);
  const openSettings = useUiStore((s) => s.openSettings);
  const { needsApiKey } = useApiConfigStatus();

  const [draftPrompt, setDraftPrompt] = useState<string | undefined>(undefined);

  const activeSession = useMemo(
    () => sessions.find((s) => s.id === activeSessionId) ?? null,
    [sessions, activeSessionId],
  );

  const latestInspectableMessage = useMemo(() => {
    const msgs = activeSession?.messages ?? [];
    for (let i = msgs.length - 1; i >= 0; i -= 1) {
      const m = msgs[i];
      if (
        m.role === 'assistant' &&
        ((m.sources && m.sources.length > 0) ||
          m.verification ||
          m.kgEnrichment ||
          m.timings)
      ) {
        return m;
      }
    }
    return null;
  }, [activeSession]);

  const prevSessionIdRef = useRef<string | null>(activeSessionId);
  const prevLatestInspectableIdRef = useRef<string | null>(
    latestInspectableMessage?.id ?? null,
  );

  // Auto-refresh the right-side textbook source pane whenever a new answer arrives
  // (or when switching conversations), while still letting users inspect earlier messages manually.
  useEffect(() => {
    const latestId = latestInspectableMessage?.id ?? null;
    if (prevSessionIdRef.current !== activeSessionId) {
      prevSessionIdRef.current = activeSessionId;
      prevLatestInspectableIdRef.current = latestId;
      syncInspectedMessage(latestId);
      return;
    }
    if (latestId && latestId !== prevLatestInspectableIdRef.current) {
      prevLatestInspectableIdRef.current = latestId;
      syncInspectedMessage(latestId);
    }
  }, [activeSessionId, latestInspectableMessage?.id, syncInspectedMessage]);

  const inspectedMessage = useMemo(() => {
    if (!activeSession) return null;
    if (inspectedMessageId) {
      const exact = activeSession.messages.find((m) => m.id === inspectedMessageId);
      if (exact) return exact;
    }
    return latestInspectableMessage;
  }, [activeSession, inspectedMessageId, latestInspectableMessage]);

  const handleAskInChat = (prompt: string) => {
    setActiveView('chat');
    if (needsApiKey) {
      openSettings();
      return;
    }
    void sendMessage(prompt, {
      showReasoning,
      verify: true,
      mode: tutorMode,
    });
  };

  const handleAskEntity = (entityName: string) => {
    handleAskInChat(`请详细讲解「${entityName}」的核心定义、前置联系及常见易错点。`);
  };

  return (
    <div
      className="flex h-full w-full overflow-hidden"
      style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--text-primary)' }}
    >
      <Sidebar />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar latestInspectableMessage={latestInspectableMessage} />

        <main className="flex min-h-0 flex-1 overflow-hidden">
          {activeView === 'chat' ? (
            <>
              <ChatCanvas
                draftPrompt={draftPrompt}
                onClearDraftPrompt={() => setDraftPrompt(undefined)}
              />
              <SupportingPane
                open={supportingPaneOpen}
                activeTab={supportingPaneTab}
                message={inspectedMessage}
                highlightedSourceIndex={highlightedSourceIndex}
                onChangeTab={setSupportingPaneTab}
                onClose={closeSupportingPane}
                onAskEntity={handleAskEntity}
              />
            </>
          ) : activeView === 'knowledge-graph' ? (
            <KnowledgeGraphView onAskQuestion={handleAskInChat} />
          ) : activeView === 'mastery' ? (
            <MasteryReportView onAskQuestion={handleAskInChat} />
          ) : (
            <PapersFavoritesView />
          )}
        </main>
      </div>

      {/* Global Lightbox & Settings Modal */}
      <ImageLightbox />
      <SettingsModal />
    </div>
  );
}
