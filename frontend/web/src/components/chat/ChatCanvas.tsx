import { useEffect, useRef } from 'react';
import { useChatStore } from '../../stores/chatStore';
import { useUiStore } from '../../stores/uiStore';
import type { SupportingPaneTab } from '../../types/chat';
import { ComposerBar } from './ComposerBar';
import { EmptyWelcome } from './EmptyWelcome';
import { MessageBubble } from './MessageBubble';

interface ChatCanvasProps {
  draftPrompt?: string;
  onClearDraftPrompt?: () => void;
}

export function ChatCanvas({ draftPrompt, onClearDraftPrompt }: ChatCanvasProps) {
  const sessions = useChatStore((s) => s.sessions);
  const activeSessionId = useChatStore((s) => s.activeSessionId);
  const isStreaming = useChatStore((s) => s.isStreaming);
  const sendMessage = useChatStore((s) => s.sendMessage);
  const stopGeneration = useChatStore((s) => s.stopGeneration);
  const regenerateMessage = useChatStore((s) => s.regenerateMessage);
  const recordDiagnosisAnswer = useChatStore((s) => s.recordDiagnosisAnswer);

  const showReasoning = useUiStore((s) => s.showReasoning);
  const toggleShowReasoning = useUiStore((s) => s.toggleShowReasoning);
  const openSupportingPane = useUiStore((s) => s.openSupportingPane);

  const activeSession = sessions.find((s) => s.id === activeSessionId) ?? null;
  const messages = activeSession?.messages ?? [];

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    stickToBottomRef.current = distanceFromBottom < 80;
  };

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !stickToBottomRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [
    activeSessionId,
    messages.length,
    messages[messages.length - 1]?.content,
    messages[messages.length - 1]?.reasoningText,
    messages[messages.length - 1]?.thoughts?.length,
  ]);

  const handleSend = (text: string) => {
    stickToBottomRef.current = true;
    void sendMessage(text, { showReasoning, verify: true });
  };

  const handleRegenerate = (messageId: string) => {
    stickToBottomRef.current = true;
    void regenerateMessage(messageId, { showReasoning, verify: true });
  };

  const handleOpenInspector = (
    messageId: string,
    tab: SupportingPaneTab,
    sourceIndex: number | null = null,
  ) => {
    openSupportingPane(messageId, tab, sourceIndex);
  };

  const handleRecordDiagnosis = (
    messageId: string,
    knowledgePoint: string,
    correct: boolean,
  ) => {
    if (!activeSession) return;
    void recordDiagnosisAnswer(activeSession.id, messageId, knowledgePoint, correct);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* Scrollable reading region */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="flex min-h-0 flex-1 flex-col overflow-y-auto"
      >
        {messages.length === 0 ? (
          <EmptyWelcome onSelectPrompt={handleSend} />
        ) : (
          <div className="mx-auto w-full max-w-[var(--chat-max-width)] px-4 pb-8 pt-4 sm:px-6">
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                isBusy={isStreaming}
                onRegenerate={handleRegenerate}
                onOpenInspector={handleOpenInspector}
                onRecordDiagnosisAnswer={handleRecordDiagnosis}
              />
            ))}
          </div>
        )}
      </div>

      {/* Floating bottom composer */}
      <ComposerBar
        isStreaming={isStreaming}
        showReasoning={showReasoning}
        onToggleReasoning={toggleShowReasoning}
        onSend={handleSend}
        onStop={stopGeneration}
        draftText={draftPrompt}
        onClearDraft={onClearDraftPrompt}
      />
    </div>
  );
}
