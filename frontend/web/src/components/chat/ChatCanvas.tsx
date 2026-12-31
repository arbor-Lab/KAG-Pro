import { useEffect, useRef, useState } from 'react';
import { ArrowDown } from 'lucide-react';
import { api } from '../../api/endpoints';
import { useApiConfigStatus } from '../../hooks/useApiConfigStatus';
import { useChatStore } from '../../stores/chatStore';
import { useUiStore } from '../../stores/uiStore';
import type { ChatMessage, SupportingPaneTab } from '../../types/chat';
import { ComposerBar, type ComposerVisualSubmit } from './ComposerBar';
import { EmptyWelcome } from './EmptyWelcome';
import { MessageBubble } from './MessageBubble';

interface ChatCanvasProps {
  draftPrompt?: string;
  onClearDraftPrompt?: () => void;
}

const BOTTOM_STICK_THRESHOLD_PX = 48;

export function ChatCanvas({ draftPrompt, onClearDraftPrompt }: ChatCanvasProps) {
  const sessions = useChatStore((s) => s.sessions);
  const activeSessionId = useChatStore((s) => s.activeSessionId);
  const isStreaming = useChatStore((s) => s.isStreaming);
  const sendMessage = useChatStore((s) => s.sendMessage);
  const sendVisualMessage = useChatStore((s) => s.sendVisualMessage);
  const stopGeneration = useChatStore((s) => s.stopGeneration);
  const regenerateMessage = useChatStore((s) => s.regenerateMessage);
  const recordDiagnosisAnswer = useChatStore((s) => s.recordDiagnosisAnswer);
  const markMessageFavorited = useChatStore((s) => s.markMessageFavorited);
  const recordQuizSelection = useChatStore((s) => s.recordQuizSelection);

  const showReasoning = useUiStore((s) => s.showReasoning);
  const toggleShowReasoning = useUiStore((s) => s.toggleShowReasoning);
  const tutorMode = useUiStore((s) => s.tutorMode);
  const setTutorMode = useUiStore((s) => s.setTutorMode);
  const openSupportingPane = useUiStore((s) => s.openSupportingPane);
  const openLightbox = useUiStore((s) => s.openLightbox);
  const openSettings = useUiStore((s) => s.openSettings);
  const { needsApiKey } = useApiConfigStatus();

  const activeSession = sessions.find((s) => s.id === activeSessionId) ?? null;
  const messages = activeSession?.messages ?? [];

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const contentContainerRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const lastScrollTopRef = useRef(0);
  const rafIdRef = useRef<number | null>(null);
  const [showJumpToBottom, setShowJumpToBottom] = useState(false);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;

    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const scrolledUp = el.scrollTop < lastScrollTopRef.current - 4;
    lastScrollTopRef.current = el.scrollTop;

    if (scrolledUp && distanceFromBottom > BOTTOM_STICK_THRESHOLD_PX) {
      stickToBottomRef.current = false;
      setShowJumpToBottom(true);
    } else if (distanceFromBottom <= BOTTOM_STICK_THRESHOLD_PX) {
      stickToBottomRef.current = true;
      setShowJumpToBottom(false);
    } else if (!stickToBottomRef.current) {
      setShowJumpToBottom(true);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (e.deltaY < 0) {
      // User intentionally scrolled upward — never yank reading position back down
      const el = scrollRef.current;
      if (el) {
        const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
        if (distanceFromBottom > 12) {
          stickToBottomRef.current = false;
          setShowJumpToBottom(true);
        }
      }
    }
  };

  const scrollToBottom = (smooth = false) => {
    const el = scrollRef.current;
    if (!el) return;
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    const prefersReduced =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (smooth && !prefersReduced && typeof el.scrollTo === 'function') {
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    } else {
      el.scrollTop = el.scrollHeight;
    }
    lastScrollTopRef.current = el.scrollTop;
  };

  // Reset scroll pinning when switching sessions
  useEffect(() => {
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
  }, [activeSessionId]);

  // Keep bottom pinned smoothly as typewriter text wraps onto new lines — ONLY when user hasn't scrolled up
  useEffect(() => {
    const contentEl = contentContainerRef.current;
    if (!contentEl || typeof ResizeObserver === 'undefined') return;

    const observer = new ResizeObserver(() => {
      if (!stickToBottomRef.current) return;
      const scrollEl = scrollRef.current;
      if (!scrollEl) return;
      if (rafIdRef.current !== null) return;
      rafIdRef.current = window.requestAnimationFrame(() => {
        rafIdRef.current = null;
        if (!stickToBottomRef.current || !scrollRef.current) return;
        scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
        lastScrollTopRef.current = scrollRef.current.scrollTop;
      });
    });

    observer.observe(contentEl);
    return () => observer.disconnect();
  }, [activeSessionId, messages.length]);

  // Coalesced auto-scroll only when the user is pinned at the bottom
  useEffect(() => {
    if (!stickToBottomRef.current) return;
    const el = scrollRef.current;
    if (!el) return;

    if (rafIdRef.current !== null) {
      window.cancelAnimationFrame(rafIdRef.current);
    }
    rafIdRef.current = window.requestAnimationFrame(() => {
      rafIdRef.current = null;
      if (!stickToBottomRef.current || !scrollRef.current) return;
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
      lastScrollTopRef.current = scrollRef.current.scrollTop;
    });

    return () => {
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, [
    activeSessionId,
    messages.length,
    messages[messages.length - 1]?.content,
    messages[messages.length - 1]?.reasoningText,
    messages[messages.length - 1]?.thoughts?.length,
    messages[messages.length - 1]?.relatedImages?.length,
    messages[messages.length - 1]?.quizCard,
  ]);

  const handleSend = (text: string) => {
    if (needsApiKey) {
      openSettings();
      return;
    }
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    void sendMessage(text, {
      showReasoning,
      verify: true,
      mode: tutorMode,
    });
  };

  const handleContinueGuided = (text: string) => {
    if (needsApiKey) {
      openSettings();
      return;
    }
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    void sendMessage(text, {
      showReasoning,
      verify: true,
      mode: 'guided',
      guidedContext: {
        attempt_status: 'correct',
        include_quiz_card: true,
      },
    });
  };

  const handleRequestFullExplanation = (assistantMsg: ChatMessage) => {
    if (needsApiKey) {
      openSettings();
      return;
    }
    if (!activeSession) return;
    const idx = activeSession.messages.findIndex((m) => m.id === assistantMsg.id);
    // Find the original problem question from the preceding user turn(s)
    let questionText = '';
    for (let i = idx - 1; i >= 0; i -= 1) {
      const m = activeSession.messages[i];
      if (m.role === 'user' && m.content.trim()) {
        questionText = m.content.trim();
        break;
      }
    }
    const prompt = questionText
      ? `请给出完整清晰的分步解析：${questionText}`
      : '我连续卡住两次了，请给出完整清晰的分步解析。';

    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    void sendMessage(prompt, {
      showReasoning,
      verify: true,
      mode: 'guided',
      guidedContext: {
        stuck_count: 2,
        attempt_status: 'stuck',
        include_quiz_card: false,
        kp_id: assistantMsg.guidedState?.kp_id || assistantMsg.quizCard?.kp_id,
      },
    });
  };

  const handleSendVisual = (payload: ComposerVisualSubmit) => {
    if (needsApiKey) {
      openSettings();
      return;
    }
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    void sendVisualMessage({
      image: payload.image,
      mode: payload.mode,
      question: payload.question,
      studentAnswer: payload.studentAnswer,
      verify: true,
    });
  };

  const handleRegenerate = (messageId: string) => {
    if (needsApiKey) {
      openSettings();
      return;
    }
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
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

  const handleSelectQuizOption = (
    messageId: string,
    option: string,
    isCorrect: boolean,
  ) => {
    if (!activeSession) return;
    recordQuizSelection(activeSession.id, messageId, option, isCorrect);
  };

  const handleFavoriteMessage = async (assistantMsg: ChatMessage) => {
    if (!activeSession) return;
    const idx = activeSession.messages.findIndex((m) => m.id === assistantMsg.id);
    let questionText = activeSession.title;
    for (let i = idx - 1; i >= 0; i -= 1) {
      if (activeSession.messages[i].role === 'user') {
        questionText = activeSession.messages[i].content;
        break;
      }
    }

    const favType = assistantMsg.isDiagnosis ? 'diagnosis' : 'qa';
    const title =
      questionText.length > 48 ? `${questionText.slice(0, 48)}…` : questionText;

    await api.saveFavorite({
      type: favType,
      title,
      stage: assistantMsg.stage || '',
      subject: String(assistantMsg.analysis?.subject || ''),
      knowledge_point:
        assistantMsg.diagnosisInfo?.knowledge_point ||
        assistantMsg.guidedState?.kp_id ||
        String(assistantMsg.analysis?.knowledge_module || ''),
      content: {
        question: questionText,
        answer: assistantMsg.content,
        diagnosis: assistantMsg.diagnosisInfo ?? undefined,
        sources: assistantMsg.sources ?? [],
      },
    });
    markMessageFavorited(activeSession.id, assistantMsg.id, true);
  };

  return (
    <div className="relative flex min-h-0 min-w-0 flex-1 flex-col">
      {/* Scrollable reading region */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        onWheel={handleWheel}
        className="chat-scroll-region flex min-h-0 flex-1 flex-col overflow-y-auto"
      >
        {messages.length === 0 ? (
          <EmptyWelcome
            onSelectPrompt={handleSend}
            needsApiKey={needsApiKey}
            onOpenSettings={openSettings}
          />
        ) : (
          <div
            ref={contentContainerRef}
            className="mx-auto w-full max-w-[var(--chat-max-width)] px-4 pb-10 pt-4 sm:px-6"
          >
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                isBusy={isStreaming}
                onRegenerate={handleRegenerate}
                onOpenInspector={handleOpenInspector}
                onRecordDiagnosisAnswer={handleRecordDiagnosis}
                onOpenLightbox={openLightbox}
                onSolveProblem={handleSend}
                onFavoriteMessage={handleFavoriteMessage}
                onSelectQuizOption={handleSelectQuizOption}
                onRequestFullExplanation={handleRequestFullExplanation}
                onContinueGuided={handleContinueGuided}
              />
            ))}
          </div>
        )}
      </div>

      {/* Subtle return-to-bottom pill when user scrolled up during reading/streaming */}
      {showJumpToBottom && messages.length > 0 ? (
        <div className="pointer-events-none sticky bottom-2 z-10 flex justify-center px-4">
          <button
            type="button"
            onClick={() => scrollToBottom(true)}
            className="pointer-events-auto inline-flex items-center gap-1.5 rounded-[var(--radius-full)] border px-3 py-1.5 text-[12px] font-medium transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-default)',
              color: 'var(--text-secondary)',
              boxShadow: 'var(--shadow-sm)',
            }}
          >
            <ArrowDown className="h-3.5 w-3.5" />
            <span>{isStreaming ? '查看最新输出' : '回到底部'}</span>
          </button>
        </div>
      ) : null}

      {/* Floating bottom composer */}
      <ComposerBar
        isStreaming={isStreaming}
        showReasoning={showReasoning}
        tutorMode={tutorMode}
        needsApiKey={needsApiKey}
        onOpenSettings={openSettings}
        onToggleReasoning={toggleShowReasoning}
        onChangeTutorMode={setTutorMode}
        onSend={handleSend}
        onSendVisual={handleSendVisual}
        onStop={stopGeneration}
        draftText={draftPrompt}
        onClearDraft={onClearDraftPrompt}
      />
    </div>
  );
}
