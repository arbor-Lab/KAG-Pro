import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { api } from '../api/endpoints';
import { streamQuery } from '../api/stream';
import {
  normalizeVerification,
  type HistoryTurn,
  type SseEvent,
} from '../types/api';
import type { ChatMessage, ChatSession, ThoughtStep } from '../types/chat';
import { IncrementalThinkParser } from '../utils/thinkParser';

function createId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID().slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function buildSessionTitle(question: string): string {
  const clean = question.replace(/\s+/g, ' ').trim();
  if (!clean) return '新对话';
  return clean.length > 26 ? `${clean.slice(0, 26)}…` : clean;
}

function buildHistory(messages: ChatMessage[], limit = 10): HistoryTurn[] {
  return messages
    .filter((m) => !m.isStreaming && !m.error && m.content.trim().length > 0)
    .slice(-limit)
    .map((m) => ({
      role: m.role === 'user' ? 'user' : 'bot',
      content: m.content,
    }));
}

let activeAbortController: AbortController | null = null;

export interface ChatState {
  sessions: ChatSession[];
  activeSessionId: string | null;
  isStreaming: boolean;
  streamingMessageId: string | null;

  createSession: () => string;
  selectSession: (sessionId: string) => void;
  renameSession: (sessionId: string, title: string) => void;
  deleteSession: (sessionId: string) => void;
  sendMessage: (question: string, options?: { showReasoning?: boolean; verify?: boolean }) => Promise<void>;
  stopGeneration: () => void;
  regenerateMessage: (
    assistantMessageId: string,
    options?: { showReasoning?: boolean; verify?: boolean },
  ) => Promise<void>;
  recordDiagnosisAnswer: (
    sessionId: string,
    messageId: string,
    knowledgePoint: string,
    correct: boolean,
  ) => Promise<void>;
}

export const useChatStore = create<ChatState>()(
  persist(
    (set, get) => {
      const updateMessage = (
        sessionId: string,
        messageId: string,
        updater: (msg: ChatMessage) => ChatMessage,
      ) => {
        set((state) => ({
          sessions: state.sessions.map((session) => {
            if (session.id !== sessionId) return session;
            return {
              ...session,
              updatedAt: Date.now(),
              messages: session.messages.map((msg) =>
                msg.id === messageId ? updater(msg) : msg,
              ),
            };
          }),
        }));
      };

      const runStreamForAssistant = async (
        sessionId: string,
        assistantMessageId: string,
        question: string,
        history: HistoryTurn[],
        showReasoning: boolean,
        verify: boolean,
      ) => {
        if (activeAbortController) {
          activeAbortController.abort();
        }
        const controller = new AbortController();
        activeAbortController = controller;

        const startedAt = Date.now();
        const thinkParser = new IncrementalThinkParser();

        set({
          isStreaming: true,
          streamingMessageId: assistantMessageId,
        });

        const handleEvent = (event: SseEvent) => {
          switch (event.type) {
            case 'thought': {
              const step: ThoughtStep = {
                ...event.data,
                id: createId('thought'),
                timestamp: Date.now(),
              };
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                thoughts: [...(msg.thoughts ?? []), step],
              }));
              break;
            }
            case 'reasoning_delta': {
              const delta = event.data.content;
              if (!delta) break;
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                reasoningText: (msg.reasoningText ?? '') + delta,
              }));
              break;
            }
            case 'answer_delta': {
              const { reasoningDelta, answerDelta } = thinkParser.push(
                event.data.content,
              );
              if (!reasoningDelta && !answerDelta) break;
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                reasoningText: reasoningDelta
                  ? (msg.reasoningText ?? '') + reasoningDelta
                  : msg.reasoningText,
                content: answerDelta ? msg.content + answerDelta : msg.content,
              }));
              break;
            }
            case 'answer_revised': {
              const normalized = normalizeVerification(event.data.verification);
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                content: event.data.content,
                wasRevised: true,
                previousFaithScore: normalized?.previous_faith_score,
                verification: normalized ?? msg.verification,
              }));
              break;
            }
            case 'meta': {
              const normalized = normalizeVerification(event.data.verification);
              const totalMs = event.data.timings?.total_ms;
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                stage: event.data.stage ?? msg.stage,
                sources: event.data.sources ?? msg.sources,
                verification: normalized ?? msg.verification,
                analysis: event.data.analysis ?? msg.analysis,
                kgEnrichment: event.data.kg_enrichment ?? msg.kgEnrichment,
                timings: event.data.timings ?? msg.timings,
                cacheHit: Boolean(event.data.cache_hit),
                clarification: Boolean(event.data.clarification),
                wasRevised: msg.wasRevised || Boolean(normalized?.revised),
                durationMs:
                  typeof totalMs === 'number' && totalMs > 0
                    ? totalMs
                    : Date.now() - startedAt,
              }));
              break;
            }
            case 'diagnosis': {
              const diag = event.data;
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                content: diag.answer || msg.content,
                stage: diag.stage ?? msg.stage,
                sources: diag.sources ?? msg.sources,
                isDiagnosis: true,
                diagnosisInfo: diag.diagnosis_info ?? null,
                diagnosisRecordStatus: 'idle',
                durationMs: Date.now() - startedAt,
              }));
              break;
            }
            case 'error': {
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                error: event.data.message || '生成过程出现异常',
                isStreaming: false,
                durationMs: Date.now() - startedAt,
              }));
              break;
            }
            case 'done': {
              const tail = thinkParser.flush();
              updateMessage(sessionId, assistantMessageId, (msg) => ({
                ...msg,
                reasoningText: tail.reasoningDelta
                  ? (msg.reasoningText ?? '') + tail.reasoningDelta
                  : msg.reasoningText,
                content: tail.answerDelta
                  ? msg.content + tail.answerDelta
                  : msg.content,
                isStreaming: false,
                durationMs: msg.durationMs ?? Date.now() - startedAt,
              }));
              break;
            }
          }
        };

        try {
          const result = await streamQuery(
            {
              question,
              show_reasoning: showReasoning,
              verify,
              history,
            },
            { onEvent: handleEvent },
            controller.signal,
          );

          const tail = thinkParser.flush();
          updateMessage(sessionId, assistantMessageId, (msg) => ({
            ...msg,
            reasoningText: tail.reasoningDelta
              ? (msg.reasoningText ?? '') + tail.reasoningDelta
              : msg.reasoningText,
            content: tail.answerDelta
              ? msg.content + tail.answerDelta
              : msg.content,
            isStreaming: false,
            aborted: result.aborted ? true : msg.aborted,
            durationMs: msg.durationMs ?? Date.now() - startedAt,
          }));
        } catch (err) {
          const tail = thinkParser.flush();
          const message =
            err instanceof Error ? err.message : '网络连接失败，请稍后重试';
          updateMessage(sessionId, assistantMessageId, (msg) => ({
            ...msg,
            reasoningText: tail.reasoningDelta
              ? (msg.reasoningText ?? '') + tail.reasoningDelta
              : msg.reasoningText,
            content: tail.answerDelta
              ? msg.content + tail.answerDelta
              : msg.content,
            isStreaming: false,
            error: message,
            durationMs: Date.now() - startedAt,
          }));
        } finally {
          if (activeAbortController === controller) {
            activeAbortController = null;
          }
          set((state) =>
            state.streamingMessageId === assistantMessageId
              ? { isStreaming: false, streamingMessageId: null }
              : state,
          );
        }
      };

      return {
        sessions: [],
        activeSessionId: null,
        isStreaming: false,
        streamingMessageId: null,

        createSession: () => {
          if (get().isStreaming) {
            get().stopGeneration();
          }
          const now = Date.now();
          const id = createId('sess');
          const session: ChatSession = {
            id,
            title: '新对话',
            createdAt: now,
            updatedAt: now,
            messages: [],
          };
          set((state) => ({
            sessions: [session, ...state.sessions],
            activeSessionId: id,
          }));
          return id;
        },

        selectSession: (sessionId) => {
          if (get().isStreaming) {
            get().stopGeneration();
          }
          set({ activeSessionId: sessionId });
        },

        renameSession: (sessionId, title) => {
          const trimmed = title.trim();
          if (!trimmed) return;
          set((state) => ({
            sessions: state.sessions.map((session) =>
              session.id === sessionId
                ? { ...session, title: trimmed, updatedAt: Date.now() }
                : session,
            ),
          }));
        },

        deleteSession: (sessionId) => {
          const state = get();
          if (state.activeSessionId === sessionId && state.isStreaming) {
            state.stopGeneration();
          }
          const remaining = state.sessions.filter((s) => s.id !== sessionId);
          const nextActiveId =
            state.activeSessionId === sessionId
              ? remaining[0]?.id ?? null
              : state.activeSessionId;
          set({
            sessions: remaining,
            activeSessionId: nextActiveId,
          });
        },

        stopGeneration: () => {
          if (activeAbortController) {
            activeAbortController.abort();
            activeAbortController = null;
          }
        },

        sendMessage: async (question, options) => {
          const trimmed = question.trim();
          if (!trimmed) return;

          if (get().isStreaming) {
            get().stopGeneration();
          }

          let sessionId = get().activeSessionId;
          let existingSession = get().sessions.find((s) => s.id === sessionId);

          if (!sessionId || !existingSession) {
            sessionId = get().createSession();
            existingSession = get().sessions.find((s) => s.id === sessionId)!;
          }

          const history = buildHistory(existingSession.messages);
          const now = Date.now();
          const userMsg: ChatMessage = {
            id: createId('msg'),
            role: 'user',
            content: trimmed,
            createdAt: now,
          };
          const assistantMsgId = createId('msg');
          const assistantMsg: ChatMessage = {
            id: assistantMsgId,
            role: 'assistant',
            content: '',
            createdAt: now + 1,
            isStreaming: true,
            thoughts: [],
            reasoningText: '',
          };

          const shouldUpdateTitle =
            existingSession.messages.length === 0 || existingSession.title === '新对话';

          set((state) => ({
            sessions: state.sessions.map((session) =>
              session.id === sessionId
                ? {
                    ...session,
                    title: shouldUpdateTitle
                      ? buildSessionTitle(trimmed)
                      : session.title,
                    updatedAt: now,
                    messages: [...session.messages, userMsg, assistantMsg],
                  }
                : session,
            ),
          }));

          await runStreamForAssistant(
            sessionId,
            assistantMsgId,
            trimmed,
            history,
            options?.showReasoning ?? true,
            options?.verify ?? true,
          );
        },

        regenerateMessage: async (assistantMessageId, options) => {
          const state = get();
          const session = state.sessions.find((s) => s.id === state.activeSessionId);
          if (!session) return;

          const idx = session.messages.findIndex((m) => m.id === assistantMessageId);
          if (idx === -1) return;

          // Find preceding user message
          let userIdx = idx - 1;
          while (userIdx >= 0 && session.messages[userIdx].role !== 'user') {
            userIdx -= 1;
          }
          if (userIdx < 0) return;

          const question = session.messages[userIdx].content;
          const history = buildHistory(session.messages.slice(0, userIdx));

          // Reset the assistant message in place
          updateMessage(session.id, assistantMessageId, (msg) => ({
            ...msg,
            content: '',
            isStreaming: true,
            aborted: false,
            error: undefined,
            thoughts: [],
            reasoningText: '',
            durationMs: undefined,
            wasRevised: false,
            previousFaithScore: undefined,
            cacheHit: false,
            clarification: false,
            sources: undefined,
            verification: undefined,
            analysis: undefined,
            kgEnrichment: undefined,
            timings: undefined,
            isDiagnosis: false,
            diagnosisInfo: null,
            diagnosisRecordStatus: undefined,
          }));

          await runStreamForAssistant(
            session.id,
            assistantMessageId,
            question,
            history,
            options?.showReasoning ?? true,
            options?.verify ?? true,
          );
        },

        recordDiagnosisAnswer: async (
          sessionId,
          messageId,
          knowledgePoint,
          correct,
        ) => {
          updateMessage(sessionId, messageId, (msg) => ({
            ...msg,
            diagnosisRecordStatus: 'submitting',
          }));
          try {
            await api.recordAnswer({
              knowledge_point: knowledgePoint,
              correct,
            });
            updateMessage(sessionId, messageId, (msg) => ({
              ...msg,
              diagnosisRecordStatus: correct ? 'mastered' : 'needs_review',
            }));
          } catch {
            updateMessage(sessionId, messageId, (msg) => ({
              ...msg,
              diagnosisRecordStatus: 'error',
            }));
          }
        },
      };
    },
    {
      name: 'kag-pro-chats',
      partialize: (state) => ({
        activeSessionId: state.activeSessionId,
        sessions: state.sessions.map((session) => ({
          ...session,
          messages: session.messages.map((msg) => ({
            ...msg,
            isStreaming: false,
          })),
        })),
      }),
    },
  ),
);
