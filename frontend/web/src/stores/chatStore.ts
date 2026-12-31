import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { api } from '../api/endpoints';
import { streamQuery } from '../api/stream';
import { shouldFetchProactiveImages } from '../components/multimodal/ProactiveImageStrip';
import {
  normalizeRelatedImages,
  normalizeVerification,
  type GuidedContext,
  type HistoryTurn,
  type SseEvent,
  type TutorMode,
} from '../types/api';
import type {
  AttachmentMode,
  ChatMessage,
  ChatSession,
  ThoughtStep,
  UploadedImageAttachment,
} from '../types/chat';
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

export interface SendVisualMessageInput {
  image: UploadedImageAttachment;
  mode: AttachmentMode;
  question: string;
  studentAnswer?: string;
  verify?: boolean;
}

export interface SendMessageOptions {
  showReasoning?: boolean;
  verify?: boolean;
  mode?: TutorMode;
  guidedContext?: GuidedContext;
}

export interface ChatState {
  sessions: ChatSession[];
  activeSessionId: string | null;
  isStreaming: boolean;
  streamingMessageId: string | null;

  createSession: () => string;
  selectSession: (sessionId: string) => void;
  renameSession: (sessionId: string, title: string) => void;
  deleteSession: (sessionId: string) => void;
  sendMessage: (question: string, options?: SendMessageOptions) => Promise<void>;
  sendVisualMessage: (input: SendVisualMessageInput) => Promise<void>;
  stopGeneration: () => void;
  regenerateMessage: (
    assistantMessageId: string,
    options?: SendMessageOptions,
  ) => Promise<void>;
  recordDiagnosisAnswer: (
    sessionId: string,
    messageId: string,
    knowledgePoint: string,
    correct: boolean,
  ) => Promise<void>;
  markMessageFavorited: (sessionId: string, messageId: string, favorited: boolean) => void;
  recordQuizSelection: (
    sessionId: string,
    messageId: string,
    option: string,
    isCorrect: boolean,
  ) => void;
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

      const fetchProactiveImagesSilently = (
        sessionId: string,
        messageId: string,
        question: string,
        answer: string,
        subject?: string,
      ) => {
        if (!shouldFetchProactiveImages(question, answer)) return;
        void api
          .searchImagesByText({
            query: question,
            subject: subject || '',
            top_k: 3,
            min_score: 0.28,
          })
          .then((res) => {
            if (res && Array.isArray(res.images) && res.images.length > 0) {
              updateMessage(sessionId, messageId, (msg) =>
                msg.relatedImages && msg.relatedImages.length > 0
                  ? msg
                  : { ...msg, relatedImages: res.images },
              );
            }
          })
          .catch(() => {
            // Silent failure by design: never disturb reading flow
          });
      };

      const runStreamForAssistant = async (
        sessionId: string,
        assistantMessageId: string,
        question: string,
        history: HistoryTurn[],
        showReasoning: boolean,
        verify: boolean,
        mode: TutorMode = 'direct',
        guidedContext?: GuidedContext,
      ) => {
        if (activeAbortController) {
          activeAbortController.abort();
        }
        const controller = new AbortController();
        activeAbortController = controller;

        const startedAt = Date.now();
        const thinkParser = new IncrementalThinkParser();
        let streamHadError = false;
        let streamWasDiagnosis = false;
        let detectedSubject = '';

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
              if (event.data.analysis?.subject) {
                detectedSubject = String(event.data.analysis.subject);
              }
              updateMessage(sessionId, assistantMessageId, (msg) => {
                const rawMetaAnswer =
                  typeof event.data.answer === 'string' && event.data.answer.trim().length > 0
                    ? event.data.answer.replace(/<think>[\s\S]*?<\/think>\s*/g, '').trim()
                    : null;
                const shouldSyncCleanAnswer =
                  rawMetaAnswer !== null &&
                  (Boolean(event.data.quiz_card) ||
                    msg.content.includes('<<<QUIZ_CARD>>>') ||
                    !msg.content.trim());

                return {
                  ...msg,
                  content: shouldSyncCleanAnswer ? rawMetaAnswer : msg.content,
                  stage: event.data.stage ?? msg.stage,
                  sources: event.data.sources ?? msg.sources,
                  citations: event.data.citations ?? msg.citations,
                  mode: event.data.mode ?? msg.mode,
                  quizCard:
                    event.data.quiz_card !== undefined
                      ? event.data.quiz_card
                      : msg.quizCard,
                  guidedState:
                    event.data.guided_state !== undefined
                      ? event.data.guided_state
                      : msg.guidedState,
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
                };
              });
              break;
            }
            case 'diagnosis': {
              streamWasDiagnosis = true;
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
              streamHadError = true;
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
              mode,
              guided_context: guidedContext,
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

          if (!result.aborted && !streamHadError && !streamWasDiagnosis) {
            const latestSession = get().sessions.find((s) => s.id === sessionId);
            const latestMsg = latestSession?.messages.find(
              (m) => m.id === assistantMessageId,
            );
            const isNonStudy = Boolean(
              latestMsg?.analysis?.intent && latestMsg.analysis.intent !== 'study',
            );
            if (latestMsg?.content && !isNonStudy) {
              fetchProactiveImagesSilently(
                sessionId,
                assistantMessageId,
                question,
                latestMsg.content,
                detectedSubject,
              );
            }
          }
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

      const ensureActiveSession = (seedText: string) => {
        let sessionId = get().activeSessionId;
        let existingSession = get().sessions.find((s) => s.id === sessionId);

        if (!sessionId || !existingSession) {
          sessionId = get().createSession();
          existingSession = get().sessions.find((s) => s.id === sessionId)!;
        }
        const shouldUpdateTitle =
          existingSession.messages.length === 0 || existingSession.title === '新对话';
        return {
          sessionId,
          existingSession,
          nextTitle: shouldUpdateTitle ? buildSessionTitle(seedText) : existingSession.title,
        };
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

          const { sessionId, existingSession, nextTitle } = ensureActiveSession(trimmed);
          const history = buildHistory(existingSession.messages);
          const now = Date.now();
          const mode: TutorMode = options?.mode ?? 'direct';
          const guidedContext: GuidedContext | undefined =
            mode === 'guided'
              ? { include_quiz_card: true, ...(options?.guidedContext ?? {}) }
              : options?.guidedContext;

          const userMsg: ChatMessage = {
            id: createId('msg'),
            role: 'user',
            content: trimmed,
            createdAt: now,
            mode,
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
            mode,
          };

          set((state) => ({
            sessions: state.sessions.map((session) =>
              session.id === sessionId
                ? {
                    ...session,
                    title: nextTitle,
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
            mode,
            guidedContext,
          );
        },

        sendVisualMessage: async ({
          image,
          mode,
          question,
          studentAnswer,
          verify = true,
        }) => {
          if (get().isStreaming) {
            get().stopGeneration();
          }

          const trimmedQ = question.trim();
          const trimmedAns = (studentAnswer ?? '').trim();
          const defaultLabel =
            mode === 'photo-problem'
              ? `拍题识别：${image.filename}`
              : trimmedQ || `图解问答：${image.filename}`;

          const userDisplayContent =
            mode === 'photo-problem'
              ? trimmedQ || '请识别图片中的题目内容'
              : [
                  trimmedQ || '请解析这张图片中的题目或知识点',
                  trimmedAns ? `我的作答：${trimmedAns}` : '',
                ]
                  .filter(Boolean)
                  .join('\n');

          const { sessionId, nextTitle } = ensureActiveSession(defaultLabel);
          const now = Date.now();
          const startedAt = Date.now();

          const storedAttachment: UploadedImageAttachment = {
            imageId: image.imageId,
            url: image.url,
            filename: image.filename,
          };

          const userMsg: ChatMessage = {
            id: createId('msg'),
            role: 'user',
            content: userDisplayContent,
            attachments: [storedAttachment],
            createdAt: now,
          };
          const assistantMsgId = createId('msg');
          const assistantMsg: ChatMessage = {
            id: assistantMsgId,
            role: 'assistant',
            content: '',
            createdAt: now + 1,
            isStreaming: true,
            isVisualQuery: true,
            thoughts: [
              {
                id: createId('thought'),
                step: 'analysis',
                title: mode === 'photo-problem' ? '图像题目识别' : '视觉理解与教材检索',
                description:
                  mode === 'photo-problem'
                    ? '正在提取图片中的题干、选项与公式…'
                    : '正在结合图片内容检索教材知识并核验…',
                timestamp: now,
              },
            ],
          };

          set((state) => ({
            isStreaming: true,
            streamingMessageId: assistantMsgId,
            sessions: state.sessions.map((session) =>
              session.id === sessionId
                ? {
                    ...session,
                    title: nextTitle,
                    updatedAt: now,
                    messages: [...session.messages, userMsg, assistantMsg],
                  }
                : session,
            ),
          }));

          try {
            if (mode === 'photo-problem') {
              const res = await api.photoProblem({
                image_id: image.imageId,
                question: trimmedQ,
              });
              updateMessage(sessionId, assistantMsgId, (msg) => ({
                ...msg,
                isStreaming: false,
                photoProblem: res.problem,
                stage: res.problem?.stage || msg.stage,
                content: res.problem?.question
                  ? '已完成图片题目识别，可点击下方「一键解析此题」获取教材溯源与深度讲解。'
                  : '未能从图片中识别出完整题干，请更换更清晰的图片重试。',
                durationMs: Date.now() - startedAt,
              }));
            } else {
              const res = await api.vqa({
                image_id: image.imageId,
                question: trimmedQ,
                student_answer: trimmedAns,
                verify,
                top_k: 5,
              });
              const normalizedVer = normalizeVerification(res.verification);
              const related = normalizeRelatedImages(res.related_images);
              const totalMs = res.timings?.total_ms;

              updateMessage(sessionId, assistantMsgId, (msg) => ({
                ...msg,
                isStreaming: false,
                content: res.answer || '',
                stage: res.stage,
                sources: res.sources,
                verification: normalizedVer,
                analysis: res.analysis,
                kgEnrichment: res.kg_enrichment,
                timings: res.timings,
                relatedImages: related.length > 0 ? related : undefined,
                isDiagnosis: Boolean(res.is_diagnosis && res.diagnosis_info),
                diagnosisInfo: res.diagnosis_info ?? null,
                diagnosisRecordStatus: res.diagnosis_info ? 'idle' : undefined,
                durationMs:
                  typeof totalMs === 'number' && totalMs > 0
                    ? totalMs
                    : Date.now() - startedAt,
              }));
            }
          } catch (err) {
            const message =
              err instanceof Error ? err.message : '图像解析请求失败，请稍后重试';
            updateMessage(sessionId, assistantMsgId, (msg) => ({
              ...msg,
              isStreaming: false,
              error: message,
              durationMs: Date.now() - startedAt,
            }));
          } finally {
            set((state) =>
              state.streamingMessageId === assistantMsgId
                ? { isStreaming: false, streamingMessageId: null }
                : state,
            );
          }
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
          const existingAssistant = session.messages[idx];
          const mode: TutorMode = options?.mode ?? existingAssistant.mode ?? 'direct';
          const guidedContext: GuidedContext | undefined =
            mode === 'guided'
              ? { include_quiz_card: true, ...(options?.guidedContext ?? {}) }
              : options?.guidedContext;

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
            mode,
            sources: undefined,
            citations: undefined,
            quizCard: null,
            guidedState: null,
            quizSelectedOption: null,
            quizWrongAttempts: 0,
            verification: undefined,
            analysis: undefined,
            kgEnrichment: undefined,
            timings: undefined,
            isDiagnosis: false,
            diagnosisInfo: null,
            diagnosisRecordStatus: undefined,
            relatedImages: undefined,
            photoProblem: null,
          }));

          await runStreamForAssistant(
            session.id,
            assistantMessageId,
            question,
            history,
            options?.showReasoning ?? true,
            options?.verify ?? true,
            mode,
            guidedContext,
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

        markMessageFavorited: (sessionId, messageId, favorited) => {
          updateMessage(sessionId, messageId, (msg) => ({
            ...msg,
            favorited,
          }));
        },

        recordQuizSelection: (sessionId, messageId, option, isCorrect) => {
          updateMessage(sessionId, messageId, (msg) => ({
            ...msg,
            quizSelectedOption: option,
            quizWrongAttempts: isCorrect
              ? msg.quizWrongAttempts ?? 0
              : (msg.quizWrongAttempts ?? 0) + 1,
          }));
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
