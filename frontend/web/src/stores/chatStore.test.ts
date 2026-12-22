import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useChatStore } from './chatStore';

function createSseResponse(frames: string[]): Response {
  const encoder = new TextEncoder();
  let idx = 0;
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx < frames.length) {
        controller.enqueue(encoder.encode(frames[idx]));
        idx += 1;
      } else {
        controller.close();
      }
    },
  });

  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

describe('useChatStore', () => {
  beforeEach(() => {
    localStorage.clear();
    useChatStore.setState({
      sessions: [],
      activeSessionId: null,
      isStreaming: false,
      streamingMessageId: null,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('creates, renames, selects, and deletes sessions', () => {
    const id1 = useChatStore.getState().createSession();
    const id2 = useChatStore.getState().createSession();
    expect(useChatStore.getState().sessions).toHaveLength(2);
    expect(useChatStore.getState().activeSessionId).toBe(id2);

    useChatStore.getState().renameSession(id1, '高中导数专题');
    expect(
      useChatStore.getState().sessions.find((s) => s.id === id1)?.title,
    ).toBe('高中导数专题');

    useChatStore.getState().selectSession(id1);
    expect(useChatStore.getState().activeSessionId).toBe(id1);

    useChatStore.getState().deleteSession(id1);
    expect(useChatStore.getState().sessions).toHaveLength(1);
    expect(useChatStore.getState().activeSessionId).toBe(id2);
  });

  it('streams thoughts, splits inline <think> tags, applies answer_revised, and stores metadata', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSseResponse([
        'event: thought\ndata: {"step":"analysis","title":"问题分析","description":"学段: 高中"}\n\n',
        'event: answer_delta\ndata: {"content":"<thi"}\n\n',
        'event: answer_delta\ndata: {"content":"nk>内部推演</think>\\n初版答案"}\n\n',
        'event: answer_revised\ndata: {"content":"修正后答案","verification":{"faith_score":0.95,"verdict":"HIGH","revised":true,"previous_faith_score":0.4}}\n\n',
        'event: meta\ndata: {"stage":"高中","sources":[{"text":"教材内容","source":"数学必修一","score":0.91}],"kg_enrichment":{"prerequisites":[{"name":"函数单调性","for":"极值"}]},"timings":{"total_ms":850}}\n\n',
        'event: done\ndata: {}\n\n',
      ]),
    );

    await useChatStore.getState().sendMessage('为什么求极值前要学导数？');

    const state = useChatStore.getState();
    expect(state.isStreaming).toBe(false);
    expect(state.sessions).toHaveLength(1);
    const msgs = state.sessions[0].messages;
    expect(msgs).toHaveLength(2);
    expect(msgs[0].role).toBe('user');
    expect(msgs[1].role).toBe('assistant');
    expect(msgs[1].reasoningText).toBe('内部推演');
    expect(msgs[1].content).toBe('修正后答案');
    expect(msgs[1].wasRevised).toBe(true);
    expect(msgs[1].stage).toBe('高中');
    expect(msgs[1].sources).toHaveLength(1);
    expect(msgs[1].kgEnrichment?.prerequisites?.[0].name).toBe('函数单调性');
    expect(msgs[1].verification?.verdict).toBe('HIGH');
    expect(msgs[1].durationMs).toBe(850);
  });

  it('preserves partial generated text when stopped via AbortController', async () => {
    const encoder = new TextEncoder();
    let emitSecond: (() => void) | null = null;

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode('event: answer_delta\ndata: {"content":"已生成的部分内容"}\n\n'),
        );
        emitSecond = () => {
          controller.enqueue(
            encoder.encode('event: answer_delta\ndata: {"content":"不应到达"}\n\n'),
          );
          controller.close();
        };
      },
    });

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      }),
    );

    const pending = useChatStore.getState().sendMessage('解释牛顿定律');
    // Wait until first chunk is processed
    await vi.waitFor(() => {
      const msg = useChatStore.getState().sessions[0]?.messages[1];
      expect(msg?.content).toBe('已生成的部分内容');
    });

    useChatStore.getState().stopGeneration();
    await pending;

    const msg = useChatStore.getState().sessions[0].messages[1];
    expect(msg.content).toBe('已生成的部分内容');
    expect(msg.aborted).toBe(true);
    expect(msg.isStreaming).toBe(false);
    expect(emitSecond).not.toBeNull();
  });

  it('handles diagnosis SSE event and records mastery via /api/v2/record-answer', async () => {
    const fetchMock = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        createSseResponse([
          'event: diagnosis\ndata: {"question":"2kg受6N力2s速度?","answer":"【公式误用】注意 v=at","stage":"初中","sources":[],"is_diagnosis":true,"diagnosis_info":{"error_type":"公式误用","knowledge_point":"牛顿第二定律","hint":"先算加速度 a=F/m","confidence":0.88,"student_answer":"3m/s","correct_answer":"6m/s","question":"2kg受6N力2s速度?","feedback":"注意 v=at"}}\n\n',
          'event: done\ndata: {}\n\n',
        ]),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            success: true,
            knowledge_point: '牛顿第二定律',
            record: { mastery: 0.72 },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
      );

    await useChatStore.getState().sendMessage('我算的是3m/s，对吗？');
    const session = useChatStore.getState().sessions[0];
    const assistantMsg = session.messages[1];

    expect(assistantMsg.isDiagnosis).toBe(true);
    expect(assistantMsg.diagnosisInfo?.knowledge_point).toBe('牛顿第二定律');

    await useChatStore
      .getState()
      .recordDiagnosisAnswer(session.id, assistantMsg.id, '牛顿第二定律', true);

    const updated = useChatStore.getState().sessions[0].messages[1];
    expect(updated.diagnosisRecordStatus).toBe('mastered');
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[1][0]).toBe('/api/v2/record-answer');
  });
});
