import { describe, expect, it } from 'vitest';
import type { SseEvent } from '../types/api';
import { decodeSseEvent, parseRawSseFrame, parseSseStream } from './stream';

function makeChunkedStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  let idx = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(encoder.encode(chunks[idx]));
        idx += 1;
      } else {
        controller.close();
      }
    },
  });
}

describe('SSE parser', () => {
  it('parses single-line and multi-line data frames and ignores comments', () => {
    const raw = [
      ': keep-alive',
      'event: thought',
      'data: {"step": "analysis",',
      'data: "title": "问题分析", "description": "学段: 高中"}',
    ].join('\n');

    const frame = parseRawSseFrame(raw);
    expect(frame).not.toBeNull();
    expect(frame?.event).toBe('thought');

    const decoded = decodeSseEvent(frame!);
    expect(decoded).toEqual({
      type: 'thought',
      data: {
        step: 'analysis',
        title: '问题分析',
        description: '学段: 高中',
      },
    });
  });

  it('parses all KAG-Pro SSE event types across arbitrary chunk boundaries', async () => {
    const payload = [
      'event: thought\ndata: {"step":"analysis","title":"问题分析","description":"学段: 高中，学科: 数学"}\n\n',
      'event: thought\ndata: {"step":"retrieval","title":"知识检索","description":"检索到 2 条相关教材片段","sources":["人教A版必修一"]}\n\n',
      'event: thought\ndata: {"step":"kg_enrichment","title":"图谱增强","description":"实体 2 个，关系 1 条"}\n\n',
      'event: reasoning_delta\ndata: {"content":"先回顾导数定义，"}\n\n',
      'event: reasoning_delta\ndata: {"content":"再推导极值判定。"}\n\n',
      'event: answer_delta\ndata: {"content":"函数极值"}\n\n',
      'event: answer_delta\ndata: {"content":"需要导数变号。"}\n\n',
      'event: thought\ndata: {"step":"verification","title":"事实校验","description":"可信度: 92%，判定: HIGH"}\n\n',
      'event: answer_revised\ndata: {"content":"修正后的准确讲解。","verification":{"faith_score":0.96,"verdict":"HIGH","revised":true}}\n\n',
      'event: meta\ndata: {"stage":"高中","sources":[{"text":"原文","source":"人教A版","score":0.88}],"timings":{"total_ms":1234.5}}\n\n',
      'event: done\ndata: {}\n\n',
    ].join('');

    // Split payload into uneven 7-char chunks to break mid-event and mid-JSON
    const chunks: string[] = [];
    for (let i = 0; i < payload.length; i += 7) {
      chunks.push(payload.slice(i, i + 7));
    }

    const events: SseEvent[] = [];
    for await (const ev of parseSseStream(makeChunkedStream(chunks))) {
      events.push(ev);
    }

    expect(events.map((e) => e.type)).toEqual([
      'thought',
      'thought',
      'thought',
      'reasoning_delta',
      'reasoning_delta',
      'answer_delta',
      'answer_delta',
      'thought',
      'answer_revised',
      'meta',
      'done',
    ]);

    const revised = events.find((e) => e.type === 'answer_revised');
    expect(revised?.type === 'answer_revised' && revised.data.content).toBe(
      '修正后的准确讲解。',
    );
  });

  it('handles CRLF separators and diagnosis/error events cleanly', async () => {
    const raw =
      'event: diagnosis\r\ndata: {"question":"1+1=?","answer":"概念混淆","stage":"小学","sources":[],"is_diagnosis":true,"diagnosis_info":{"error_type":"计算失误","knowledge_point":"加法","hint":"再数一遍","confidence":0.9,"student_answer":"3","correct_answer":"2","question":"1+1=?","feedback":"注意进位"}}\r\n\r\n' +
      'event: error\r\ndata: {"message":"演示错误"}\r\n\r\n';

    const events: SseEvent[] = [];
    for await (const ev of parseSseStream(makeChunkedStream([raw]))) {
      events.push(ev);
    }

    expect(events).toHaveLength(2);
    expect(events[0].type).toBe('diagnosis');
    expect(events[1]).toEqual({ type: 'error', data: { message: '演示错误' } });
  });

  it('stops reading immediately when AbortSignal aborts', async () => {
    const controller = new AbortController();
    const stream = makeChunkedStream([
      'event: answer_delta\ndata: {"content":"第一段"}\n\n',
      'event: answer_delta\ndata: {"content":"第二段"}\n\n',
      'event: done\ndata: {}\n\n',
    ]);

    const received: SseEvent[] = [];
    for await (const ev of parseSseStream(stream, controller.signal)) {
      received.push(ev);
      if (received.length === 1) {
        controller.abort();
      }
    }

    expect(received).toHaveLength(1);
    expect(received[0]).toEqual({
      type: 'answer_delta',
      data: { content: '第一段' },
    });
  });
});
