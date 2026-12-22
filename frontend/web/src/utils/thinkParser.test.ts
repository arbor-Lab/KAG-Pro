import { describe, expect, it } from 'vitest';
import { IncrementalThinkParser, splitThinkTags } from './thinkParser';

describe('splitThinkTags & IncrementalThinkParser', () => {
  it('passes through plain text without think tags', () => {
    const res = splitThinkTags('牛顿第二定律表述为 $F = ma$。');
    expect(res.reasoning).toBe('');
    expect(res.answer).toBe('牛顿第二定律表述为 $F = ma$。');
    expect(res.hasOpenThink).toBe(false);
  });

  it('splits a complete <think>...</think> block cleanly', () => {
    const res = splitThinkTags(
      '<think>先回忆导数与单调性的关系，再连接极值判定定理。</think>\n当 $f\'(x_0)=0$ 且左右变号时取得极值。',
    );
    expect(res.reasoning).toBe('先回忆导数与单调性的关系，再连接极值判定定理。');
    expect(res.answer).toBe("当 $f'(x_0)=0$ 且左右变号时取得极值。");
    expect(res.hasOpenThink).toBe(false);
  });

  it('handles arbitrary chunk boundaries splitting <think> and </think> mid-tag', () => {
    const full =
      '前言<think>第一步分析题干\n第二步代入公式</think>\n最终答案是 $42$。';
    const parser = new IncrementalThinkParser();
    let reasoning = '';
    let answer = '';

    // Feed 1 character at a time to stress-test every possible boundary
    for (const ch of full) {
      const { reasoningDelta, answerDelta } = parser.push(ch);
      reasoning += reasoningDelta;
      answer += answerDelta;
    }
    const flushed = parser.flush();
    reasoning += flushed.reasoningDelta;
    answer += flushed.answerDelta;

    expect(reasoning).toBe('第一步分析题干\n第二步代入公式');
    expect(answer).toBe('前言最终答案是 $42$。');
    expect(parser.isInsideThink).toBe(false);
  });

  it('handles multiple <think> blocks in a single stream', () => {
    const parser = new IncrementalThinkParser();
    const chunks = [
      '<thi',
      'nk>思考1</thi',
      'nk>\n段落1',
      '<think>思考2</think>\n段落2',
    ];
    let reasoning = '';
    let answer = '';
    for (const c of chunks) {
      const d = parser.push(c);
      reasoning += d.reasoningDelta;
      answer += d.answerDelta;
    }
    const tail = parser.flush();
    expect(reasoning + tail.reasoningDelta).toBe('思考1思考2');
    expect(answer + tail.answerDelta).toBe('段落1段落2');
  });

  it('handles unclosed <think> block during aborted/in-progress streaming', () => {
    const res = splitThinkTags('<think>正在推导中，尚未结束');
    expect(res.reasoning).toBe('正在推导中，尚未结束');
    expect(res.answer).toBe('');
    expect(res.hasOpenThink).toBe(true);
  });

  it('preserves literal < characters that are not think tags', () => {
    const parser = new IncrementalThinkParser();
    const d1 = parser.push('若 a < b 且 x <');
    const d2 = parser.push(' 10，则成立');
    const tail = parser.flush();
    expect(d1.answerDelta + d2.answerDelta + tail.answerDelta).toBe(
      '若 a < b 且 x < 10，则成立',
    );
    expect(d1.reasoningDelta + d2.reasoningDelta + tail.reasoningDelta).toBe('');
  });
});
