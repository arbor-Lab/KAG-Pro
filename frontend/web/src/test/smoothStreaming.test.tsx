import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import { MessageBubble } from '../components/chat/MessageBubble';
import type { ChatMessage } from '../types/chat';
import {
  computeSmoothCharsToReveal,
  getSafeStreamingPrefix,
} from '../utils/smoothStreaming';

describe('smoothStreaming adaptive pacing and syntax-safe prefixing', () => {
  it('increases per-frame reveal rate as backlog grows so total latency is never prolonged', () => {
    const small = computeSmoothCharsToReveal(8, 16.67);
    const medium = computeSmoothCharsToReveal(45, 16.67);
    const large = computeSmoothCharsToReveal(160, 16.67);

    expect(small).toBeGreaterThanOrEqual(1);
    expect(small).toBeLessThanOrEqual(2);
    expect(medium).toBeGreaterThan(small);
    expect(large).toBeGreaterThan(medium);
    expect(computeSmoothCharsToReveal(0, 16.67)).toBe(0);
  });

  it('never leaks partial inline or display LaTeX delimiters while streaming', () => {
    const text = '浓度公式为 $c = \\frac{20}{100} = 20\\%$。\n$$\n\\frac{20}{20+80} = 20\\%\n$$\n计算完成。';

    // Inside inline $...$
    const midInlineIdx = text.indexOf('\\frac{20}') + 4;
    const inlineSafe = getSafeStreamingPrefix(text, midInlineIdx);
    expect(inlineSafe).toBe('浓度公式为');
    expect(inlineSafe).not.toContain('$');

    // Once closing $ is reached, full inline math appears cleanly
    const afterInlineIdx = text.indexOf('。') + 1;
    expect(getSafeStreamingPrefix(text, afterInlineIdx)).toBe(
      '浓度公式为 $c = \\frac{20}{100} = 20\\%$。',
    );

    // Inside display $$...$$
    const midDisplayIdx = text.indexOf('20+80') + 3;
    const displaySafe = getSafeStreamingPrefix(text, midDisplayIdx);
    expect(displaySafe).toBe('浓度公式为 $c = \\frac{20}{100} = 20\\%$。');
    expect(displaySafe).not.toContain('$$');

    // After closing $$
    const afterDisplayIdx = text.indexOf('计算完成');
    expect(getSafeStreamingPrefix(text, afterDisplayIdx)).toContain('$$\n\\frac{20}{20+80} = 20\\%\n$$');
  });

  it('never leaks partial citations [1], bold **, fenced code headers, tables, or <<<QUIZ_CARD>>> tags', () => {
    const citeText = '遗传信息的携带者是核酸 [1]。';
    const midCite = citeText.indexOf('[1') + 2;
    expect(getSafeStreamingPrefix(citeText, midCite)).toBe('遗传信息的携带者是核酸');
    expect(getSafeStreamingPrefix(citeText, citeText.length)).toBe(citeText);

    const boldText = '注意区分 **核酸** 和细胞核。';
    const midBold = boldText.indexOf('核酸') + 1;
    expect(getSafeStreamingPrefix(boldText, midBold)).toBe('注意区分');
    expect(getSafeStreamingPrefix(boldText, boldText.indexOf(' 和'))).toBe('注意区分 **核酸**');

    const codeText = '示例：\n```python\nprint(1 + 1)\n```\n结束';
    // Halfway through opening fence line "```py"
    expect(getSafeStreamingPrefix(codeText, codeText.indexOf('python') + 2)).toBe('示例：');
    // Inside code block body: synthetically closed so CodeBlock renders cleanly
    const midCode = getSafeStreamingPrefix(codeText, codeText.indexOf('print(1') + 7);
    expect(midCode).toContain('```python\nprint(1');
    expect(midCode.endsWith('\n```')).toBe(true);

    const tableText = '对比如下：\n| 物理量 | 串联 |\n| --- | --- |\n| 电流 | 相等 |';
    // Halfway through separator row "| --" -> holds header & separator until complete
    const midSep = tableText.indexOf('| ---') + 4;
    expect(getSafeStreamingPrefix(tableText, midSep)).toBe('对比如下：');

    const quizText = '先想一步：总质量是多少克？\n<<<QUIZ_CARD>>>{"question":"总质量?"}<<<END_QUIZ_CARD>>>';
    for (let i = 1; i <= quizText.length; i += 1) {
      const safe = getSafeStreamingPrefix(quizText, i);
      expect(safe).not.toContain('<<<');
      expect(safe).not.toContain('QUIZ_CARD');
    }
  });
});

describe('MessageBubble smooth typewriter rendering (direct & guided)', () => {
  let rafQueue: Array<FrameRequestCallback> = [];
  let currentNow = 0;

  beforeEach(() => {
    rafQueue = [];
    currentNow = 0;
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {});
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  const flushFrame = (dt = 16.67) => {
    currentNow += dt;
    const pending = rafQueue.splice(0, rafQueue.length);
    for (const cb of pending) {
      cb(currentNow);
    }
  };

  it('reveals direct-mode streaming text progressively via rAF and flushes instantly on stream end', () => {
    const fullText = '盐水的浓度是 20% [1]。\n\n第一步计算溶质和溶剂的总质量，再代入公式求得结果。';
    const baseMsg: ChatMessage = {
      id: 'msg_smooth_direct',
      role: 'assistant',
      mode: 'direct',
      content: fullText,
      isStreaming: true,
      createdAt: 1,
      sources: [
        {
          citation_index: 1,
          source: 'gen_ele_oly_16.txt',
          text: '浓度=溶质/溶液×100%',
          score: 0.94,
          display_name: '小学奥数 — 浓度问题',
        },
      ],
    };

    const { rerender, container } = render(
      <MessageBubble
        message={baseMsg}
        isBusy={true}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    // Before frames run, progressive buffer hasn't dumped the entire chunk at once
    expect(container.textContent).not.toContain('代入公式求得结果');

    // Step one animation frame -> reveals only the first few characters
    act(() => {
      flushFrame();
    });
    const afterOneFrame = container.textContent || '';
    expect(afterOneFrame).toContain('盐');
    expect(afterOneFrame).not.toContain('代入公式求得结果');

    // Stream finishes -> immediately flushes the entire remaining text with 0 lag
    rerender(
      <MessageBubble
        message={{ ...baseMsg, isStreaming: false }}
        isBusy={false}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect(container.textContent).toContain('盐水的浓度是 20%');
    expect(container.textContent).toContain('代入公式求得结果');
  });

  it('reveals guided-mode text progressively via rAF without exposing quiz card tags', () => {
    const guidedText =
      '我们先拆成两小步，不急着报最终答案。\n你觉得这杯盐水的总质量是多少克？\n<<<QUIZ_CARD>>>{"question":"总质量"}<<<END_QUIZ_CARD>>>';

    const { rerender, container } = render(
      <MessageBubble
        message={{
          id: 'msg_smooth_guided_prog',
          role: 'assistant',
          mode: 'guided',
          content: guidedText,
          isStreaming: true,
          createdAt: 1,
        }}
        isBusy={true}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    act(() => {
      flushFrame();
    });
    const early = container.textContent || '';
    expect(early).toContain('我');
    expect(early).not.toContain('总质量是多少克');
    expect(early).not.toContain('<<<');

    // Flush to end on stream completion
    rerender(
      <MessageBubble
        message={{
          id: 'msg_smooth_guided_prog',
          role: 'assistant',
          mode: 'guided',
          content: guidedText,
          isStreaming: false,
          createdAt: 1,
        }}
        isBusy={false}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
      />,
    );
    expect(screen.getByRole('region', { name: '下一步追问' })).toHaveTextContent(
      '你觉得这杯盐水的总质量是多少克？',
    );
    expect(container.textContent).not.toContain('<<<QUIZ_CARD>>>');
  });

  it('reveals guided-mode text smoothly without exposing quiz card tags and respects prefers-reduced-motion', () => {
    const guidedText =
      '我们先拆成两小步，不急着报最终答案。\n你觉得这杯盐水的总质量是多少克？\n<<<QUIZ_CARD>>>{"question":"总质量"}<<<END_QUIZ_CARD>>>';

    // Mock prefers-reduced-motion: reduce -> immediate full display even while streaming
    vi.spyOn(window, 'matchMedia').mockImplementation(
      (query: string) =>
        ({
          matches: query === '(prefers-reduced-motion: reduce)',
          media: query,
          onchange: null,
          addListener: vi.fn(),
          removeListener: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          dispatchEvent: vi.fn(),
        }) as unknown as MediaQueryList,
    );

    render(
      <MessageBubble
        message={{
          id: 'msg_smooth_guided',
          role: 'assistant',
          mode: 'guided',
          content: guidedText,
          isStreaming: true,
          createdAt: 1,
        }}
        isBusy={true}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    expect(screen.getByText(/我们先拆成两小步/)).toBeInTheDocument();
    expect(screen.getByRole('region', { name: '下一步追问' })).toHaveTextContent(
      '你觉得这杯盐水的总质量是多少克？',
    );
    expect(document.body.textContent).not.toContain('<<<QUIZ_CARD>>>');
  });
});
