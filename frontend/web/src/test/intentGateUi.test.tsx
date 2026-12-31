import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { MessageBubble } from '../components/chat/MessageBubble';
import type { ChatMessage } from '../types/chat';

function makeBaseCallbacks() {
  return {
    isBusy: false,
    onRegenerate: vi.fn(),
    onOpenInspector: vi.fn(),
    onRecordDiagnosisAnswer: vi.fn(),
    onOpenLightbox: vi.fn(),
    onSolveProblem: vi.fn(),
    onFavoriteMessage: vi.fn().mockResolvedValue(undefined),
  };
}

describe('Non-study intent UI presentation', () => {
  it.each(['direct', 'guided'] as const)(
    'renders greeting reply cleanly without thinking trace, citations, or lead/question cards in %s mode',
    (mode) => {
      const msg: ChatMessage = {
        id: `msg-greet-${mode}`,
        role: 'assistant',
        mode,
        stage: '通用',
        content: '你好！今天想一起弄懂什么知识点？你可以直接发一道题目，或者告诉我你卡住的概念。',
        createdAt: Date.now(),
        thoughts: [],
        sources: [],
        citations: [],
        timings: { total_ms: 1.2 },
        analysis: {
          stage: '通用',
          subject: '通用',
          knowledge_module: '',
          intent: 'greeting',
        },
      };

      const { container } = render(
        <MessageBubble message={msg} {...makeBaseCallbacks()} />,
      );

      expect(screen.getByText(/你好！今天想一起弄懂什么知识点/)).toBeInTheDocument();
      expect(screen.getByText('通用')).toBeInTheDocument();
      expect(screen.queryByText('引导模式')).not.toBeInTheDocument();
      expect(screen.queryByText(/教材证据/)).not.toBeInTheDocument();
      expect(screen.queryByText(/已思考/)).not.toBeInTheDocument();
      expect(screen.queryByText(/参考来源/)).not.toBeInTheDocument();
      expect(screen.queryByText('耗时与核验')).not.toBeInTheDocument();
      expect(container.querySelector('[data-testid="direct-lead-conclusion"]')).toBeNull();
      expect(container.querySelector('[data-testid="guided-question-card"]')).toBeNull();
    },
  );

  it('still renders thinking trace, citations, and 通用 badge for an uncertain study follow-up', () => {
    const msg: ChatMessage = {
      id: 'msg-followup',
      role: 'assistant',
      mode: 'direct',
      stage: '通用',
      content: '第二步把因式分解的结果分别令每个因式等于 0，解得 x=2 或 x=3 [1]。',
      createdAt: Date.now(),
      thoughts: [
        {
          id: 't1',
          step: 'retrieval',
          title: '知识检索',
          description: '检索到 1 条相关教材片段',
          timestamp: Date.now(),
        },
      ],
      sources: [
        {
          citation_index: 1,
          source: 'gen_mid_math_01.txt',
          text: '一元二次方程因式分解法。',
          score: 0.89,
          stage: '初中',
          subject: '数学',
          edition: '浙教版',
          knowledge_point: '一元二次方程',
          display_name: '初中数学 · 浙教版 — 一元二次方程',
        },
      ],
      citations: [
        {
          index: 1,
          marker: '[1]',
          source: 'gen_mid_math_01.txt',
          score: 0.89,
          stage: '初中',
          subject: '数学',
          edition: '浙教版',
          knowledge_point: '一元二次方程',
          display_name: '初中数学 · 浙教版 — 一元二次方程',
        },
      ],
      analysis: {
        stage: '通用',
        subject: '通用',
        knowledge_module: '',
        intent: 'study',
      },
    };

    const { container } = render(
      <MessageBubble message={msg} {...makeBaseCallbacks()} />,
    );

    expect(screen.getByText('通用')).toBeInTheDocument();
    expect(screen.getByText(/检索 1 条教材证据/)).toBeInTheDocument();
    expect(container.querySelector('[data-testid="direct-lead-conclusion"]')).not.toBeNull();
    expect(screen.getByText(/初中数学 · 浙教版/)).toBeInTheDocument();
  });
});
