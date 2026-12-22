import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { DiagnosisCard } from './DiagnosisCard';
import { ReasoningTraceAccordion } from './ReasoningTraceAccordion';

describe('ReasoningTraceAccordion', () => {
  it('auto-expands while streaming and collapses to compact summary when done', () => {
    const thoughts = [
      {
        id: 't1',
        step: 'analysis',
        title: '问题分析',
        description: '学段: 高中，学科: 数学',
        timestamp: Date.now(),
      },
      {
        id: 't2',
        step: 'retrieval',
        title: '知识检索',
        description: '检索到 3 条相关教材片段',
        timestamp: Date.now(),
      },
    ];

    const { rerender } = render(
      <ReasoningTraceAccordion
        thoughts={thoughts}
        reasoningText="先分析导数与单调性的联系"
        isStreaming={true}
        sources={[
          { text: 'a', source: '教材1', score: 0.9 },
          { text: 'b', source: '教材2', score: 0.85 },
          { text: 'c', source: '教材3', score: 0.8 },
        ]}
      />,
    );

    // Expanded during streaming
    expect(screen.getByText('先分析导数与单调性的联系')).toBeInTheDocument();

    // Collapses once streaming completes
    rerender(
      <ReasoningTraceAccordion
        thoughts={thoughts}
        reasoningText="先分析导数与单调性的联系"
        isStreaming={false}
        durationMs={3400}
        sources={[
          { text: 'a', source: '教材1', score: 0.9 },
          { text: 'b', source: '教材2', score: 0.85 },
          { text: 'c', source: '教材3', score: 0.8 },
        ]}
        verification={{
          faith_score: 0.95,
          verdict: 'HIGH',
          details: '',
          supported_count: 3,
          contradicted_count: 0,
          contradicted_claims: [],
          total_claims: 3,
          revised: false,
          from_cache: false,
        }}
      />,
    );

    const summaryBtn = screen.getByRole('button');
    expect(summaryBtn).toHaveTextContent('已思考 3.4 秒 · 检索 3 条教材证据 · 事实核验通过');
    expect(screen.queryByText('先分析导数与单调性的联系')).not.toBeInTheDocument();

    // Clicking expands the full reasoning timeline
    fireEvent.click(summaryBtn);
    expect(screen.getByText('先分析导数与单调性的联系')).toBeInTheDocument();
  });
});

describe('DiagnosisCard', () => {
  it('renders diagnosis details and invokes record-answer callbacks', () => {
    const onRecord = vi.fn();
    render(
      <DiagnosisCard
        diagnosis={{
          error_type: '公式误用',
          knowledge_point: '牛顿第二定律',
          hint: '先根据 a = F / m 计算加速度',
          confidence: 0.9,
          student_answer: '3 m/s',
          correct_answer: '6 m/s',
          question: '2kg物体受6N力2s后的速度',
          feedback: '漏乘了时间',
        }}
        status="idle"
        onRecordAnswer={onRecord}
      />,
    );

    expect(screen.getByText(/公式误用/)).toBeInTheDocument();
    expect(screen.getByText('牛顿第二定律')).toBeInTheDocument();
    expect(screen.getByText('3 m/s')).toBeInTheDocument();
    expect(screen.getByText('6 m/s')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '记录已掌握' }));
    expect(onRecord).toHaveBeenCalledWith('牛顿第二定律', true);

    fireEvent.click(screen.getByRole('button', { name: '仍需巩固' }));
    expect(onRecord).toHaveBeenCalledWith('牛顿第二定律', false);
  });
});
