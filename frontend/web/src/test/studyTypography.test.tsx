import { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ComposerBar } from '../components/chat/ComposerBar';
import { MessageBubble } from '../components/chat/MessageBubble';
import { QuizCardPanel } from '../components/chat/QuizCardPanel';
import { SourceEvidenceTab } from '../components/inspector/SourceEvidenceTab';
import { useChatStore } from '../stores/chatStore';
import type { TutorMode } from '../types/api';
import type { ChatMessage } from '../types/chat';
import {
  extractFirstStepHint,
  parseDirectAnswer,
  parseGuidedAnswer,
  stripQuizCardMarkup,
} from '../utils/studyFormatter';
import {
  assembleDisplayLabel,
  resolveDisplaySource,
  sanitizeReasoningDetail,
} from '../utils/textbookSourceMeta';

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

describe('studyFormatter utilities', () => {
  it('strips complete and partial streaming <<<QUIZ_CARD>>> blocks cleanly', () => {
    const complete =
      '先把溶质和溶剂相加。你觉得总质量是多少？\n<<<QUIZ_CARD>>>\n{"question":"q"}\n<<<END_QUIZ_CARD>>>';
    expect(stripQuizCardMarkup(complete)).toBe('先把溶质和溶剂相加。你觉得总质量是多少？');

    const partial = '先把溶质和溶剂相加。\n<<<QUIZ_CARD>>>\n{"question":"正在流式';
    expect(stripQuizCardMarkup(partial)).toBe('先把溶质和溶剂相加。');
  });

  it('parses direct-mode lead sentence with trailing citations, math blocks, and uncovered footnote', () => {
    const text = [
      '原电池中发生氧化反应的是负极 [1]。',
      '电子从负极流出，锌失去电子生成 $Zn^{2+}$，半反应式为：',
      '$$Zn - 2e^- = Zn^{2+}$$',
      '正极则发生还原反应 [2]。（注：教材未覆盖，以上为一般知识补充）',
    ].join('\n');

    const parsed = parseDirectAnswer(text);
    expect(parsed.leadSentence).toBe('原电池中发生氧化反应的是负极 [1]。');
    expect(parsed.bodyMarkdown).toContain('$$\nZn - 2e^- = Zn^{2+}\n$$');
    expect(parsed.bodyMarkdown).toContain('正极则发生还原反应 [2]。');
    expect(parsed.footnote).toBe('注：教材未覆盖，以上为一般知识补充');
  });

  it('separates guided-mode scaffolding prose and the single trailing follow-up question', () => {
    const text =
      '先找题目里的两个量：盐 20 克是溶质，水 80 克是溶剂。溶液质量要把溶质和溶剂合在一起算。\n你觉得这杯盐水的总质量一共是多少克？';
    const parsed = parseGuidedAnswer(text);
    expect(parsed.scaffoldingMarkdown).toContain('盐 20 克是溶质');
    expect(parsed.trailingQuestion).toBe('你觉得这杯盐水的总质量一共是多少克？');
  });

  it('extracts a first-step-only hint without leaking final numeric result or answer key', () => {
    const hint = extractFirstStepHint(
      '溶液质量=溶质+溶剂=20+80=100克，再代入浓度公式。',
      'B',
      '浓度问题',
    );
    expect(hint).toContain('溶液质量 = 溶质+溶剂');
    expect(hint).not.toContain('100克');
    expect(hint).not.toContain('20+80');
  });
});

describe('Direct mode typography, muted superscript citations, and source layering', () => {
  it('renders lightweight lead conclusion, hoverable/clickable [1][2] superscripts, and layered source list', () => {
    const onOpenInspector = vi.fn();
    const message: ChatMessage = {
      id: 'msg_direct_1',
      role: 'assistant',
      mode: 'direct',
      createdAt: Date.now(),
      stage: '高中',
      content: [
        '原电池中发生氧化反应的是负极 [1]。',
        '锌原子失去电子生成 $Zn^{2+}$，同时立方根写作 $\\sqrt[3]{8}=2$ 不受角标影响。',
        '$$Zn - 2e^- = Zn^{2+}$$',
        '正极得到电子发生还原反应 [2]。',
      ].join('\n'),
      sources: [
        {
          citation_index: 1,
          source: 'gen_hig_che_04.txt',
          score: 0.93,
          text: '原电池负极失去电子发生氧化反应。',
          stage: '高中',
          subject: '化学',
          edition: '苏教版',
          knowledge_point: '原电池原理',
          display_name: '高中化学 · 苏教版 — 原电池原理',
        },
        {
          citation_index: 2,
          source: 'gen_hig_che_05.txt',
          score: 0.87,
          text: '原电池正极得到电子发生还原反应。',
          stage: '高中',
          subject: '化学',
          edition: '苏教版',
          knowledge_point: '原电池电极反应',
          display_name: '高中化学 · 苏教版 — 原电池电极反应',
        },
      ],
      citations: [
        {
          index: 1,
          marker: '[1]',
          source: 'gen_hig_che_04.txt',
          score: 0.93,
          stage: '高中',
          subject: '化学',
          edition: '苏教版',
          knowledge_point: '原电池原理',
          display_name: '高中化学 · 苏教版 — 原电池原理',
        },
        {
          index: 2,
          marker: '[2]',
          source: 'gen_hig_che_05.txt',
          score: 0.87,
          stage: '高中',
          subject: '化学',
          edition: '苏教版',
          knowledge_point: '原电池电极反应',
          display_name: '高中化学 · 苏教版 — 原电池电极反应',
        },
      ],
    };

    render(
      <MessageBubble
        message={message}
        isBusy={false}
        onRegenerate={vi.fn()}
        onOpenInspector={onOpenInspector}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    // Lightweight lead callout contains first sentence and binds [1]。 inside .study-citation-group
    const lead = screen.getByTestId('direct-lead-conclusion');
    expect(lead).toHaveTextContent('原电池中发生氧化反应的是负极');
    const leadGroup = lead.querySelector('.study-citation-group');
    expect(leadGroup).not.toBeNull();
    expect(leadGroup?.textContent).toBe('负极1。');

    // Superscript citation button uses packaged textbook label (never raw filename)
    const cite1 = screen.getByLabelText(/查看来源 \[1\]：高中化学 · 苏教版/);
    expect(cite1.tagName).toBe('BUTTON');
    expect(cite1.closest('sup')).not.toBeNull();

    // KaTeX math with [3] optional arg is preserved intact (no bogus citation button for [3])
    expect(screen.queryByLabelText(/查看来源 \[3\]/)).toBeNull();

    fireEvent.focus(cite1);
    const tooltip = document.querySelector('[role="tooltip"]');
    expect(tooltip).not.toBeNull();
    expect(tooltip?.textContent).toContain('高中化学 · 苏教版');
    expect(tooltip?.textContent).toContain('原电池负极失去电子发生氧化反应。');
    expect(tooltip?.textContent).not.toMatch(/gen_|\.txt/i);

    fireEvent.click(cite1);
    expect(onOpenInspector).toHaveBeenCalledWith('msg_direct_1', 'sources', 0);

    // Centered display math block renders with .katex-display
    expect(document.querySelector('.katex-display')).not.toBeNull();

    // End-of-message layered source list shows packaged Wenzhou textbook + topic, ZERO raw filenames
    const sourceSection = screen.getByLabelText('参考来源');
    expect(sourceSection).toHaveTextContent('高中化学 · 苏教版');
    expect(document.body.innerHTML).not.toMatch(/gen_hig_che_|\.txt/i);
  });
});

describe('Guided mode question elevation, guided_state indicator, and 2-stall gate', () => {
  const baseGuidedMessage = (stuckCount: number, fallbackFull = false): ChatMessage => ({
    id: `msg_guided_${stuckCount}`,
    role: 'assistant',
    mode: 'guided',
    createdAt: Date.now(),
    content:
      '先分清两个量：盐 20 克是溶质，水 80 克是溶剂。\n你觉得这杯盐水的总质量是多少克？',
    guidedState: {
      stuck_count: stuckCount,
      attempt_status: stuckCount === 0 ? 'initial' : 'stuck',
      action:
        fallbackFull || stuckCount >= 2
          ? 'fallback_full'
          : stuckCount === 1
            ? 'hint_first_step'
            : 'probe',
      fallback_full_explanation: fallbackFull,
      kp_id: '浓度问题',
    },
  });

  it('elevates the trailing question card and hides full explanation button when stuck_count < 2', () => {
    const { rerender } = render(
      <MessageBubble
        message={baseGuidedMessage(0, false)}
        isBusy={false}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
        onRequestFullExplanation={vi.fn()}
      />,
    );

    expect(screen.getByText('摸底定位')).toBeInTheDocument();
    const questionCard = screen.getByRole('region', { name: '下一步追问' });
    expect(questionCard).toHaveTextContent('你觉得这杯盐水的总质量是多少克？');
    expect(screen.queryByRole('button', { name: '查看完整解析' })).not.toBeInTheDocument();

    // Still hidden at stuck_count = 1
    rerender(
      <MessageBubble
        message={baseGuidedMessage(1, false)}
        isBusy={false}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
        onRequestFullExplanation={vi.fn()}
      />,
    );
    expect(screen.getByText('第一步提示')).toBeInTheDocument();
    expect(screen.getByText('轻提示 1/2')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '查看完整解析' })).not.toBeInTheDocument();
  });

  it('reveals full explanation entry ONLY after 2 consecutive stalls', () => {
    const onRequestFull = vi.fn();
    render(
      <MessageBubble
        message={baseGuidedMessage(2, true)}
        isBusy={false}
        onRegenerate={vi.fn()}
        onOpenInspector={vi.fn()}
        onRecordDiagnosisAnswer={vi.fn()}
        onOpenLightbox={vi.fn()}
        onSolveProblem={vi.fn()}
        onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
        onRequestFullExplanation={onRequestFull}
      />,
    );

    expect(screen.getByText('完整解析已解锁')).toBeInTheDocument();
    const fullBtn = screen.getByRole('button', { name: '查看完整解析' });
    fireEvent.click(fullBtn);
    expect(onRequestFull).toHaveBeenCalledTimes(1);
  });
});

describe('QuizCardPanel keyboard interaction, first-step hint, and 2-miss unlock', () => {
  const sampleCard = {
    question: '20克盐溶解在80克水中，溶液总质量是多少？',
    options: ['A. 80克', 'B. 100克', 'C. 120克'],
    answer: 'B',
    explanation: '溶液质量=溶质+溶剂=20+80=100克',
    kp_id: '浓度问题',
  };

  it('supports keyboard navigation, gives first-step hint on wrong answer, and reveals full entry after 2 misses', () => {
    const onSelect = vi.fn();
    const onFull = vi.fn();

    render(
      <QuizCardPanel
        quizCard={sampleCard}
        onSelectOption={onSelect}
        onRequestFullExplanation={onFull}
      />,
    );

    const radios = screen.getAllByRole('radio');
    expect(radios).toHaveLength(3);

    // Arrow key navigation moves focus between options
    radios[0].focus();
    fireEvent.keyDown(radios[0], { key: 'ArrowDown' });
    expect(document.activeElement).toBe(radios[1]);

    // 1st wrong answer: first-step hint ONLY, no full explanation button yet
    fireEvent.click(radios[0]);
    expect(onSelect).toHaveBeenCalledWith('A. 80克', false);
    expect(screen.getByRole('status')).toHaveTextContent('溶液质量 = 溶质+溶剂');
    expect(screen.getByRole('status')).not.toHaveTextContent('100克');
    expect(screen.queryByRole('button', { name: '查看完整解析' })).not.toBeInTheDocument();

    // 2nd wrong answer: unlocks "查看完整解析"
    fireEvent.click(radios[2]);
    expect(onSelect).toHaveBeenCalledWith('C. 120克', false);
    const fullBtn = screen.getByRole('button', { name: '查看完整解析' });
    fireEvent.click(fullBtn);
    expect(onFull).toHaveBeenCalledTimes(1);

    // Correct answer shows full explanation
    fireEvent.click(radios[1]);
    expect(onSelect).toHaveBeenCalledWith('B. 100克', true);
    expect(screen.getByRole('status')).toHaveTextContent('回答正确');
    expect(screen.getByRole('status')).toHaveTextContent('20+80=100克');
  });
});

describe('ComposerBar direct/guided mode switching', () => {
  it('switches modes freely without losing typed draft input', () => {
    function ControlledComposer() {
      const [mode, setMode] = useState<TutorMode>('direct');
      return (
        <ComposerBar
          isStreaming={false}
          showReasoning={true}
          tutorMode={mode}
          onToggleReasoning={vi.fn()}
          onChangeTutorMode={setMode}
          onSend={vi.fn()}
          onSendVisual={vi.fn()}
          onStop={vi.fn()}
        />
      );
    }

    render(<ControlledComposer />);

    const textarea = screen.getByLabelText('输入问题') as HTMLTextAreaElement;
    expect(textarea.placeholder).toBe('速答模式：直接给结论和讲解，输入你的问题…');
    expect(textarea.placeholder).not.toMatch(/粘贴|拖拽/);
    const uploadBtn = screen.getByRole('button', { name: '上传图片' });
    expect(uploadBtn).toHaveAttribute('title', '上传图片');
    expect(uploadBtn).toHaveAttribute('aria-label', '上传图片');
    expect(document.body.innerHTML).not.toMatch(/粘贴|拖拽|Ctrl\/Cmd\+V|题目图片/);
    expect(screen.queryByRole('button', { name: '切回速答' })).not.toBeInTheDocument();

    fireEvent.change(textarea, {
      target: { value: '把20克盐溶解在80克水中，盐水的浓度是多少？' },
    });
    expect(textarea.value).toBe('把20克盐溶解在80克水中，盐水的浓度是多少？');

    // Switch to guided mode via bottom-left segmented control
    fireEvent.click(screen.getByRole('radio', { name: '引导' }));
    expect(screen.getByRole('radio', { name: '引导' })).toHaveAttribute('aria-checked', 'true');
    expect(textarea.placeholder).toBe(
      '引导模式：分步启发提问，先帮你理清思路、不直接剧透答案，输入题目或你卡住的地方…',
    );
    expect(screen.queryByRole('button', { name: '切回速答' })).not.toBeInTheDocument();
    expect(textarea.value).toBe('把20克盐溶解在80克水中，盐水的浓度是多少？');

    // Switch back to direct mode via bottom-left segmented control
    fireEvent.click(screen.getByRole('radio', { name: '速答' }));
    expect(screen.getByRole('radio', { name: '速答' })).toHaveAttribute('aria-checked', 'true');
    expect(textarea.placeholder).toBe('速答模式：直接给结论和讲解，输入你的问题…');
    expect(textarea.value).toBe('把20克盐溶解在80克水中，盐水的浓度是多少？');
  });
});

describe('chatStore guided mode SSE pass-through', () => {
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

  it('sends mode and guided_context, stores citations/quiz_card/guided_state, and cleans raw quiz markup', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSseResponse([
        'event: answer_delta\ndata: {"content":"先回忆电子得失。失去电子是氧化还是还原？\\n<<<QUIZ_CARD>>>{\\"question\\":\\"失去电子属于？\\"}<<<END_QUIZ_CARD>>>"}\n\n',
        'event: meta\ndata: {"stage":"高中","mode":"guided","answer":"先回忆电子得失。失去电子是氧化还是还原？","citations":[{"index":1,"marker":"[1]","source":"chem_1.txt","score":0.91}],"sources":[{"citation_index":1,"text":"原电池负极失去电子发生氧化反应。","source":"chem_1.txt","score":0.91}],"quiz_card":{"question":"失去电子的过程属于？","options":["A. 氧化反应","B. 还原反应"],"answer":"A","explanation":"失电子化合价升高为氧化反应","kp_id":"原电池"},"guided_state":{"stuck_count":0,"attempt_status":"initial","action":"probe","fallback_full_explanation":false,"kp_id":"原电池"}}\n\n',
        'event: done\ndata: {}\n\n',
      ]),
    );

    await useChatStore
      .getState()
      .sendMessage('原电池中发生氧化反应的是正极还是负极？', { mode: 'guided' });

    const reqBody = JSON.parse(String(fetchSpy.mock.calls[0][1]?.body));
    expect(reqBody.mode).toBe('guided');
    expect(reqBody.guided_context).toEqual({ include_quiz_card: true });

    const assistantMsg = useChatStore.getState().sessions[0].messages[1];
    expect(assistantMsg.mode).toBe('guided');
    expect(assistantMsg.content).toBe('先回忆电子得失。失去电子是氧化还是还原？');
    expect(assistantMsg.content).not.toContain('<<<QUIZ_CARD>>>');
    expect(assistantMsg.quizCard?.answer).toBe('A');
    expect(assistantMsg.guidedState?.action).toBe('probe');
    expect(assistantMsg.citations?.[0].marker).toBe('[1]');
  });
});

describe('Frontend consumption of backend display metadata & zero raw-filename leakage', () => {
  it('prefers backend display metadata, assembles structured fields, and falls back safely without hardcoded editions', () => {
    // 1. Uses backend display_name directly (manifest single source of truth)
    const fromBackend = resolveDisplaySource({
      source: 'gen_hig_bio_02.txt',
      stage: '高中',
      subject: '生物',
      edition: '浙科版',
      knowledge_point: '细胞的结构与功能',
      display_name: '高中生物 · 浙科版 — 细胞的结构与功能',
    });
    expect(fromBackend.fullLabel).toBe('高中生物 · 浙科版 — 细胞的结构与功能');
    expect(fromBackend.edition).toBe('浙科版');

    // 2. Assembles from structured backend fields when display_name is absent
    const assembled = assembleDisplayLabel('初中', '英语', '外研版', '一般过去时');
    expect(assembled.fullLabel).toBe('初中英语 · 外研版 — 一般过去时');

    const unmapped = resolveDisplaySource({
      source: 'gen_ele_oly_16.txt',
      stage: '小学',
      subject: '奥数',
      edition: null,
      knowledge_point: '浓度问题',
      display_name: '小学奥数 — 浓度问题',
    });
    expect(unmapped.edition).toBeNull();
    expect(unmapped.fullLabel).toBe('小学奥数 — 浓度问题');

    // 3. Fallback when backend metadata is absent: broad stage+subject only, NO hardcoded edition, NO raw filename
    const legacyFallback = resolveDisplaySource({
      source: 'gen_hig_bio_02.txt',
    });
    expect(legacyFallback.edition).toBeNull();
    expect(legacyFallback.fullLabel).toBe('高中生物 — 生物知识点');
    expect(legacyFallback.fullLabel).not.toMatch(/gen_|\.txt/);

    // 4. Reasoning detail sanitization uses backend display_name when available
    const sanitized = sanitizeReasoningDetail(
      'gen_hig_bio_02.txt(0.93)；gen_ele_oly_16.txt(0.88)',
      [
        {
          source: 'gen_hig_bio_02.txt',
          display_name: '高中生物 · 浙科版 — 细胞的结构与功能',
        },
        {
          source: 'gen_ele_oly_16.txt',
          display_name: '小学奥数 — 浓度问题',
        },
      ],
    );
    expect(sanitized).toContain('高中生物 · 浙科版 — 细胞的结构与功能');
    expect(sanitized).toContain('小学奥数 — 浓度问题');
    expect(sanitized).not.toMatch(/gen_|\.txt/);
  });

  it('never leaks raw filenames in SourceEvidenceTab, CitationSourceList, tooltip, aria-label, or title, and binds guided inline citations atomically', () => {
    const sources = [
      {
        citation_index: 1,
        source: 'gen_hig_bio_02.txt',
        score: 0.93,
        text: '核酸是细胞内携带遗传信息的物质，包括 DNA 和 RNA。',
        stage: '高中',
        subject: '生物',
        edition: '浙科版',
        knowledge_point: '细胞的结构与功能',
        display_name: '高中生物 · 浙科版 — 细胞的结构与功能',
      },
      {
        citation_index: 2,
        source: 'gen_hig_bio_06.txt',
        score: 0.88,
        text: '细胞核是遗传信息库，是细胞代谢和遗传的控制中心。',
        stage: '高中',
        subject: '生物',
        edition: '浙科版',
        knowledge_point: '细胞核的结构与功能',
        display_name: '高中生物 · 浙科版 — 细胞核的结构与功能',
      },
    ];

    const guidedMsg: ChatMessage = {
      id: 'msg_guided_bio',
      role: 'assistant',
      mode: 'guided',
      stage: '高中',
      createdAt: Date.now(),
      content:
        '在细胞结构层面，存放并控制遗传信息的是细胞核 [1][2]。\n你能区分“遗传信息的携带者”和“控制中心”吗 [1]？',
      sources,
      citations: [
        {
          index: 1,
          marker: '[1]',
          source: 'gen_hig_bio_02.txt',
          score: 0.93,
          display_name: '高中生物 · 浙科版 — 细胞的结构与功能',
        },
        {
          index: 2,
          marker: '[2]',
          source: 'gen_hig_bio_06.txt',
          score: 0.88,
          display_name: '高中生物 · 浙科版 — 细胞核的结构与功能',
        },
      ],
      guidedState: {
        stuck_count: 0,
        attempt_status: 'initial',
        action: 'probe',
        fallback_full_explanation: false,
        kp_id: '核酸与遗传信息',
      },
    };

    const { container } = render(
      <>
        <MessageBubble
          message={guidedMsg}
          isBusy={false}
          onRegenerate={vi.fn()}
          onOpenInspector={vi.fn()}
          onRecordDiagnosisAnswer={vi.fn()}
          onOpenLightbox={vi.fn()}
          onSolveProblem={vi.fn()}
          onFavoriteMessage={vi.fn().mockResolvedValue(undefined)}
        />
        <SourceEvidenceTab
          sources={sources}
          highlightedIndex={0}
          sourceContext={{ stage: '高中', kpId: '核酸与遗传信息' }}
        />
      </>,
    );

    // Guided prose binds 胞核 + [1][2] + 。 and 吗 + [1] + ？ atomically so citations never orphan
    const groups = container.querySelectorAll('.study-citation-group');
    expect(groups.length).toBeGreaterThanOrEqual(2);
    expect(groups[0].textContent).toBe('胞核12。');
    expect(groups[1].textContent).toBe('吗1？');

    // Every rendered label (evidence tab, source list, aria-labels, titles) has ZERO raw filenames
    expect(container.innerHTML).not.toMatch(/gen_hig_bio_|\.txt/i);
    expect(container.textContent).toContain('高中生物 · 浙科版 — 细胞的结构与功能');
    expect(container.textContent).toContain('高中生物 · 浙科版 — 细胞核的结构与功能');
  });
});
