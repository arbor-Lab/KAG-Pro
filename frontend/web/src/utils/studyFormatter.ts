import type { CitationItem, GuidedState, SourceItem } from '../types/api';
import {
  resolveDisplaySource,
  type SourceFormattingContext,
} from './textbookSourceMeta';

const COMPLETE_QUIZ_CARD_RE = /<<<QUIZ_CARD>>>[\s\S]*?<<<END_QUIZ_CARD>>>/g;
const TRAILING_PARTIAL_QUIZ_RE = /\n*<<<(?:Q(?:U(?:I(?:Z(?:_(?:C(?:A(?:R(?:D(?:>(?:>(?:>[\s\S]*)?)?)?)?)?)?)?)?)?)?)?)?$/;

const UNCOVERED_NOTE_RE =
  /[（(]\s*注\s*[：:]\s*[^）)\n]*教材未覆盖[^）)\n]*[）)]\s*$/;

/**
 * Strip complete or in-progress <<<QUIZ_CARD>>>...<<<END_QUIZ_CARD>>> markup
 * so raw JSON blocks never flash into rendered prose during SSE streaming.
 */
export function stripQuizCardMarkup(text: string): string {
  if (!text) return '';
  return text
    .replace(COMPLETE_QUIZ_CARD_RE, '')
    .replace(TRAILING_PARTIAL_QUIZ_RE, '')
    .trimEnd();
}

/**
 * Split trailing textbook-uncovered disclaimer note (if any) so it can be
 * displayed as a subtle secondary footnote rather than crowding main prose.
 */
export function extractUncoveredFootnote(text: string): {
  body: string;
  footnote: string | null;
} {
  const trimmed = text.trim();
  const match = UNCOVERED_NOTE_RE.exec(trimmed);
  if (!match) {
    return { body: trimmed, footnote: null };
  }
  const footnote = match[0].replace(/^[（(]|[）)]$/g, '').trim();
  const body = trimmed.slice(0, match.index).trimEnd();
  return { body, footnote };
}

/**
 * Ensure standalone $$...$$ display math blocks have surrounding blank lines
 * and preserve natural single-newline breaks in plain-text KAG-Pro answers
 * without disturbing Markdown tables, lists, headings, or fenced code blocks.
 */
export function normalizeStudyMarkdown(text: string): string {
  if (!text) return '';
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const out: string[] = [];
  let inCodeFence = false;
  let inMathBlock = false;

  const isStructuralLine = (line: string): boolean => {
    const t = line.trim();
    if (!t) return true;
    return (
      t.startsWith('#') ||
      t.startsWith('|') ||
      t.startsWith('>') ||
      /^[-*+]\s+/.test(t) ||
      /^\d+[.)、]\s+/.test(t) ||
      t === '---' ||
      t === '***'
    );
  };

  for (let i = 0; i < lines.length; i += 1) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (trimmed.startsWith('```')) {
      inCodeFence = !inCodeFence;
      out.push(rawLine);
      continue;
    }

    if (inCodeFence) {
      out.push(rawLine);
      continue;
    }

    // Standalone single-line display math: $$ ... $$
    // Expand to fenced multi-line $$\n...\n$$ so remark-math v6 emits display math (.katex-display)
    if (!inMathBlock && /^\$\$[\s\S]+\$\$$/.test(trimmed) && trimmed.length > 4) {
      const innerMath = trimmed.slice(2, -2).trim();
      if (innerMath) {
        if (out.length > 0 && out[out.length - 1].trim() !== '') {
          out.push('');
        }
        out.push('$$', innerMath, '$$');
        if (i + 1 < lines.length && lines[i + 1].trim() !== '') {
          out.push('');
        }
        continue;
      }
    }

    // Multi-line display math delimiter $$
    if (trimmed === '$$') {
      if (!inMathBlock && out.length > 0 && out[out.length - 1].trim() !== '') {
        out.push('');
      }
      inMathBlock = !inMathBlock;
      out.push(rawLine);
      if (!inMathBlock && i + 1 < lines.length && lines[i + 1].trim() !== '') {
        out.push('');
      }
      continue;
    }

    if (inMathBlock) {
      out.push(rawLine);
      continue;
    }

    // Preserve single-newline paragraph breaks between plain prose lines
    if (
      out.length > 0 &&
      trimmed !== '' &&
      out[out.length - 1].trim() !== '' &&
      !isStructuralLine(trimmed) &&
      !isStructuralLine(out[out.length - 1])
    ) {
      out.push('');
    }

    out.push(rawLine);
  }

  return out.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

/**
 * Find the end offset (exclusive) of the first complete sentence in a paragraph,
 * ignoring sentence-like characters inside LaTeX ($...$, $$...$$) or brackets.
 * Keeps immediately following citation markers like [1][2] attached to the sentence.
 */
function findFirstSentenceEnd(paragraph: string): number {
  let inInlineMath = false;
  let inDisplayMath = false;
  let parenDepth = 0;

  for (let i = 0; i < paragraph.length; i += 1) {
    const ch = paragraph[i];
    const next = paragraph[i + 1] ?? '';

    if (ch === '\\' && next) {
      i += 1;
      continue;
    }

    if (ch === '$' && next === '$' && !inInlineMath) {
      inDisplayMath = !inDisplayMath;
      i += 1;
      continue;
    }

    if (ch === '$' && !inDisplayMath) {
      inInlineMath = !inInlineMath;
      continue;
    }

    if (inInlineMath || inDisplayMath) continue;

    if (ch === '(' || ch === '（' || ch === '「' || ch === '《') {
      parenDepth += 1;
      continue;
    }
    if ((ch === ')' || ch === '）' || ch === '」' || ch === '》') && parenDepth > 0) {
      parenDepth -= 1;
      continue;
    }

    if (parenDepth > 0) continue;

    const isZhEnd = ch === '。' || ch === '！' || ch === '？';
    const isEnEnd =
      (ch === '.' || ch === '!' || ch === '?') &&
      (next === '' || next === ' ' || next === '\n' || next === '[') &&
      !(i > 0 && /\d/.test(paragraph[i - 1]) && ch === '.');

    if (isZhEnd || isEnEnd) {
      let end = i + 1;
      // Attach any trailing closing quote/bracket or citation markers like [1][2]
      while (end < paragraph.length) {
        const rest = paragraph.slice(end);
        const citeMatch = /^\s*\[(?:来源|教材|参考)?\d{1,2}\]/.exec(rest);
        if (citeMatch) {
          end += citeMatch[0].length;
          continue;
        }
        if (/^[”’」》]/.test(rest)) {
          end += 1;
          continue;
        }
        break;
      }
      return end;
    }
  }

  return -1;
}

export interface ParsedDirectAnswer {
  leadSentence: string | null;
  bodyMarkdown: string;
  footnote: string | null;
}

/**
 * Structure a direct-mode answer so its opening conclusion sentence receives
 * lightweight editorial emphasis (never full-paragraph bold), while keeping
 * follow-up explanation paragraphs, math blocks, and footnotes cleanly layered.
 */
export function parseDirectAnswer(rawContent: string): ParsedDirectAnswer {
  const clean = stripQuizCardMarkup(rawContent);
  if (!clean.trim()) {
    return { leadSentence: null, bodyMarkdown: '', footnote: null };
  }

  const { body, footnote } = extractUncoveredFootnote(clean);
  if (!body) {
    return { leadSentence: null, bodyMarkdown: '', footnote };
  }

  const trimmed = body.trim();
  // Do not force lead extraction when answer begins with structured Markdown syntax
  if (/^(#{1,6}\s|```|>|\||[-*+]\s|\$\$)/.test(trimmed)) {
    return {
      leadSentence: null,
      bodyMarkdown: normalizeStudyMarkdown(trimmed),
      footnote,
    };
  }

  const firstNewline = trimmed.indexOf('\n');
  const firstPara = firstNewline === -1 ? trimmed : trimmed.slice(0, firstNewline).trim();
  const restAfterFirstPara = firstNewline === -1 ? '' : trimmed.slice(firstNewline + 1).trim();

  const sentenceEnd = findFirstSentenceEnd(firstPara);
  if (sentenceEnd !== -1 && sentenceEnd <= 160) {
    const lead = firstPara.slice(0, sentenceEnd).trim();
    const firstParaRemainder = firstPara.slice(sentenceEnd).trim();
    const remainingParts = [firstParaRemainder, restAfterFirstPara].filter(Boolean);
    return {
      leadSentence: lead,
      bodyMarkdown: normalizeStudyMarkdown(remainingParts.join('\n\n')),
      footnote,
    };
  }

  // Short single-line opening (e.g. during early streaming or concise 1-line answer)
  if (firstPara.length <= 120) {
    return {
      leadSentence: firstPara,
      bodyMarkdown: normalizeStudyMarkdown(restAfterFirstPara),
      footnote,
    };
  }

  return {
    leadSentence: null,
    bodyMarkdown: normalizeStudyMarkdown(trimmed),
    footnote,
  };
}

export interface ParsedGuidedAnswer {
  scaffoldingMarkdown: string;
  trailingQuestion: string | null;
  footnote: string | null;
}

/**
 * Find the start offset of the final question sentence inside a paragraph.
 */
function splitTrailingQuestionInParagraph(paragraph: string): {
  prefix: string;
  question: string;
} | null {
  const trimmed = paragraph.trim();
  if (!/[？?]\s*(?:\[(?:来源|教材|参考)?\d{1,2}\]\s*)*$/.test(trimmed)) {
    return null;
  }

  // Scan backwards for the previous sentence boundary outside math spans
  let inInlineMath = false;
  let inDisplayMath = false;
  let lastBoundary = -1;

  for (let i = 0; i < trimmed.length - 1; i += 1) {
    const ch = trimmed[i];
    const next = trimmed[i + 1] ?? '';

    if (ch === '\\' && next) {
      i += 1;
      continue;
    }
    if (ch === '$' && next === '$' && !inInlineMath) {
      inDisplayMath = !inDisplayMath;
      i += 1;
      continue;
    }
    if (ch === '$' && !inDisplayMath) {
      inInlineMath = !inInlineMath;
      continue;
    }
    if (inInlineMath || inDisplayMath) continue;

    if (ch === '。' || ch === '！' || ch === '；') {
      let idx = i + 1;
      while (idx < trimmed.length) {
        const citeMatch = /^\s*\[(?:来源|教材|参考)?\d{1,2}\]/.exec(trimmed.slice(idx));
        if (citeMatch) {
          idx += citeMatch[0].length;
          continue;
        }
        break;
      }
      if (idx < trimmed.length - 2) {
        lastBoundary = idx;
      }
    }
  }

  if (lastBoundary === -1) {
    return { prefix: '', question: trimmed };
  }

  return {
    prefix: trimmed.slice(0, lastBoundary).trim(),
    question: trimmed.slice(lastBoundary).trim(),
  };
}

/**
 * Separate a guided-mode turn into short scaffolding prose and its single
 * trailing follow-up question so the question stands out clearly.
 */
export function parseGuidedAnswer(
  rawContent: string,
  guidedState?: GuidedState | null,
): ParsedGuidedAnswer {
  const clean = stripQuizCardMarkup(rawContent);
  if (!clean.trim()) {
    return { scaffoldingMarkdown: '', trailingQuestion: null, footnote: null };
  }

  const { body, footnote } = extractUncoveredFootnote(clean);
  if (!body) {
    return { scaffoldingMarkdown: '', trailingQuestion: null, footnote };
  }

  const paragraphs = body
    .replace(/\r\n/g, '\n')
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  if (paragraphs.length === 0) {
    return { scaffoldingMarkdown: '', trailingQuestion: null, footnote };
  }

  const lastPara = paragraphs[paragraphs.length - 1];
  const splitLast = splitTrailingQuestionInParagraph(lastPara);

  // Even during fallback_full, only elevate a trailing question if one exists explicitly
  if (splitLast && splitLast.question.length <= 180) {
    const earlier = paragraphs.slice(0, -1);
    if (splitLast.prefix) {
      earlier.push(splitLast.prefix);
    }
    return {
      scaffoldingMarkdown: normalizeStudyMarkdown(earlier.join('\n\n')),
      trailingQuestion: splitLast.question,
      footnote,
    };
  }

  // Fallback full explanation or no trailing question present
  void guidedState;
  return {
    scaffoldingMarkdown: normalizeStudyMarkdown(paragraphs.join('\n\n')),
    trailingQuestion: null,
    footnote,
  };
}

/**
 * Extract the canonical option key (e.g. "A", "B", "C", "D") from a quiz option string.
 */
export function parseQuizOptionKey(option: string, index: number): string {
  const match = /^\s*([A-Za-z])\s*[.、．)）:：\s]/.exec(option);
  if (match) {
    return match[1].toUpperCase();
  }
  const singleLetter = /^\s*([A-Za-z])\s*$/.exec(option);
  if (singleLetter) {
    return singleLetter[1].toUpperCase();
  }
  return String.fromCharCode(65 + index);
}

/**
 * Strip leading option prefix like "A. " or "B、" for cleaner visual layout.
 */
export function stripQuizOptionPrefix(option: string): string {
  return option.replace(/^\s*[A-Za-z]\s*[.、．)）:：]\s*/, '').trim() || option.trim();
}

/**
 * Check whether the selected quiz option matches the card's canonical answer.
 */
export function isQuizOptionCorrect(
  option: string,
  index: number,
  answer: string,
): boolean {
  const normalizedAnswer = answer.trim();
  if (!normalizedAnswer) return false;

  const optionKey = parseQuizOptionKey(option, index);
  const answerKeyMatch = /^\s*([A-Za-z])(?:\s*[.、．)）:：\s]|$)/.exec(normalizedAnswer);
  if (answerKeyMatch && answerKeyMatch[1].toUpperCase() === optionKey) {
    return true;
  }

  return (
    option.trim().toLowerCase() === normalizedAnswer.toLowerCase() ||
    stripQuizOptionPrefix(option).toLowerCase() ===
      stripQuizOptionPrefix(normalizedAnswer).toLowerCase()
  );
}

/**
 * Build a safe first-step-only hint when the student selects a wrong option on
 * a quiz card, without spoiling the final answer or option letter.
 */
export function extractFirstStepHint(
  explanation: string,
  answer: string,
  kpId?: string,
): string {
  const fallback = kpId
    ? `先回到「${kpId}」最核心的第一步关系，重新核对题目中的已知条件，再试一次。`
    : '先别急着看结论，回到题干的第一步定义或数量关系，重新核对后再试一次。';

  const trimmed = (explanation || '').trim();
  if (!trimmed) return fallback;

  // Take only the first sentence/clause before any final conclusion or numeric answer
  let firstClause = trimmed.split(/[。；;！!\n]/)[0]?.trim() ?? '';

  // If the clause has a chained equation like "溶液质量=溶质+溶剂=20+80=100克",
  // keep only the conceptual relation "溶液质量=溶质+溶剂" without revealing the final number.
  const eqParts = firstClause.split('=');
  if (eqParts.length >= 3) {
    firstClause = `${eqParts[0].trim()} = ${eqParts[1].trim()}`;
  } else if (eqParts.length === 2 && /\d/.test(eqParts[1])) {
    firstClause = `先检查「${eqParts[0].trim()}」该由哪两部分组成`;
  }

  // Strip explicit answer references like "故选B" / "答案是A" / "为氧化反应" if too revealing
  const answerKey = answer.trim().replace(/[.、．)）].*$/, '').trim();
  if (
    answerKey &&
    new RegExp(`(?:选|答案[是为]?|应为)\\s*${answerKey.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`, 'i').test(
      firstClause,
    )
  ) {
    return fallback;
  }

  if (firstClause.length < 4) return fallback;
  return `第一步提示：${firstClause}。再对照选项试一次吧。`;
}

export interface UnifiedReferenceItem {
  index: number;
  /** Internal opaque identifier used strictly in JS logic (never rendered to users) */
  source: string;
  /** User-facing textbook label, e.g. "高中生物 · 浙科版" */
  textbookLabel: string;
  /** User-facing knowledge point / topic, e.g. "核酸与遗传信息" */
  topic: string;
  /** Combined user-facing label: "高中生物 · 浙科版 — 核酸与遗传信息" */
  displayName: string;
  score: number;
  text: string;
  sourceArrayIndex: number;
}

/**
 * Format a source record into a user-facing display label using backend
 * manifest metadata (with safe broad-category fallback).
 */
export function formatSourceDisplayName(
  source: string,
  chunkText = '',
  context?: SourceFormattingContext,
): string {
  return resolveDisplaySource({ source, text: chunkText }, context).fullLabel;
}

/**
 * Merge `sources` and `citations` into a single 1-based ordered reference list
 * matching inline `[1]` / `[2]` markers 1-to-1, reading backend-provided display
 * metadata (`display_name`, `stage`, `subject`, `edition`, `knowledge_point`).
 */
export function buildUnifiedReferences(
  sources?: SourceItem[],
  citations?: CitationItem[],
  context?: SourceFormattingContext,
): UnifiedReferenceItem[] {
  const srcList = sources ?? [];
  const citeList = citations ?? [];

  if (srcList.length > 0) {
    return srcList.map((src, idx) => {
      const refIdx = src.citation_index ?? idx + 1;
      const matchingCite = citeList.find((c) => c.index === refIdx);
      const rawSource = src.source || matchingCite?.source || '';
      const formatted = resolveDisplaySource(
        {
          source: rawSource,
          text: src.text || '',
          stage: src.stage ?? matchingCite?.stage,
          subject: src.subject ?? matchingCite?.subject,
          edition: src.edition ?? matchingCite?.edition,
          knowledge_point: src.knowledge_point ?? matchingCite?.knowledge_point,
          display_name: src.display_name ?? matchingCite?.display_name,
        },
        context,
      );
      return {
        index: refIdx,
        source: rawSource,
        textbookLabel: formatted.textbookLabel,
        topic: formatted.topic,
        displayName: formatted.fullLabel,
        score: typeof src.score === 'number' ? src.score : matchingCite?.score ?? 0,
        text: src.text || '',
        sourceArrayIndex: idx,
      };
    });
  }

  if (citeList.length > 0) {
    return citeList.map((cite, idx) => {
      const rawSource = cite.source || '';
      const formatted = resolveDisplaySource(
        {
          source: rawSource,
          stage: cite.stage,
          subject: cite.subject,
          edition: cite.edition,
          knowledge_point: cite.knowledge_point,
          display_name: cite.display_name,
        },
        context,
      );
      return {
        index: cite.index || idx + 1,
        source: rawSource,
        textbookLabel: formatted.textbookLabel,
        topic: formatted.topic,
        displayName: formatted.fullLabel,
        score: cite.score ?? 0,
        text: '',
        sourceArrayIndex: idx,
      };
    });
  }

  return [];
}
