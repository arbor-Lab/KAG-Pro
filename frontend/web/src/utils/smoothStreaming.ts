/**
 * Smooth typewriter streaming helpers for KAG-Pro's display layer.
 *
 * Guarantees:
 * - Adaptive release rate: larger buffered backlog releases faster, and stream end
 *   flushes immediately so total response duration is never prolonged.
 * - Syntax-safe prefix projection: never exposes half-typed LaTeX ($/$$), inline
 *   citations ([1]), Markdown markers (** / ` / headings / tables), or guided
 *   <<<QUIZ_CARD>>> markup while streaming.
 * - Respects `prefers-reduced-motion: reduce`.
 */

import { stripQuizCardMarkup } from './studyFormatter';

/**
 * Detect whether the user prefers reduced motion.
 */
export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}

/**
 * Compute how many characters to advance on a single animation frame.
 *
 * - Small backlog (1–16 chars): gentle 1–2 chars per ~16ms frame (~60–110 chars/s).
 * - Medium backlog (17–60 chars): catches up smoothly within ~150–240ms.
 * - Large backlog (>60 chars): scales proportionally so bursts never accumulate lag.
 */
export function computeSmoothCharsToReveal(
  remaining: number,
  dtMs: number,
): number {
  if (remaining <= 0) return 0;

  const clampedDt = Math.max(8, Math.min(dtMs || 16.67, 64));
  const frameScale = clampedDt / 16.67;

  let perFrame: number;
  if (remaining <= 12) {
    perFrame = 1.25;
  } else if (remaining <= 32) {
    perFrame = 2.5 + (remaining - 12) * 0.1;
  } else if (remaining <= 80) {
    perFrame = remaining * 0.15;
  } else {
    perFrame = remaining * 0.24;
  }

  return Math.min(remaining, Math.max(1, Math.round(perFrame * frameScale)));
}

/**
 * Advance a UTF-16 string offset cleanly so we never split surrogate pairs.
 */
export function clampCodePointBoundary(text: string, index: number): number {
  if (index <= 0) return 0;
  if (index >= text.length) return text.length;
  const prevCode = text.charCodeAt(index - 1);
  // If index lands right after a high surrogate (0xD800..0xDBFF), include its low surrogate
  if (prevCode >= 0xd800 && prevCode <= 0xdbff) {
    return Math.min(text.length, index + 1);
  }
  return index;
}

const TRAILING_PARTIAL_CITE_RE = /\[(?:(?:来源|教材|参考|资料)?\d{0,2})?$/;
const TRAILING_HEADING_OR_LIST_PREFIX_RE = /(?:^|\n)[ \t]*(?:#{1,6}|[-*+]|\d{1,2}[.)、])$/;
const TRAILING_FENCE_OPEN_RE = /(?:^|\n)[ \t]*`{1,3}[^\n`]*$/;
const TABLE_SEP_PARTIAL_RE = /^[ \t]*\|[\s|:-]*$/;

/**
 * Project a prefix of length `desiredLen` from `fullText` into a syntax-safe
 * Markdown/LaTeX/citation string for live streaming display.
 *
 * When `desiredLen` falls inside an unclosed inline construct (LaTeX math,
 * bold/code markers, citation bracket, link, table header/separator, or partial
 * quiz-card tag), the returned preview holds just before that construct (or
 * synthetically closes an open multi-line fenced code block) so raw broken
 * tokens never flash on screen.
 */
export function getSafeStreamingPrefix(
  fullText: string,
  desiredLen: number,
): string {
  if (!fullText || desiredLen <= 0) return '';

  const safeBoundary = clampCodePointBoundary(fullText, desiredLen);
  let slice = stripQuizCardMarkup(fullText.slice(0, safeBoundary));
  if (!slice) return '';

  // 1. Track fenced code blocks line-by-line
  const lines = slice.split('\n');
  let inCodeFence = false;
  let fenceStartLineIdx = -1;

  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trimStart();
    if (trimmed.startsWith('```')) {
      if (!inCodeFence) {
        inCodeFence = true;
        fenceStartLineIdx = i;
      } else {
        inCodeFence = false;
        fenceStartLineIdx = -1;
      }
    }
  }

  if (inCodeFence) {
    // If still typing the opening fence header line (e.g. "```py"), hide that partial line
    if (fenceStartLineIdx === lines.length - 1) {
      return lines.slice(0, fenceStartLineIdx).join('\n').trimEnd();
    }
    // Otherwise keep the code streaming smoothly and synthetically close the fence
    return `${slice}\n\`\`\``;
  }

  // If the trailing characters look like a partial opening backtick fence ("`" or "``" on new line)
  const fencePartialMatch = TRAILING_FENCE_OPEN_RE.exec(slice);
  if (fencePartialMatch && slice.slice(fencePartialMatch.index).trimStart().startsWith('``')) {
    slice = slice.slice(0, fencePartialMatch.index);
  }

  // 2. Protect incomplete Markdown table headers/separator rows and mid-row pipes
  const postFenceLines = slice.split('\n');
  const lastLine = postFenceLines[postFenceLines.length - 1] ?? '';
  const prevLine = postFenceLines.length >= 2 ? postFenceLines[postFenceLines.length - 2] : '';

  if (lastLine.trimStart().startsWith('|')) {
    const trimmedLast = lastLine.trim();
    const isCompleteRow = trimmedLast.length >= 2 && trimmedLast.endsWith('|');
    const isSeparatorLine = TABLE_SEP_PARTIAL_RE.test(trimmedLast);
    if (!isCompleteRow || isSeparatorLine) {
      // If we're on an incomplete separator line right after a header row, hide both
      // until the separator completes so the table snaps in cleanly.
      if (isSeparatorLine && prevLine.trimStart().startsWith('|')) {
        slice = postFenceLines.slice(0, -2).join('\n');
      } else {
        slice = postFenceLines.slice(0, -1).join('\n');
      }
    }
  }

  // 3. Scan outside code fences for unclosed display math ($$), inline math ($),
  //    inline code (`), bold (**), and markdown links ([label](url)).
  let inDisplayMath = false;
  let displayMathStart = -1;
  let inInlineMath = false;
  let inlineMathStart = -1;
  let inInlineCode = false;
  let inlineCodeStart = -1;
  let boldStart = -1;
  let inCodeFenceScan = false;

  for (let i = 0; i < slice.length; i += 1) {
    const ch = slice[i];
    const next = slice[i + 1] ?? '';

    // Skip already-closed fenced code blocks during inline scan
    if (
      (i === 0 || slice[i - 1] === '\n') &&
      slice.slice(i, i + 3) === '```'
    ) {
      inCodeFenceScan = !inCodeFenceScan;
      i += 2;
      continue;
    }
    if (inCodeFenceScan) continue;

    if (ch === '\\' && next) {
      i += 1;
      continue;
    }

    // Inline code (`...`) takes precedence over $ and **
    if (ch === '`' && !inDisplayMath && !inInlineMath) {
      if (!inInlineCode) {
        inInlineCode = true;
        inlineCodeStart = i;
      } else {
        inInlineCode = false;
        inlineCodeStart = -1;
      }
      continue;
    }
    if (inInlineCode) continue;

    // Display math $$
    if (ch === '$' && next === '$' && !inInlineMath) {
      if (!inDisplayMath) {
        inDisplayMath = true;
        displayMathStart = i;
      } else {
        inDisplayMath = false;
        displayMathStart = -1;
      }
      i += 1;
      continue;
    }

    // Inline math $
    if (ch === '$' && !inDisplayMath) {
      if (!inInlineMath) {
        // Ignore literal currency like "$ 100"
        if (next !== ' ' && next !== '\n' && next !== '\t') {
          inInlineMath = true;
          inlineMathStart = i;
        }
      } else {
        inInlineMath = false;
        inlineMathStart = -1;
      }
      continue;
    }

    if (inDisplayMath || inInlineMath) continue;

    // Bold **...**
    if (ch === '*' && next === '*') {
      if (boldStart === -1) {
        boldStart = i;
      } else {
        boldStart = -1;
      }
      i += 1;
      continue;
    }
  }

  let cutAt = slice.length;
  if (inDisplayMath && displayMathStart !== -1) {
    cutAt = Math.min(cutAt, displayMathStart);
  }
  if (inInlineMath && inlineMathStart !== -1) {
    cutAt = Math.min(cutAt, inlineMathStart);
  }
  if (inInlineCode && inlineCodeStart !== -1) {
    cutAt = Math.min(cutAt, inlineCodeStart);
  }
  if (boldStart !== -1) {
    cutAt = Math.min(cutAt, boldStart);
  }

  if (cutAt < slice.length) {
    slice = slice.slice(0, cutAt);
  }

  // 4. Trim incomplete trailing single `*` (start of `**`), incomplete
  //    citation `[1`, incomplete markdown link `[text](url`, or lone heading/list prefix.
  if (slice.endsWith('*') && !slice.endsWith('**')) {
    // Only hide if the full text actually continues into `**` or `*italic*`
    const nextCharInFull = fullText[slice.length] ?? '';
    if (nextCharInFull === '*' || nextCharInFull === '' || /\S/.test(nextCharInFull)) {
      slice = slice.slice(0, -1);
    }
  }

  // Incomplete citation marker like "[" or "[1" or "[来源1"
  const partialCite = TRAILING_PARTIAL_CITE_RE.exec(slice);
  if (partialCite) {
    slice = slice.slice(0, partialCite.index);
  }

  // Incomplete markdown link like "[标题](https://..."
  const partialLinkMatch = /\[[^\]\n]{0,80}(?:\]\([^)\n]*)?$/.exec(slice);
  if (partialLinkMatch) {
    const tail = partialLinkMatch[0];
    // Hold only if it looks like a link (`](` present) or unclosed `[`
    if (tail.includes('](') || !tail.includes(']')) {
      slice = slice.slice(0, partialLinkMatch.index);
    }
  }

  // Bare heading/list marker at start of line before space/text (e.g. "###" or "-")
  const barePrefix = TRAILING_HEADING_OR_LIST_PREFIX_RE.exec(slice);
  if (barePrefix) {
    const cut = barePrefix.index + (slice[barePrefix.index] === '\n' ? 1 : 0);
    slice = slice.slice(0, cut);
  }

  // Final strip pass in case slicing exposed a partial <<< prefix
  return stripQuizCardMarkup(slice);
}
