/**
 * Incremental & batch `<think>...</think>` parser.
 *
 * Designed for reasoning models (e.g., Qwen / DeepSeek-R1) whose thinking traces
 * may arrive embedded inside `answer_delta` chunks, potentially split across
 * arbitrary chunk boundaries (including mid-tag like `<thi` + `nk>`).
 */

const OPEN_TAG = '<think>';
const CLOSE_TAG = '</think>';

export interface ThinkSplitResult {
  reasoning: string;
  answer: string;
  hasOpenThink: boolean;
}

/**
 * Returns the length of the longest suffix of `text` that is a strict prefix of `tag`.
 * Example: trailingPartialTagLength("hello <thi", "<think>") === 4.
 */
function trailingPartialTagLength(text: string, tag: string): number {
  const maxCheck = Math.min(text.length, tag.length - 1);
  for (let len = maxCheck; len >= 1; len -= 1) {
    if (text.endsWith(tag.slice(0, len))) {
      return len;
    }
  }
  return 0;
}

export interface ThinkChunkDelta {
  reasoningDelta: string;
  answerDelta: string;
}

/**
 * Stateful incremental splitter for streaming text chunks.
 */
export class IncrementalThinkParser {
  private inThink = false;
  private carry = '';
  private skipLeadingNewline = false;

  /** Whether the parser is currently inside an unclosed `<think>` block. */
  get isInsideThink(): boolean {
    return this.inThink;
  }

  /** Feed the next streamed text chunk and receive cleanly separated deltas. */
  push(chunk: string): ThinkChunkDelta {
    if (!chunk) {
      return { reasoningDelta: '', answerDelta: '' };
    }

    let buffer = this.carry + chunk;
    this.carry = '';

    let reasoningDelta = '';
    let answerDelta = '';

    while (buffer.length > 0) {
      if (this.inThink) {
        const closeIdx = buffer.indexOf(CLOSE_TAG);
        if (closeIdx !== -1) {
          reasoningDelta += buffer.slice(0, closeIdx);
          buffer = buffer.slice(closeIdx + CLOSE_TAG.length);
          this.inThink = false;
          this.skipLeadingNewline = true;
          continue;
        }

        const partialLen = trailingPartialTagLength(buffer, CLOSE_TAG);
        if (partialLen > 0) {
          reasoningDelta += buffer.slice(0, buffer.length - partialLen);
          this.carry = buffer.slice(buffer.length - partialLen);
        } else {
          reasoningDelta += buffer;
        }
        break;
      } else {
        if (this.skipLeadingNewline) {
          if (buffer === '\r') {
            this.carry = '\r';
            break;
          }
          if (buffer.startsWith('\r\n')) {
            buffer = buffer.slice(2);
          } else if (buffer.startsWith('\n')) {
            buffer = buffer.slice(1);
          }
          this.skipLeadingNewline = false;
          if (buffer.length === 0) {
            break;
          }
        }

        const openIdx = buffer.indexOf(OPEN_TAG);
        if (openIdx !== -1) {
          answerDelta += buffer.slice(0, openIdx);
          buffer = buffer.slice(openIdx + OPEN_TAG.length);
          this.inThink = true;
          continue;
        }

        const partialLen = trailingPartialTagLength(buffer, OPEN_TAG);
        if (partialLen > 0) {
          answerDelta += buffer.slice(0, buffer.length - partialLen);
          this.carry = buffer.slice(buffer.length - partialLen);
        } else {
          answerDelta += buffer;
        }
        break;
      }
    }

    return { reasoningDelta, answerDelta };
  }

  /** Flush any buffered trailing characters when the stream completes or aborts. */
  flush(): ThinkChunkDelta {
    if (!this.carry) {
      return { reasoningDelta: '', answerDelta: '' };
    }
    const leftover = this.carry;
    this.carry = '';
    return this.inThink
      ? { reasoningDelta: leftover, answerDelta: '' }
      : { reasoningDelta: '', answerDelta: leftover };
  }
}

/**
 * One-shot helper for splitting a complete or partial text string containing `<think>...</think>`.
 */
export function splitThinkTags(input: string): ThinkSplitResult {
  const parser = new IncrementalThinkParser();
  const first = parser.push(input);
  const rest = parser.flush();
  return {
    reasoning: (first.reasoningDelta + rest.reasoningDelta).trim(),
    answer: (first.answerDelta + rest.answerDelta).trimStart(),
    hasOpenThink: parser.isInsideThink,
  };
}
