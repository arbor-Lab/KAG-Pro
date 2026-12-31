import React, { useId, useMemo, useRef, useState } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { Highlight, type PrismTheme } from 'prism-react-renderer';
import { Check, Copy } from 'lucide-react';
import type { CitationItem, SourceItem } from '../../types/api';
import {
  buildUnifiedReferences,
  type UnifiedReferenceItem,
} from '../../utils/studyFormatter';

/**
 * Token-backed Prism theme — zero hardcoded hex values in component code.
 */
const tokenPrismTheme: PrismTheme = {
  plain: {
    color: 'var(--syntax-plain)',
    backgroundColor: 'transparent',
  },
  styles: [
    {
      types: ['comment', 'prolog', 'doctype', 'cdata'],
      style: { color: 'var(--syntax-comment)', fontStyle: 'italic' },
    },
    {
      types: ['punctuation'],
      style: { color: 'var(--syntax-punctuation)' },
    },
    {
      types: ['keyword', 'tag', 'selector', 'atrule', 'builtin'],
      style: { color: 'var(--syntax-keyword)', fontWeight: '500' },
    },
    {
      types: ['string', 'char', 'attr-value', 'regex'],
      style: { color: 'var(--syntax-string)' },
    },
    {
      types: ['number', 'boolean', 'constant'],
      style: { color: 'var(--syntax-number)' },
    },
    {
      types: ['function', 'class-name', 'attr-name', 'property'],
      style: { color: 'var(--syntax-function)' },
    },
    {
      types: ['operator'],
      style: { color: 'var(--syntax-operator)' },
    },
  ],
};

interface CodeBlockProps {
  language: string;
  code: string;
}

function CodeBlock({ language, code }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  };

  return (
    <div
      className="my-5 overflow-hidden rounded-[var(--radius-md)] border"
      style={{
        backgroundColor: 'var(--bg-code-block)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      <div
        className="flex items-center justify-between border-b px-3.5 py-2 text-xs"
        style={{
          backgroundColor: 'var(--bg-code-header)',
          borderColor: 'var(--border-subtle)',
          color: 'var(--text-secondary)',
        }}
      >
        <span className="font-mono font-medium">{language || 'text'}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 rounded-[var(--radius-xs)] px-2 py-1 text-xs transition-colors hover:bg-[var(--bg-surface-hover)]"
          style={{ color: 'var(--text-secondary)' }}
          aria-label="复制代码"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5" style={{ color: 'var(--status-success)' }} />
              <span style={{ color: 'var(--status-success)' }}>已复制</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              <span>复制</span>
            </>
          )}
        </button>
      </div>
      <div className="overflow-x-auto p-3.5">
        <Highlight theme={tokenPrismTheme} code={code} language={language || 'text'}>
          {({ tokens, getLineProps, getTokenProps }) => (
            <pre
              className="m-0 font-mono text-[13.5px] leading-[1.6]"
              style={{ fontFamily: 'var(--font-mono)' }}
            >
              {tokens.map((line, lineIdx) => {
                const { key: _lineKey, ...lineProps } = getLineProps({ line, key: lineIdx });
                return (
                  <div key={lineIdx} {...lineProps}>
                    {line.map((token, tokenIdx) => {
                      const { key: _tokenKey, ...tokenProps } = getTokenProps({
                        token,
                        key: tokenIdx,
                      });
                      return <span key={tokenIdx} {...tokenProps} />;
                    })}
                  </div>
                );
              })}
            </pre>
          )}
        </Highlight>
      </div>
    </div>
  );
}

interface InlineCitationProps {
  reference: UnifiedReferenceItem;
  onClick?: (sourceArrayIndex: number) => void;
  onHover?: (refIndex: number | null) => void;
}

/**
 * Small muted superscript citation [1]/[2] with hover/focus source preview popover
 * and click-to-inspect action.
 */
function InlineCitation({ reference, onClick, onHover }: InlineCitationProps) {
  const [open, setOpen] = useState(false);
  const [align, setAlign] = useState<'left' | 'center' | 'right'>('center');
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const tooltipId = useId();
  const scorePct = Math.round((reference.score ?? 0) * 100);

  const handleOpen = () => {
    const el = triggerRef.current;
    if (el && typeof window !== 'undefined') {
      const rect = el.getBoundingClientRect();
      // Keep the 240px tooltip safely inside both the reading column and viewport
      const container = el.closest('.markdown-body, .study-lead-callout, .study-question-card');
      const bounds = container
        ? container.getBoundingClientRect()
        : { left: 16, right: window.innerWidth - 16 };
      const distLeft = rect.left - bounds.left;
      const distRight = bounds.right - rect.right;
      if (distLeft < 130) {
        setAlign('left');
      } else if (distRight < 130) {
        setAlign('right');
      } else {
        setAlign('center');
      }
    }
    setOpen(true);
    onHover?.(reference.index);
  };

  const handleClose = () => {
    setOpen(false);
    onHover?.(null);
  };

  const alignClass =
    align === 'left'
      ? 'left-0'
      : align === 'right'
        ? 'right-0'
        : 'left-1/2 -translate-x-1/2';

  return (
    <sup
      className="study-citation-sup"
      onMouseEnter={handleOpen}
      onMouseLeave={handleClose}
    >
      <button
        ref={triggerRef}
        type="button"
        onClick={() => onClick?.(reference.sourceArrayIndex)}
        onFocus={handleOpen}
        onBlur={handleClose}
        aria-label={`查看来源 [${reference.index}]：${reference.displayName}`}
        aria-describedby={open ? tooltipId : undefined}
        className="study-citation-btn"
      >
        {reference.index}
      </button>

      {open ? (
        <span
          id={tooltipId}
          role="tooltip"
          className={`pointer-events-none absolute bottom-full z-30 mb-1.5 block w-60 max-w-[72vw] rounded-[var(--radius-md)] border px-3 py-2 text-left text-[12px] font-normal leading-[1.5] whitespace-normal ${alignClass}`}
          style={{
            backgroundColor: 'var(--bg-elevated)',
            borderColor: 'var(--border-default)',
            color: 'var(--text-primary)',
            boxShadow: 'var(--shadow-sm)',
          }}
        >
          <span className="flex items-center justify-between gap-2">
            <span
              className="truncate font-semibold"
              style={{ color: 'var(--text-primary)' }}
            >
              [{reference.index}] {reference.displayName}
            </span>
            {scorePct > 0 ? (
              <span
                className="shrink-0 text-[11px] tabular-nums"
                style={{ color: 'var(--text-tertiary)' }}
              >
                {scorePct}%
              </span>
            ) : null}
          </span>
          {reference.text ? (
            <span
              className="mt-1 line-clamp-2 block text-[11.5px]"
              style={{ color: 'var(--text-secondary)' }}
            >
              {reference.text}
            </span>
          ) : null}
          <span
            className="mt-1 block text-[11px]"
            style={{ color: 'var(--accent-primary)' }}
          >
            点击查看教材原文
          </span>
        </span>
      ) : null}
    </sup>
  );
}

/**
 * Replaces inline numeric citations like `[1]` or `[来源1]` in text children
 * with subtle superscript citations when matching references exist.
 * Math elements rendered by rehype-katex are skipped safely.
 */
function renderWithCitations(
  children: React.ReactNode,
  refMap: Map<number, UnifiedReferenceItem>,
  onCitationClick?: (sourceArrayIndex: number) => void,
  onCitationHover?: (refIndex: number | null) => void,
): React.ReactNode {
  if (refMap.size === 0) return children;

  return React.Children.map(children, (child) => {
    if (typeof child === 'string') {
      const regex = /\[(?:来源|教材|参考|资料)?(\d{1,2})\]/g;
      if (!regex.test(child)) return child;
      regex.lastIndex = 0;

      const nodes: React.ReactNode[] = [];
      let lastIndex = 0;
      let match: RegExpExecArray | null;

      while ((match = regex.exec(child)) !== null) {
        const idx = Number.parseInt(match[1], 10);
        const refItem = refMap.get(idx);
        if (!refItem) continue;

        if (match.index > lastIndex) {
          // Avoid leaving a trailing regular space that lets [1] orphan on the next line
          const beforeText = child.slice(lastIndex, match.index).replace(/[ \t]+$/, '');
          if (beforeText) {
            nodes.push(beforeText);
          }
        }

        nodes.push(
          <InlineCitation
            key={`${match.index}-${idx}`}
            reference={refItem}
            onClick={onCitationClick}
            onHover={onCitationHover}
          />,
        );

        lastIndex = match.index + match[0].length;
      }

      if (lastIndex === 0) return child;
      if (lastIndex < child.length) {
        nodes.push(child.slice(lastIndex));
      }
      return nodes;
    }

    if (React.isValidElement<{ children?: React.ReactNode; className?: string }>(child)) {
      const className = child.props?.className ?? '';
      // Never walk into KaTeX math DOM or inline code
      if (
        typeof className === 'string' &&
        (className.includes('katex') || className.includes('math'))
      ) {
        return child;
      }
      if (child.type === 'code' || child.type === 'pre') {
        return child;
      }
      if (child.props && child.props.children !== undefined) {
        return React.cloneElement(child, {
          children: renderWithCitations(
            child.props.children,
            refMap,
            onCitationClick,
            onCitationHover,
          ),
        });
      }
    }

    return child;
  });
}

export interface MarkdownRendererProps {
  content: string;
  sources?: SourceItem[];
  citations?: CitationItem[];
  isStreaming?: boolean;
  onCitationClick?: (sourceIndex: number) => void;
  onCitationHover?: (refIndex: number | null) => void;
}

export function MarkdownRenderer({
  content,
  sources,
  citations,
  isStreaming = false,
  onCitationClick,
  onCitationHover,
}: MarkdownRendererProps) {
  const onCitationClickRef = useRef(onCitationClick);
  onCitationClickRef.current = onCitationClick;
  const onCitationHoverRef = useRef(onCitationHover);
  onCitationHoverRef.current = onCitationHover;

  const refMap = useMemo(() => {
    const unified = buildUnifiedReferences(sources, citations);
    const map = new Map<number, UnifiedReferenceItem>();
    for (const item of unified) {
      map.set(item.index, item);
    }
    return map;
  }, [sources, citations]);

  const components = useMemo<Components>(
    () => {
      const stableClick = (idx: number) => onCitationClickRef.current?.(idx);
      const stableHover = (idx: number | null) => onCitationHoverRef.current?.(idx);

      return {
        pre({ children }) {
          return <>{children}</>;
        },
        code({ className, children, ...props }) {
          const match = /language-([\w-]+)/.exec(className || '');
          const rawCode = String(children ?? '').replace(/\n$/, '');
          const isBlock = Boolean(match) || rawCode.includes('\n');
          if (isBlock) {
            return <CodeBlock language={match?.[1] || 'text'} code={rawCode} />;
          }
          return (
            <code className={className} {...props}>
              {children}
            </code>
          );
        },
        table({ children }) {
          return (
            <div className="table-scroll-wrap">
              <table>{children}</table>
            </div>
          );
        },
        p({ children }) {
          return (
            <p>{renderWithCitations(children, refMap, stableClick, stableHover)}</p>
          );
        },
        li({ children }) {
          return (
            <li>{renderWithCitations(children, refMap, stableClick, stableHover)}</li>
          );
        },
        blockquote({ children }) {
          return (
            <blockquote>
              {renderWithCitations(children, refMap, stableClick, stableHover)}
            </blockquote>
          );
        },
      };
    },
    [refMap],
  );

  return (
    <div className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={components}
      >
        {content}
      </ReactMarkdown>
      {isStreaming ? <span className="streaming-cursor" aria-hidden="true" /> : null}
    </div>
  );
}
