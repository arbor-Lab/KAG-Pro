import React, { useMemo, useState } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { Highlight, type PrismTheme } from 'prism-react-renderer';
import { Check, Copy } from 'lucide-react';
import type { SourceItem } from '../../types/api';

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
      className="my-3 overflow-hidden rounded-[var(--radius-md)] border"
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

/**
 * Replaces inline numeric citations like `[1]` or `[来源1]` in text children
 * with interactive citation chips when matching sources exist.
 */
function renderWithCitations(
  children: React.ReactNode,
  sourceCount: number,
  onCitationClick?: (index: number) => void,
): React.ReactNode {
  if (!sourceCount || !onCitationClick) return children;

  return React.Children.map(children, (child) => {
    if (typeof child !== 'string') return child;

    const regex = /\[(?:来源|教材|参考)?(\d{1,2})\]/g;
    if (!regex.test(child)) return child;
    regex.lastIndex = 0;

    const nodes: React.ReactNode[] = [];
    let lastIndex = 0;
    let match: RegExpExecArray | null;

    while ((match = regex.exec(child)) !== null) {
      const idx = Number.parseInt(match[1], 10);
      if (idx < 1 || idx > sourceCount) continue;

      if (match.index > lastIndex) {
        nodes.push(child.slice(lastIndex, match.index));
      }

      nodes.push(
        <button
          key={`${match.index}-${idx}`}
          type="button"
          onClick={() => onCitationClick(idx - 1)}
          title={`查看教材溯源 #${idx}`}
          className="mx-0.5 inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-[var(--radius-full)] border px-1 align-super text-[11px] font-semibold leading-none tabular-nums transition-colors hover:bg-[var(--accent-soft-hover)]"
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent-primary)',
          }}
        >
          {idx}
        </button>,
      );

      lastIndex = match.index + match[0].length;
    }

    if (lastIndex === 0) return child;
    if (lastIndex < child.length) {
      nodes.push(child.slice(lastIndex));
    }
    return nodes;
  });
}

export interface MarkdownRendererProps {
  content: string;
  sources?: SourceItem[];
  isStreaming?: boolean;
  onCitationClick?: (sourceIndex: number) => void;
}

export function MarkdownRenderer({
  content,
  sources,
  isStreaming = false,
  onCitationClick,
}: MarkdownRendererProps) {
  const sourceCount = sources?.length ?? 0;

  const components = useMemo<Components>(
    () => ({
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
        return <p>{renderWithCitations(children, sourceCount, onCitationClick)}</p>;
      },
      li({ children }) {
        return <li>{renderWithCitations(children, sourceCount, onCitationClick)}</li>;
      },
      blockquote({ children }) {
        return (
          <blockquote>
            {renderWithCitations(children, sourceCount, onCitationClick)}
          </blockquote>
        );
      },
    }),
    [sourceCount, onCitationClick],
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
