import { useEffect, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  RotateCcw,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useUiStore } from '../../stores/uiStore';

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 3;
const ZOOM_STEP = 0.25;

export function ImageLightbox() {
  const images = useUiStore((s) => s.lightboxImages);
  const index = useUiStore((s) => s.lightboxIndex);
  const setIndex = useUiStore((s) => s.setLightboxIndex);
  const close = useUiStore((s) => s.closeLightbox);

  const [zoom, setZoom] = useState(1);

  const isOpen = images.length > 0;
  const current = isOpen ? images[Math.min(index, images.length - 1)] : null;
  const hasMultiple = images.length > 1;

  // Reset zoom whenever image changes or modal opens
  useEffect(() => {
    setZoom(1);
  }, [index, isOpen]);

  // Keyboard shortcuts: Esc, Left/Right arrows, +/-/0 zoom
  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        close();
      } else if (e.key === 'ArrowLeft' && hasMultiple) {
        e.preventDefault();
        setIndex((index - 1 + images.length) % images.length);
      } else if (e.key === 'ArrowRight' && hasMultiple) {
        e.preventDefault();
        setIndex((index + 1) % images.length);
      } else if (e.key === '+' || e.key === '=') {
        e.preventDefault();
        setZoom((z) => Math.min(MAX_ZOOM, Number((z + ZOOM_STEP).toFixed(2))));
      } else if (e.key === '-') {
        e.preventDefault();
        setZoom((z) => Math.max(MIN_ZOOM, Number((z - ZOOM_STEP).toFixed(2))));
      } else if (e.key === '0') {
        e.preventDefault();
        setZoom(1);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, hasMultiple, index, images.length, setIndex, close]);

  if (!isOpen || !current) return null;

  const zoomPct = Math.round(zoom * 100);
  const scorePct =
    typeof current.score === 'number' && current.score > 0
      ? Math.round(current.score * 100)
      : null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="图片预览灯箱"
      className="glass-backdrop fixed inset-0 z-50 flex flex-col"
      onClick={close}
    >
      {/* Top toolbar */}
      <div
        className="flex items-center justify-between gap-3 px-4 py-3 sm:px-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="rounded-[var(--radius-full)] border px-3 py-1 text-xs font-medium tabular-nums"
          style={{
            backgroundColor: 'var(--bg-elevated)',
            borderColor: 'var(--border-default)',
            color: 'var(--text-primary)',
          }}
        >
          {hasMultiple ? `${index + 1} / ${images.length}` : '图片预览'}
        </div>

        <div
          className="flex items-center gap-1 rounded-[var(--radius-full)] border p-1"
          style={{
            backgroundColor: 'var(--bg-elevated)',
            borderColor: 'var(--border-default)',
          }}
        >
          <button
            type="button"
            onClick={() =>
              setZoom((z) => Math.max(MIN_ZOOM, Number((z - ZOOM_STEP).toFixed(2))))
            }
            disabled={zoom <= MIN_ZOOM}
            aria-label="缩小"
            title="缩小 (-)"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-full)] transition-colors hover:bg-[var(--bg-surface-hover)] disabled:opacity-40"
            style={{ color: 'var(--text-primary)' }}
          >
            <ZoomOut className="h-4 w-4" />
          </button>

          <span
            className="min-w-[46px] text-center text-xs font-medium tabular-nums"
            style={{ color: 'var(--text-secondary)' }}
          >
            {zoomPct}%
          </span>

          <button
            type="button"
            onClick={() =>
              setZoom((z) => Math.min(MAX_ZOOM, Number((z + ZOOM_STEP).toFixed(2))))
            }
            disabled={zoom >= MAX_ZOOM}
            aria-label="放大"
            title="放大 (+)"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-full)] transition-colors hover:bg-[var(--bg-surface-hover)] disabled:opacity-40"
            style={{ color: 'var(--text-primary)' }}
          >
            <ZoomIn className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={() => setZoom(1)}
            aria-label="重置缩放"
            title="重置缩放 (0)"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-full)] transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{ color: 'var(--text-secondary)' }}
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>

          <span
            className="mx-0.5 h-4 w-px"
            style={{ backgroundColor: 'var(--border-default)' }}
            aria-hidden="true"
          />

          <button
            type="button"
            onClick={close}
            aria-label="关闭灯箱"
            title="关闭 (Esc)"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[var(--radius-full)] transition-colors hover:bg-[var(--bg-surface-hover)]"
            style={{ color: 'var(--text-primary)' }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Main image stage */}
      <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-auto px-4 py-2 sm:px-14">
        {hasMultiple ? (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setIndex((index - 1 + images.length) % images.length);
            }}
            aria-label="上一张"
            className="absolute left-3 z-10 inline-flex h-10 w-10 items-center justify-center rounded-[var(--radius-full)] border transition-colors hover:bg-[var(--bg-surface-hover)] sm:left-5"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-default)',
              color: 'var(--text-primary)',
            }}
          >
            <ChevronLeft className="h-5 w-5" />
          </button>
        ) : null}

        <div
          onClick={(e) => e.stopPropagation()}
          className="flex max-h-full max-w-full items-center justify-center"
        >
          <img
            src={current.url}
            alt={current.caption || '预览图片'}
            style={{
              transform: `scale(${zoom})`,
              transformOrigin: 'center center',
              transition: 'transform 160ms cubic-bezier(0.2, 0, 0, 1)',
            }}
            className="max-h-[74vh] max-w-[88vw] rounded-[var(--radius-md)] object-contain shadow-lg"
          />
        </div>

        {hasMultiple ? (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setIndex((index + 1) % images.length);
            }}
            aria-label="下一张"
            className="absolute right-3 z-10 inline-flex h-10 w-10 items-center justify-center rounded-[var(--radius-full)] border transition-colors hover:bg-[var(--bg-surface-hover)] sm:right-5"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-default)',
              color: 'var(--text-primary)',
            }}
          >
            <ChevronRight className="h-5 w-5" />
          </button>
        ) : null}
      </div>

      {/* Bottom caption bar */}
      <div
        className="flex justify-center px-4 pb-5 pt-2"
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex max-w-[680px] flex-wrap items-center justify-center gap-2 rounded-[var(--radius-lg)] border px-4 py-2.5 text-center text-xs"
          style={{
            backgroundColor: 'var(--bg-elevated)',
            borderColor: 'var(--border-default)',
            color: 'var(--text-primary)',
          }}
        >
          <span className="font-medium">{current.caption || '图片预览'}</span>
          {current.source ? (
            <span
              className="rounded-[var(--radius-full)] border px-2 py-0.5 text-[11px]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              {current.source}
            </span>
          ) : null}
          {scorePct !== null ? (
            <span
              className="rounded-[var(--radius-full)] border px-2 py-0.5 text-[11px] font-medium tabular-nums"
              style={{
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent-border)',
                color: 'var(--accent-primary)',
              }}
            >
              相关度 {scorePct}%
            </span>
          ) : null}
        </div>
      </div>
    </div>
  );
}
