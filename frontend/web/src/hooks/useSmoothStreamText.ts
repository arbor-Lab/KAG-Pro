import { useEffect, useRef, useState } from 'react';
import {
  computeSmoothCharsToReveal,
  getSafeStreamingPrefix,
  prefersReducedMotion,
} from '../utils/smoothStreaming';

/**
 * Display-layer smooth streaming hook (ChatGPT-like character pacing).
 *
 * - Buffers incoming SSE chunks in `targetText` and releases them smoothly via
 *   `requestAnimationFrame` with adaptive catch-up speed.
 * - Immediately flushes full `targetText` when `isStreaming` becomes false (zero added latency).
 * - Immediately renders full `targetText` when `prefers-reduced-motion: reduce` is enabled.
 * - Projects every intermediate frame through `getSafeStreamingPrefix` so broken
 *   Markdown/LaTeX/citation/quiz-card tokens never flash.
 */
export function useSmoothStreamText(
  targetText: string,
  isStreaming: boolean,
): string {
  const reducedMotion = prefersReducedMotion();
  const shouldSmooth = isStreaming && !reducedMotion;

  const cursorRef = useRef<number>(shouldSmooth ? 0 : targetText.length);
  const targetRef = useRef<string>(targetText);
  const rafIdRef = useRef<number | null>(null);
  const lastFrameTimeRef = useRef<number | null>(null);

  const [displayed, setDisplayed] = useState<string>(() =>
    shouldSmooth ? getSafeStreamingPrefix(targetText, 0) : targetText,
  );

  targetRef.current = targetText;

  // Immediate flush when streaming stops, reduced motion is on, or content resets/shrinks
  useEffect(() => {
    if (!shouldSmooth) {
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
      lastFrameTimeRef.current = null;
      cursorRef.current = targetText.length;
      setDisplayed(targetText);
      return;
    }

    if (targetText.length < cursorRef.current) {
      cursorRef.current = 0;
      setDisplayed('');
    }
  }, [shouldSmooth, targetText]);

  // Smooth rAF drain loop while streaming with buffered characters remaining
  useEffect(() => {
    if (!shouldSmooth) return;
    if (cursorRef.current >= targetText.length) return;
    if (rafIdRef.current !== null) return;

    const tick = (now: number) => {
      rafIdRef.current = null;
      const latest = targetRef.current;

      if (cursorRef.current >= latest.length) {
        lastFrameTimeRef.current = null;
        return;
      }

      const dt =
        lastFrameTimeRef.current !== null ? now - lastFrameTimeRef.current : 16.67;
      lastFrameTimeRef.current = now;

      const remaining = latest.length - cursorRef.current;
      const step = computeSmoothCharsToReveal(remaining, dt);
      cursorRef.current = Math.min(latest.length, cursorRef.current + step);

      const nextDisplay = getSafeStreamingPrefix(latest, cursorRef.current);
      setDisplayed((prev) => (prev === nextDisplay ? prev : nextDisplay));

      if (cursorRef.current < latest.length) {
        rafIdRef.current = window.requestAnimationFrame(tick);
      } else {
        lastFrameTimeRef.current = null;
      }
    };

    rafIdRef.current = window.requestAnimationFrame(tick);
  }, [shouldSmooth, targetText]);

  // Clean up animation frame on unmount
  useEffect(() => {
    return () => {
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, []);

  // Guarantee zero-delay flush on the exact render where streaming finishes or reduced motion applies
  if (!shouldSmooth) {
    return targetText;
  }

  return displayed;
}
