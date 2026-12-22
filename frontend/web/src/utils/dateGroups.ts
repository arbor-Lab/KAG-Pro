import type { ChatSession } from '../types/chat';

export interface SessionGroup {
  label: '今天' | '7 天内' | '更早';
  sessions: ChatSession[];
}

export function groupSessionsByTime(
  sessions: ChatSession[],
  now: number = Date.now(),
): SessionGroup[] {
  const startOfToday = new Date(now);
  startOfToday.setHours(0, 0, 0, 0);
  const todayCutoff = startOfToday.getTime();
  const sevenDaysCutoff = todayCutoff - 7 * 24 * 60 * 60 * 1000;

  const sorted = [...sessions].sort((a, b) => b.updatedAt - a.updatedAt);
  const today: ChatSession[] = [];
  const last7Days: ChatSession[] = [];
  const earlier: ChatSession[] = [];

  for (const session of sorted) {
    if (session.updatedAt >= todayCutoff) {
      today.push(session);
    } else if (session.updatedAt >= sevenDaysCutoff) {
      last7Days.push(session);
    } else {
      earlier.push(session);
    }
  }

  const groups: SessionGroup[] = [];
  if (today.length > 0) groups.push({ label: '今天', sessions: today });
  if (last7Days.length > 0) groups.push({ label: '7 天内', sessions: last7Days });
  if (earlier.length > 0) groups.push({ label: '更早', sessions: earlier });
  return groups;
}

export function formatDurationSeconds(ms?: number): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms <= 0) {
    return '0.0 秒';
  }
  const secs = ms / 1000;
  if (secs < 10) {
    return `${secs.toFixed(1)} 秒`;
  }
  return `${Math.round(secs)} 秒`;
}

export function formatMs(ms?: number): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms)) return '—';
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}
