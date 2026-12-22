import { describe, expect, it } from 'vitest';
import type { ChatSession } from '../types/chat';
import { formatDurationSeconds, formatMs, groupSessionsByTime } from './dateGroups';

describe('dateGroups utilities', () => {
  it('groups sessions into 今天, 7 天内, and 更早 in descending updatedAt order', () => {
    const now = new Date('2026-12-22T18:00:00+08:00').getTime();
    const day = 24 * 60 * 60 * 1000;

    const sessions: ChatSession[] = [
      { id: 'old', title: '更早', createdAt: now - 15 * day, updatedAt: now - 15 * day, messages: [] },
      { id: 'today1', title: '今天早些', createdAt: now - 3600_000, updatedAt: now - 3600_000, messages: [] },
      { id: 'week', title: '三天前', createdAt: now - 3 * day, updatedAt: now - 3 * day, messages: [] },
      { id: 'today2', title: '刚刚', createdAt: now - 10_000, updatedAt: now - 10_000, messages: [] },
    ];

    const groups = groupSessionsByTime(sessions, now);
    expect(groups.map((g) => g.label)).toEqual(['今天', '7 天内', '更早']);
    expect(groups[0].sessions.map((s) => s.id)).toEqual(['today2', 'today1']);
    expect(groups[1].sessions.map((s) => s.id)).toEqual(['week']);
    expect(groups[2].sessions.map((s) => s.id)).toEqual(['old']);
  });

  it('formats durations and millisecond timings cleanly', () => {
    expect(formatDurationSeconds(3400)).toBe('3.4 秒');
    expect(formatDurationSeconds(12400)).toBe('12 秒');
    expect(formatMs(450.4)).toBe('450 ms');
    expect(formatMs(1250)).toBe('1.25 s');
  });
});
