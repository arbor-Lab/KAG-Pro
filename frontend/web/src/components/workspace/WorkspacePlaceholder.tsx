import { ArrowLeft, FileSpreadsheet, GitBranch, GraduationCap } from 'lucide-react';
import type { WorkspaceView } from '../../types/chat';

interface WorkspacePlaceholderProps {
  view: Exclude<WorkspaceView, 'chat'>;
  onBackToChat: () => void;
}

const META: Record<
  Exclude<WorkspaceView, 'chat'>,
  {
    title: string;
    subtitle: string;
    endpoints: string;
    icon: typeof GitBranch;
  }
> = {
  'knowledge-graph': {
    title: '知识图谱检索工作台',
    subtitle:
      '支持按学科与学段浏览教材知识树，检索任意概念的前置知识链、关联考点与高频易错点。',
    endpoints: '将在 PR-2 完整接入 /api/v2/kg/search 与 /api/knowledge-tree',
    icon: GitBranch,
  },
  mastery: {
    title: '学情报告与错题本',
    subtitle:
      '基于 BKT 知识追踪展示各知识点掌握度走势，并按薄弱环节汇总历史错题与巩固练习。',
    endpoints: '将在 PR-2 完整接入 /api/v2/mastery 与 /api/v2/error-history',
    icon: GraduationCap,
  },
  'papers-favorites': {
    title: '智能组卷与收藏夹',
    subtitle:
      '按知识点与难度一键生成专项练习卷，管理已保存试卷与重点问答收藏。',
    endpoints: '将在 PR-2 完整接入 /api/generate-paper、/api/papers 与 /api/favorites',
    icon: FileSpreadsheet,
  },
};

export function WorkspacePlaceholder({
  view,
  onBackToChat,
}: WorkspacePlaceholderProps) {
  const info = META[view];
  const Icon = info.icon;

  return (
    <div className="flex flex-1 flex-col items-center justify-center px-6 py-16 text-center">
      <div
        className="mb-4 flex h-12 w-12 items-center justify-center rounded-[var(--radius-lg)] border"
        style={{
          backgroundColor: 'var(--accent-soft)',
          borderColor: 'var(--accent-border)',
          color: 'var(--accent-primary)',
        }}
      >
        <Icon className="h-6 w-6" strokeWidth={1.75} />
      </div>
      <h1
        className="text-xl font-bold"
        style={{ color: 'var(--text-primary)' }}
      >
        {info.title}
      </h1>
      <p
        className="mt-2 max-w-[460px] text-sm leading-relaxed"
        style={{ color: 'var(--text-secondary)' }}
      >
        {info.subtitle}
      </p>
      <p
        className="mt-3 rounded-[var(--radius-full)] border px-3 py-1 text-xs"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
          color: 'var(--text-tertiary)',
        }}
      >
        {info.endpoints}
      </p>
      <button
        type="button"
        onClick={onBackToChat}
        className="mt-6 inline-flex items-center gap-2 rounded-[var(--radius-md)] px-4 py-2 text-sm font-medium transition-opacity hover:opacity-90"
        style={{
          backgroundColor: 'var(--accent-primary)',
          color: 'var(--text-on-accent)',
        }}
      >
        <ArrowLeft className="h-4 w-4" />
        <span>返回智能问答</span>
      </button>
    </div>
  );
}
