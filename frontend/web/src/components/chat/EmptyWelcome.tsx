import { BookOpen, Compass, GitBranch, Stethoscope } from 'lucide-react';

interface QuickPrompt {
  icon: typeof BookOpen;
  category: string;
  title: string;
  prompt: string;
}

const QUICK_PROMPTS: QuickPrompt[] = [
  {
    icon: GitBranch,
    category: '前置知识链',
    title: '为什么求函数极值前要先学导数？',
    prompt: '高中数学中，为什么学习函数极值之前必须先掌握导数与单调性？请结合教材前置知识链说明。',
  },
  {
    icon: Stethoscope,
    category: '错题归因诊断',
    title: '判断我的受力分析哪里做错了',
    prompt: '一道物理题：质量为 2kg 的物体静止在光滑水平面上，受 6N 水平拉力作用 2s，我的答案是速度为 3m/s，请问我算对了吗？错在哪里？',
  },
  {
    icon: Compass,
    category: '概念辨析',
    title: '对比串联与并联电路的电流电压规律',
    prompt: '请用表格对比初中物理串联电路与并联电路中电流、电压和电阻的规律，并给出典型易错点。',
  },
  {
    icon: BookOpen,
    category: '公式推导',
    title: '推导一元二次方程求根公式与判别式',
    prompt: '请用配方法一步步推导一元二次方程 $ax^2+bx+c=0$ ($a \\neq 0$) 的求根公式，并说明判别式 $\\Delta$ 的几何意义。',
  },
];

interface EmptyWelcomeProps {
  onSelectPrompt: (prompt: string) => void;
}

export function EmptyWelcome({ onSelectPrompt }: EmptyWelcomeProps) {
  return (
    <div className="mx-auto flex w-full max-w-[var(--chat-max-width)] flex-1 flex-col justify-center px-4 py-10 sm:px-6">
      <div className="mb-8 text-center">
        <div
          className="mx-auto mb-4 inline-flex h-12 w-12 items-center justify-center rounded-[var(--radius-lg)] border"
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent-primary)',
          }}
        >
          <BookOpen className="h-6 w-6" strokeWidth={1.75} />
        </div>
        <h1
          className="text-[26px] font-bold tracking-tight sm:text-[28px]"
          style={{ color: 'var(--text-primary)', lineHeight: 1.25 }}
        >
          今天想一起弄懂什么知识点？
        </h1>
        <p
          className="mx-auto mt-2.5 max-w-[520px] text-[15px]"
          style={{ color: 'var(--text-secondary)' }}
        >
          结合知识图谱检索、分步推理链与教材事实核验，帮助你扎实理解每一个概念。
        </p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        {QUICK_PROMPTS.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.title}
              type="button"
              onClick={() => onSelectPrompt(item.prompt)}
              className="group flex flex-col items-start gap-2 rounded-[var(--radius-lg)] border p-4 text-left transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--bg-surface)]"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div className="flex items-center gap-2">
                <Icon
                  className="h-4 w-4 shrink-0"
                  style={{ color: 'var(--accent-primary)' }}
                  strokeWidth={1.75}
                />
                <span
                  className="text-xs font-medium"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  {item.category}
                </span>
              </div>
              <span
                className="text-[14.5px] font-medium leading-snug"
                style={{ color: 'var(--text-primary)' }}
              >
                {item.title}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
