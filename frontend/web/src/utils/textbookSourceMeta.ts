import type {
  KgEnrichment,
  QueryAnalysis,
  SourceDisplayMetadata,
} from '../types/api';

export interface SourceFormattingContext {
  stage?: string;
  analysis?: QueryAnalysis;
  kgEnrichment?: KgEnrichment;
  kpId?: string;
}

export interface SourceDisplayInput extends SourceDisplayMetadata {
  source?: string;
  text?: string;
}

export interface FormattedTextbookSource {
  /** e.g. "高中生物 · 浙科版" or "小学奥数" */
  textbookLabel: string;
  /** e.g. "细胞的结构与功能" */
  topic: string;
  /** Full user-facing label: "高中生物 · 浙科版 — 细胞的结构与功能" */
  fullLabel: string;
  stage: string;
  subject: string;
  edition: string | null;
}

const RAW_FILENAME_RE =
  /(?:^|\/)(?:gen_[a-z]+_[a-z]+_\d+|\d{1,3}_[^\s/]+|[a-z0-9_-]+\.(?:txt|md|pdf|json|csv))$/i;

const GEN_FILENAME_RE = /(?:^|\/)gen_([a-z]+)_([a-z]+)_\d+(?:\.[a-z0-9]+)?$/i;

const STAGE_CODE_MAP: Record<string, string> = {
  ele: '小学',
  elem: '小学',
  elementary: '小学',
  primary: '小学',
  mid: '初中',
  middle: '初中',
  junior: '初中',
  hig: '高中',
  high: '高中',
  senior: '高中',
};

const SUBJECT_CODE_MAP: Record<string, string> = {
  chi: '语文',
  chn: '语文',
  chinese: '语文',
  mat: '数学',
  math: '数学',
  mathematics: '数学',
  eng: '英语',
  english: '英语',
  sci: '科学',
  science: '科学',
  phy: '物理',
  phys: '物理',
  physics: '物理',
  che: '化学',
  chem: '化学',
  chemistry: '化学',
  bio: '生物',
  biology: '生物',
  his: '历史',
  history: '历史',
  geo: '地理',
  geography: '地理',
  oly: '奥数',
  olympiad: '奥数',
  soc: '历史与社会',
  it: '信息技术',
  tech: '通用技术',
};

/**
 * Detect whether a string is an internal corpus filename or ID that must never
 * be displayed to users (e.g. `gen_hig_bio_02`, `foo.txt`, `01_xxx.txt`).
 */
export function isRawSourceIdentifier(raw?: string | null): boolean {
  if (!raw) return true;
  const trimmed = raw.trim();
  if (!trimmed) return true;
  if (trimmed.toLowerCase().includes('gen_')) return true;
  if (/\.(?:txt|md|pdf|json|csv|jsonl)$/i.test(trimmed)) return true;
  if (RAW_FILENAME_RE.test(trimmed)) return true;
  if (/^[a-z0-9_.-]+$/i.test(trimmed)) return true;
  return false;
}

/**
 * Assemble a user-facing label strictly from structured metadata without any
 * hardcoded textbook edition tables on the frontend.
 */
export function assembleDisplayLabel(
  stage: string,
  subject: string,
  edition: string | null | undefined,
  knowledgePoint: string,
): { textbookLabel: string; topic: string; fullLabel: string } {
  const cleanStage = stage.trim();
  const cleanSubject = subject.trim();
  const cleanEdition = (edition || '').trim() || null;
  const cleanKp = knowledgePoint.trim();

  let textbookLabel = '';
  if (cleanStage && cleanSubject) {
    textbookLabel = cleanEdition
      ? `${cleanStage}${cleanSubject} · ${cleanEdition}`
      : `${cleanStage}${cleanSubject}`;
  } else if (cleanSubject) {
    textbookLabel = `${cleanSubject}教材`;
  } else if (cleanStage) {
    textbookLabel = `${cleanStage}教材`;
  } else {
    textbookLabel = 'K-12 教材';
  }

  const topic = cleanKp || (cleanSubject ? `${cleanSubject}知识点` : '学科知识点');
  const fullLabel =
    topic && !textbookLabel.includes(topic)
      ? `${textbookLabel} — ${topic}`
      : textbookLabel;

  return { textbookLabel, topic, fullLabel };
}

function inferFallbackStageSubject(
  rawSource: string,
  context?: SourceFormattingContext,
): { stage: string; subject: string } {
  let stage = '';
  let subject = '';

  const genMatch = GEN_FILENAME_RE.exec(rawSource.trim());
  if (genMatch) {
    stage = STAGE_CODE_MAP[genMatch[1].toLowerCase()] ?? '';
    const subjCode = genMatch[2].toLowerCase();
    if (subjCode === 'pol') {
      subject = stage === '高中' ? '思想政治' : '道德与法治';
    } else {
      subject = SUBJECT_CODE_MAP[subjCode] ?? '';
    }
  }

  if (!stage && context?.stage) {
    const s = context.stage.trim();
    if (s.includes('小学')) stage = '小学';
    else if (s.includes('初中')) stage = '初中';
    else if (s.includes('高中')) stage = '高中';
  }

  if (!subject && context?.analysis?.subject) {
    const subjRaw = String(context.analysis.subject).trim();
    const lower = subjRaw.toLowerCase();
    if (lower === 'pol' || lower === 'politics') {
      subject = stage === '高中' ? '思想政治' : '道德与法治';
    } else {
      subject = SUBJECT_CODE_MAP[lower] ?? (isRawSourceIdentifier(subjRaw) ? '' : subjRaw);
    }
  }

  return { stage, subject };
}

/**
 * Resolve display metadata for a textbook source.
 *
 * Strictly prefers backend-provided manifest metadata (`display_name`, `stage`,
 * `subject`, `edition`, `knowledge_point`). When absent (e.g. legacy persisted
 * sessions or unregistered test fixtures), falls back to broad stage+subject
 * category only — never hardcoding editions and never exposing raw filenames.
 */
export function resolveDisplaySource(
  input: SourceDisplayInput,
  context?: SourceFormattingContext,
): FormattedTextbookSource {
  const backendStage = (input.stage || '').trim();
  const backendSubject = (input.subject || '').trim();
  const backendEdition = (input.edition || '').trim() || null;
  const backendKp = (input.knowledge_point || '').trim();
  const backendDisplay = (input.display_name || '').trim();

  // 1. Primary path: trust backend manifest display metadata directly
  if (backendDisplay && !isRawSourceIdentifier(backendDisplay)) {
    const { textbookLabel, topic } = assembleDisplayLabel(
      backendStage,
      backendSubject,
      backendEdition,
      backendKp,
    );
    return {
      textbookLabel: backendStage || backendSubject ? textbookLabel : backendDisplay,
      topic: backendKp || topic,
      fullLabel: backendDisplay,
      stage: backendStage,
      subject: backendSubject,
      edition: backendEdition,
    };
  }

  // 2. Secondary path: assemble from backend structured fields
  if (backendStage || backendSubject || backendKp) {
    const { textbookLabel, topic, fullLabel } = assembleDisplayLabel(
      backendStage,
      backendSubject,
      backendEdition,
      backendKp,
    );
    return {
      textbookLabel,
      topic,
      fullLabel,
      stage: backendStage,
      subject: backendSubject,
      edition: backendEdition,
    };
  }

  // 3. Fallback path (legacy cached messages / unregistered mocks): broad category, NO edition table, NO raw filename
  const rawSource = (input.source || '').trim();
  const fallback = inferFallbackStageSubject(rawSource, context);
  const safeKp =
    context?.kpId && !isRawSourceIdentifier(context.kpId)
      ? context.kpId.trim()
      : fallback.subject
        ? `${fallback.subject}知识点`
        : '学科知识点';

  if (!fallback.stage && !fallback.subject && !isRawSourceIdentifier(rawSource)) {
    return {
      textbookLabel: rawSource,
      topic: '',
      fullLabel: rawSource,
      stage: '',
      subject: '',
      edition: null,
    };
  }

  const { textbookLabel, topic, fullLabel } = assembleDisplayLabel(
    fallback.stage,
    fallback.subject,
    null,
    safeKp,
  );
  return {
    textbookLabel,
    topic,
    fullLabel,
    stage: fallback.stage,
    subject: fallback.subject,
    edition: null,
  };
}

/**
 * Sanitize legacy reasoning detail strings so raw filenames (e.g. `gen_hig_bio_02.txt`)
 * are replaced with backend-provided display names or safe broad categories.
 */
export function sanitizeReasoningDetail(
  detail: string,
  sources?: SourceDisplayInput[],
  context?: SourceFormattingContext,
): string {
  if (!detail) return '';
  const byRawId = new Map<string, SourceDisplayInput>();
  for (const s of sources ?? []) {
    if (s.source) {
      byRawId.set(s.source.trim(), s);
    }
  }

  return detail.replace(
    /\b(?:gen_[a-z]+_[a-z]+_\d+|\d{1,3}_[^\s(（；;,，]+)(?:\.(?:txt|md|pdf))?/gi,
    (match) => {
      const matched =
        byRawId.get(match) ?? byRawId.get(`${match}.txt`) ?? { source: match };
      return resolveDisplaySource(matched, context).fullLabel;
    },
  );
}
