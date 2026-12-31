import type { KgEnrichment, QueryAnalysis } from '../types/api';

export type EducationStageLabel = '小学' | '初中' | '高中';

/**
 * Centralized Zhejiang Wenzhou K-12 textbook edition mapping table (Stage × Subject → Edition).
 * Maintain all edition mappings strictly here — never hardcode editions inside UI components.
 */
export const WENZHOU_TEXTBOOK_EDITIONS: Record<
  EducationStageLabel,
  Record<string, string>
> = {
  小学: {
    语文: '统编版',
    道德与法治: '统编版',
    数学: '人教版',
    英语: '人教版（PEP）',
    科学: '教科版',
  },
  初中: {
    语文: '统编版',
    道德与法治: '统编版',
    历史: '统编版',
    数学: '浙教版',
    科学: '浙教版',
    英语: '外研版',
    历史与社会: '人教版',
    地理: '人教版',
  },
  高中: {
    语文: '统编版',
    思想政治: '统编版',
    历史: '统编版',
    数学: '人教A版',
    英语: '人教版（2019新版）',
    物理: '人教版',
    化学: '苏教版',
    生物: '浙科版',
    地理: '湘教版',
    信息技术: '浙教版',
    通用技术: '苏教版',
  },
};

export interface SourceFormattingContext {
  stage?: string;
  analysis?: QueryAnalysis;
  kgEnrichment?: KgEnrichment;
  kpId?: string;
}

export interface FormattedTextbookSource {
  /** e.g. "高中生物 · 浙科版" or "小学奥数" (fallback when edition is unmapped) */
  textbookLabel: string;
  /** Concise knowledge point or subject topic category (never fabricated chapter/page/volume) */
  topic: string;
  /** Full user-facing label: "高中生物 · 浙科版 — 核酸与遗传信息" */
  fullLabel: string;
  stage: EducationStageLabel | '';
  subject: string;
  edition: string | null;
}

const STAGE_CODE_MAP: Record<string, EducationStageLabel> = {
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

const KNOWN_SUBJECTS = [
  '道德与法治',
  '思想政治',
  '历史与社会',
  '信息技术',
  '通用技术',
  '语文',
  '数学',
  '英语',
  '科学',
  '物理',
  '化学',
  '生物',
  '历史',
  '地理',
  '奥数',
] as const;

const RAW_FILENAME_RE =
  /(?:^|\/)(?:gen_[a-z]+_[a-z]+_\d+|\d{1,3}_[^\s/]+|[a-z0-9_-]+\.(?:txt|md|pdf|json))$/i;

const GEN_FILENAME_RE = /(?:^|\/)gen_([a-z]+)_([a-z]+)_\d+(?:\.[a-z0-9]+)?$/i;
const NUMBERED_FILENAME_RE = /(?:^|\/)\d{1,3}_(.+?)(?:\.(?:txt|md|pdf))?$/i;

const HEADER_TITLE_RE =
  /^\s*(小学|初中|高中)\s*(道德与法治|思想政治|历史与社会|信息技术|通用技术|语文|数学|英语|科学|物理|化学|生物|历史|地理|奥数)\s*[-—:：]\s*([^\n]{2,36})/;

const FABRICATED_LOCATOR_RE =
  /(?:第[一二三四五六七八九十百\d]+[章节单元课讲页]|必修[一二三四五\d]|选修[一二三四五\d]|选择性必修[一二三四五\d]|[上下]册|P\d+)/g;

/**
 * Look up the Wenzhou textbook edition for a given (stage, subject) pair.
 * Returns null if the pair is outside the mapping table (caller must fall back to stage+subject without edition).
 */
export function lookupTextbookEdition(
  stage: string,
  subject: string,
): string | null {
  const normStage = normalizeStageLabel(stage);
  if (!normStage) return null;
  const normSubject = normalizeSubjectLabel(subject, normStage);
  if (!normSubject) return null;
  return WENZHOU_TEXTBOOK_EDITIONS[normStage][normSubject] ?? null;
}

export function normalizeStageLabel(raw?: string): EducationStageLabel | '' {
  if (!raw) return '';
  const cleaned = raw.trim().toLowerCase();
  if (!cleaned) return '';
  if (cleaned.includes('小学') || cleaned in STAGE_CODE_MAP && STAGE_CODE_MAP[cleaned] === '小学') {
    return '小学';
  }
  if (cleaned.includes('初中') || cleaned in STAGE_CODE_MAP && STAGE_CODE_MAP[cleaned] === '初中') {
    return '初中';
  }
  if (cleaned.includes('高中') || cleaned in STAGE_CODE_MAP && STAGE_CODE_MAP[cleaned] === '高中') {
    return '高中';
  }
  return '';
}

export function normalizeSubjectLabel(
  raw?: string,
  stage?: EducationStageLabel | '',
): string {
  if (!raw) return '';
  const trimmed = raw.trim();
  const lower = trimmed.toLowerCase();
  if (!lower) return '';

  // Direct Chinese canonical match
  for (const subj of KNOWN_SUBJECTS) {
    if (trimmed === subj || trimmed.includes(subj)) {
      if (subj === '道德与法治' && stage === '高中') return '思想政治';
      if (subj === '思想政治' && stage && stage !== '高中') return '道德与法治';
      return subj;
    }
  }

  // Subject codes (from gen_* filenames or analysis.subject)
  switch (lower) {
    case 'chi':
    case 'chn':
    case 'chinese':
    case 'yuwen':
      return '语文';
    case 'mat':
    case 'math':
    case 'mathematics':
      return '数学';
    case 'eng':
    case 'english':
      return '英语';
    case 'sci':
    case 'science':
      return '科学';
    case 'phy':
    case 'phys':
    case 'physics':
      return '物理';
    case 'che':
    case 'chem':
    case 'chemistry':
      return '化学';
    case 'bio':
    case 'biology':
      return '生物';
    case 'his':
    case 'history':
      return '历史';
    case 'geo':
    case 'geography':
      return '地理';
    case 'pol':
    case 'politics':
    case 'morality':
    case '政治':
    case '道法':
      return stage === '高中' ? '思想政治' : '道德与法治';
    case 'soc':
    case 'society':
    case '社会':
      return '历史与社会';
    case 'oly':
    case 'olympiad':
      return '奥数';
    case 'it':
    case 'inf':
    case 'info':
    case 'information':
      return '信息技术';
    case 'tech':
    case 'gt':
    case 'technology':
      return '通用技术';
    default:
      return '';
  }
}

/**
 * Detect whether a source string looks like an internal filename or ID that must never be shown to users.
 */
export function isRawSourceIdentifier(raw?: string): boolean {
  if (!raw) return true;
  const trimmed = raw.trim();
  if (!trimmed) return true;
  if (trimmed.toLowerCase().includes('gen_')) return true;
  if (/\.(?:txt|md|pdf|json|csv|jsonl)$/i.test(trimmed)) return true;
  if (RAW_FILENAME_RE.test(trimmed)) return true;
  if (/^[a-z0-9_.-]+$/i.test(trimmed)) return true;
  return false;
}

function inferSubjectFromChineseTitle(title: string): string {
  const t = title.trim();
  for (const subj of KNOWN_SUBJECTS) {
    if (t.includes(subj)) return subj;
  }
  if (/(?:分数|小数|三角形|四则运算|面积|周长|代数|方程|函数|几何|导数|微积分|概率|统计)/.test(t)) {
    return '数学';
  }
  if (/(?:力学|压强|声光|电磁|物态|牛顿|电路)/.test(t)) return '物理';
  if (/(?:化学|反应|平衡|原电池|溶液|酸碱)/.test(t)) return '化学';
  if (/(?:细胞|核酸|遗传|光合|呼吸|生态|生物)/.test(t)) return '生物';
  if (/(?:浓度|行程|工程|鸡兔|植树|奥数)/.test(t)) return '奥数';
  return '';
}

function inferStageFromChineseTitle(title: string): EducationStageLabel | '' {
  if (title.includes('小学')) return '小学';
  if (title.includes('初中')) return '初中';
  if (title.includes('高中')) return '高中';
  if (/(?:分数初步|小数认识|三角形|四则运算|面积与周长)/.test(title)) return '小学';
  return '';
}

function sanitizeTopicText(raw: string): string {
  return raw
    .replace(FABRICATED_LOCATOR_RE, '')
    .replace(/^(?:[一二三四五六七八九十]+|\d+)[、.．)）:：\s]+/, '')
    .replace(/^[\s\-—:：·,，。；;、()（）【】《》「」#]+/, '')
    .replace(/[\s\-—:：·,，。；;、()（）【】《》「」]+$/, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function collectCandidateKgNodes(context?: SourceFormattingContext): string[] {
  const candidates: string[] = [];
  const push = (val?: unknown) => {
    if (typeof val !== 'string') return;
    const cleaned = sanitizeTopicText(val);
    if (cleaned.length >= 2 && cleaned.length <= 20 && !candidates.includes(cleaned)) {
      candidates.push(cleaned);
    }
  };

  push(context?.kpId);
  push(context?.analysis?.knowledge_module);

  const kg = context?.kgEnrichment;
  if (kg) {
    for (const item of kg.entities ?? []) {
      push(typeof item === 'string' ? item : item?.name);
    }
    for (const item of kg.prerequisites ?? []) {
      push(item?.name);
    }
    for (const item of kg.related ?? []) {
      push(item?.name);
    }
  }
  return candidates;
}

/**
 * Extract a concise knowledge point topic from corpus chunk text without fabricating
 * chapter numbers, page numbers, or book volumes.
 */
function extractTopicFromChunkText(
  text: string,
  subject: string,
  kgCandidates: string[],
): string {
  const cleanedText = (text || '').trim();
  if (!cleanedText) return '';

  // 1. Explicit corpus header: "高中生物 - 细胞的结构与功能"
  const headerMatch = HEADER_TITLE_RE.exec(cleanedText);
  if (headerMatch?.[3]) {
    const topic = sanitizeTopicText(headerMatch[3]);
    if (topic.length >= 2 && topic.length <= 24) return topic;
  }

  // 2. Explicit Markdown/bracketed/labeled headings inside chunk
  const headingPatterns = [
    /^#{1,3}\s+([^\n]{2,26})/m,
    /【([^】\n]{2,20})】/,
    /(?:知识点|核心概念|专题|主题)\s*[：:]\s*([^\n，。；;]{2,20})/,
    /^[一二三四五六七八九十]+[、.．]\s*([^\n，。；;]{2,22})/m,
  ];
  for (const pattern of headingPatterns) {
    const m = pattern.exec(cleanedText);
    if (m?.[1]) {
      const topic = sanitizeTopicText(m[1]);
      if (topic.length >= 2 && topic.length <= 22) return topic;
    }
  }

  // 3. KG node / analysis knowledge_module explicitly mentioned inside this chunk
  for (const node of kgCandidates) {
    if (cleanedText.includes(node)) {
      return node;
    }
  }

  // 4. Distill a concise topic from the chunk's core subject phrase
  const firstSentence = cleanedText.split(/[。！？\n]/)[0]?.trim() ?? '';
  if (firstSentence) {
    // Pattern A: "浓度问题核心公式：..." / "原电池工作时，..." / "计算盐水浓度时..."
    const leadMatch =
      /^(?:计算|判断|关于|理解|在)?([\u4e00-\u9fffA-Za-z0-9]{2,10}?)(?:核心公式|基本概念|工作时|时|中|里|内|发生|是指|是|指|包括|主要|的(?:组成|结构|性质|规律|作用|公式|计算|原理))/.exec(
        firstSentence,
      );
    if (leadMatch?.[1]) {
      const candidate = sanitizeTopicText(leadMatch[1]);
      if (
        candidate.length >= 2 &&
        candidate.length <= 14 &&
        !/^(?:这|该|其|它|我们|他们|如果|当|因为|所以|常见|正确|错误)$/.test(candidate)
      ) {
        // Enrich ultra-short 2-char concept with paired context keyword when clearly stated
        if (candidate === '核酸' && firstSentence.includes('遗传信息')) {
          return '核酸与遗传信息';
        }
        if (candidate === '细胞核' && firstSentence.includes('遗传信息')) {
          return '细胞核与遗传控制';
        }
        if (candidate === '溶液质量' && firstSentence.includes('浓度')) {
          return '溶液质量与浓度';
        }
        if (candidate === '原电池' && firstSentence.includes('氧化')) {
          return '原电池与氧化还原';
        }
        if (candidate === '正极' && firstSentence.includes('还原')) {
          return '原电池正极还原反应';
        }
        if (candidate === '负极' && firstSentence.includes('氧化')) {
          return '原电池负极氧化反应';
        }
        return candidate;
      }
    }
  }

  // 5. Fallback to broad subject knowledge category when uncertain
  if (subject) {
    return `${subject}核心知识`;
  }
  return '';
}

/**
 * Package any internal textbook source identifier + chunk text into a clean,
 * user-facing Wenzhou-edition label + knowledge point.
 *
 * Strictly guarantees raw filenames / internal IDs (e.g. `gen_hig_bio_02`, `.txt`)
 * are NEVER returned.
 */
export function formatTextbookSource(
  rawSource: string,
  chunkText = '',
  context?: SourceFormattingContext,
): FormattedTextbookSource {
  const trimmedSource = (rawSource || '').trim();
  let stage: EducationStageLabel | '' = '';
  let subject = '';
  let titleFromLegacyFile = '';

  // 1. Parse structured corpus ID: gen_<stage>_<subj>_<NN>.txt
  const genMatch = GEN_FILENAME_RE.exec(trimmedSource);
  if (genMatch) {
    stage = STAGE_CODE_MAP[genMatch[1].toLowerCase()] ?? '';
    subject = normalizeSubjectLabel(genMatch[2], stage);
  }

  // 2. Parse corpus header in chunk text: "高中生物 - 细胞的结构与功能"
  const chunkHeader = HEADER_TITLE_RE.exec(chunkText || '');
  if (chunkHeader) {
    if (!stage) stage = normalizeStageLabel(chunkHeader[1]);
    if (!subject) subject = normalizeSubjectLabel(chunkHeader[2], stage);
  }

  // 3. Parse legacy numbered filename: "08_初中物理力学.txt"
  if (!genMatch) {
    const numMatch = NUMBERED_FILENAME_RE.exec(trimmedSource);
    if (numMatch?.[1]) {
      const cnPart = numMatch[1].trim();
      if (!stage) stage = inferStageFromChineseTitle(cnPart);
      if (!subject) subject = inferSubjectFromChineseTitle(cnPart);
      const strippedTopic = sanitizeTopicText(
        cnPart
          .replace(/^(?:小学|初中|高中)/, '')
          .replace(/^(?:道德与法治|思想政治|历史与社会|信息技术|通用技术|语文|数学|英语|科学|物理|化学|生物|历史|地理|奥数)/, ''),
      );
      if (strippedTopic.length >= 2) {
        titleFromLegacyFile = strippedTopic;
      }
    }
  }

  // 4. Fallback to query-level context (stage / analysis.subject)
  if (!stage) {
    stage = normalizeStageLabel(context?.stage || context?.analysis?.stage);
  }
  if (!subject) {
    subject = normalizeSubjectLabel(context?.analysis?.subject, stage);
  }

  // 5. If source is already a clean non-filename human label (not gen_* / *.txt / ASCII ID)
  if (!stage && !subject && !isRawSourceIdentifier(trimmedSource)) {
    const inferredStage = inferStageFromChineseTitle(trimmedSource);
    const inferredSubject = inferSubjectFromChineseTitle(trimmedSource);
    if (inferredStage) stage = inferredStage;
    if (inferredSubject) subject = inferredSubject;
  }

  // Look up Wenzhou edition from centralized mapping table
  const edition = lookupTextbookEdition(stage, subject);

  let textbookLabel = '';
  if (stage && subject) {
    textbookLabel = edition ? `${stage}${subject} · ${edition}` : `${stage}${subject}`;
  } else if (subject) {
    textbookLabel = `${subject}教材`;
  } else if (stage) {
    textbookLabel = `${stage}教材`;
  } else if (!isRawSourceIdentifier(trimmedSource)) {
    textbookLabel = trimmedSource;
  } else {
    textbookLabel = 'K-12 教材';
  }

  // Resolve knowledge point topic (Priority: chunk title/heading > matched KG node > distilled topic > legacy title > broad category)
  const kgCandidates = collectCandidateKgNodes(context);
  let topic = extractTopicFromChunkText(chunkText, '', kgCandidates);
  if (!topic && titleFromLegacyFile) {
    topic = titleFromLegacyFile;
  }
  if (!topic && kgCandidates.length > 0) {
    topic = kgCandidates[0];
  }
  if (!topic) {
    topic = subject ? `${subject}核心知识` : '核心知识点';
  }

  // Final safety guard: never let raw filename / ID slip into output
  if (isRawSourceIdentifier(topic)) {
    topic = subject ? `${subject}核心知识` : '核心知识点';
  }
  if (isRawSourceIdentifier(textbookLabel)) {
    textbookLabel = stage && subject ? `${stage}${subject}` : 'K-12 教材';
  }

  const fullLabel =
    topic && !textbookLabel.includes(topic)
      ? `${textbookLabel} — ${topic}`
      : textbookLabel;

  return {
    textbookLabel,
    topic,
    fullLabel,
    stage,
    subject,
    edition,
  };
}

/**
 * Sanitize reasoning trace detail strings that may contain raw filenames
 * like `gen_hig_bio_02.txt(0.93)；gen_hig_bio_06.txt(0.88)`.
 */
export function sanitizeReasoningDetail(
  detail: string,
  sources?: Array<{ source?: string; text?: string }>,
  context?: SourceFormattingContext,
): string {
  if (!detail) return '';
  const sourceTextByRaw = new Map<string, string>();
  for (const s of sources ?? []) {
    if (s.source) {
      sourceTextByRaw.set(s.source.trim(), s.text ?? '');
    }
  }

  return detail.replace(
    /\b(?:gen_[a-z]+_[a-z]+_\d+|\d{1,3}_[^\s(（；;,，]+)(?:\.(?:txt|md|pdf))?/gi,
    (match) => {
      const matchedText =
        sourceTextByRaw.get(match) ?? sourceTextByRaw.get(`${match}.txt`) ?? '';
      return formatTextbookSource(match, matchedText, context).fullLabel;
    },
  );
}
