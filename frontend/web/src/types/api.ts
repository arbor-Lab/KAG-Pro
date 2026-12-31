/**
 * TypeScript contracts mirroring frontend/server.py & EducationOrchestrator.
 */

export type TutorMode = 'direct' | 'guided';

export interface GuidedContext {
  stuck_count?: number;
  attempt_status?: 'initial' | 'correct' | 'incorrect' | 'stuck' | 'attempt' | string;
  kp_id?: string;
  include_quiz_card?: boolean;
  mastery?: Record<string, unknown>;
}

export interface SourceDisplayMetadata {
  stage?: string | null;
  subject?: string | null;
  edition?: string | null;
  knowledge_point?: string | null;
  display_name?: string | null;
}

export interface CitationItem extends SourceDisplayMetadata {
  index: number;
  marker: string;
  source: string;
  score: number;
}

export interface QuizCard {
  question: string;
  options: string[];
  answer: string;
  explanation: string;
  kp_id?: string;
}

export type GuidedAction =
  | 'probe'
  | 'advance'
  | 'hint_first_step'
  | 'evaluate_attempt'
  | 'fallback_full'
  | string;

export interface GuidedState {
  stuck_count: number;
  attempt_status: string;
  action: GuidedAction;
  fallback_full_explanation: boolean;
  mastery_summary?: string;
  kp_id?: string;
  include_quiz_card?: boolean;
}

export interface HistoryTurn {
  role: 'user' | 'bot';
  content: string;
}

export interface QueryRequest {
  question: string;
  show_reasoning?: boolean;
  verify?: boolean;
  history?: HistoryTurn[];
  mode?: TutorMode;
  guided_context?: GuidedContext;
}

export interface SourceItem extends SourceDisplayMetadata {
  text: string;
  source: string;
  score: number;
  citation_index?: number | null;
  vector_score?: number | null;
  graph_score?: number | null;
}

export interface RawClaimItem {
  claim?: string;
  [key: string]: unknown;
}

export interface VerificationPayload {
  faith_score: number;
  verdict: 'HIGH' | 'MEDIUM' | 'LOW' | string;
  details?: string;
  supported?: (string | RawClaimItem)[];
  contradicted?: (string | RawClaimItem)[];
  unsupported?: (string | RawClaimItem)[];
  supported_count?: number;
  contradicted_count?: number;
  contradicted_claims?: string[];
  total_claims?: number;
  revised?: boolean;
  previous_faith_score?: number;
  confidence?: number;
  low_confidence?: boolean;
  from_cache?: boolean;
}

export interface NormalizedVerification {
  faith_score: number;
  verdict: 'HIGH' | 'MEDIUM' | 'LOW' | string;
  details: string;
  supported_count: number;
  contradicted_count: number;
  contradicted_claims: string[];
  total_claims: number;
  revised: boolean;
  previous_faith_score?: number;
  confidence?: number;
  low_confidence?: boolean;
  from_cache: boolean;
}

export interface KgPrerequisite {
  name: string;
  for?: string;
}

export interface KgRelatedConcept {
  name: string;
  ppr_score?: number;
}

export interface KgMistake {
  name: string;
  for?: string;
}

export interface KgEnrichment {
  prerequisites?: KgPrerequisite[];
  related?: KgRelatedConcept[];
  mistakes?: KgMistake[];
  entities?: Array<string | { name?: string; id?: string }>;
  relations?: unknown[];
}

export interface QueryAnalysis {
  stage?: string;
  subject?: string;
  knowledge_module?: string;
  intent?: 'study' | 'greeting' | 'chitchat' | 'meta' | string;
  reason?: string;
  [key: string]: unknown;
}

export interface PipelineTimings {
  analysis_ms?: number;
  retrieval_ms?: number;
  kg_ms?: number;
  llm_ms?: number;
  verifier_ms?: number;
  vlm_extract_ms?: number;
  total_ms?: number;
  [key: string]: number | undefined;
}

export interface DiagnosisInfo {
  error_type: string;
  knowledge_point: string;
  hint: string;
  confidence: number;
  student_answer: string;
  correct_answer: string;
  question: string;
  feedback: string;
}

export interface QueryResponse {
  question: string;
  answer: string;
  stage: string;
  sources: SourceItem[];
  verification?: VerificationPayload | null;
  analysis?: QueryAnalysis;
  kg_enrichment?: KgEnrichment;
  is_diagnosis?: boolean;
  diagnosis_info?: DiagnosisInfo | null;
  timings?: PipelineTimings;
  mode?: TutorMode;
  citations?: CitationItem[];
  quiz_card?: QuizCard | null;
  guided_state?: GuidedState | null;
}

export interface VisualQueryRequest {
  image_id: string;
  question?: string;
  top_k?: number;
  student_answer?: string;
  correct_answer?: string;
  verify?: boolean;
}

export interface ProactiveImageItem {
  image_id: string;
  url: string;
  caption: string;
  source: string;
  score: number;
}

export interface SearchImagesByTextRequest {
  query: string;
  subject?: string;
  top_k?: number;
  min_score?: number;
}

export interface SearchImagesByTextResponse {
  images: ProactiveImageItem[];
}

export interface PhotoProblemData {
  question: string;
  options?: string[];
  subject?: string;
  stage?: string;
  conditions?: string[];
  type?: string;
  raw?: string;
}

export interface PhotoProblemResponse {
  success: boolean;
  problem: PhotoProblemData;
}

export interface VisualQueryResponse extends QueryResponse {
  related_images?: Array<Record<string, unknown>>;
  image_analysis?: Record<string, unknown>;
  is_visual_query?: boolean;
}

export interface ImageUploadResponse {
  success: boolean;
  image_id: string;
  message: string;
  analysis?: Record<string, unknown> | null;
}

export interface HealthV2Response {
  status: 'ok' | 'error' | string;
  document_count?: number;
  error_history_count?: number;
  services?: string[];
  edition_profile?: string;
  edition_region?: string;
  api_configured?: boolean;
  detail?: string;
}

export interface RecordAnswerRequest {
  knowledge_point: string;
  correct: boolean;
}

export interface RecordAnswerResponse {
  success: boolean;
  knowledge_point: string;
  record: Record<string, unknown>;
}

// ---- Workspace domain types ----

export type KnowledgeTreeData = Record<string, Record<string, string[]>>;

export interface KgSearchEntity {
  id: string;
  name: string;
  type?: string;
  subject?: string;
  stage?: string;
  description?: string;
}

export interface KgSearchResultItem {
  entity: KgSearchEntity;
  prerequisites: string[];
  common_mistakes: string[];
}

export interface KgSearchResponse {
  results: KgSearchResultItem[];
}

export interface MasteryEntry {
  p_know: number;
  mastery: string;
}

export interface MasteryHistoryEntry {
  knowledge_point?: string;
  correct?: boolean;
  p_know_after?: number;
  timestamp?: string;
}

export interface MasteryResponse {
  knowledge: Record<string, MasteryEntry>;
  history: MasteryHistoryEntry[];
}

export interface ErrorHistoryItem {
  question: string;
  knowledge_point: string;
  error_type: string;
  student_answer?: string;
  correct_answer?: string;
  hint?: string;
  feedback?: string;
  timestamp?: string;
}

export interface ErrorHistoryResponse {
  errors: ErrorHistoryItem[];
}

export interface QuestionTypeItem {
  type: string;
  count: number;
}

export interface PaperQuestion {
  id: number;
  type: string;
  question: string;
  answer: string;
  analysis: string;
  difficulty: string;
}

export interface GeneratePaperRequest {
  stage: string;
  subject: string;
  topics: string[];
  count: number;
  difficulty: string;
  question_types?: QuestionTypeItem[];
  allocations?: Array<Record<string, unknown>>;
}

export interface ExamPaper {
  id?: string;
  title: string;
  stage: string;
  subject: string;
  topics: string[];
  difficulty: string;
  question_types?: QuestionTypeItem[];
  count: number;
  questions: PaperQuestion[];
  created_at?: string;
}

export interface PaperSummary {
  id: string;
  title: string;
  stage: string;
  subject: string;
  difficulty: string;
  count: number;
  created_at: string;
}

export interface FavoriteSaveRequest {
  type: string;
  title?: string;
  content: Record<string, unknown>;
  subject?: string;
  stage?: string;
  knowledge_point?: string;
}

export interface FavoriteSummary {
  id: string;
  type: string;
  title: string;
  subject: string;
  stage: string;
  knowledge_point: string;
  created_at: string;
}

export interface FavoriteDetail extends FavoriteSummary {
  content: Record<string, unknown>;
}

// ---- SSE events ----

export type ThoughtStepType =
  | 'analysis'
  | 'retrieval'
  | 'kg_enrichment'
  | 'clarification'
  | 'cache_hit'
  | 'reasoning'
  | 'verification'
  | 'answer_revision'
  | string;

export interface ThoughtEventData {
  step: ThoughtStepType;
  title: string;
  description: string;
  detail?: string;
  sources?: string[];
}

export interface StreamMetaEventData {
  stage?: string;
  sources?: SourceItem[];
  citations?: CitationItem[];
  mode?: TutorMode;
  quiz_card?: QuizCard | null;
  guided_state?: GuidedState | null;
  verification?: VerificationPayload | null;
  analysis?: QueryAnalysis;
  kg_enrichment?: KgEnrichment;
  answer?: string;
  clarification?: boolean;
  cache_hit?: boolean;
  timings?: PipelineTimings;
}

export interface AnswerRevisedEventData {
  content: string;
  verification?: VerificationPayload | null;
}

export type SseEvent =
  | { type: 'thought'; data: ThoughtEventData }
  | { type: 'reasoning_delta'; data: { content: string } }
  | { type: 'answer_delta'; data: { content: string } }
  | { type: 'answer_revised'; data: AnswerRevisedEventData }
  | { type: 'meta'; data: StreamMetaEventData }
  | { type: 'diagnosis'; data: QueryResponse }
  | { type: 'error'; data: { message: string } }
  | { type: 'done'; data: Record<string, unknown> };

export function normalizeVerification(
  raw?: VerificationPayload | null,
): NormalizedVerification | null {
  if (!raw) return null;

  const supportedArr = Array.isArray(raw.supported) ? raw.supported : [];
  const contradictedArr = Array.isArray(raw.contradicted) ? raw.contradicted : [];
  const unsupportedArr = Array.isArray(raw.unsupported) ? raw.unsupported : [];

  const contradictedClaims = Array.isArray(raw.contradicted_claims)
    ? raw.contradicted_claims
    : contradictedArr.map((item) =>
        typeof item === 'string'
          ? item
          : String(item.claim ?? JSON.stringify(item)),
      );

  const supportedCount =
    typeof raw.supported_count === 'number'
      ? raw.supported_count
      : supportedArr.length;
  const contradictedCount =
    typeof raw.contradicted_count === 'number'
      ? raw.contradicted_count
      : contradictedClaims.length;
  const totalClaims =
    typeof raw.total_claims === 'number'
      ? raw.total_claims
      : supportedCount + unsupportedArr.length + contradictedCount;

  return {
    faith_score: typeof raw.faith_score === 'number' ? raw.faith_score : 1,
    verdict: raw.verdict || 'HIGH',
    details: raw.details || '',
    supported_count: supportedCount,
    contradicted_count: contradictedCount,
    contradicted_claims: contradictedClaims,
    total_claims: totalClaims,
    revised: Boolean(raw.revised),
    previous_faith_score: raw.previous_faith_score,
    confidence: raw.confidence,
    low_confidence: raw.low_confidence,
    from_cache: Boolean(raw.from_cache),
  };
}

export function normalizeRelatedImages(
  raw?: Array<Record<string, unknown>> | null,
): ProactiveImageItem[] {
  if (!Array.isArray(raw) || raw.length === 0) return [];

  const out: ProactiveImageItem[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const meta =
      item.metadata && typeof item.metadata === 'object'
        ? (item.metadata as Record<string, unknown>)
        : {};
    const imagePath = String(item.image_path ?? meta.image_path ?? '');
    const stemFromPath = imagePath
      ? imagePath.split('/').pop()?.replace(/\.[^.]+$/, '') ?? ''
      : '';
    const imageId = String(item.image_id ?? item.id ?? stemFromPath).trim();
    const url = String(
      item.url ?? (imageId ? `/api/images/${encodeURIComponent(imageId)}/file` : ''),
    ).trim();
    if (!url) continue;

    const caption = String(
      item.caption ??
        meta.caption ??
        meta.description ??
        item.description ??
        '相关教材配图',
    );
    const source = String(item.source ?? meta.source ?? meta.subject ?? '教材图库');
    const score = typeof item.score === 'number' ? item.score : 0;

    out.push({
      image_id: imageId || url,
      url,
      caption,
      source,
      score,
    });
  }
  return out;
}
