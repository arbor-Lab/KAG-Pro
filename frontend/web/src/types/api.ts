/**
 * TypeScript contracts mirroring frontend/server.py & EducationOrchestrator.
 */

export interface HistoryTurn {
  role: 'user' | 'bot';
  content: string;
}

export interface QueryRequest {
  question: string;
  show_reasoning?: boolean;
  verify?: boolean;
  history?: HistoryTurn[];
}

export interface SourceItem {
  text: string;
  source: string;
  score: number;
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
  reason?: string;
  [key: string]: unknown;
}

export interface PipelineTimings {
  analysis_ms?: number;
  retrieval_ms?: number;
  kg_ms?: number;
  llm_ms?: number;
  verifier_ms?: number;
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
}

export interface VisualQueryRequest {
  image_id: string;
  question?: string;
  top_k?: number;
  student_answer?: string;
  correct_answer?: string;
  verify?: boolean;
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
