import type {
  DiagnosisInfo,
  KgEnrichment,
  NormalizedVerification,
  PipelineTimings,
  QueryAnalysis,
  SourceItem,
  ThoughtEventData,
} from './api';

export interface ThoughtStep extends ThoughtEventData {
  id: string;
  timestamp: number;
}

export type DiagnosisRecordStatus = 'idle' | 'submitting' | 'mastered' | 'needs_review' | 'error';

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: number;
  /** True while SSE stream is actively receiving chunks */
  isStreaming?: boolean;
  /** True when user clicked Stop Generation before done */
  aborted?: boolean;
  /** Error text if stream failed */
  error?: string;
  /** Step-by-step pipeline thoughts from `thought` SSE events */
  thoughts?: ThoughtStep[];
  /** Streamed pre-hoc reasoning (`reasoning_delta`) + inline `<think>` content */
  reasoningText?: string;
  /** Duration of thinking/generation in ms */
  durationMs?: number;
  /** True if backend emitted `answer_revised` self-correction */
  wasRevised?: boolean;
  previousFaithScore?: number;
  /** Cache hit or clarification indicators from `meta` */
  cacheHit?: boolean;
  clarification?: boolean;
  stage?: string;
  sources?: SourceItem[];
  verification?: NormalizedVerification | null;
  analysis?: QueryAnalysis;
  kgEnrichment?: KgEnrichment;
  timings?: PipelineTimings;
  /** Structured diagnosis card payload from `diagnosis` SSE event */
  isDiagnosis?: boolean;
  diagnosisInfo?: DiagnosisInfo | null;
  diagnosisRecordStatus?: DiagnosisRecordStatus;
}

export interface ChatSession {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
}

export type SupportingPaneTab = 'sources' | 'kg' | 'verification';

export type WorkspaceView = 'chat' | 'knowledge-graph' | 'mastery' | 'papers-favorites';
