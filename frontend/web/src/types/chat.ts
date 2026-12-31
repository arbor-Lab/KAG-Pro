import type {
  CitationItem,
  DiagnosisInfo,
  GuidedState,
  KgEnrichment,
  NormalizedVerification,
  PhotoProblemData,
  PipelineTimings,
  ProactiveImageItem,
  QueryAnalysis,
  QuizCard,
  SourceItem,
  ThoughtEventData,
  TutorMode,
} from './api';

export interface ThoughtStep extends ThoughtEventData {
  id: string;
  timestamp: number;
}

export type DiagnosisRecordStatus = 'idle' | 'submitting' | 'mastered' | 'needs_review' | 'error';

export type AttachmentMode = 'vqa' | 'photo-problem';

export interface UploadedImageAttachment {
  imageId: string;
  url: string;
  filename: string;
  previewUrl?: string;
}

export interface LightboxImageItem {
  url: string;
  caption?: string;
  source?: string;
  score?: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: number;
  /** User-uploaded image attachments shown on user bubbles */
  attachments?: UploadedImageAttachment[];
  /** True while SSE or VQA/photo-problem request is actively running */
  isStreaming?: boolean;
  /** True when user clicked Stop Generation before done */
  aborted?: boolean;
  /** Error text if request failed */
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
  /** Structured diagnosis card payload from `diagnosis` SSE event or VQA */
  isDiagnosis?: boolean;
  diagnosisInfo?: DiagnosisInfo | null;
  diagnosisRecordStatus?: DiagnosisRecordStatus;
  /** Proactive or VQA-returned visual diagrams */
  relatedImages?: ProactiveImageItem[];
  /** Extracted problem card from /api/v2/photo-problem */
  photoProblem?: PhotoProblemData | null;
  isVisualQuery?: boolean;
  /** Saved into /api/favorites */
  favorited?: boolean;
  /** Tutor mode used for this message (direct or guided) */
  mode?: TutorMode;
  /** Ordered lightweight [1]/[2] citations metadata from backend */
  citations?: CitationItem[];
  /** Optional structured quiz card returned in guided mode */
  quizCard?: QuizCard | null;
  /** Lightweight guided tutoring state returned from backend */
  guidedState?: GuidedState | null;
  /** User's selected option on this message's quiz card (persisted locally) */
  quizSelectedOption?: string | null;
  /** Number of wrong attempts made on this message's quiz card */
  quizWrongAttempts?: number;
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
