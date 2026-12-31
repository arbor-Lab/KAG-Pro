/**
 * Typed client wrappers for KAG-Pro's FastAPI endpoints.
 */

import type {
  ErrorHistoryResponse,
  ExamPaper,
  FavoriteDetail,
  FavoriteSaveRequest,
  FavoriteSummary,
  GeneratePaperRequest,
  HealthV2Response,
  ImageUploadResponse,
  KgSearchResponse,
  KnowledgeTreeData,
  MasteryResponse,
  PaperSummary,
  PhotoProblemResponse,
  QueryRequest,
  QueryResponse,
  RecordAnswerRequest,
  RecordAnswerResponse,
  SearchImagesByTextRequest,
  SearchImagesByTextResponse,
  VisualQueryRequest,
  VisualQueryResponse,
} from '../types/api';
import { apiFetch } from './client';
import { streamQuery } from './stream';
import { getApiSettings } from '../utils/apiSettings';

export const api = {
  // Health & Model Discovery
  health: () => apiFetch<{ status: string }>('/api/health'),
  healthProbe: () => apiFetch<{ status: string }>('/health'),
  healthV2: () => apiFetch<HealthV2Response>('/api/v2/health'),
  listModels: (params: { baseUrl: string; apiKey?: string }) => {
    const headers: Record<string, string> = {};
    if (params.apiKey?.trim()) {
      headers['X-LLM-API-Key'] = params.apiKey.trim();
    }
    return apiFetch<{ models: string[] }>('/api/models', {
      method: 'POST',
      headers,
      body: JSON.stringify({ base_url: params.baseUrl }),
    });
  },

  // Core Query & Streaming
  query: (req: QueryRequest) => {
    const apiSettings = getApiSettings();
    const payload: Record<string, unknown> = { ...req };
    const headers: Record<string, string> = {};
    if (apiSettings.apiKey) {
      headers['X-LLM-API-Key'] = apiSettings.apiKey;
      payload.llm_base_url = apiSettings.baseUrl;
      payload.llm_model = apiSettings.model;
    }
    return apiFetch<QueryResponse>('/api/query', {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
  },
  queryStream: streamQuery,

  // Multimodal, Image Serving & Proactive Visual Attachment
  getImageFileUrl: (imageId: string) =>
    `/api/images/${encodeURIComponent(imageId)}/file`,

  uploadImage: (file: File, description = '', metadata?: Record<string, unknown>) => {
    const form = new FormData();
    form.append('file', file);
    if (description) form.append('description', description);
    if (metadata) form.append('metadata_json', JSON.stringify(metadata));
    return apiFetch<ImageUploadResponse>('/api/upload-image', {
      method: 'POST',
      body: form,
    });
  },
  vqa: (req: VisualQueryRequest) =>
    apiFetch<VisualQueryResponse>('/api/vqa', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  searchSimilarImages: (req: VisualQueryRequest) =>
    apiFetch<{ images: Array<Record<string, unknown>> }>('/api/search-similar-images', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  searchImagesByText: (req: SearchImagesByTextRequest) =>
    apiFetch<SearchImagesByTextResponse>('/api/search-images-by-text', {
      method: 'POST',
      body: JSON.stringify({
        query: req.query,
        subject: req.subject ?? '',
        top_k: req.top_k ?? 3,
        min_score: req.min_score ?? 0.28,
      }),
    }),
  listImages: () =>
    apiFetch<{ images: Array<Record<string, unknown>> }>('/api/images'),
  photoProblem: (req: VisualQueryRequest) =>
    apiFetch<PhotoProblemResponse>('/api/v2/photo-problem', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  // Knowledge Graph & Tree
  knowledgeTree: () => apiFetch<KnowledgeTreeData>('/api/knowledge-tree'),
  kgSearch: (q: string) =>
    apiFetch<KgSearchResponse>(`/api/v2/kg/search?q=${encodeURIComponent(q)}`),

  // Learning Mastery & Error History
  recordAnswer: (req: RecordAnswerRequest) =>
    apiFetch<RecordAnswerResponse>('/api/v2/record-answer', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  mastery: () => apiFetch<MasteryResponse>('/api/v2/mastery'),
  errorHistory: () => apiFetch<ErrorHistoryResponse>('/api/v2/error-history'),

  // Papers
  generatePaper: (payload: GeneratePaperRequest) =>
    apiFetch<ExamPaper>('/api/generate-paper', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listPapers: () => apiFetch<PaperSummary[]>('/api/papers'),
  getPaper: (paperId: string) =>
    apiFetch<ExamPaper>(`/api/papers/${encodeURIComponent(paperId)}`),
  savePaper: (payload: ExamPaper) =>
    apiFetch<ExamPaper>('/api/papers', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deletePaper: (paperId: string) =>
    apiFetch<{ status: string }>(`/api/papers/${encodeURIComponent(paperId)}`, {
      method: 'DELETE',
    }),

  // Favorites
  listFavorites: (params?: { type?: string; subject?: string; knowledge_point?: string }) => {
    const query = new URLSearchParams();
    if (params?.type) query.set('type', params.type);
    if (params?.subject) query.set('subject', params.subject);
    if (params?.knowledge_point) query.set('knowledge_point', params.knowledge_point);
    const qs = query.toString();
    return apiFetch<FavoriteSummary[]>(`/api/favorites${qs ? `?${qs}` : ''}`);
  },
  getFavorite: (itemId: string) =>
    apiFetch<FavoriteDetail>(`/api/favorites/${encodeURIComponent(itemId)}`),
  saveFavorite: (payload: FavoriteSaveRequest) =>
    apiFetch<FavoriteDetail>('/api/favorites', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteFavorite: (itemId: string) =>
    apiFetch<{ status: string }>(`/api/favorites/${encodeURIComponent(itemId)}`, {
      method: 'DELETE',
    }),

  // Index maintenance
  reindex: () =>
    apiFetch<{ status: string; indexed: number }>('/api/v2/reindex', {
      method: 'POST',
    }),
};
