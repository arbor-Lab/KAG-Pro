/**
 * Typed client wrappers for KAG-Pro's FastAPI endpoints.
 */

import type {
  HealthV2Response,
  ImageUploadResponse,
  QueryRequest,
  QueryResponse,
  RecordAnswerRequest,
  RecordAnswerResponse,
  VisualQueryRequest,
  VisualQueryResponse,
} from '../types/api';
import { apiFetch } from './client';
import { streamQuery } from './stream';

export const api = {
  // Health
  health: () => apiFetch<{ status: string }>('/api/health'),
  healthProbe: () => apiFetch<{ status: string }>('/health'),
  healthV2: () => apiFetch<HealthV2Response>('/api/v2/health'),

  // Core Query & Streaming
  query: (req: QueryRequest) =>
    apiFetch<QueryResponse>('/api/query', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  queryStream: streamQuery,

  // Multimodal & VQA (PR-2 integration ready)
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
  listImages: () =>
    apiFetch<{ images: Array<Record<string, unknown>> }>('/api/images'),
  photoProblem: (req: VisualQueryRequest) =>
    apiFetch<{ success: boolean; problem: Record<string, unknown> }>(
      '/api/v2/photo-problem',
      {
        method: 'POST',
        body: JSON.stringify(req),
      },
    ),

  // Knowledge Graph & Tree
  knowledgeTree: () => apiFetch<Record<string, unknown>>('/api/knowledge-tree'),
  kgSearch: (q: string) =>
    apiFetch<{ results: Array<Record<string, unknown>> }>(
      `/api/v2/kg/search?q=${encodeURIComponent(q)}`,
    ),

  // Learning Mastery & Error History
  recordAnswer: (req: RecordAnswerRequest) =>
    apiFetch<RecordAnswerResponse>('/api/v2/record-answer', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  mastery: () =>
    apiFetch<{ knowledge: Record<string, unknown>; history: Array<Record<string, unknown>> }>(
      '/api/v2/mastery',
    ),
  errorHistory: () =>
    apiFetch<{ errors: Array<Record<string, unknown>> }>('/api/v2/error-history'),

  // Papers
  generatePaper: (payload: Record<string, unknown>) =>
    apiFetch<Record<string, unknown>>('/api/generate-paper', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listPapers: () => apiFetch<Array<Record<string, unknown>>>('/api/papers'),
  getPaper: (paperId: string) =>
    apiFetch<Record<string, unknown>>(`/api/papers/${encodeURIComponent(paperId)}`),
  savePaper: (payload: Record<string, unknown>) =>
    apiFetch<Record<string, unknown>>('/api/papers', {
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
    return apiFetch<Array<Record<string, unknown>>>(`/api/favorites${qs ? `?${qs}` : ''}`);
  },
  getFavorite: (itemId: string) =>
    apiFetch<Record<string, unknown>>(`/api/favorites/${encodeURIComponent(itemId)}`),
  saveFavorite: (payload: Record<string, unknown>) =>
    apiFetch<Record<string, unknown>>('/api/favorites', {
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
