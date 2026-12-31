/**
 * Browser-only sessionStorage helper for user-configured API credentials.
 *
 * Security invariants:
 * - API key is stored strictly in `window.sessionStorage` (cleared when tab closes).
 * - Never written to `localStorage`, cookies, URLs, or server storage.
 */

const SK_KEY = 'kag_api_key';
const SK_BASE = 'kag_api_base_url';
const SK_MODEL = 'kag_api_model';
const CHANGE_EVENT = 'kag-api-settings-changed';

export const DEFAULT_API_BASE_URL = 'https://api.deepseek.com/v1';
export const DEFAULT_API_MODEL = 'deepseek-chat';

export interface ApiSettingsConfig {
  apiKey: string;
  baseUrl: string;
  model: string;
}

export function getApiSettings(): ApiSettingsConfig {
  if (typeof window === 'undefined') {
    return {
      apiKey: '',
      baseUrl: DEFAULT_API_BASE_URL,
      model: DEFAULT_API_MODEL,
    };
  }
  try {
    const apiKey = (window.sessionStorage.getItem(SK_KEY) || '').trim();
    const baseUrl =
      (window.sessionStorage.getItem(SK_BASE) || '').trim() ||
      DEFAULT_API_BASE_URL;
    const model =
      (window.sessionStorage.getItem(SK_MODEL) || '').trim() ||
      DEFAULT_API_MODEL;
    return { apiKey, baseUrl, model };
  } catch {
    return {
      apiKey: '',
      baseUrl: DEFAULT_API_BASE_URL,
      model: DEFAULT_API_MODEL,
    };
  }
}

export function hasUserApiKey(): boolean {
  return getApiSettings().apiKey.length > 0;
}

export function saveApiSettings(input: Partial<ApiSettingsConfig>): ApiSettingsConfig {
  const prev = getApiSettings();
  const next: ApiSettingsConfig = {
    apiKey: input.apiKey !== undefined ? input.apiKey.trim() : prev.apiKey,
    baseUrl:
      (input.baseUrl !== undefined ? input.baseUrl.trim() : prev.baseUrl) ||
      DEFAULT_API_BASE_URL,
    model:
      (input.model !== undefined ? input.model.trim() : prev.model) ||
      DEFAULT_API_MODEL,
  };

  if (typeof window !== 'undefined') {
    try {
      if (next.apiKey) {
        window.sessionStorage.setItem(SK_KEY, next.apiKey);
      } else {
        window.sessionStorage.removeItem(SK_KEY);
      }
      window.sessionStorage.setItem(SK_BASE, next.baseUrl);
      window.sessionStorage.setItem(SK_MODEL, next.model);
      window.dispatchEvent(new Event(CHANGE_EVENT));
    } catch {
      // sessionStorage unavailable
    }
  }
  return next;
}

export function clearApiKey(): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.removeItem(SK_KEY);
    window.dispatchEvent(new Event(CHANGE_EVENT));
  } catch {
    // ignore
  }
}

export function subscribeApiSettingsChange(listener: () => void): () => void {
  if (typeof window === 'undefined') return () => {};
  window.addEventListener(CHANGE_EVENT, listener);
  return () => window.removeEventListener(CHANGE_EVENT, listener);
}
