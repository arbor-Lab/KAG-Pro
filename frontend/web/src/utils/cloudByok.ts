/**
 * Cloud Run BYOK (Bring Your Own Key) browser-only sessionStorage helper.
 *
 * Security invariants:
 * - Keys are stored strictly in `window.sessionStorage` (cleared when tab closes).
 * - Never written to `localStorage`, URLs, cookies, or server disk.
 */

const SK_KEY = 'kag_byok_api_key';
const SK_BASE = 'kag_byok_base_url';
const SK_MODEL = 'kag_byok_model';
const CHANGE_EVENT = 'kag-byok-changed';

export const DEFAULT_BYOK_BASE_URL = 'https://api.deepseek.com/v1';
export const DEFAULT_BYOK_MODEL = 'deepseek-chat';

export interface ByokConfig {
  apiKey: string;
  baseUrl: string;
  model: string;
}

export function getByokConfig(): ByokConfig {
  if (typeof window === 'undefined') {
    return {
      apiKey: '',
      baseUrl: DEFAULT_BYOK_BASE_URL,
      model: DEFAULT_BYOK_MODEL,
    };
  }
  try {
    const apiKey = (window.sessionStorage.getItem(SK_KEY) || '').trim();
    const baseUrl =
      (window.sessionStorage.getItem(SK_BASE) || '').trim() ||
      DEFAULT_BYOK_BASE_URL;
    const model =
      (window.sessionStorage.getItem(SK_MODEL) || '').trim() ||
      DEFAULT_BYOK_MODEL;
    return { apiKey, baseUrl, model };
  } catch {
    return {
      apiKey: '',
      baseUrl: DEFAULT_BYOK_BASE_URL,
      model: DEFAULT_BYOK_MODEL,
    };
  }
}

export function hasByokKey(): boolean {
  return getByokConfig().apiKey.length > 0;
}

export function saveByokConfig(input: Partial<ByokConfig>): ByokConfig {
  const prev = getByokConfig();
  const next: ByokConfig = {
    apiKey: input.apiKey !== undefined ? input.apiKey.trim() : prev.apiKey,
    baseUrl:
      (input.baseUrl !== undefined ? input.baseUrl.trim() : prev.baseUrl) ||
      DEFAULT_BYOK_BASE_URL,
    model:
      (input.model !== undefined ? input.model.trim() : prev.model) ||
      DEFAULT_BYOK_MODEL,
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

export function clearByokConfig(): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.removeItem(SK_KEY);
    window.dispatchEvent(new Event(CHANGE_EVENT));
  } catch {
    // ignore
  }
}

export function subscribeByokChange(listener: () => void): () => void {
  if (typeof window === 'undefined') return () => {};
  window.addEventListener(CHANGE_EVENT, listener);
  return () => window.removeEventListener(CHANGE_EVENT, listener);
}
