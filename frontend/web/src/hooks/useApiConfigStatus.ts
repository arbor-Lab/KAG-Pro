import { useEffect, useState } from 'react';
import { useUiStore } from '../stores/uiStore';
import {
  getApiSettings,
  subscribeApiSettingsChange,
  type ApiSettingsConfig,
} from '../utils/apiSettings';

export interface ApiConfigStatus {
  serverApiConfigured: boolean;
  hasUserKey: boolean;
  isReady: boolean;
  needsApiKey: boolean;
  settings: ApiSettingsConfig;
}

export function useApiConfigStatus(): ApiConfigStatus {
  const serverApiConfigured = useUiStore((s) => s.serverApiConfigured);
  const [settings, setSettings] = useState<ApiSettingsConfig>(() =>
    getApiSettings(),
  );

  useEffect(() => {
    return subscribeApiSettingsChange(() => {
      setSettings(getApiSettings());
    });
  }, []);

  const hasUserKey = settings.apiKey.length > 0;
  const isReady = serverApiConfigured || hasUserKey;

  return {
    serverApiConfigured,
    hasUserKey,
    isReady,
    needsApiKey: !isReady,
    settings,
  };
}
