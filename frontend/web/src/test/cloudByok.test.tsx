import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { CloudDemoBanner } from '../components/layout/CloudDemoBanner';
import {
  clearByokConfig,
  DEFAULT_BYOK_BASE_URL,
  DEFAULT_BYOK_MODEL,
  getByokConfig,
  saveByokConfig,
} from '../utils/cloudByok';
import { api } from '../api/endpoints';

describe('cloudByok sessionStorage helper', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
  });

  it('stores API key only in sessionStorage and never in localStorage', () => {
    saveByokConfig({
      apiKey: 'demo-placeholder-key',
      baseUrl: 'https://api.deepseek.com/v1',
      model: 'deepseek-chat',
    });

    expect(window.sessionStorage.getItem('kag_byok_api_key')).toBe('demo-placeholder-key');
    expect(window.localStorage.getItem('kag_byok_api_key')).toBeNull();
    expect(window.localStorage.length).toBe(0);

    const cfg = getByokConfig();
    expect(cfg.apiKey).toBe('demo-placeholder-key');
    expect(cfg.baseUrl).toBe(DEFAULT_BYOK_BASE_URL);
    expect(cfg.model).toBe(DEFAULT_BYOK_MODEL);

    clearByokConfig();
    expect(getByokConfig().apiKey).toBe('');
    expect(window.sessionStorage.getItem('kag_byok_api_key')).toBeNull();
  });
});

describe('CloudDemoBanner', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('stays hidden when backend does not advertise demo_mode', async () => {
    vi.spyOn(api, 'healthV2').mockResolvedValue({
      status: 'ok',
      document_count: 100,
    } as never);

    const { container } = render(<CloudDemoBanner />);
    await waitFor(() => {
      expect(api.healthV2).toHaveBeenCalledTimes(1);
    });
    expect(container.firstChild).toBeNull();
  });

  it('renders demo notice, expands BYOK form, explains sessionStorage, and saves/clears key', async () => {
    vi.spyOn(api, 'healthV2').mockResolvedValue({
      status: 'ok',
      demo_mode: true,
      byok_supported: true,
      edition_region: '浙江温州',
      document_count: 475,
    } as never);

    render(<CloudDemoBanner />);

    expect(await screen.findByText('演示模式')).toBeInTheDocument();
    expect(screen.getByText(/免 Key 离线演示/)).toBeInTheDocument();
    expect(screen.getByText(/浙江温州口径/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /配置 API Key/ }));
    expect(screen.getByText(/sessionStorage/)).toBeInTheDocument();

    const keyInput = screen.getByLabelText(/API Key（密码输入）/);
    expect(keyInput).toHaveAttribute('type', 'password');
    fireEvent.change(keyInput, { target: { value: 'test-session-token-123' } });

    fireEvent.click(screen.getByRole('button', { name: '保存并启用' }));

    expect(await screen.findByText('真实问答')).toBeInTheDocument();
    expect(window.sessionStorage.getItem('kag_byok_api_key')).toBe('test-session-token-123');
    expect(window.localStorage.length).toBe(0);

    fireEvent.click(screen.getByRole('button', { name: /清除 API Key/ }));
    expect(await screen.findByText('演示模式')).toBeInTheDocument();
    expect(window.sessionStorage.getItem('kag_byok_api_key')).toBeNull();
  });
});
