import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { api } from '../api/endpoints';
import { AppShell } from '../components/layout/AppShell';
import { useChatStore } from '../stores/chatStore';
import { useUiStore } from '../stores/uiStore';
import {
  clearApiKey,
  DEFAULT_API_BASE_URL,
  DEFAULT_API_MODEL,
  getApiSettings,
  saveApiSettings,
} from '../utils/apiSettings';

describe('apiSettings sessionStorage helper', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
  });

  it('stores credentials strictly in sessionStorage and never in localStorage', () => {
    saveApiSettings({
      apiKey: 'session-only-token',
      baseUrl: 'https://api.deepseek.com/v1',
      model: 'deepseek-chat',
    });

    expect(window.sessionStorage.getItem('kag_api_key')).toBe('session-only-token');
    expect(window.localStorage.getItem('kag_api_key')).toBeNull();
    expect(window.localStorage.length).toBe(0);

    const cfg = getApiSettings();
    expect(cfg.apiKey).toBe('session-only-token');
    expect(cfg.baseUrl).toBe(DEFAULT_API_BASE_URL);
    expect(cfg.model).toBe(DEFAULT_API_MODEL);

    clearApiKey();
    expect(getApiSettings().apiKey).toBe('');
    expect(window.sessionStorage.getItem('kag_api_key')).toBeNull();
  });
});

describe('API Settings gate & right-side source panel refresh', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
    useChatStore.setState({
      sessions: [],
      activeSessionId: null,
      isStreaming: false,
      streamingMessageId: null,
    });
    useUiStore.setState({
      activeView: 'chat',
      settingsOpen: false,
      serverApiConfigured: true,
      editionRegion: '',
      supportingPaneOpen: false,
      supportingPaneTab: 'sources',
      inspectedMessageId: null,
      highlightedSourceIndex: null,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('gates chat cleanly when api_configured=false, fetches models into dropdown, and unlocks after saving', async () => {
    vi.spyOn(api, 'healthV2').mockResolvedValue({
      status: 'ok',
      document_count: 1741,
      api_configured: false,
      edition_region: '浙江温州',
    });
    const listModelsSpy = vi.spyOn(api, 'listModels').mockResolvedValue({
      models: ['deepseek-reasoner', 'deepseek-chat'],
    });

    render(<AppShell />);

    expect(await screen.findByText('开始前请先在设置中配置 API')).toBeInTheDocument();
    expect(screen.queryByText(/演示模式/)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /配置 API Key/ })).not.toBeInTheDocument();

    const textarea = screen.getByLabelText('输入问题') as HTMLTextAreaElement;
    expect(textarea).toBeDisabled();
    expect(textarea.placeholder).toContain('请先在左下角「设置」填写 API Key');

    // Open Settings from bottom-left sidebar entry
    const settingsBtn = screen.getByRole('button', { name: '设置' });
    fireEvent.click(settingsBtn);

    const dialog = await screen.findByRole('dialog', { name: '设置' });
    expect(dialog).toBeInTheDocument();
    expect(within(dialog).getByText(/sessionStorage/)).toBeInTheDocument();

    const keyInput = screen.getByLabelText('API Key');
    expect(keyInput).toHaveAttribute('type', 'password');
    fireEvent.change(keyInput, { target: { value: 'test-user-session-key' } });

    // Fetch models via backend proxy and pick from dropdown
    fireEvent.click(within(dialog).getByRole('button', { name: '获取模型' }));

    await waitFor(() => {
      expect(listModelsSpy).toHaveBeenCalledWith({
        baseUrl: DEFAULT_API_BASE_URL,
        apiKey: 'test-user-session-key',
      });
    });

    const modelSelect = (await within(dialog).findByLabelText(
      '模型名称',
    )) as HTMLSelectElement;
    expect(modelSelect.tagName).toBe('SELECT');
    // Default saved model (deepseek-chat) is in the returned list, so it stays selected
    expect(modelSelect.value).toBe('deepseek-chat');

    // Change selection to deepseek-reasoner
    fireEvent.change(modelSelect, { target: { value: 'deepseek-reasoner' } });
    expect(modelSelect.value).toBe('deepseek-reasoner');

    fireEvent.click(screen.getByRole('button', { name: '保存设置' }));

    await waitFor(() => {
      expect(screen.getByLabelText('输入问题')).not.toBeDisabled();
    });
    expect(screen.queryByText('开始前请先在设置中配置 API')).not.toBeInTheDocument();
    expect((screen.getByLabelText('输入问题') as HTMLTextAreaElement).placeholder).toBe(
      '速答模式：直接给结论和讲解，输入你的问题…',
    );
    fireEvent.click(screen.getByRole('radio', { name: '引导' }));
    expect((screen.getByLabelText('输入问题') as HTMLTextAreaElement).placeholder).toBe(
      '引导模式：分步启发提问，先帮你理清思路、不直接剧透答案，输入题目或你卡住的地方…',
    );
    expect(window.sessionStorage.getItem('kag_api_key')).toBe('test-user-session-key');
    expect(window.sessionStorage.getItem('kag_api_model')).toBe('deepseek-reasoner');
    expect(window.localStorage.getItem('kag_api_key')).toBeNull();
  });

  it('auto-fetches models when saved key exists, selects first if saved model missing, and supports manual fallback on error', async () => {
    saveApiSettings({
      apiKey: 'saved-session-key',
      baseUrl: 'https://api.example.com/v1',
      model: 'obsolete-model',
    });
    vi.spyOn(api, 'healthV2').mockResolvedValue({
      status: 'ok',
      document_count: 1741,
      api_configured: false,
      edition_region: '浙江温州',
    });
    const listModelsSpy = vi
      .spyOn(api, 'listModels')
      .mockResolvedValueOnce({ models: ['gpt-4.1', 'gpt-4o-mini'] })
      .mockRejectedValueOnce(new Error('获取模型失败（HTTP 404）：该接口不支持 /models 列表'));

    render(<AppShell />);

    // Opening Settings with saved config auto-fetches models once
    fireEvent.click(screen.getByRole('button', { name: '设置' }));
    const dialog = await screen.findByRole('dialog', { name: '设置' });

    await waitFor(() => {
      expect(listModelsSpy).toHaveBeenCalledTimes(1);
    });
    // Saved model was not in fetched list -> auto-selects first model
    await waitFor(() => {
      expect((within(dialog).getByLabelText('模型名称') as HTMLSelectElement).value).toBe(
        'gpt-4.1',
      );
    });

    // Triggering another fetch that fails shows clear error & lets user switch to manual input
    fireEvent.click(within(dialog).getByRole('button', { name: '获取模型' }));
    const alert = await within(dialog).findByRole('alert');
    expect(alert).toHaveTextContent('HTTP 404');

    fireEvent.click(within(dialog).getByRole('button', { name: '改为手动输入' }));
    const manualInput = within(dialog).getByLabelText('模型名称（Model）') as HTMLInputElement;
    expect(manualInput.tagName).toBe('INPUT');
    fireEvent.change(manualInput, { target: { value: 'custom-manual-model' } });

    fireEvent.click(within(dialog).getByRole('button', { name: '保存设置' }));
    await waitFor(() => {
      expect(window.sessionStorage.getItem('kag_api_model')).toBe('custom-manual-model');
    });
  });

  it('leaves local .env environments unlocked without requiring Settings input', async () => {
    vi.spyOn(api, 'healthV2').mockResolvedValue({
      status: 'ok',
      document_count: 2606,
      api_configured: true,
      edition_region: '浙江温州',
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(api.healthV2).toHaveBeenCalledTimes(1);
    });
    expect(screen.queryByText('开始前请先在设置中配置 API')).not.toBeInTheDocument();
    expect(screen.getByLabelText('输入问题')).not.toBeDisabled();
  });

  it('refreshes the right-side textbook source panel automatically when a new answer arrives', async () => {
    vi.spyOn(api, 'healthV2').mockResolvedValue({
      status: 'ok',
      document_count: 2606,
      api_configured: true,
      edition_region: '浙江温州',
    });

    const sessionId = 'sess_refresh_test';
    const msg1Id = 'msg_ans_1';
    const msg2Id = 'msg_ans_2';

    useChatStore.setState({
      activeSessionId: sessionId,
      sessions: [
        {
          id: sessionId,
          title: '溯源刷新测试',
          createdAt: 1,
          updatedAt: 1,
          messages: [
            { id: 'msg_q_1', role: 'user', content: '遗传信息携带者是谁？', createdAt: 1 },
            {
              id: msg1Id,
              role: 'assistant',
              content: '遗传信息的携带者是核酸 [1]。',
              createdAt: 2,
              sources: [
                {
                  citation_index: 1,
                  source: 'gen_hig_bio_01.txt',
                  text: '核酸是细胞内携带遗传信息的物质。',
                  score: 0.94,
                  stage: '高中',
                  subject: '生物',
                  edition: '浙科版',
                  knowledge_point: '细胞的分子组成',
                  display_name: '高中生物 · 浙科版 — 细胞的分子组成',
                },
              ],
            },
          ],
        },
      ],
    });

    useUiStore.setState({
      supportingPaneOpen: true,
      supportingPaneTab: 'sources',
      inspectedMessageId: msg1Id,
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(api.healthV2).toHaveBeenCalledTimes(1);
    });

    const aside = screen.getAllByLabelText('辅助检查面板')[0];
    expect(aside).toHaveTextContent('高中生物 · 浙科版 — 细胞的分子组成');

    // Simulate a second question + answer arriving in the same session
    act(() => {
      useChatStore.setState((state) => ({
        sessions: state.sessions.map((s) =>
          s.id === sessionId
            ? {
                ...s,
                updatedAt: 4,
                messages: [
                  ...s.messages,
                  { id: 'msg_q_2', role: 'user', content: '20克盐80克水浓度？', createdAt: 3 },
                  {
                    id: msg2Id,
                    role: 'assistant',
                    content: '盐水浓度是 20% [1]。',
                    createdAt: 4,
                    sources: [
                      {
                        citation_index: 1,
                        source: 'gen_ele_sci_11.txt',
                        text: '溶质质量除以溶液总质量等于浓度。',
                        score: 0.92,
                        stage: '小学',
                        subject: '科学',
                        edition: '教科版',
                        knowledge_point: '溶解与溶液',
                        display_name: '小学科学 · 教科版 — 溶解与溶液',
                      },
                    ],
                  },
                ],
              }
            : s,
        ),
      }));
    });

    await waitFor(() => {
      expect(aside).toHaveTextContent('小学科学 · 教科版 — 溶解与溶液');
    });
    expect(aside).not.toHaveTextContent('细胞的分子组成');
  });
});
