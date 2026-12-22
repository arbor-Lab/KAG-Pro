import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '../api/endpoints';
import { MAX_IMAGE_BYTES, validateImageFile } from '../components/chat/ComposerBar';
import {
  ProactiveImageStrip,
  shouldFetchProactiveImages,
} from '../components/multimodal/ProactiveImageStrip';
import { useChatStore } from '../stores/chatStore';
import { useUiStore } from '../stores/uiStore';
import { normalizeRelatedImages } from '../types/api';

describe('shouldFetchProactiveImages gating logic', () => {
  it('returns true for visual physics, geometry, chemistry, and biology concepts', () => {
    expect(shouldFetchProactiveImages('请画出斜面上物体的受力分析示意图', '')).toBe(true);
    expect(shouldFetchProactiveImages('串联电路和并联电路有什么区别？', '')).toBe(true);
    expect(shouldFetchProactiveImages('植物细胞的叶绿体和线粒体结构是什么？', '')).toBe(true);
    expect(shouldFetchProactiveImages('二次函数抛物线图像顶点怎么求？', '')).toBe(true);
    expect(shouldFetchProactiveImages('实验室蒸馏装置怎么搭建？', '')).toBe(true);
  });

  it('returns false for greetings, ultra-short queries, and pure text questions', () => {
    expect(shouldFetchProactiveImages('你好', '你好，请问有什么可以帮您？')).toBe(false);
    expect(shouldFetchProactiveImages('什么是修辞手法中的比喻？', '比喻是一种修辞手法。')).toBe(
      false,
    );
    expect(shouldFetchProactiveImages('如何记忆英语不规则动词？', '可以按变化规律分组记忆。')).toBe(
      false,
    );
  });

  it('returns true when question asks about structure/principle and answer discusses visual concepts', () => {
    expect(
      shouldFetchProactiveImages(
        '请说明这个实验的工作原理',
        '该装置利用凸透镜的折射成像规律，当物体位于两倍焦距之外时，在光屏上形成倒立缩小的实像，光路图清晰展示入射光线。',
      ),
    ).toBe(true);
  });
});

describe('validateImageFile upload constraints', () => {
  it('accepts valid PNG/JPG/JPEG/WEBP files within 10MB', () => {
    expect(
      validateImageFile({ name: 'problem.png', type: 'image/png', size: 1024 }),
    ).toBeNull();
    expect(
      validateImageFile({ name: 'diagram.webp', type: 'image/webp', size: 500_000 }),
    ).toBeNull();
    expect(
      validateImageFile({ name: 'photo.JPG', type: '', size: 2048 }),
    ).toBeNull();
  });

  it('rejects unsupported file types, empty files, and oversized files', () => {
    expect(
      validateImageFile({ name: 'notes.pdf', type: 'application/pdf', size: 1024 }),
    ).toContain('仅支持');
    expect(
      validateImageFile({ name: 'empty.png', type: 'image/png', size: 0 }),
    ).toContain('为空');
    expect(
      validateImageFile({
        name: 'huge.jpg',
        type: 'image/jpeg',
        size: MAX_IMAGE_BYTES + 1,
      }),
    ).toContain('10MB');
  });
});

describe('ProactiveImageStrip component', () => {
  it('renders nothing when images are empty or undefined', () => {
    const onOpen = vi.fn();
    const { container: c1 } = render(
      React.createElement(ProactiveImageStrip, {
        images: [],
        onOpenLightbox: onOpen,
      }),
    );
    expect(c1.firstChild).toBeNull();

    const { container: c2 } = render(
      React.createElement(ProactiveImageStrip, {
        images: undefined,
        onOpenLightbox: onOpen,
      }),
    );
    expect(c2.firstChild).toBeNull();
  });

  it('renders up to 3 cards with caption, source, similarity badge and opens Lightbox on click', () => {
    const onOpen = vi.fn();
    const images = [
      {
        image_id: 'img_1',
        url: '/api/images/img_1/file',
        caption: '牛顿第二定律受力图',
        source: '人教版物理必修一',
        score: 0.87,
      },
      {
        image_id: 'img_2',
        url: '/api/images/img_2/file',
        caption: '斜面摩擦力分解图',
        source: '教材图库',
        score: 0.64,
      },
    ];

    render(
      React.createElement(ProactiveImageStrip, {
        images,
        onOpenLightbox: onOpen,
      }),
    );

    expect(screen.getByText('牛顿第二定律受力图')).toBeInTheDocument();
    expect(screen.getByText('人教版物理必修一')).toBeInTheDocument();
    expect(screen.getByText('87%')).toBeInTheDocument();

    fireEvent.click(screen.getByText('斜面摩擦力分解图'));
    expect(onOpen).toHaveBeenCalledTimes(1);
    expect(onOpen.mock.calls[0][1]).toBe(1);
    expect(onOpen.mock.calls[0][0]).toHaveLength(2);
  });
});

describe('PR-2 API wrappers, Lightbox store, and visual chat store', () => {
  beforeEach(() => {
    localStorage.clear();
    useChatStore.setState({
      sessions: [],
      activeSessionId: null,
      isStreaming: false,
      streamingMessageId: null,
    });
    useUiStore.setState({
      lightboxImages: [],
      lightboxIndex: 0,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('constructs image file URLs and calls searchImagesByText with defaults', async () => {
    expect(api.getImageFileUrl('abc_123')).toBe('/api/images/abc_123/file');

    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({
          images: [
            {
              image_id: 'abc_123',
              url: '/api/images/abc_123/file',
              caption: '电路图',
              source: '物理',
              score: 0.72,
            },
          ],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    );

    const res = await api.searchImagesByText({ query: '串联电路' });
    expect(res.images).toHaveLength(1);
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/search-images-by-text',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          query: '串联电路',
          subject: '',
          top_k: 3,
          min_score: 0.28,
        }),
      }),
    );
  });

  it('normalizes VQA related_images payloads and manages lightbox index safely', () => {
    const normalized = normalizeRelatedImages([
      {
        image_path: '/tmp/uploads/fig_01.png',
        score: 0.81,
        metadata: { caption: '光学折射图', source: '物理八年级' },
      },
    ]);
    expect(normalized).toEqual([
      {
        image_id: 'fig_01',
        url: '/api/images/fig_01/file',
        caption: '光学折射图',
        source: '物理八年级',
        score: 0.81,
      },
    ]);

    useUiStore.getState().openLightbox(
      [
        { url: '/a.png', caption: 'A' },
        { url: '/b.png', caption: 'B' },
      ],
      1,
    );
    expect(useUiStore.getState().lightboxImages).toHaveLength(2);
    expect(useUiStore.getState().lightboxIndex).toBe(1);
    useUiStore.getState().closeLightbox();
    expect(useUiStore.getState().lightboxImages).toHaveLength(0);
  });

  it('handles sendVisualMessage for both photo-problem and VQA modes', async () => {
    const fetchMock = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            success: true,
            problem: {
              question: '已知 $x^2 - 5x + 6 = 0$，求根。',
              options: ['A. 1, 6', 'B. 2, 3'],
              subject: '数学',
              type: 'choice',
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            question: '解析电路图',
            answer: '该电路为并联电路。',
            stage: '初中',
            sources: [{ text: '并联电路特点', source: '物理九年级', score: 0.9 }],
            related_images: [
              {
                image_id: 'img_circuit',
                url: '/api/images/img_circuit/file',
                caption: '并联电路标准图',
                source: '物理九年级',
                score: 0.88,
              },
            ],
            is_visual_query: true,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
      );

    await useChatStore.getState().sendVisualMessage({
      image: {
        imageId: 'img_q1',
        url: '/api/images/img_q1/file',
        filename: 'q1.png',
      },
      mode: 'photo-problem',
      question: '',
    });

    let msgs = useChatStore.getState().sessions[0].messages;
    expect(msgs[0].attachments?.[0].imageId).toBe('img_q1');
    expect(msgs[1].photoProblem?.subject).toBe('数学');

    await useChatStore.getState().sendVisualMessage({
      image: {
        imageId: 'img_c1',
        url: '/api/images/img_c1/file',
        filename: 'circuit.png',
      },
      mode: 'vqa',
      question: '这是什么电路？',
    });

    msgs = useChatStore.getState().sessions[0].messages;
    expect(msgs[3].content).toBe('该电路为并联电路。');
    expect(msgs[3].relatedImages?.[0].image_id).toBe('img_circuit');
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[0][0]).toBe('/api/v2/photo-problem');
    expect(fetchMock.mock.calls[1][0]).toBe('/api/vqa');
  });
});
