import { useState } from 'react';
import { Image as ImageIcon, ZoomIn } from 'lucide-react';
import type { ProactiveImageItem } from '../../types/api';
import type { LightboxImageItem } from '../../types/chat';
import {
  isRawSourceIdentifier,
  resolveDisplaySource,
} from '../../utils/textbookSourceMeta';

const VISUAL_CONCEPT_PATTERNS: RegExp[] = [
  // Math geometry & function graphs
  /几何|三角形|四边形|平行四边形|梯形|菱形|圆锥|圆柱|棱柱|多面体|三视图|展开图|函数图像|抛物线|双曲线|椭圆|坐标系|数轴|曲线|图形|示意图|向量/,
  // Physics diagrams & experiments
  /受力|受力分析|电路|电路图|串联|并联|光路|凸透镜|凹透镜|折射|反射|磁场|电场|磁感线|电磁感应|滑轮|斜面|杠杆|波形|实验装置|装置图/,
  // Chemistry structures & lab apparatus
  /分子结构|原子结构|电子式|结构简式|晶体结构|蒸馏|过滤|萃取|滴定|制取装置|实验仪器|结构示意图/,
  // Biology & Geography diagrams
  /细胞|叶绿体|线粒体|细胞核|器官|解剖|反射弧|神经元|心脏|血液循环|染色体|有丝分裂|减数分裂|DNA|食物链|生态系统|等高线|气候|地形|大气环流|洋流|板块|经纬网|结构图|流程图/i,
];

/**
 * Pure gating predicate for deciding whether an AI answer should trigger
 * asynchronous proactive diagram lookup via POST /api/search-images-by-text.
 *
 * Strict by design ("宁缺毋滥"): returns false for greetings, short queries,
 * and purely textual/linguistic questions without visual concepts.
 */
export function shouldFetchProactiveImages(question: string, answer: string): boolean {
  const q = (question || '').trim();
  const a = (answer || '').trim();
  if (q.length < 4) return false;

  const matchedInQuestion = VISUAL_CONCEPT_PATTERNS.some((pattern) => pattern.test(q));
  if (matchedInQuestion) return true;

  // Allow strong visual cues in a substantial answer when question mentions diagram/structure
  if (a.length >= 40 && /图|结构|原理|实验|过程|演示/.test(q)) {
    return VISUAL_CONCEPT_PATTERNS.some((pattern) => pattern.test(a));
  }

  return false;
}

interface ProactiveImageStripProps {
  images?: ProactiveImageItem[];
  onOpenLightbox: (items: LightboxImageItem[], index: number) => void;
}

export function ProactiveImageStrip({
  images,
  onOpenLightbox,
}: ProactiveImageStripProps) {
  const [failedIds, setFailedIds] = useState<Record<string, boolean>>({});

  if (!images || images.length === 0) {
    return null;
  }

  const visibleImages = images.filter((img) => !failedIds[img.image_id]);
  if (visibleImages.length === 0) {
    return null;
  }

  const formatImageSource = (raw?: string, caption?: string) => {
    if (!raw) return '教材图库';
    return isRawSourceIdentifier(raw)
      ? resolveDisplaySource({ source: raw, text: caption || '' }).fullLabel
      : raw;
  };

  const lightboxItems: LightboxImageItem[] = visibleImages.map((img) => ({
    url: img.url,
    caption: img.caption,
    source: formatImageSource(img.source, img.caption),
    score: img.score,
  }));

  return (
    <section
      aria-label="相关教材配图"
      className="mt-4"
    >
      <div
        className="mb-2 flex items-center gap-1.5 text-xs font-medium"
        style={{ color: 'var(--text-secondary)' }}
      >
        <ImageIcon
          className="h-3.5 w-3.5"
          style={{ color: 'var(--accent-primary)' }}
          strokeWidth={1.8}
        />
        <span>相关示意图参考</span>
      </div>

      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 md:grid-cols-3">
        {visibleImages.slice(0, 3).map((img, idx) => {
          const scorePct = img.score > 0 ? Math.round(img.score * 100) : null;
          return (
            <button
              key={`${img.image_id}-${idx}`}
              type="button"
              onClick={() => onOpenLightbox(lightboxItems, idx)}
              className="group flex flex-col overflow-hidden rounded-[var(--radius-sm)] border text-left transition-colors hover:border-[var(--accent-border)]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              <div
                className="relative aspect-[16/10] w-full overflow-hidden"
                style={{ backgroundColor: 'var(--bg-surface-hover)' }}
              >
                <img
                  src={img.url}
                  alt={img.caption || '教材配图'}
                  loading="lazy"
                  onError={() =>
                    setFailedIds((prev) => ({ ...prev, [img.image_id]: true }))
                  }
                  className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                />
                <span
                  className="pointer-events-none absolute top-2 right-2 inline-flex h-6 w-6 items-center justify-center rounded-[var(--radius-full)] opacity-0 transition-opacity group-hover:opacity-100"
                  style={{
                    backgroundColor: 'var(--bg-overlay)',
                    color: 'var(--text-on-accent)',
                  }}
                  aria-hidden="true"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </span>
              </div>

              <div className="flex flex-1 flex-col justify-between gap-1.5 p-2.5">
                <p
                  className="line-clamp-2 text-xs font-medium leading-snug"
                  style={{ color: 'var(--text-primary)' }}
                  title={img.caption}
                >
                  {img.caption || '相关教材配图'}
                </p>
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span
                    className="truncate"
                    style={{ color: 'var(--text-tertiary)' }}
                    title={formatImageSource(img.source, img.caption)}
                  >
                    {formatImageSource(img.source, img.caption)}
                  </span>
                  {scorePct !== null ? (
                    <span
                      className="shrink-0 rounded-[var(--radius-full)] border px-1.5 py-0.5 font-medium tabular-nums"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent-primary)',
                      }}
                    >
                      {scorePct}%
                    </span>
                  ) : null}
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
