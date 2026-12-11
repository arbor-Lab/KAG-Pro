"""Corpus-wide BM25 sparse index with K12 domain lexicon for hybrid retrieval."""

import math
import re
from collections import Counter

import jieba

try:
    from rank_bm25 import BM25Okapi as _RankBM25Okapi
except ImportError:
    _RankBM25Okapi = None

# Stopwords carrying minimal discriminative value in K12 Chinese QA queries
_STOPWORDS = frozenset({
    "的", "是", "了", "在", "和", "与", "或", "什么", "怎么", "怎样", "如何",
    "为什么", "多少", "哪些", "吗", "呢", "吧", "啊", "请", "请问", "一下",
    "我们", "你", "我", "他", "她", "它", "这", "那", "这个", "那个",
    "一个", "一种", "以及", "关于", "是否", "可以", "应该", "需要",
})

# High-value K12 domain terms to prevent jieba over-segmentation
_K12_DOMAIN_TERMS = (
    "勾股定理", "韦达定理", "余弦定理", "正弦定理", "一元二次方程", "二次函数",
    "三角函数", "等差数列", "等比数列", "均值不等式", "导数", "圆锥曲线",
    "欧姆定律", "牛顿第一定律", "牛顿第二定律", "牛顿第三定律", "动能定理",
    "机械能守恒", "杠杆平衡", "阿基米德原理", "楞次定律", "法拉第电磁感应",
    "焦耳定律", "万有引力定律", "库仑定律", "质量守恒定律", "元素周期律",
    "氧化还原反应", "勒夏特列原理", "原电池", "电解池", "化学平衡", "离子方程式",
    "光合作用", "有丝分裂", "减数分裂", "中心法则", "孟德尔遗传定律", "生态系统",
    "细胞呼吸", "反射弧", "辛亥革命", "洋务运动", "戊戌变法", "新文化运动",
    "商鞅变法", "丝绸之路", "工业革命", "文艺复兴", "启蒙运动", "热力环流",
    "板块构造", "水循环", "季风气候", "人民代表大会制度", "社会主义市场经济",
    "矛盾的对立统一", "抽屉原理", "容斥原理", "鸽巢原理", "费马小定理",
)

_TOKEN_KEEP_RE = re.compile(r"^[a-zA-Z0-9\u4e00-\u9fff]+$")
_LEXICON_LOADED = False


def _ensure_k12_lexicon() -> None:
    global _LEXICON_LOADED
    if _LEXICON_LOADED:
        return
    for term in _K12_DOMAIN_TERMS:
        jieba.add_word(term)
    _LEXICON_LOADED = True


def tokenize_k12(text: str) -> list[str]:
    """Tokenize Chinese/English/formula text for BM25 indexing and querying."""
    if not text:
        return []
    _ensure_k12_lexicon()
    tokens: list[str] = []
    for raw in jieba.lcut(text.lower()):
        tok = raw.strip()
        if not tok or tok in _STOPWORDS:
            continue
        if not _TOKEN_KEEP_RE.match(tok):
            continue
        # Keep multi-char Chinese words, ASCII identifiers, and numbers
        if len(tok) >= 2 or tok.isascii():
            tokens.append(tok)
    return tokens


class _PureBM25Okapi:
    """Exact pure-Python BM25Okapi fallback when `rank_bm25` is not installed."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / self.corpus_size if self.corpus_size else 0.0
        self.doc_freqs: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for doc in corpus:
            tf = Counter(doc)
            self.doc_freqs.append(tf)
            for term in tf:
                df[term] += 1

        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            # Robertson-Sparck Jones IDF with +1 smoothing (always non-negative)
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        if self.corpus_size == 0 or self.avgdl == 0.0 or not query_tokens:
            return scores
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.doc_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_len[idx] / self.avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class BM25Index:
    """In-memory BM25Okapi index synced lazily with VectorStore."""

    def __init__(self, documents: list[dict] | None = None, k1: float = 1.5, b: float = 0.75):
        self._k1 = k1
        self._b = b
        self._docs: list[dict] = []
        self._bm25 = None
        if documents:
            self.build(documents)

    def build(self, documents: list[dict]) -> None:
        """Build BM25 index from document dicts: `{id?, text, metadata?}`."""
        self._docs = list(documents)
        if not self._docs:
            self._bm25 = None
            return
        tokenized = [tokenize_k12(doc.get("text", "")) for doc in self._docs]
        if _RankBM25Okapi is not None:
            self._bm25 = _RankBM25Okapi(tokenized, k1=self._k1, b=self._b)
        else:
            self._bm25 = _PureBM25Okapi(tokenized, k1=self._k1, b=self._b)

    @property
    def size(self) -> int:
        return len(self._docs)

    def search(
        self,
        query: str,
        top_k: int = 20,
        stage_filter: str | None = None,
        subject_filter: str | None = None,
    ) -> list[dict]:
        """Return top_k BM25 hits with positive score."""
        if not self._docs or self._bm25 is None:
            return []
        query_tokens = tokenize_k12(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[float, float, int]] = []
        for idx, raw in enumerate(raw_scores):
            raw_f = float(raw)
            if raw_f <= 0.0:
                continue
            meta = self._docs[idx].get("metadata") or {}
            boost = 1.0
            if stage_filter and stage_filter != "unknown":
                doc_stage = meta.get("stage", "unknown")
                if doc_stage == stage_filter:
                    boost *= 1.15
                elif doc_stage != "unknown":
                    boost *= 0.85
            if subject_filter and subject_filter != "unknown":
                doc_subject = meta.get("subject", "unknown")
                if doc_subject == subject_filter:
                    boost *= 1.2
                elif doc_subject != "unknown":
                    boost *= 0.75
            scored.append((raw_f * boost, raw_f, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[dict] = []
        for boosted, raw_f, idx in scored[:top_k]:
            doc = self._docs[idx]
            hits.append({
                "id": doc.get("id"),
                "text": doc.get("text", ""),
                "metadata": doc.get("metadata") or {},
                "score": round(boosted, 4),
                "bm25_score": round(raw_f, 4),
            })
        return hits
