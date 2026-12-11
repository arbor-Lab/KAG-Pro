"""LLM Structured Output KG extractor with entity normalization, deduplication, and token accounting."""

import json
import re
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError

from kag_pro.kg.graph import KnowledgeGraph

_VALID_RELATIONS = ("prerequisite", "contains", "related_to", "common_mistake")
_VALID_ENTITY_TYPES = ("concept", "formula", "law", "theorem", "method", "event", "person")

_SYSTEM_PROMPT = """你是一位严谨的 K-12 教材知识图谱构建专家。
请从给定的教材段落中抽取**高置信度、教材明确支撑**的知识三元组 (head, relation, tail)。

严格遵守以下规则：
1. relation 只能从以下 4 种中选择：
   - prerequisite: head 是学习 tail 的前置知识
   - contains: head 包含子知识点 tail
   - related_to: head 与 tail 存在明确学科关联
   - common_mistake: head 的常见易错点是 tail
2. 实体名必须是简洁规范的**名词性学科术语**（2~12 个汉字/符号），不要抽取整句、例题编号或泛词（如“本章”“例题”“方法”）。
   反例（一律不要抽取）：
   - 并列枚举名：“钾钙钠”“力热光电”；
   - 动作/特征短语：“句子短”“与水优先反应”“三公互不统属”“光密介质射向光疏介质”；
   - 判断句片段：“任何金属都能置换盐溶液中的金属”。
3. prerequisite / contains / related_to 的 head 与 tail 都必须是名词性知识点、公式、定理、定律、事件或人物；
   只有 common_mistake 的 tail 允许是短语级易错描述，且同样不得是并列枚举。
4. 每段最多抽取 {max_triples} 条最高价值的三元组；如果段落只是纯例题或无明确知识关系，返回空列表 []。
5. 只输出合法 JSON，格式：
{{"triples": [{{"head": "...", "head_type": "concept", "relation": "prerequisite", "tail": "...", "tail_type": "concept", "confidence": 0.9}}]}}
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_NOISE_PUNCT_RE = re.compile(r"[\s《》「」【】“”\"'()（）:：;；。，,]+")

# 实体名归一化：剥离“什么是X”“X的定义”这类不改变所指的前后缀，避免同一概念被拆成孤岛节点
_ENTITY_PREFIXES = ("什么是", "认识", "了解", "理解")
_ENTITY_SUFFIXES = (
    "的定义", "的概念", "的含义", "的意义", "的性质", "的特点",
    "的用途", "的作用", "的分类", "的表示方法", "的计算公式",
)

# 实体颗粒度守卫：把描述句、特征短语、并列枚举挡在构图之前
_ENUM_METAL_RE = re.compile(r"^[钾钙钠镁铝锌铁锡铅氢铜汞银铂金]{3,}$")
_ENUM_SPLIT_RE = re.compile(r"[、／/]")
_FEATURE_TAIL_RE = re.compile(r"(短|长|大|小|快|慢|多|少|强|弱)$")
_ACTION_PREFIXES = (
    "把", "使", "让", "认为", "误以为", "需要", "应该", "可以", "必须",
    "通过", "利用", "与", "将",
)
_PHRASE_MARKERS = ("互不", "射向", "射入", "转化为", "变成", "导致", "造成", "取决于", "优先")


class ExtractedTriple(BaseModel):
    head: str = Field(..., min_length=2, max_length=32)
    head_type: str = Field(default="concept")
    relation: str
    tail: str = Field(..., min_length=2, max_length=32)
    tail_type: str = Field(default="concept")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    evidence_chunk_id: str = ""
    subject: str = ""


class ExtractionUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class ChunkExtractionOutput:
    chunk_id: str
    subject: str
    triples: list[ExtractedTriple] = field(default_factory=list)
    usage: ExtractionUsage = field(default_factory=ExtractionUsage)
    error: str | None = None


def normalize_entity_name(name: str) -> str:
    """Normalize an extracted entity name for cross-chunk deduplication."""
    cleaned = _NOISE_PUNCT_RE.sub("", (name or "").strip())
    changed = True
    while changed and len(cleaned) > 2:
        changed = False
        for prefix in _ENTITY_PREFIXES:
            if cleaned.startswith(prefix) and len(cleaned) - len(prefix) >= 2:
                cleaned = cleaned[len(prefix):]
                changed = True
        for suffix in _ENTITY_SUFFIXES:
            if cleaned.endswith(suffix) and len(cleaned) - len(suffix) >= 2:
                cleaned = cleaned[: -len(suffix)]
                changed = True
    return cleaned


def is_valid_entity_surface(name: str, allow_phrase: bool = False) -> bool:
    """Reject phrase-like surfaces (enumeration / action / feature clause) as graph nodes.

    ``allow_phrase`` relaxes only the length and feature-adjective checks, so
    ``common_mistake`` tails may stay phrase-level while enumerations and
    action clauses are still rejected.
    """
    text = normalize_entity_name(name)
    if not text or len(text) < 2:
        return False
    if _ENUM_METAL_RE.match(text) or _ENUM_SPLIT_RE.search(text):
        return False
    if any(m in text for m in _PHRASE_MARKERS):
        return False
    if not allow_phrase:
        if any(text.startswith(p) for p in _ACTION_PREFIXES):
            return False
        if len(text) > 12:
            return False
        if 3 <= len(text) <= 4 and _FEATURE_TAIL_RE.search(text):
            return False
    return True


def _extract_json_payload(raw_text: str) -> dict:
    """Parse JSON from raw LLM output, tolerating markdown fences or leading prose."""
    text = (raw_text or "").strip()
    if not text:
        return {"triples": []}
    m = _JSON_BLOCK_RE.search(text)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


class StructuredKGExtractor:
    """Extract schema-validated KG triples per chunk with exact token usage tracking."""

    def __init__(
        self,
        client=None,
        model: str | None = None,
        max_triples_per_chunk: int = 5,
        min_confidence: float = 0.75,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ):
        from kag_pro.utils.config import get_config

        config = get_config()
        self._model = model or config["llm_model"]
        self._max_triples = max_triples_per_chunk
        self._min_confidence = min_confidence
        self._temperature = temperature
        self._max_tokens = max_tokens

        if client is not None:
            self._client = client
        else:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=config["openai_api_key"],
                base_url=config["openai_base_url"],
            )

    def extract_chunk(self, chunk_id: str, text: str, subject: str = "unknown") -> ChunkExtractionOutput:
        """Extract validated triples from a single textbook chunk."""
        t0 = time.perf_counter()
        system_prompt = _SYSTEM_PROMPT.format(max_triples=self._max_triples)
        user_prompt = f"学科：{subject}\n段落ID：{chunk_id}\n教材内容：\n{text[:1800]}"

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            return ChunkExtractionOutput(
                chunk_id=chunk_id,
                subject=subject,
                usage=ExtractionUsage(latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)),
                error=str(exc),
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        usage_obj = getattr(response, "usage", None)
        usage = ExtractionUsage(
            prompt_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage_obj, "total_tokens", 0) or 0),
            latency_ms=latency_ms,
        )

        raw_content = response.choices[0].message.content or ""
        try:
            payload = _extract_json_payload(raw_content)
        except Exception as exc:
            return ChunkExtractionOutput(
                chunk_id=chunk_id,
                subject=subject,
                usage=usage,
                error=f"JSON parse error: {exc}",
            )

        raw_triples = payload.get("triples") if isinstance(payload, dict) else []
        if not isinstance(raw_triples, list):
            raw_triples = []

        valid: list[ExtractedTriple] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for item in raw_triples:
            if not isinstance(item, dict):
                continue
            head = normalize_entity_name(str(item.get("head", "")))
            tail = normalize_entity_name(str(item.get("tail", "")))
            rel = str(item.get("relation", "")).strip()
            if not head or not tail or head == tail or rel not in _VALID_RELATIONS:
                continue
            if not is_valid_entity_surface(head):
                continue
            if not is_valid_entity_surface(tail, allow_phrase=(rel == "common_mistake")):
                continue
            head_type = str(item.get("head_type", "concept")).strip()
            tail_type = str(item.get("tail_type", "concept")).strip()
            if head_type not in _VALID_ENTITY_TYPES:
                head_type = "concept"
            if tail_type not in _VALID_ENTITY_TYPES:
                tail_type = "concept"

            try:
                triple = ExtractedTriple(
                    head=head,
                    head_type=head_type,
                    relation=rel,
                    tail=tail,
                    tail_type=tail_type,
                    confidence=float(item.get("confidence", 0.8)),
                    evidence_chunk_id=chunk_id,
                    subject=subject,
                )
            except (ValidationError, ValueError, TypeError):
                continue

            if triple.confidence < self._min_confidence:
                continue
            dedup_key = (triple.head, triple.relation, triple.tail)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            valid.append(triple)
            if len(valid) >= self._max_triples:
                break

        return ChunkExtractionOutput(chunk_id=chunk_id, subject=subject, triples=valid, usage=usage)


def merge_triples_into_kg(
    triples: list[ExtractedTriple],
    base_kg: KnowledgeGraph | None = None,
) -> KnowledgeGraph:
    """Merge normalized triples into a KnowledgeGraph with cross-chunk entity deduplication."""
    kg = base_kg if base_kg is not None else KnowledgeGraph()

    # Map normalized entity name -> existing entity_id
    name_to_id: dict[str, str] = {}
    for eid, ent in kg._entities.items():
        name_to_id[normalize_entity_name(ent["name"])] = eid
        for alias in ent.get("metadata", {}).get("aliases", []):
            name_to_id[normalize_entity_name(alias)] = eid

    existing_rels: set[tuple[str, str, str]] = set(kg._relations)

    def _get_or_create(name: str, etype: str, chunk_id: str, subject: str) -> str:
        norm = normalize_entity_name(name)
        if norm in name_to_id:
            eid = name_to_id[norm]
            meta = kg._entities[eid].setdefault("metadata", {})
            ev_list = meta.setdefault("evidence_chunk_ids", [])
            if chunk_id and chunk_id not in ev_list:
                ev_list.append(chunk_id)
            if name and name != kg._entities[eid]["name"]:
                aliases = meta.setdefault("aliases", [])
                if name not in aliases:
                    aliases.append(name)
            return eid
        eid = f"auto_{len(kg._entities) + 1:04d}"
        kg.add_entity(
            entity_id=eid,
            name=name,
            entity_type=etype,
            metadata={
                "subject": subject,
                "evidence_chunk_ids": [chunk_id] if chunk_id else [],
                "source": "llm_structured_extract",
            },
        )
        name_to_id[norm] = eid
        return eid

    for t in triples:
        src_id = _get_or_create(t.head, t.head_type, t.evidence_chunk_id, t.subject)
        tgt_id = _get_or_create(t.tail, t.tail_type, t.evidence_chunk_id, t.subject)
        rel_tuple = (src_id, t.relation, tgt_id)
        if rel_tuple not in existing_rels:
            kg.add_relation(src_id, t.relation, tgt_id)
            existing_rels.add(rel_tuple)

    return kg
