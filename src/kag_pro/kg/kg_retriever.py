"""KG-enhanced retrieval with NetworkX Personalized PageRank (HippoRAG-style) and non-penalizing boost."""

import jieba

from kag_pro.core.vector_store import VectorStore
from kag_pro.kg.graph import KnowledgeGraph


def _edit_distance_le1(a: str, b: str) -> bool:
    """True if two strings differ by at most one edit (insert/delete/replace)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    if la > lb:
        a, b = b, a
    i = j = 0
    skipped = False
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif skipped:
            return False
        else:
            skipped = True
            j += 1
    return True


class KGRetriever:
    """Combines base retrieval with Personalized PageRank (PPR) knowledge graph scoring.

    Key design fix over legacy 1-hop KGRetriever:
    - Legacy convex combination `alpha * vec + (1 - alpha) * graph` systematically *penalized*
      high-scoring vector hits whenever `graph_score < vec_score` (dragging MRR@5 from 0.864 -> 0.825).
    - This implementation uses NetworkX Personalized PageRank (2+ hop weighted propagation) and a
      **strictly non-penalizing additive boost** (`base_score + graph_boost * ppr_signal`), optionally
      layered directly on top of a `base_retriever` (e.g., `dense_lexical`).
    """

    def __init__(
        self,
        kg: KnowledgeGraph,
        vector_store: VectorStore,
        alpha: float = 0.6,
        use_ppr: bool = True,
        graph_boost: float = 0.08,
        ppr_alpha: float = 0.5,
        base_retriever=None,
        ppr_hops: int | None = 2,
        drop_mistake_leaves: bool = True,
        seed_top_n: int = 3,
    ):
        self._kg = kg
        self._store = vector_store
        self._alpha = alpha  # Kept for backward compatibility
        self._use_ppr = use_ppr
        self._graph_boost = graph_boost
        self._ppr_alpha = ppr_alpha
        self._base_retriever = base_retriever
        self._ppr_hops = ppr_hops
        self._drop_mistake_leaves = drop_mistake_leaves
        self._seed_top_n = seed_top_n
        self._entity_stats: dict[str, dict] | None = None

    def _core_stats(self) -> dict[str, dict]:
        """Per-entity coreness: mention count (evidence chunks) and graph degree.

        Computed once per retriever. On the 5k-node auto graph, ranking seed hits by this
        prevents a one-off long-tail entity from stealing a seed slot from a core concept.
        """
        if self._entity_stats is not None:
            return self._entity_stats
        g = self._kg.to_networkx()
        stats: dict[str, dict] = {}
        for eid, entity in self._kg._entities.items():
            meta = entity.get("metadata") or {}
            stats[eid] = {
                "mentions": len(meta.get("evidence_chunk_ids") or []),
                "degree": g.degree(eid) if g.has_node(eid) else 0,
                "is_base": not eid.startswith("auto_"),
            }
        self._entity_stats = stats
        return stats

    def _seed_rank(self, entity: dict) -> tuple:
        """Higher is better: longer (more specific) match first, then coreness.

        Query mention length is the strongest specificity signal ("一次函数" must outrank the
        generic "函数" it contains); coreness breaks ties so long-tail one-off surfaces cannot
        outrank a curated/well-connected concept of the same length.
        """
        stat = self._core_stats().get(entity["id"], {"mentions": 0, "degree": 0, "is_base": False})
        return (len(entity["name"]), stat["is_base"], stat["degree"], stat["mentions"])

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.3,
        stage: str | None = None,
        subject: str | None = None,
    ) -> list[dict]:
        # Step 1: Base candidate retrieval (either injected dense_lexical retriever or store.search)
        if self._base_retriever is not None:
            prev_top_k = getattr(self._base_retriever, "_top_k", top_k)
            prev_thresh = getattr(self._base_retriever, "_threshold", threshold)
            try:
                self._base_retriever._top_k = top_k * 2
                self._base_retriever._threshold = threshold
                base_hits = self._base_retriever.retrieve(query, stage=stage, subject=subject)
            finally:
                self._base_retriever._top_k = prev_top_k
                self._base_retriever._threshold = prev_thresh
        else:
            base_hits = self._store.search(query=query, top_k=top_k * 2, threshold=threshold)

        if not base_hits:
            return []

        # Step 2: Link query to KG seed entities
        kg_entities = self._find_entities(query)
        ppr_scores = (
            self._kg.personalized_pagerank(
                [e["id"] for e in kg_entities],
                alpha=self._ppr_alpha,
                top_n=25,
                hops=self._ppr_hops,
                drop_mistake_leaves=self._drop_mistake_leaves,
            )
            if (self._use_ppr and kg_entities)
            else {}
        )

        # Step 3: Non-penalizing additive graph boost
        scored = []
        for hit in base_hits:
            base_score = float(hit["score"])
            if self._use_ppr and ppr_scores:
                graph_score = self._compute_ppr_graph_score(hit, ppr_scores)
            else:
                graph_score = self._compute_graph_score(hit["text"], kg_entities)

            if kg_entities and graph_score > 0.0:
                combined = min(base_score + self._graph_boost * graph_score, 1.0)
            else:
                combined = base_score

            scored.append({
                **hit,
                "vector_score": hit.get("vector_score", base_score),
                "graph_score": round(graph_score, 4),
                "score": round(combined, 4),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _find_entities(self, query: str) -> list[dict]:
        """Entity linking: exact (incl. aliases) -> jieba token fuzzy match, ranked by coreness."""
        all_entities = list(self._kg._entities.values())

        # Pass 1: exact substring match, longest entity names first
        matched: list[dict] = []
        for entity in sorted(all_entities, key=lambda e: len(e["name"]), reverse=True):
            names = [entity["name"], *entity.get("metadata", {}).get("aliases", [])]
            if any(name and name in query for name in names):
                matched.append(entity)
        if matched:
            matched.sort(key=self._seed_rank, reverse=True)
            return matched[: self._seed_top_n]

        # Pass 2: jieba token match — token equals name/alias, or differs by <=1 edit.
        # Only graph-attached / repeated entities can be seeds; one-off surfaces are long-tail noise.
        tokens = [t.strip() for t in jieba.lcut(query) if len(t.strip()) >= 2]
        stats = self._core_stats()
        candidates = [
            e
            for e in all_entities
            if (stats.get(e["id"], {}).get("degree") or 0) > 0
            or (stats.get(e["id"], {}).get("mentions") or 0) > 1
        ]
        candidates.sort(key=self._seed_rank, reverse=True)
        for entity in candidates:
            names = [entity["name"], *entity.get("metadata", {}).get("aliases", [])]
            names = [n for n in names if len(n) >= 2]
            for token in tokens:
                if any(_edit_distance_le1(token, name) for name in names):
                    matched.append(entity)
                    break
        matched.sort(key=self._seed_rank, reverse=True)
        return matched[: self._seed_top_n]

    def _compute_ppr_graph_score(self, hit: dict, ppr_scores: dict[str, float]) -> float:
        """Score a chunk using PPR-ranked entities appearing in text or bound via evidence_chunk_ids."""
        text = hit.get("text") or ""
        chunk_id = hit.get("id")
        best_signal = 0.0
        matched_mass = 0.0

        for eid, ppr_val in ppr_scores.items():
            entity = self._kg._entities.get(eid)
            if not entity:
                continue
            meta = entity.get("metadata") or {}
            evidence_ids = meta.get("evidence_chunk_ids") or []
            if chunk_id and chunk_id in evidence_ids:
                best_signal = max(best_signal, ppr_val)
                matched_mass += ppr_val
                continue
            names = [entity["name"], *meta.get("aliases", [])]
            if any(name and len(name) >= 2 and name in text for name in names):
                best_signal = max(best_signal, ppr_val)
                matched_mass += ppr_val * 0.6

        if best_signal == 0.0:
            return 0.0
        # Combine strongest entity signal with mild multi-entity corroboration, capped at 1.0
        return min(round(0.7 * best_signal + 0.3 * min(matched_mass, 1.0), 4), 1.0)

    def _compute_graph_score(self, text: str, query_entities: list[dict]) -> float:
        """Legacy 1-hop graph score (retained for ablation comparison)."""
        if not query_entities:
            return 0.0
        score = 0.0
        text_entities = []
        for _eid, entity in self._kg._entities.items():
            if entity["name"] in text:
                text_entities.append(entity)
        if not text_entities:
            return 0.0
        for qe in query_entities:
            for te in text_entities:
                if qe["id"] == te["id"]:
                    score += 1.0
                    continue
                neighbors = self._kg.get_neighbors(qe["id"], depth=1)
                for n in neighbors:
                    if n["id"] == te["id"]:
                        score += 0.5
                        break
        return min(score / max(len(query_entities), 1), 1.0)

    def get_enrichment(self, query: str) -> dict:
        """Get KG-enriched context: prerequisites, PPR-related concepts, and common mistakes."""
        entities = self._find_entities(query)
        enrichment = {"prerequisites": [], "related": [], "mistakes": []}
        seed_ids = {e["id"] for e in entities}

        for entity in entities:
            for p in self._kg.get_prerequisites(entity["id"]):
                enrichment["prerequisites"].append({"name": p["name"], "for": entity["name"]})
            for m in self._kg.get_common_mistakes(entity["id"]):
                enrichment["mistakes"].append({"name": m["name"], "for": entity["name"]})

        if self._use_ppr and seed_ids:
            ppr = self._kg.personalized_pagerank(list(seed_ids), alpha=self._ppr_alpha, top_n=8)
            for eid, score in ppr.items():
                if eid in seed_ids:
                    continue
                ent = self._kg.get_entity(eid)
                if ent:
                    enrichment["related"].append({"name": ent["name"], "ppr_score": score})

        return enrichment
