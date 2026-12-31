"""Lightweight knowledge graph for educational knowledge points."""

import json
from collections import defaultdict
from pathlib import Path


class KnowledgeGraph:
    """In-memory graph of educational entities (knowledge points) and their relations.

    Supports:
    - Entity storage with metadata
    - Relation types: prerequisite, contains, related_to, common_mistake
    - Graph traversal for knowledge retrieval
    - JSON persistence
    """

    RELATION_TYPES = ["prerequisite", "contains", "related_to", "common_mistake"]

    def __init__(self):
        self._entities: dict[str, dict] = {}
        self._relations: list[tuple[str, str, str]] = []
        self._adj_out: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._adj_in: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._nx_cache: dict[tuple, object] = {}

    def add_entity(self, entity_id: str, name: str, entity_type: str, metadata: dict | None = None) -> None:
        self._entities[entity_id] = {
            "id": entity_id,
            "name": name,
            "type": entity_type,
            "metadata": metadata or {},
        }
        self._nx_cache.clear()

    def add_relation(self, source: str, relation: str, target: str) -> None:
        if relation not in self.RELATION_TYPES:
            raise ValueError(f"Unknown relation type: {relation}")
        if source not in self._entities:
            raise ValueError(f"Source entity not found: {source}")
        if target not in self._entities:
            raise ValueError(f"Target entity not found: {target}")
        self._relations.append((source, relation, target))
        self._adj_out[source].append((target, relation))
        self._adj_in[target].append((source, relation))
        self._nx_cache.clear()

    _RELATION_WEIGHTS = {
        "prerequisite": 1.0,
        "contains": 0.9,
        "related_to": 0.7,
        "common_mistake": 0.5,
    }

    def to_networkx(
        self,
        drop_mistake_leaves: bool = False,
        relation_weights: dict[str, float] | None = None,
    ):
        """Build (and cache) an undirected weighted NetworkX graph for PPR traversal.

        ``drop_mistake_leaves`` removes `common_mistake` targets that have no other edge:
        they are useful prompt material (`get_enrichment`) but act as noise sinks for PPR.
        ``relation_weights`` optionally overrides edge weights per relation type.
        """
        weights = (
            {**self._RELATION_WEIGHTS, **{k: float(v) for k, v in relation_weights.items()}}
            if relation_weights
            else self._RELATION_WEIGHTS
        )
        weight_key = tuple(sorted(weights.items())) if relation_weights else None
        cache_key = (bool(drop_mistake_leaves), weight_key)
        cached = self._nx_cache.get(cache_key)
        if cached is not None:
            return cached
        import networkx as nx

        g = nx.Graph()
        for eid, entity in self._entities.items():
            g.add_node(eid, name=entity["name"], entity_type=entity["type"])
        for src, rel, tgt in self._relations:
            w = weights.get(rel, 0.5)
            if w <= 0.0:
                continue
            if g.has_edge(src, tgt):
                g[src][tgt]["weight"] = max(g[src][tgt]["weight"], w)
            else:
                g.add_edge(src, tgt, weight=w, relation=rel)
        if drop_mistake_leaves:
            for _src, rel, tgt in self._relations:
                if rel != "common_mistake" or not g.has_node(tgt):
                    continue
                if g.degree(tgt) <= 1:
                    g.remove_node(tgt)
        self._nx_cache[cache_key] = g
        return g

    def personalized_pagerank(
        self,
        seed_entity_ids: list[str],
        alpha: float = 0.5,
        top_n: int = 20,
        hops: int | None = None,
        drop_mistake_leaves: bool = False,
        relation_weights: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Compute Personalized PageRank (HippoRAG-style) centered on query seed entities.

        ``hops`` restricts propagation to the seed's k-hop neighborhood. On large auto-extracted
        graphs a full 5k-node PageRank costs ~40ms per query while PPR mass beyond 2 hops is
        negligible; the subgraph keeps latency flat without changing the ranking materially.

        Returns a dict `{entity_id: normalized_score}` in (0, 1] for the top_n reachable nodes.
        """
        valid_seeds = [eid for eid in seed_entity_ids if eid in self._entities]
        if not valid_seeds:
            return {}
        import networkx as nx

        g = self.to_networkx(drop_mistake_leaves=drop_mistake_leaves, relation_weights=relation_weights)
        if g.number_of_nodes() == 0:
            return {}
        seeds_present = [eid for eid in valid_seeds if g.has_node(eid)]
        if not seeds_present:
            return {}
        if hops is not None:
            keep: set[str] = set()
            for seed in seeds_present:
                keep |= set(nx.single_source_shortest_path_length(g, seed, cutoff=hops))
            g = g.subgraph(keep).copy()
            if g.number_of_nodes() == 0:
                return {}

        seed_weight = 1.0 / len(seeds_present)
        personalization = {node: (seed_weight if node in seeds_present else 0.0) for node in g.nodes()}
        try:
            raw_ppr = nx.pagerank(g, alpha=alpha, personalization=personalization, weight="weight")
        except nx.PowerIterationFailedConvergence:
            raw_ppr = nx.pagerank(g, alpha=alpha, personalization=personalization, weight="weight", max_iter=500)

        # Keep only nodes with positive PPR mass and normalize max -> 1.0
        positive = [(eid, score) for eid, score in raw_ppr.items() if score > 1e-9]
        positive.sort(key=lambda x: x[1], reverse=True)
        top_items = positive[:top_n]
        if not top_items:
            return {}
        max_score = top_items[0][1]
        return {eid: round(score / max_score, 4) for eid, score in top_items}

    def get_entity(self, entity_id: str) -> dict | None:
        return self._entities.get(entity_id)

    def search_entities(self, query: str) -> list[dict]:
        results = []
        for _eid, entity in self._entities.items():
            if query.lower() in entity["name"].lower():
                results.append(entity)
        return results

    def get_neighbors(self, entity_id: str, depth: int = 1) -> list[dict]:
        if entity_id not in self._entities:
            return []
        visited: set[str] = {entity_id}
        frontier = [entity_id]
        neighbors: list[dict] = []
        for _ in range(depth):
            next_frontier = []
            for node in frontier:
                for neighbor, rel in self._adj_out[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        entity = self._entities[neighbor]
                        neighbors.append({**entity, "relation": rel, "from": node})
                        next_frontier.append(neighbor)
                for neighbor, rel in self._adj_in[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        entity = self._entities[neighbor]
                        neighbors.append({**entity, "relation": f"inverse_{rel}", "from": node})
                        next_frontier.append(neighbor)
            frontier = next_frontier
        return neighbors

    def get_prerequisites(self, entity_id: str) -> list[dict]:
        prereqs = []
        for source, rel in self._adj_in[entity_id]:
            if rel == "prerequisite":
                prereqs.append(self._entities[source])
        return prereqs

    def get_common_mistakes(self, entity_id: str) -> list[dict]:
        mistakes = []
        for target, rel in self._adj_out[entity_id]:
            if rel == "common_mistake":
                mistakes.append(self._entities[target])
        return mistakes

    def entity_count(self) -> int:
        return len(self._entities)

    def relation_count(self) -> int:
        return len(self._relations)

    def save(self, path: str | Path) -> None:
        data = {
            "entities": self._entities,
            "relations": [
                {"source": s, "relation": r, "target": t}
                for s, r, t in self._relations
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        kg = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for eid, entity in data["entities"].items():
            kg._entities[eid] = entity
        for rel in data["relations"]:
            kg._relations.append((rel["source"], rel["relation"], rel["target"]))
            kg._adj_out[rel["source"]].append((rel["target"], rel["relation"]))
            kg._adj_in[rel["target"]].append((rel["source"], rel["relation"]))
        return kg
