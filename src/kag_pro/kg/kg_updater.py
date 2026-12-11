"""Knowledge graph auto-updater with semi-automated maintenance."""

import json
from dataclasses import dataclass
from pathlib import Path

from kag_pro.kg.auto_extractor import AutoExtractor, LLMEntityEnricher
from kag_pro.kg.graph import KnowledgeGraph


@dataclass
class KGChange:
    """Represents a proposed change to the knowledge graph."""
    entities_to_add: list[dict] = None
    entities_to_update: list[dict] = None
    relations_to_add: list[tuple] = None
    relations_to_remove: list[tuple] = None

    def __post_init__(self):
        self.entities_to_add = self.entities_to_add or []
        self.entities_to_update = self.entities_to_update or []
        self.relations_to_add = self.relations_to_add or []
        self.relations_to_remove = self.relations_to_remove or []


class KGUpdater:
    """Semi-automated knowledge graph updater with validation workflow."""

    def __init__(
        self,
        extractor: AutoExtractor | None = None,
        enricher: LLMEntityEnricher | None = None,
        confidence_threshold: float = 0.75,
    ):
        self._extractor = extractor or AutoExtractor()
        self._enricher = enricher or LLMEntityEnricher()
        self._confidence_threshold = confidence_threshold

    def analyze_text_for_changes(
        self,
        text: str,
        source_id: str,
        context_window: int = 200,
    ) -> KGChange:
        """Analyze textbook text and propose KG changes.

        Returns a KGChange object containing all proposed additions.
        Low-confidence changes can be flagged for human review.
        """
        change = KGChange()

        # Step 1: Extract entities using rules
        extracted_entities = self._extractor.extract_entities(text)

        # Step 2: Load seed vocabulary from text
        self._extractor.load_seed_from_text(text)

        # Step 3: Suggest relations using LLM
        for entity_name, entity_type, snippet in extracted_entities:
            suggestions = self._enricher.suggest_relations(entity_name, snippet)

            # Map suggestions to relations
            for prereq in suggestions["prerequisite"]:
                change.relations_to_add.append((entity_name, "prerequisite", prereq))
            for contained in suggestions["contains"]:
                change.relations_to_add.append((entity_name, "contains", contained))
            for related in suggestions["related_to"]:
                change.relations_to_add.append((entity_name, "related_to", related))
            for mistake in suggestions["common_mistake"]:
                change.relations_to_add.append((entity_name, "common_mistake", mistake))

            change.entities_to_add.append({
                "name": entity_name,
                "type": entity_type,
                "source_id": source_id,
                "context": snippet[:context_window],
                "confidence": 0.85,  # Medium-high confidence for rule-extracted
            })

        return change

    def build_incremental_kg(
        self,
        texts: list[str],
        base_kg: KnowledgeGraph | None = None,
    ) -> tuple[KnowledgeGraph, dict]:
        """Build KG incrementally by processing new textbooks.

        Args:
            texts: List of textbook text chunks
            base_kg: Optional base KG to extend (if None, starts fresh)

        Returns:
            Tuple of (updated KG, statistics dict)
        """
        if base_kg is None:
            base_kg = KnowledgeGraph()

        existing_entities = set(base_kg._entities.keys())
        existing_rels = set(base_kg._relations)

        total_added = 0
        duplicates_skipped = 0

        for i, text in enumerate(texts):
            change = self.analyze_text_for_changes(
                text=text,
                source_id=f"chunk_{i:04d}",
            )

            # Apply changes
            for entity in change.entities_to_add:
                # Generate unique ID
                eid = f"auto_{entity['name']}"
                if eid not in existing_entities:
                    base_kg.add_entity(
                        entity_id=eid,
                        name=entity["name"],
                        entity_type=entity["type"],
                        metadata={
                            "source_id": entity["source_id"],
                            "snippet": entity["context"],
                            "confidence": entity["confidence"],
                        },
                    )
                    existing_entities.add(eid)
                    total_added += 1
                else:
                    duplicates_skipped += 1

            for rel_source, rel_type, rel_target in change.relations_to_add:
                # Convert names to IDs
                src_id = f"auto_{rel_source}"
                tgt_id = f"auto_{rel_target}"

                rel_tuple = (src_id, rel_type, tgt_id)
                if rel_tuple not in existing_rels:
                    try:
                        base_kg.add_relation(src_id, rel_type, tgt_id)
                        existing_rels.add(rel_tuple)
                    except ValueError:
                        # Entity doesn't exist yet, will add later
                        pass

        statistics = {
            "total_processed": len(texts),
            "entities_added": total_added,
            "duplicates_skipped": duplicates_skipped,
            "total_entities": len(existing_entities),
            "total_relations": len(existing_rels),
        }

        return base_kg, statistics

    def validate_and_review(self, kg: KnowledgeGraph) -> list[dict]:
        """Identify low-confidence items requiring human review.

        Returns a list of review tasks with priorities.
        """
        review_tasks = []

        # Find low-confidence entities
        for eid, entity in kg._entities.items():
            confidence = entity.get("metadata", {}).get("confidence", 1.0)
            if confidence < self._confidence_threshold:
                review_tasks.append({
                    "task_type": "entity_validation",
                    "entity_id": eid,
                    "entity_name": entity["name"],
                    "priority": "high" if confidence < 0.6 else "medium",
                    "reason": "Low confidence extraction",
                })

        # Find orphan relations (references non-existent entities)
        for src, rel_type, tgt in kg._relations:
            if src not in kg._entities or tgt not in kg._entities:
                review_tasks.append({
                    "task_type": "relation_fix",
                    "source": src,
                    "target": tgt,
                    "relation_type": rel_type,
                    "priority": "urgent",
                    "reason": "Orphan relation detected",
                })

        # Sort by priority
        priority_order = {"urgent": 0, "high": 1, "medium": 2, "low": 3}
        review_tasks.sort(key=lambda x: priority_order.get(x["priority"], 4))

        return review_tasks

    def save_updated_kg(self, kg: KnowledgeGraph, output_path: str, backup: bool = True):
        """Save KG with automatic versioning and backup."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if backup and output_path.exists():
            timestamp = Path(__file__).parent / "kg_backup" / f"kg_backup_{Path(output_path).stem}_{Path.output_path().suffix}_backup"
            output_path.backup(timestamp)

        kg.save(str(output_path))

        # Save migration metadata
        metadata = {
            "version": "1.1",
            "timestamp": "2026-10-02T14:30:00Z",
            "changes_applied": True,
        }
        with open(output_path.parent / f"{output_path.stem}.meta.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
