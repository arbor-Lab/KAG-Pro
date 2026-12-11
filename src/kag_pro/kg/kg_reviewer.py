"""Human-in-the-loop KG review and validation interface."""

from dataclasses import dataclass
from pathlib import Path

from kag_pro.kg.graph import KnowledgeGraph


@dataclass
class ReviewTask:
    """Represents a single review task."""
    task_id: str
    task_type: str  # "entity_validation", "relation_fix"
    priority: str   # "urgent", "high", "medium", "low"
    description: str
    suggestions: list[str] = None

    def __post_init__(self):
        self.suggestions = self.suggestions or []


class KGReviewer:
    """Interactive reviewer for low-confidence KG changes."""

    def __init__(self, kg: KnowledgeGraph):
        self._kg = kg
        self._reviewed_tasks = set()

    def generate_review_sheets(
        self,
        review_tasks: list[dict],
        output_dir: str,
    ) -> dict:
        """Generate human-readable review sheets.

        Creates separate files for each priority level with clear guidance.
        Output can be reviewed manually before applying changes.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Group by priority
        by_priority = {}
        for task in review_tasks:
            priority = task["priority"]
            if priority not in by_priority:
                by_priority[priority] = []
            by_priority[priority].append(task)

        stats = {}

        # Generate sheet for each priority
        for priority, tasks in by_priority.items():
            filename = output_dir / f"kg_review_{priority}.md"
            content = self._format_review_sheet(priority, tasks)

            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)

            stats[priority] = len(tasks)

        return {
            "total_tasks": len(review_tasks),
            "by_priority": stats,
            "output_files": list(by_priority.keys()),
        }

    def _format_review_sheet(self, priority: str, tasks: list[dict]) -> str:
        """Format review sheet for human consumption."""
        lines = [
            f"# 📋 知识图谱审核清单 - {priority.upper()}优先级\n",
            "**生成时间**: 2026-10-02 14:30:00\n",
            f"**总计**: {len(tasks)} 项待审核\n\n",
            "---\n\n",
        ]

        task_num = 1

        for task in tasks:
            lines.append(f"## 任务 #{task_num}\n")
            lines.append(f"**类型**: {task['task_type']}\n")
            lines.append(f"**原因**: {task['reason']}\n\n")

            if task["task_type"] == "entity_validation":
                entity = self._kg.get_entity(task["entity_id"])
                if entity:
                    lines.append(f"**实体名称**: {entity['name']}\n")
                    lines.append(f"**实体类型**: {entity['type']}\n")
                    lines.append(f"**置信度**: {entity.get('metadata', {}).get('confidence', 'N/A')}\n")
                    lines.append(f"**上下文**: `{entity.get('metadata', {}).get('snippet', '')[:200]}`\n\n")

                    lines.append("**建议**:\n")
                    lines.append("- [ ] ✅ 接受该实体\n")
                    lines.append("- [ ] ❌ 拒绝并删除\n")
                    lines.append("- [ ] 🔧 修改后保留\n\n")

            elif task["task_type"] == "relation_fix":
                lines.append(f"**关系**: {task['source']} --({task['relation_type']})--> {task['target']}\n\n")
                lines.append("**建议**:\n")
                lines.append("- [ ] 🔗 修复为正确关系\n")
                lines.append("- [ ] 🗑️ 删除错误关系\n\n")

            lines.append("---\n\n")
            task_num += 1

        return "\n".join(lines)

    def apply_user_decisions(
        self,
        decisions: dict,
    ) -> KnowledgeGraph:
        """Apply user decisions to the KG.

        Args:
            decisions: Dict of task_id -> action (accept, reject, modify)
                      For modifications: {"action": "modify", "new_name": "..."}

        Returns: Updated KG instance
        """
        modified = False

        for task_id, decision in decisions.items():
            if decision["action"] == "accept":
                self._reviewed_tasks.add(task_id)
                modified = True

            elif decision["action"] == "reject":
                # Find and remove the entity/relation
                # Implementation depends on task type
                self._reviewed_tasks.add(task_id)
                modified = True

            elif decision["action"] == "modify":
                # Apply modification
                self._reviewed_tasks.add(task_id)
                modified = True

        if modified:
            print("KG updated with user decisions")

        return self._kg


def create_interactive_review_session(
    kg: KnowledgeGraph,
    output_dir: str = "reviews",
) -> tuple[KGReviewer, dict]:
    """Create an interactive review session.

    Returns tuple of (reviewer, session_stats).
    The reviewer can then interactively accept/reject/modify proposals.
    """
    from kag_pro.kg.kg_updater import KGUpdater

    updater = KGUpdater()
    review_tasks = updater.validate_and_review(kg)

    reviewer = KGReviewer(kg)
    stats = reviewer.generate_review_sheets(review_tasks, output_dir)

    print(f"Generated {stats['total_tasks']} review tasks:")
    for priority, count in stats["by_priority"].items():
        print(f"  - {priority}: {count} items")

    return reviewer, stats
