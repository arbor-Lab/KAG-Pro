"""Server-side paper persistence — JSON file storage in data/papers/."""

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

PAPER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_paper_id(paper_id: str) -> str:
    """Validate paper_id against strict allowlist regex to prevent path traversal."""
    if not isinstance(paper_id, str) or not PAPER_ID_PATTERN.fullmatch(paper_id):
        raise ValueError(
            "Invalid paper_id: must be 1-64 characters of letters, digits, '_' or '-'"
        )
    return paper_id


class PaperStore:
    """CRUD for saved exam papers stored as JSON files."""

    def __init__(self, store_dir: str | None = None):
        if store_dir is None:
            store_dir = str(
                Path(__file__).resolve().parent.parent / "data" / "papers"
            )
        self._dir = Path(store_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, paper_id: str) -> Path:
        """Validate paper_id and ensure the target JSON path stays inside store_dir."""
        validated_id = validate_paper_id(paper_id)
        base_dir = self._dir.resolve()
        candidate = (self._dir / f"{validated_id}.json").resolve()
        try:
            candidate.relative_to(base_dir)
        except ValueError as err:
            raise ValueError(f"paper_id escapes storage directory: {paper_id!r}") from err
        return candidate

    def save(self, paper: dict) -> dict:
        """Save a paper dict. If it has no id, one is generated.
        Returns the saved paper dict with id."""
        paper = dict(paper)  # shallow copy
        if "id" not in paper or paper["id"] is None or paper["id"] == "":
            paper["id"] = uuid.uuid4().hex[:12]
        filepath = self._resolve_path(paper["id"])
        paper.setdefault("created_at", datetime.now().isoformat())

        filepath.write_text(
            json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return paper

    def list_all(self) -> list[dict]:
        """Return summary list of all saved papers."""
        papers = []
        for fpath in sorted(self._dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(fpath.read_text(encoding="utf-8"))
                papers.append({
                    "id": data.get("id", fpath.stem),
                    "title": data.get("title", "未命名试卷"),
                    "stage": data.get("stage", ""),
                    "subject": data.get("subject", ""),
                    "difficulty": data.get("difficulty", ""),
                    "count": data.get("count", 0),
                    "created_at": data.get("created_at", ""),
                })
            except (json.JSONDecodeError, KeyError):
                continue
        return papers

    def get(self, paper_id: str) -> dict | None:
        """Get full paper data by id."""
        filepath = self._resolve_path(paper_id)
        if not filepath.exists():
            return None
        return json.loads(filepath.read_text(encoding="utf-8"))

    def delete(self, paper_id: str) -> bool:
        """Delete a saved paper. Returns True if deleted."""
        filepath = self._resolve_path(paper_id)
        if filepath.exists():
            filepath.unlink()
            return True
        return False
