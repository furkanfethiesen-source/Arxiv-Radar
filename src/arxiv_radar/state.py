"""State and Deduplication Store Module.

Tracks previously processed papers in Git-friendly JSON files (`data/seen_ids.json`
and `data/notified_history.json`) with O(1) duplicate suppression and automatic
retention pruning.

Formats:
    - seen_ids.json: {"arxiv_id": "YYYY-MM-DD"}
    - notified_history.json: [
        {
          "arxiv_id": "...",
          "title": "...",
          "summary": "...",
          "similarity_score": 0.85,
          "profile_name": "...",
          "primary_category": "...",
          "categories": ["..."],
          "published": "YYYY-MM-DD",
          "notified_date": "YYYY-MM-DD",
          "entry_id": "...",
          "pdf_url": "..."
        },
        ...
      ]

Usage:
    - Standalone test: `uv run python -m arxiv_radar.state`
    - As a module: `from arxiv_radar.state import StateManager`
"""

import json
import logging
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


class StateManager:
    """Lightweight JSON-backed state and paper history manager."""

    def __init__(
        self,
        state_file_path: Union[str, Path] = "data/seen_ids.json",
        history_file_path: Union[str, Path] = "data/notified_history.json",
    ):
        self.state_file_path = Path(state_file_path)
        self.history_file_path = Path(history_file_path)

        self.seen_data: dict[str, str] = self._load_state()
        self.history_data: list[dict[str, Any]] = self._load_history()

    def _load_state(self) -> dict[str, str]:
        """Load seen_ids JSON from disk, migrating legacy list format if encountered."""
        if not self.state_file_path.exists():
            logger.info(f"State file not found; a new one will be created: {self.state_file_path}")
            return {}

        try:
            with open(self.state_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                data = {str(item): today_str for item in data}

            if isinstance(data, dict):
                logger.info(f"Loaded {len(data)} seen paper IDs from {self.state_file_path}")
                return data

            logger.warning("Unexpected format in state file; starting with empty state.")
            return {}

        except Exception as e:
            logger.error(f"Error reading state file; resetting to empty:\n{e}")
            return {}

    def _load_history(self) -> list[dict[str, Any]]:
        """Load rich paper metadata history (`notified_history.json`)."""
        if not self.history_file_path.exists():
            return []

        try:
            with open(self.history_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                logger.info(
                    f"Loaded {len(data)} historical paper records from {self.history_file_path}"
                )
                return data
            return []
        except Exception as e:
            logger.error(f"Error reading history file: {e}")
            return []

    def is_seen(self, arxiv_id: str) -> bool:
        """Check in O(1) whether an arXiv ID has already been recorded."""
        return arxiv_id in self.seen_data

    def mark_as_seen(self, arxiv_id: str, seen_date: Union[datetime, str, None] = None) -> None:
        """Mark a single arXiv ID as seen in memory."""
        if seen_date is None:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        elif isinstance(seen_date, datetime):
            date_str = seen_date.strftime("%Y-%m-%d")
        else:
            date_str = str(seen_date)

        self.seen_data[str(arxiv_id)] = date_str

    def mark_many_as_seen(
        self,
        items: list[Any],
        seen_date: Union[datetime, str, None] = None,
    ) -> None:
        """Mark a list of string IDs, Paper, or ScoredPaper objects as seen."""
        for item in items:
            aid = self._extract_arxiv_id(item)
            if aid:
                self.mark_as_seen(aid, seen_date=seen_date)

    def filter_unseen(self, items: list[Any]) -> list[Any]:
        """Return only items whose arXiv ID is not in `seen_data`."""
        unseen = []
        for item in items:
            aid = self._extract_arxiv_id(item)
            if aid and not self.is_seen(aid):
                unseen.append(item)
        return unseen

    def record_notified_papers(
        self,
        items: list[Any],
        profile_name: str,
        notified_date: Union[datetime, str, None] = None,
    ) -> None:
        """Append rich paper metadata to `history_data` (deduplicated by arxiv_id)."""
        if notified_date is None:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        elif isinstance(notified_date, datetime):
            date_str = notified_date.strftime("%Y-%m-%d")
        else:
            date_str = str(notified_date)

        existing_ids = {h.get("arxiv_id") for h in self.history_data}

        for item in items:
            aid = self._extract_arxiv_id(item)
            if not aid or aid in existing_ids:
                continue

            score = getattr(item, "similarity_score", None)
            paper = getattr(item, "paper", item)
            primary_cat = getattr(paper, "primary_category", "Unknown")
            categories = list(getattr(paper, "categories", None) or ([primary_cat] if primary_cat else []))

            record = {
                "arxiv_id": str(aid),
                "title": getattr(paper, "title", ""),
                "summary": getattr(paper, "summary", ""),
                "similarity_score": round(float(score), 4) if score is not None else None,
                "profile_name": profile_name,
                "primary_category": primary_cat,
                "categories": categories,
                "published": (
                    paper.published.strftime("%Y-%m-%d")
                    if hasattr(paper, "published") and isinstance(paper.published, datetime)
                    else str(getattr(paper, "published", ""))
                ),
                "notified_date": date_str,
                "entry_id": getattr(paper, "entry_id", f"http://arxiv.org/abs/{aid}"),
                "pdf_url": getattr(paper, "pdf_url", f"http://arxiv.org/pdf/{aid}"),
            }
            self.history_data.append(record)
            existing_ids.add(aid)

    def get_recent_notified_papers(self, days: int = 30) -> list[dict[str, Any]]:
        """Return historical papers recorded within the last `days` days."""
        cutoff_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        return [
            record
            for record in self.history_data
            if record.get("notified_date", "") >= cutoff_date
        ]

    def get_papers_between(
        self,
        start_date: Union[datetime, str],
        end_date: Union[datetime, str],
        date_field: str = "notified_date",
    ) -> list[dict[str, Any]]:
        """Return historical papers whose date falls within [start_date, end_date] inclusive.

        `date_field` selects the record date to filter on: `notified_date` (scan date,
        default) or `published` (arXiv publication date). When filtering by `published`,
        records lacking a valid publication date fall back to `notified_date`.
        """
        start_str = (
            start_date.strftime("%Y-%m-%d")
            if isinstance(start_date, datetime)
            else str(start_date)
        )
        end_str = (
            end_date.strftime("%Y-%m-%d")
            if isinstance(end_date, datetime)
            else str(end_date)
        )
        def record_date(record: dict[str, Any]) -> str:
            value = str(record.get(date_field) or "")[:10]
            if date_field != "notified_date" and len(value) != 10:
                value = str(record.get("notified_date") or "")[:10]
            return value

        return [
            record
            for record in self.history_data
            if start_str <= record_date(record) <= end_str
        ]

    def _extract_arxiv_id(self, item: Any) -> Optional[str]:
        """Extract `arxiv_id` from a string, Paper, or ScoredPaper object."""
        if isinstance(item, str):
            return item
        if hasattr(item, "paper") and hasattr(item.paper, "arxiv_id"):
            return str(item.paper.arxiv_id)
        if hasattr(item, "arxiv_id"):
            return str(item.arxiv_id)
        return None

    def prune_old_records(self, days_retention: int = 90) -> tuple[int, int]:
        """Remove records older than `days_retention` from both seen_ids and history."""
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=days_retention)
        cutoff_str = cutoff_date.strftime("%Y-%m-%d")

        initial_seen_count = len(self.seen_data)
        survived_seen: dict[str, str] = {}
        for aid, date_str in self.seen_data.items():
            try:
                rec_date = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if rec_date >= cutoff_date:
                    survived_seen[aid] = date_str
            except ValueError:
                survived_seen[aid] = date_str

        pruned_seen = initial_seen_count - len(survived_seen)
        self.seen_data = survived_seen

        initial_hist_count = len(self.history_data)
        survived_hist = [h for h in self.history_data if h.get("notified_date", "") >= cutoff_str]
        pruned_hist = initial_hist_count - len(survived_hist)
        self.history_data = survived_hist

        if pruned_seen > 0 or pruned_hist > 0:
            logger.info(
                f"Pruned records older than {days_retention} days: "
                f"{pruned_seen} seen_ids, {pruned_hist} history entries."
            )

        return pruned_seen, pruned_hist

    @staticmethod
    def _atomic_write_json(path: Path, data: Any, **dump_kwargs: Any) -> None:
        """Write JSON to a temp file in the same directory, then atomically replace `path`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, **dump_kwargs)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def save(self, auto_prune: bool = True, retention_days: int = 90) -> None:
        """Atomically persist `seen_ids.json` and `notified_history.json` to disk."""
        if auto_prune:
            self.prune_old_records(days_retention=retention_days)

        try:
            self._atomic_write_json(
                Path(self.state_file_path), self.seen_data, indent=2, sort_keys=True
            )
            logger.info(f"State file saved: {self.state_file_path}")
        except Exception as e:
            logger.error(f"Error saving state file: {e}")
            raise

        try:
            self._atomic_write_json(Path(self.history_file_path), self.history_data, indent=2)
            logger.info(f"History file saved: {self.history_file_path}")
        except Exception as e:
            logger.error(f"Error saving history file: {e}")
            raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    manager = StateManager(
        state_file_path="data/test_seen_ids.json",
        history_file_path="data/test_history.json",
    )

    manager.mark_as_seen("2310.12345")
    print("Is 2310.12345 seen?", manager.is_seen("2310.12345"))
    manager.save(auto_prune=True, retention_days=60)
