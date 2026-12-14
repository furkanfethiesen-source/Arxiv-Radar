import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from arxiv_radar.state import StateManager


class DummyPaper:
    def __init__(self, aid: str, title: str = "Test Title", summary: str = "Test Summary"):
        self.arxiv_id = aid
        self.title = title
        self.summary = summary
        self.published = datetime.now(timezone.utc)
        self.primary_category = "cs.LG"
        self.entry_id = f"http://arxiv.org/abs/{aid}"
        self.pdf_url = f"http://arxiv.org/pdf/{aid}"


class DummyScoredPaper:
    def __init__(self, paper: DummyPaper, similarity_score: float = 0.85):
        self.paper = paper
        self.similarity_score = similarity_score


class TestStateManager(unittest.TestCase):
    def test_state_lifecycle_and_pruning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "seen_ids.json"
            history_file = Path(tmpdir) / "notified_history.json"
            manager = StateManager(state_file_path=state_file, history_file_path=history_file)

            # Başlangıçta boş olmalı
            self.assertFalse(manager.is_seen("2401.00001"))

            # Yeni kayıt ekle
            manager.mark_as_seen("2401.00001")
            self.assertTrue(manager.is_seen("2401.00001"))

            # 150 gün eski kayıt ekle
            old_date = (datetime.now(timezone.utc) - timedelta(days=150)).strftime("%Y-%m-%d")
            manager.mark_as_seen("2301.00002", seen_date=old_date)

            # Kaydet ve 90 günlük budama yap
            manager.save(auto_prune=True, retention_days=90)

            # Yeni instance ile diskten yükle
            manager_reloaded = StateManager(state_file_path=state_file, history_file_path=history_file)
            self.assertTrue(manager_reloaded.is_seen("2401.00001"))
            self.assertFalse(manager_reloaded.is_seen("2301.00002"))

    def test_filter_unseen_and_mark_many(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "seen_ids.json"
            manager = StateManager(state_file_path=state_file)

            paper_seen = DummyPaper("2401.00001")
            paper_unseen = DummyPaper("2401.00002")
            scored_unseen = DummyScoredPaper(DummyPaper("2401.00003"))

            manager.mark_as_seen("2401.00001")

            items = [paper_seen, paper_unseen, scored_unseen, "2401.00004"]
            unseen = manager.filter_unseen(items)

            self.assertEqual(len(unseen), 3)
            self.assertEqual(unseen[0], paper_unseen)
            self.assertEqual(unseen[1], scored_unseen)
            self.assertEqual(unseen[2], "2401.00004")

            # Toplu işaretleme
            manager.mark_many_as_seen(unseen)
            self.assertTrue(manager.is_seen("2401.00002"))
            self.assertTrue(manager.is_seen("2401.00003"))
            self.assertTrue(manager.is_seen("2401.00004"))
            self.assertEqual(len(manager.filter_unseen(items)), 0)

    def test_notified_history_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "seen_ids.json"
            history_file = Path(tmpdir) / "notified_history.json"
            manager = StateManager(state_file_path=state_file, history_file_path=history_file)

            sp1 = DummyScoredPaper(DummyPaper("2401.00001", "Paper One"), similarity_score=0.91)
            sp2 = DummyScoredPaper(DummyPaper("2401.00002", "Paper Two"), similarity_score=0.82)

            # Bugünün kaydı
            manager.record_notified_papers([sp1, sp2], profile_name="Scientific and Industrial ML")
            manager.save()

            # Diskten yeniden yükleme
            reloaded = StateManager(state_file_path=state_file, history_file_path=history_file)
            recent = reloaded.get_recent_notified_papers(days=30)
            self.assertEqual(len(recent), 2)
            self.assertEqual(recent[0]["arxiv_id"], "2401.00001")
            self.assertEqual(recent[0]["profile_name"], "Scientific and Industrial ML")
            self.assertEqual(recent[0]["similarity_score"], 0.91)

            # Eski tarihli kayıt ekleyip budama testi
            old_date = (datetime.now(timezone.utc) - timedelta(days=120)).strftime("%Y-%m-%d")
            sp_old = DummyScoredPaper(DummyPaper("2301.99999", "Old Paper"), similarity_score=0.77)
            reloaded.record_notified_papers([sp_old], profile_name="Control Systems / Avionics", notified_date=old_date)
            self.assertEqual(len(reloaded.history_data), 3)

            reloaded.save(auto_prune=True, retention_days=90)
            pruned_mgr = StateManager(state_file_path=state_file, history_file_path=history_file)
            self.assertEqual(len(pruned_mgr.history_data), 2)

    def test_legacy_list_json_compatibility(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "legacy_seen.json"
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(["2301.11111", "2301.22222"], f)

            manager = StateManager(state_file_path=state_file)
            self.assertTrue(manager.is_seen("2301.11111"))
            self.assertTrue(manager.is_seen("2301.22222"))

    def test_get_papers_between_calendar_window(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "seen_ids.json"
            history_file = Path(tmpdir) / "notified_history.json"
            manager = StateManager(state_file_path=state_file, history_file_path=history_file)

            manager.record_notified_papers(
                [DummyScoredPaper(DummyPaper("2610.00001"))],
                profile_name="ML",
                notified_date="2026-10-31",
            )
            manager.record_notified_papers(
                [DummyScoredPaper(DummyPaper("2611.00002"))],
                profile_name="ML",
                notified_date="2026-11-15",
            )
            manager.record_notified_papers(
                [DummyScoredPaper(DummyPaper("2612.00003"))],
                profile_name="ML",
                notified_date="2026-12-01",
            )

            nov_papers = manager.get_papers_between("2026-11-01", "2026-11-30")
            self.assertEqual([p["arxiv_id"] for p in nov_papers], ["2611.00002"])

    def test_get_papers_between_published_date_with_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "seen_ids.json"
            history_file = Path(tmpdir) / "notified_history.json"
            manager = StateManager(state_file_path=state_file, history_file_path=history_file)

            # Published Nov 29, scanned Dec 2 -> should belong to November when filtering by published
            p_late_nov = DummyPaper("2611.99999")
            p_late_nov.published = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
            manager.record_notified_papers(
                [DummyScoredPaper(p_late_nov)],
                profile_name="ML",
                notified_date="2026-12-02",
            )

            # Record with missing published date -> falls back to notified_date
            manager.history_data.append(
                {
                    "arxiv_id": "2611.88888",
                    "title": "Legacy record",
                    "published": "",
                    "notified_date": "2026-11-15",
                }
            )

            nov_by_pub = manager.get_papers_between(
                "2026-11-01", "2026-11-30", date_field="published"
            )
            self.assertEqual(
                [p["arxiv_id"] for p in nov_by_pub], ["2611.99999", "2611.88888"]
            )

    def test_atomic_save_preserves_existing_file_on_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "seen_ids.json"
            history_file = Path(tmpdir) / "notified_history.json"
            manager = StateManager(state_file_path=state_file, history_file_path=history_file)
            manager.mark_as_seen("2401.00001")
            manager.save(auto_prune=False)

            original_text = state_file.read_text(encoding="utf-8")
            # Inject an unserializable object to force json.dump to fail mid-write
            manager.seen_data["bad"] = object()  # type: ignore[assignment]
            with self.assertRaises(TypeError):
                manager.save(auto_prune=False)

            # Original file must remain intact and no stray .tmp files left behind
            self.assertEqual(state_file.read_text(encoding="utf-8"), original_text)
            leftovers = list(Path(tmpdir).glob("*.tmp"))
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
