import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np

from arxiv_radar.config_loader import AppConfig, ProfileConfig
from arxiv_radar.fetcher import Paper
from arxiv_radar.pipeline import run_pipeline


def _create_paper(
    paper_id: str,
    title: str,
    category: str = "cs.LG",
    categories: list[str] | None = None,
) -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=paper_id,
        raw_id=f"http://arxiv.org/abs/{paper_id}v1",
        title=title,
        summary="Sample abstract",
        published=now,
        updated=now,
        authors=["Author A"],
        pdf_url=f"http://arxiv.org/pdf/{paper_id}",
        entry_id=f"http://arxiv.org/abs/{paper_id}",
        primary_category=category,
        categories=categories or [category],
    )


class TestPipelineValidationAndErrors(unittest.TestCase):
    @patch("arxiv_radar.pipeline.load_config")
    @patch("arxiv_radar.pipeline.os.getenv")
    def test_raises_on_missing_telegram_credentials_when_per_paper_enabled(
        self, mock_getenv, mock_load_config
    ):
        cfg = AppConfig()
        cfg.scorer.observation_mode = False
        cfg.notifier.per_paper_messages = True
        mock_load_config.return_value = cfg
        mock_getenv.return_value = None

        with self.assertRaises(RuntimeError):
            run_pipeline(force_send=True, dry_run=False, per_paper=True)

    @patch("arxiv_radar.pipeline.load_config")
    def test_raises_on_unknown_profile(self, mock_load_config):
        cfg = AppConfig()
        cfg.profiles = {
            "ml": ProfileConfig(
                name="ML",
                categories=["cs.LG"],
                embedding_path="data/profiles/ml.npy",
                seed_texts=["seed"],
            )
        }
        mock_load_config.return_value = cfg

        with self.assertRaises(ValueError):
            run_pipeline(profile_filter="nonexistent", dry_run=True)


class TestMultiProfilePipeline(unittest.TestCase):
    @patch("arxiv_radar.pipeline.get_notifier")
    @patch("arxiv_radar.pipeline.StateManager")
    @patch("arxiv_radar.pipeline.ensure_profile_vector")
    @patch("arxiv_radar.pipeline.Embedder")
    @patch("arxiv_radar.pipeline.fetch_papers_for_profiles")
    @patch("arxiv_radar.pipeline.load_config")
    def test_multi_profile_collision_and_cross_list_matching(
        self,
        mock_load_config,
        mock_fetch,
        mock_embedder_cls,
        mock_ensure_vector,
        mock_state_mgr_cls,
        mock_get_notifier,
    ):
        cfg = AppConfig()
        cfg.scorer.observation_mode = False
        cfg.notifier.per_paper_messages = True
        cfg.profiles = {
            "prof_ml": ProfileConfig(
                name="Scientific and Industrial ML",
                categories=["cs.LG", "stat.ML"],
                similarity_threshold=0.60,
                top_k=5,
                embedding_path="data/profiles/prof_ml.npy",
                seed_texts=["ML seeds"],
            ),
            "prof_ctrl": ProfileConfig(
                name="Control Systems / Avionics",
                categories=["eess.SY"],
                similarity_threshold=0.60,
                top_k=5,
                embedding_path="data/profiles/prof_ctrl.npy",
                seed_texts=["Control seeds"],
            ),
        }
        mock_load_config.return_value = cfg

        # Cross-listed paper matches both profiles via categories=["cs.LG", "eess.SY"]
        paper1 = _create_paper(
            "2401.00001",
            "PINN for Flight Dynamics",
            category="cs.LG",
            categories=["cs.LG", "eess.SY"],
        )
        mock_fetch.return_value = [paper1]

        mock_embedder = MagicMock()
        mock_embedder.embed_texts.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        mock_embedder_cls.return_value = mock_embedder

        def vector_side_effect(embedding_path, seed_texts, embedder):
            if "prof_ml" in str(embedding_path):
                return np.array([0.90, 0.43, 0.0, 0.0], dtype=np.float32)
            return np.array([0.70, 0.71, 0.0, 0.0], dtype=np.float32)

        mock_ensure_vector.side_effect = vector_side_effect

        mock_state_mgr = MagicMock()
        mock_state_mgr.is_seen.return_value = False
        mock_state_mgr_cls.return_value = mock_state_mgr

        mock_notifier = MagicMock()
        mock_notifier.send_papers.side_effect = lambda items, **kwargs: list(items)
        mock_get_notifier.return_value = mock_notifier

        with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "token", "TELEGRAM_CHAT_ID": "chat"}):
            res = run_pipeline(force_send=True, dry_run=False, per_paper=True)

        self.assertEqual(mock_notifier.send_papers.call_count, 1)
        sent_profile_name = mock_notifier.send_papers.call_args.kwargs.get("profile_name")
        self.assertEqual(sent_profile_name, "Scientific and Industrial ML")
        self.assertEqual(res["sent"], 1)
        self.assertTrue(mock_state_mgr.save.called)

    @patch("arxiv_radar.pipeline.StateManager")
    @patch("arxiv_radar.pipeline.ensure_profile_vector")
    @patch("arxiv_radar.pipeline.Embedder")
    @patch("arxiv_radar.pipeline.fetch_papers_for_profiles")
    @patch("arxiv_radar.pipeline.load_config")
    def test_unseen_filter_runs_before_top_k_and_no_per_paper_records_history(
        self,
        mock_load_config,
        mock_fetch,
        mock_embedder_cls,
        mock_ensure_vector,
        mock_state_mgr_cls,
    ):
        cfg = AppConfig()
        cfg.scorer.observation_mode = False
        cfg.notifier.per_paper_messages = False
        cfg.state.history_top_n = 2
        cfg.profiles = {
            "prof_ml": ProfileConfig(
                name="Scientific and Industrial ML",
                categories=["cs.LG"],
                similarity_threshold=0.50,
                top_k=1,
                embedding_path="data/profiles/prof_ml.npy",
                seed_texts=["ML seeds"],
            ),
        }
        mock_load_config.return_value = cfg

        # p1 has higher score (1.0) but is ALREADY SEEN; p2 has lower score (0.8) and is UNSEEN.
        # Because unseen filtering runs BEFORE top_k=1, p2 MUST be selected!
        p1 = _create_paper("2401.00001", "Seen High Score", category="cs.LG")
        p2 = _create_paper("2401.00002", "Unseen Next Score", category="cs.LG")
        mock_fetch.return_value = [p1, p2]

        mock_embedder = MagicMock()
        # Only unseen paper p2 should be embedded (p1 is filtered out before embedding)
        mock_embedder.embed_texts.return_value = np.array([[0.8, 0.6]], dtype=np.float32)
        mock_embedder_cls.return_value = mock_embedder
        mock_ensure_vector.return_value = np.array([1.0, 0.0], dtype=np.float32)

        mock_state_mgr = MagicMock()
        mock_state_mgr.is_seen.side_effect = lambda aid: aid == "2401.00001"
        mock_state_mgr_cls.return_value = mock_state_mgr

        res = run_pipeline(force_send=True, dry_run=False, per_paper=False)

        self.assertEqual(res["recorded"], 1)
        self.assertEqual(res["sent"], 0)
        self.assertEqual(len(mock_embedder.embed_texts.call_args.args[0]), 1)
        self.assertIn("Unseen Next Score", mock_embedder.embed_texts.call_args.args[0][0])
        recorded_items = mock_state_mgr.record_notified_papers.call_args.args[0]
        self.assertEqual([sp.paper.arxiv_id for sp in recorded_items], ["2401.00002"])
        self.assertTrue(mock_state_mgr.save.called)

    @patch("arxiv_radar.pipeline.StateManager")
    @patch("arxiv_radar.pipeline.Embedder")
    @patch("arxiv_radar.pipeline.fetch_papers_for_profiles")
    @patch("arxiv_radar.pipeline.load_config")
    def test_skips_embedding_when_all_papers_already_seen(
        self,
        mock_load_config,
        mock_fetch,
        mock_embedder_cls,
        mock_state_mgr_cls,
    ):
        cfg = AppConfig()
        cfg.scorer.observation_mode = False
        cfg.profiles = {
            "prof_ml": ProfileConfig(
                name="Scientific and Industrial ML",
                categories=["cs.LG"],
                similarity_threshold=0.50,
                top_k=5,
                embedding_path="data/profiles/prof_ml.npy",
                seed_texts=["ML seeds"],
            ),
        }
        mock_load_config.return_value = cfg
        mock_fetch.return_value = [_create_paper("2401.00001", "Already Seen", category="cs.LG")]

        mock_state_mgr = MagicMock()
        mock_state_mgr.is_seen.return_value = True
        mock_state_mgr_cls.return_value = mock_state_mgr

        res = run_pipeline(force_send=True, dry_run=False, per_paper=False)

        self.assertEqual(res, {"fetched": 1, "matched": 0, "recorded": 0, "sent": 0})
        mock_embedder_cls.assert_not_called()


if __name__ == "__main__":
    unittest.main()
