import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import arxiv

from arxiv_radar.fetcher import (
    _configure_user_agent,
    fetch_papers_for_profiles,
    fetch_recent_papers,
    strip_arxiv_version,
)


class TestFetcher(unittest.TestCase):
    def test_strip_arxiv_version_modern(self):
        self.assertEqual(strip_arxiv_version("http://arxiv.org/abs/2310.12345v2"), "2310.12345")
        self.assertEqual(strip_arxiv_version("2310.12345v1"), "2310.12345")
        self.assertEqual(strip_arxiv_version("2310.12345"), "2310.12345")
        self.assertEqual(strip_arxiv_version("2401.00001v3"), "2401.00001")

    def test_strip_arxiv_version_legacy(self):
        self.assertEqual(strip_arxiv_version("math/0501123v1"), "math/0501123")
        self.assertEqual(strip_arxiv_version("cs.AI/0102003v2"), "cs.AI/0102003")

    def test_fetch_recent_papers_empty_categories(self):
        self.assertEqual(fetch_recent_papers(categories=[]), [])
        self.assertEqual(fetch_recent_papers(categories=["  "]), [])

    def test_fetch_recent_papers_parsing_early_stop_and_categories(self):
        now = datetime.now(timezone.utc)

        mock_result_recent = MagicMock()
        mock_result_recent.entry_id = "http://arxiv.org/abs/2401.00001v1"
        mock_result_recent.title = "Recent  Paper\nTitle "
        mock_result_recent.summary = "A quick\nsummary of  the paper."
        mock_result_recent.published = now - timedelta(days=1)
        mock_result_recent.updated = now - timedelta(days=1)
        mock_author = MagicMock()
        mock_author.name = "Alice Smith"
        mock_result_recent.authors = [mock_author]
        mock_result_recent.pdf_url = "http://arxiv.org/pdf/2401.00001v1"
        mock_result_recent.primary_category = "cs.AI"
        mock_result_recent.categories = ["cs.AI", "eess.SY"]

        mock_result_old = MagicMock()
        mock_result_old.entry_id = "http://arxiv.org/abs/2401.00002v1"
        mock_result_old.published = now - timedelta(days=10)

        # Should never be iterated because loop breaks on mock_result_old
        after_cutoff_accessed = False

        def result_gen():
            nonlocal after_cutoff_accessed
            yield mock_result_recent
            yield mock_result_old
            after_cutoff_accessed = True
            yield mock_result_recent

        mock_client = MagicMock()
        mock_client.results.return_value = result_gen()

        papers = fetch_recent_papers(
            categories=["cs.AI"],
            client=mock_client,
            days_back=7,
        )

        self.assertEqual(len(papers), 1)
        self.assertFalse(after_cutoff_accessed)
        p = papers[0]
        self.assertEqual(p.arxiv_id, "2401.00001")
        self.assertEqual(p.title, "Recent Paper Title")
        self.assertEqual(p.summary, "A quick summary of the paper.")
        self.assertEqual(p.authors, ["Alice Smith"])
        self.assertEqual(p.primary_category, "cs.AI")
        self.assertEqual(p.categories, ["cs.AI", "eess.SY"])

    def test_fetch_recent_papers_429_retry_success(self):
        now = datetime.now(timezone.utc)
        mock_result = MagicMock()
        mock_result.entry_id = "http://arxiv.org/abs/2401.00001v1"
        mock_result.title = "Recovered Paper"
        mock_result.summary = "Summary after 429"
        mock_result.published = now - timedelta(days=1)
        mock_result.updated = now - timedelta(days=1)
        mock_result.authors = [MagicMock(name="Alice")]
        mock_result.pdf_url = "http://arxiv.org/pdf/2401.00001v1"
        mock_result.primary_category = "cs.AI"
        mock_result.categories = ["cs.AI"]

        http_429 = arxiv.HTTPError("https://export.arxiv.org", 0, 429)

        mock_client = MagicMock()
        mock_client.results.side_effect = [http_429, [mock_result]]

        papers = fetch_recent_papers(
            categories=["cs.AI"],
            client=mock_client,
            days_back=7,
            delay_seconds=0.01,
            backoff_factor=1.0,
            max_retries=3,
        )

        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0].arxiv_id, "2401.00001")
        self.assertEqual(mock_client.results.call_count, 2)

    def test_fetch_recent_papers_unexpected_empty_page_retry(self):
        now = datetime.now(timezone.utc)
        mock_result = MagicMock()
        mock_result.entry_id = "http://arxiv.org/abs/2401.00009v1"
        mock_result.title = "Recovered After Empty Page"
        mock_result.summary = "Summary"
        mock_result.published = now - timedelta(days=1)
        mock_result.updated = now - timedelta(days=1)
        mock_result.authors = [MagicMock(name="Bob")]
        mock_result.pdf_url = "http://arxiv.org/pdf/2401.00009v1"
        mock_result.primary_category = "cs.LG"
        mock_result.categories = ["cs.LG"]

        empty_err = arxiv.UnexpectedEmptyPageError("https://export.arxiv.org", 0, {})
        mock_client = MagicMock()
        mock_client.results.side_effect = [empty_err, [mock_result]]

        papers = fetch_recent_papers(
            categories=["cs.LG"],
            client=mock_client,
            days_back=7,
            delay_seconds=0.01,
            backoff_factor=1.0,
            max_retries=3,
        )

        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0].arxiv_id, "2401.00009")
        self.assertEqual(mock_client.results.call_count, 2)

    def test_fetch_recent_papers_429_exhaustion(self):
        http_429 = arxiv.HTTPError("https://export.arxiv.org", 0, 429)
        mock_client = MagicMock()
        mock_client.results.side_effect = http_429

        with self.assertRaises(RuntimeError):
            fetch_recent_papers(
                categories=["cs.AI"],
                client=mock_client,
                days_back=7,
                delay_seconds=0.01,
                backoff_factor=1.0,
                max_retries=2,
            )

        self.assertEqual(mock_client.results.call_count, 2)

        # Opt-out raises=False still returns empty list
        mock_client.results.reset_mock()
        papers = fetch_recent_papers(
            categories=["cs.AI"],
            client=mock_client,
            days_back=7,
            delay_seconds=0.01,
            backoff_factor=1.0,
            max_retries=2,
            raise_on_error=False,
        )
        self.assertEqual(papers, [])
        self.assertEqual(mock_client.results.call_count, 2)

    def test_configure_user_agent_on_session(self):
        custom_ua = "test-agent/1.0 (test@example.com)"
        mock_client = MagicMock()
        mock_client._session = MagicMock()
        mock_client._session.headers = {}

        _configure_user_agent(mock_client, custom_ua)
        self.assertEqual(mock_client._session.headers["User-Agent"], custom_ua)

    def test_fetch_papers_for_profiles_deduplication(self):
        from arxiv_radar.config_loader import ProfileConfig

        now = datetime.now(timezone.utc)

        def make_mock_result(aid, title, cat):
            m = MagicMock()
            m.entry_id = f"http://arxiv.org/abs/{aid}v1"
            m.title = title
            m.summary = f"Summary of {title}"
            m.published = now - timedelta(days=1)
            m.updated = now - timedelta(days=1)
            m.authors = [MagicMock(name="Author")]
            m.pdf_url = f"http://arxiv.org/pdf/{aid}v1"
            m.primary_category = cat
            m.categories = [cat]
            return m

        res_p1 = make_mock_result("2401.00001", "Shared Paper", "cs.LG")
        res_p2 = make_mock_result("2401.00002", "Control Paper", "eess.SY")

        profiles = {
            "ml": ProfileConfig(
                name="ML",
                categories=["cs.LG"],
                embedding_path="data/ml.npy",
            ),
            "control": ProfileConfig(
                name="Control",
                categories=["eess.SY"],
                embedding_path="data/ctrl.npy",
            ),
        }

        mock_client = MagicMock()
        # Separate per-profile queries: ml returns res_p1, control returns shared res_p1 + res_p2
        mock_client.results.side_effect = [[res_p1], [res_p1, res_p2]]

        papers = fetch_papers_for_profiles(
            profiles=profiles,
            client=mock_client,
            max_results_per_profile=750,
            days_back=7,
            delay_seconds=0.0,
        )

        self.assertEqual(mock_client.results.call_count, 2)
        search_calls = [call.args[0] for call in mock_client.results.call_args_list]
        self.assertEqual(search_calls[0].max_results, 750)
        self.assertEqual(search_calls[1].max_results, 750)
        self.assertEqual(len(papers), 2)
        ids = [p.arxiv_id for p in papers]
        self.assertEqual(ids, ["2401.00001", "2401.00002"])


if __name__ == "__main__":
    unittest.main()
