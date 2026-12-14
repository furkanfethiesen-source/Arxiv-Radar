import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from arxiv_radar.fetcher import Paper
from arxiv_radar.notifier import TelegramNotifier, _split_text_smartly, get_notifier
from arxiv_radar.scorer import ScoredPaper


def _create_paper(paper_id: str, title: str, summary: str = "Test summary") -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=paper_id,
        raw_id=f"http://arxiv.org/abs/{paper_id}v1",
        title=title,
        summary=summary,
        published=now,
        updated=now,
        authors=["Author 1", "Author 2", "Author 3", "Author 4"],
        pdf_url=f"http://arxiv.org/pdf/{paper_id}",
        entry_id=f"http://arxiv.org/abs/{paper_id}",
        primary_category="cs.AI",
        categories=["cs.AI"],
    )


class TestTelegramNotifier(unittest.TestCase):
    def setUp(self):
        self.notifier = TelegramNotifier(bot_token="test_token_123", chat_id="12345678")

    def test_init_validation(self):
        with self.assertRaises(ValueError):
            TelegramNotifier(bot_token="", chat_id="12345678")
        with self.assertRaises(ValueError):
            TelegramNotifier(bot_token="test_token", chat_id="")

    def test_get_notifier_rejects_unsupported_channel(self):
        with self.assertRaises(ValueError):
            get_notifier(channel="discord", telegram_bot_token="tok", telegram_chat_id="123")

    def test_build_message_formatting_and_safe_entity_truncation(self):
        # Put '&' right around the 347-char boundary to ensure raw truncation happens BEFORE escaping
        tricky_summary = ("A" * 345) + " & " + ("B" * 50)
        paper = _create_paper(
            paper_id="2401.00002",
            title="Graph <Neural> Networks & LLMs",
            summary=tricky_summary,
        )
        scored = ScoredPaper(paper=paper, similarity_score=0.912)

        msg = self.notifier._build_message(scored, profile_name="Control Systems / Avionics")

        self.assertIn("📌 [Control Systems / Avionics]", msg)
        self.assertIn("Graph &lt;Neural&gt; Networks &amp; LLMs", msg)
        self.assertIn("91.2%", msg)
        self.assertIn("(0.912)", msg)
        self.assertIn("(+1 others)", msg)
        # Ensure no broken HTML entity like "&am..." or "&a..." exists
        self.assertNotIn("&am...", msg)
        self.assertNotIn("&a...", msg)
        self.assertNotIn("&...", msg)

    @patch("arxiv_radar.notifier.requests.post")
    def test_send_papers_success_returns_all_items(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        papers = [_create_paper(f"2401.0000{i}", f"Paper {i}") for i in range(3)]
        sent = self.notifier.send_papers(papers, rate_limit_delay=0.0)

        self.assertEqual(len(sent), 3)
        self.assertEqual(mock_post.call_count, 3)

    @patch("arxiv_radar.notifier.requests.post")
    def test_send_papers_partial_failure_returns_only_delivered(self, mock_post):
        ok_resp = MagicMock(status_code=200)
        err_resp = MagicMock(status_code=400, text="Bad Request")
        mock_post.side_effect = [ok_resp, err_resp]

        papers = [_create_paper(f"2401.0000{i}", f"Paper {i}") for i in range(3)]
        sent = self.notifier.send_papers(papers, rate_limit_delay=0.0)

        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].arxiv_id, "2401.00000")

    @patch("arxiv_radar.notifier.requests.post")
    def test_send_digest_telegram(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_post.return_value = mock_resp

        result = self.notifier.send_digest("Weekly research TL;DR.", title="Weekly Report")
        self.assertTrue(result)
        self.assertEqual(mock_post.call_count, 1)
        payload = mock_post.call_args_list[0].kwargs["json"]
        self.assertIn("Weekly Report", payload["text"])
        self.assertIn("Weekly research TL;DR.", payload["text"])
        self.assertLessEqual(len(payload["text"]), 4096)

    @patch("arxiv_radar.notifier.requests.post")
    def test_send_file_pdf_and_markdown_mime_types(self, mock_post):
        mock_resp = MagicMock(status_code=200)
        mock_post.return_value = mock_resp

        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp_pdf:
            result = self.notifier.send_file(tmp_pdf.name, title="PDF Report", message="Summary")
            self.assertTrue(result)
            _, _, mime = mock_post.call_args.kwargs["files"]["document"]
            self.assertEqual(mime, "application/pdf")

        with tempfile.NamedTemporaryFile(suffix=".md") as tmp_md:
            result = self.notifier.send_file(tmp_md.name, title="Markdown Report", message="Summary")
            self.assertTrue(result)
            _, _, mime = mock_post.call_args.kwargs["files"]["document"]
            self.assertIn("markdown", mime)

    @patch("arxiv_radar.notifier.time.sleep")
    @patch("arxiv_radar.notifier.requests.post")
    def test_send_file_retries_network_error_with_backoff(self, mock_post, mock_sleep):
        import requests

        mock_post.side_effect = [
            requests.ConnectionError("transient reset"),
            MagicMock(status_code=200),
        ]

        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp_pdf:
            result = self.notifier.send_file(tmp_pdf.name, title="PDF Report")
            self.assertTrue(result)
            self.assertEqual(mock_post.call_count, 2)
            mock_sleep.assert_called_once_with(2.0)


class TestTextSplitting(unittest.TestCase):
    def test_split_text_smartly(self):
        p1 = "Paragraph 1: " + ("A" * 200)
        p2 = "Paragraph 2: " + ("B" * 200)
        text = f"{p1}\n\n{p2}"

        chunks = _split_text_smartly(text, max_length=250)
        self.assertEqual(len(chunks), 2)
        self.assertIn("Paragraph 1", chunks[0])
        self.assertIn("Paragraph 2", chunks[1])


if __name__ == "__main__":
    unittest.main()
