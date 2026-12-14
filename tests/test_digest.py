import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from arxiv_radar.digest import (
    build_digest_prompt,
    call_llm_api,
    call_llm_with_fallback,
    collect_digest_papers,
    compute_period_window,
    parse_llm_sections,
    write_markdown_report,
)
from arxiv_radar.state import StateManager


class TestDigestModule(unittest.TestCase):
    def test_compute_period_window_monthly_previous_calendar_month(self):
        # On Dec 1, 2026 -> November 2026 (2026-11-01 to 2026-11-30)
        start, end, label, stem = compute_period_window(
            period="monthly", now=datetime(2026, 12, 1, 6, 30, tzinfo=timezone.utc)
        )
        self.assertEqual(start, "2026-11-01")
        self.assertEqual(end, "2026-11-30")
        self.assertEqual(label, "November 2026")
        self.assertEqual(stem, "arxiv_radar_monthly_2026_11")

        # Year rollover: Jan 1, 2027 -> December 2026
        start_jan, end_jan, label_jan, stem_jan = compute_period_window(
            period="monthly", now=datetime(2027, 1, 1, 6, 30, tzinfo=timezone.utc)
        )
        self.assertEqual(start_jan, "2026-12-01")
        self.assertEqual(end_jan, "2026-12-31")
        self.assertEqual(label_jan, "December 2026")
        self.assertEqual(stem_jan, "arxiv_radar_monthly_2026_12")

    def test_compute_period_window_weekly(self):
        start, end, label, stem = compute_period_window(
            period="weekly", now=datetime(2026, 12, 14, 6, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(start, "2026-12-08")
        self.assertEqual(end, "2026-12-14")
        self.assertIn("Week 51, 2026", label)
        self.assertEqual(stem, "arxiv_radar_weekly_2026_W51")

    def test_collect_digest_papers_from_history(self):
        state_mgr = MagicMock(spec=StateManager)
        state_mgr.get_recent_notified_papers.return_value = [
            {"arxiv_id": "2401.00001", "similarity_score": 0.75, "title": "Paper Low"},
            {"arxiv_id": "2401.00002", "similarity_score": 0.95, "title": "Paper High"},
            {"arxiv_id": "2401.00003", "similarity_score": 0.88, "title": "Paper Mid"},
        ]

        papers = collect_digest_papers(state_mgr, days_back=30, max_papers=2)
        self.assertEqual(len(papers), 2)
        self.assertEqual(papers[0]["arxiv_id"], "2401.00002")
        self.assertEqual(papers[1]["arxiv_id"], "2401.00003")

    def test_build_digest_prompt_english_structure_and_anti_hallucination(self):
        sample_papers = [
            {
                "title": "Physics-Informed Neural Networks for Flight Control",
                "arxiv_id": "2401.12345",
                "summary": "This paper presents adaptive PINN architectures for UAV control.",
                "similarity_score": 0.892,
                "profile_name": "Control Systems / Avionics",
                "primary_category": "eess.SY",
            }
        ]

        prompt = build_digest_prompt(sample_papers, period="weekly", period_label="Week 50, 2026")

        self.assertIn("Physics-Informed Neural Networks for Flight Control", prompt)
        self.assertIn("2401.12345", prompt)
        self.assertIn("=== Subject: Control Systems / Avionics ===", prompt)
        self.assertIn("[TLDR_START]", prompt)
        self.assertIn("[SECTION_1_START]", prompt)
        self.assertIn("[SECTION_2_START]", prompt)
        self.assertIn("[SECTION_3_START]", prompt)
        self.assertIn("STRICT ANTI-HALLUCINATION RULE", prompt)

    def test_build_digest_prompt_truncates_long_abstracts(self):
        long_summary = "A" * 2000
        sample_papers = [
            {
                "title": "Long Abstract Paper",
                "arxiv_id": "2401.99999",
                "summary": long_summary,
                "similarity_score": 0.91,
                "profile_name": "Scientific and Industrial ML",
                "primary_category": "cs.LG",
            }
        ]

        prompt = build_digest_prompt(
            sample_papers, period="monthly", period_label="November 2026", max_abstract_chars=200
        )

        self.assertNotIn(long_summary, prompt)
        self.assertIn("A" * 197 + "...", prompt)

    @patch("arxiv_radar.digest.groq_sdk.Groq")
    def test_call_llm_api_groq_success(self, mock_groq_cls):
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        mock_message = MagicMock()
        mock_message.content = "[SECTION_1_START]\nPINN trends.\n[SECTION_1_END]"
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_completion

        res = call_llm_api(
            prompt="Test Prompt",
            provider="groq",
            model_name="openai/gpt-oss-120b",
            api_key="gsk_test_key",
        )

        self.assertIn("PINN trends", res)
        mock_groq_cls.assert_called_once_with(api_key="gsk_test_key", timeout=120.0)
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "openai/gpt-oss-120b")
        self.assertAlmostEqual(call_kwargs["temperature"], 0.2)
        self.assertEqual(call_kwargs["timeout"], 120.0)

    @patch("arxiv_radar.digest.groq_sdk.Groq")
    def test_call_llm_api_groq_none_content_raises(self, mock_groq_cls):
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        mock_message = MagicMock()
        mock_message.content = None
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_completion

        with self.assertRaises(RuntimeError):
            call_llm_api(
                prompt="Test Prompt",
                provider="groq",
                model_name="openai/gpt-oss-120b",
                api_key="gsk_test_key",
            )

    @patch("arxiv_radar.digest.time.sleep")
    @patch("arxiv_radar.digest.call_llm_api")
    def test_call_llm_with_fallback_switches_to_gemini(self, mock_call_llm, mock_sleep):
        mock_call_llm.side_effect = [
            RuntimeError("Groq 429"),
            RuntimeError("Groq 429 retry"),
            "[SECTION_1_START]\nGemini fallback synthesis.\n[SECTION_1_END]",
        ]

        text, provider, model = call_llm_with_fallback(
            prompt="Prompt",
            provider="groq",
            model_name="openai/gpt-oss-120b",
            api_key="gsk_key",
            fallback_provider="gemini",
            fallback_model_name="gemini-2.5-flash",
            fallback_api_key="gem_key",
        )

        self.assertIn("Gemini fallback synthesis", text)
        self.assertEqual(provider, "gemini")
        self.assertEqual(model, "gemini-2.5-flash")
        self.assertEqual(mock_call_llm.call_count, 3)
        mock_sleep.assert_called_once_with(5.0)

    @patch("arxiv_radar.digest.time.sleep")
    @patch("arxiv_radar.digest.call_llm_api")
    def test_call_llm_with_fallback_retries_secondary_with_backoff(
        self, mock_call_llm, mock_sleep
    ):
        mock_call_llm.side_effect = [
            RuntimeError("Groq 429 #1"),
            RuntimeError("Groq 429 #2"),
            RuntimeError("Gemini 503 #1"),
            "[SECTION_1_START]\nGemini second try succeeded.\n[SECTION_1_END]",
        ]

        text, provider, model = call_llm_with_fallback(
            prompt="Prompt",
            provider="groq",
            model_name="openai/gpt-oss-120b",
            api_key="gsk_key",
            fallback_provider="gemini",
            fallback_model_name="gemini-2.5-flash",
            fallback_api_key="gem_key",
        )

        self.assertIn("Gemini second try succeeded", text)
        self.assertEqual(provider, "gemini")
        self.assertEqual(mock_call_llm.call_count, 4)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [5.0, 15.0])

    @patch("arxiv_radar.digest.genai_sdk.Client")
    def test_call_llm_api_gemini_success(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = "Gemini synthesis result."
        mock_client.models.generate_content.return_value = mock_response

        res = call_llm_api(
            prompt="Test Prompt",
            provider="gemini",
            model_name="gemini-2.5-flash",
            api_key="ai_test_key",
        )

        self.assertEqual(res, "Gemini synthesis result.")
        call_kwargs = mock_client_cls.call_args.kwargs
        self.assertEqual(call_kwargs["api_key"], "ai_test_key")
        self.assertEqual(call_kwargs["http_options"].timeout, 120000)

    def test_call_llm_api_missing_key_raises(self):
        with self.assertRaises(ValueError):
            call_llm_api(prompt="Test", provider="groq", api_key="")

    def test_parse_llm_sections_english_and_tldr(self):
        synthesis = (
            "[TLDR_START]\n- Key point 1\n- Key point 2\n[TLDR_END]\n\n"
            "[SECTION_1_START]\nTrends content.\n[SECTION_1_END]\n\n"
            "[SECTION_2_START]\nComparison content.\n[SECTION_2_END]\n\n"
            "[SECTION_3_START]\nCritical picks content.\n[SECTION_3_END]\n"
        )
        sections = parse_llm_sections(synthesis)
        self.assertIn("Key point 1", sections["tldr"])
        self.assertEqual(sections["trends"], "Trends content.")
        self.assertEqual(sections["comparison"], "Comparison content.")
        self.assertEqual(sections["critical"], "Critical picks content.")

    def test_parse_llm_sections_fallback_and_empty(self):
        synthesis = "Unstructured synthesis without tags."
        sections = parse_llm_sections(synthesis)
        self.assertEqual(sections["trends"], synthesis)
        self.assertEqual(sections["comparison"], "")
        self.assertEqual(sections["critical"], "")

        empty_sections = parse_llm_sections("")
        self.assertEqual(empty_sections["trends"], "")

    def test_write_markdown_report(self):
        papers = [
            {
                "arxiv_id": "2611.00001",
                "title": "Neural Surrogate for Aerodynamics",
                "summary": "A fast surrogate model.",
                "similarity_score": 0.88,
                "profile_name": "Scientific and Industrial ML",
                "primary_category": "cs.LG",
                "published": "2026-11-10",
                "entry_id": "https://arxiv.org/abs/2611.00001",
                "pdf_url": "https://arxiv.org/pdf/2611.00001",
            }
        ]
        sections = {
            "tldr": "- Surrogates speed up CFD.",
            "trends": "Operator learning trend.",
            "comparison": "PINN vs FNO.",
            "critical": "Read 2611.00001.",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = write_markdown_report(
                papers=papers,
                sections=sections,
                period="monthly",
                period_label="November 2026",
                output_dir=tmpdir,
                file_stem="arxiv_radar_monthly_2026_11",
            )
            self.assertTrue(md_path.exists())
            content = md_path.read_text(encoding="utf-8")
            self.assertIn("# arXiv Radar — Monthly Research Bulletin", content)
            self.assertIn("### Scientific and Industrial ML", content)
            self.assertIn("Neural Surrogate for Aerodynamics", content)


if __name__ == "__main__":
    unittest.main()
