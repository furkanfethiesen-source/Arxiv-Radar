import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from arxiv_radar.pdf_generator import (
    DigestPDFGenerator,
    sanitize_for_latex,
    verify_latex_installation,
)


class TestSanitizeForLatex(unittest.TestCase):
    """LaTeX özel karakter kaçış fonksiyonunun birim testleri."""

    def test_basic_special_characters(self):
        self.assertEqual(sanitize_for_latex("&"), "\\&")
        self.assertEqual(sanitize_for_latex("%"), "\\%")
        self.assertEqual(sanitize_for_latex("$"), "\\$")
        self.assertEqual(sanitize_for_latex("#"), "\\#")
        self.assertEqual(sanitize_for_latex("_"), "\\_")
        self.assertEqual(sanitize_for_latex("{"), "\\{")
        self.assertEqual(sanitize_for_latex("}"), "\\}")

    def test_tilde_and_caret(self):
        self.assertEqual(sanitize_for_latex("~"), "\\textasciitilde{}")
        self.assertEqual(sanitize_for_latex("^"), "\\textasciicircum{}")

    def test_backslash_first(self):
        """Backslash'ın diğerlerinden önce işlenmesi gerektiğini doğrular."""
        result = sanitize_for_latex("\\&")
        # Backslash önce textbackslash olur, sonra & ayrıca escape olur
        self.assertIn("\\textbackslash{}", result)
        self.assertIn("\\&", result)

    def test_mixed_text(self):
        result = sanitize_for_latex("Price is $100 & 50% off")
        self.assertIn("\\$", result)
        self.assertIn("\\&", result)
        self.assertIn("\\%", result)

    def test_markdown_bold_conversion(self):
        result = sanitize_for_latex("This is **bold** text")
        self.assertIn("\\textbf{bold}", result)
        self.assertNotIn("**", result)

    def test_markdown_header_conversion(self):
        result = sanitize_for_latex("### Sub-heading")
        self.assertIn("\\subsubsection*{", result)

    def test_non_string_input(self):
        self.assertEqual(sanitize_for_latex(42), "42")
        self.assertEqual(sanitize_for_latex(None), "None")

    def test_empty_string(self):
        self.assertEqual(sanitize_for_latex(""), "")

    def test_no_special_characters(self):
        text = "Normal text without special characters"
        self.assertEqual(sanitize_for_latex(text), text)

    def test_turkish_characters(self):
        """Türkçe karakterlerin korunduğunu doğrular."""
        text = "Güneş ışığı çöle düştü, şöföre söyledi"
        result = sanitize_for_latex(text)
        self.assertEqual(result, text)


class TestVerifyLatexInstallation(unittest.TestCase):
    """LaTeX engine (tectonic / pdflatex) availability tests."""

    @patch("arxiv_radar.pdf_generator.resolve_tectonic_command")
    @patch("arxiv_radar.pdf_generator.resolve_pdflatex_command")
    def test_pdflatex_found(self, mock_pdflatex, mock_tectonic):
        mock_tectonic.return_value = None
        mock_pdflatex.return_value = "/usr/bin/pdflatex"
        self.assertTrue(verify_latex_installation())

    @patch("arxiv_radar.pdf_generator.resolve_tectonic_command")
    @patch("arxiv_radar.pdf_generator.resolve_pdflatex_command")
    def test_tectonic_found(self, mock_pdflatex, mock_tectonic):
        mock_tectonic.return_value = "/usr/local/bin/tectonic"
        mock_pdflatex.return_value = None
        self.assertTrue(verify_latex_installation())

    @patch("arxiv_radar.pdf_generator.resolve_tectonic_command")
    @patch("arxiv_radar.pdf_generator.resolve_pdflatex_command")
    def test_no_latex_engine_found(self, mock_pdflatex, mock_tectonic):
        mock_tectonic.return_value = None
        mock_pdflatex.return_value = None
        self.assertFalse(verify_latex_installation())

    @patch("arxiv_radar.pdf_generator.shutil.which")
    def test_resolve_pdflatex_command_via_which(self, mock_which):
        from arxiv_radar.pdf_generator import resolve_pdflatex_command
        mock_which.return_value = "/usr/bin/pdflatex"
        self.assertEqual(resolve_pdflatex_command(), "/usr/bin/pdflatex")


class TestDigestPDFGeneratorPrepareContext(unittest.TestCase):
    """Bağlam sözlüğü (context) hazırlama testleri."""

    def setUp(self):
        self.generator = DigestPDFGenerator(
            output_dir="/tmp/test_pdf_output",
            template_name="digest_bulletin",
        )
        self.sample_papers = [
            {
                "arxiv_id": "2310.12345",
                "title": "A Test Paper & Its Analysis",
                "summary": "This paper explores $special characters% in LaTeX.",
                "similarity_score": 0.85,
                "profile_name": "Scientific ML",
                "primary_category": "cs.LG",
                "published": "2023-10-15",
                "entry_id": "http://arxiv.org/abs/2310.12345v1",
                "pdf_url": "https://arxiv.org/pdf/2310.12345v1",
            },
            {
                "arxiv_id": "2311.67890",
                "title": "Another Paper",
                "summary": "Short summary.",
                "similarity_score": 0.72,
                "profile_name": "Control Systems",
                "primary_category": "eess.SY",
                "published": "2023-11-20",
                "entry_id": "http://arxiv.org/abs/2311.67890v1",
                "pdf_url": "https://arxiv.org/pdf/2311.67890v1",
            },
        ]
        self.sample_sections = {
            "trends": "Trend analysis with **bold** text.",
            "comparison": "Comparison section.",
            "critical": "Critical picks.",
        }

    def test_context_has_required_keys(self):
        context = self.generator._prepare_context(
            self.sample_papers, self.sample_sections, "Eylül 2026"
        )
        required_keys = [
            "month_str", "generation_date", "profiles",
            "score_min", "score_max", "sections", "papers",
        ]
        for key in required_keys:
            self.assertIn(key, context, f"Context missing key: {key}")

    def test_papers_are_sanitized(self):
        context = self.generator._prepare_context(
            self.sample_papers, self.sample_sections, "Eylül 2026"
        )
        first_paper = context["papers"][0]
        # Title should have escaped &
        self.assertIn("\\&", first_paper["title"])
        # Summary should have escaped $ and %
        self.assertIn("\\$", first_paper["summary"])
        self.assertIn("\\%", first_paper["summary"])

    def test_raw_urls_preserved(self):
        context = self.generator._prepare_context(
            self.sample_papers, self.sample_sections, "Eylül 2026"
        )
        first_paper = context["papers"][0]
        self.assertEqual(first_paper["raw_entry_id"], "http://arxiv.org/abs/2310.12345v1")
        self.assertEqual(first_paper["raw_pdf_url"], "https://arxiv.org/pdf/2310.12345v1")

    def test_profiles_extracted(self):
        context = self.generator._prepare_context(
            self.sample_papers, self.sample_sections, "Eylül 2026"
        )
        # Profiles should be sorted list of unique sanitized profile names
        self.assertEqual(len(context["profiles"]), 2)

    def test_score_range_calculated(self):
        context = self.generator._prepare_context(
            self.sample_papers, self.sample_sections, "Eylül 2026"
        )
        self.assertEqual(context["score_min"], "72.0")
        self.assertEqual(context["score_max"], "85.0")

    def test_sections_sanitized(self):
        context = self.generator._prepare_context(
            self.sample_papers, self.sample_sections, "Eylül 2026"
        )
        # Bold markdown should be converted
        self.assertIn("\\textbf{bold}", context["sections"]["trends"])

    def test_summary_truncation_does_not_split_latex_commands(self):
        long_summary = ("A" * 290) + " **bold_phrase** & 50% " + ("B" * 100)
        papers = [{
            **self.sample_papers[0],
            "summary": long_summary,
        }]
        context = self.generator._prepare_context(
            papers, self.sample_sections, "September 2026"
        )
        short = context["papers"][0]["summary_short"]
        self.assertTrue(short.endswith("..."))
        # Braces must be balanced even after truncation
        self.assertEqual(short.count("{"), short.count("}"))


class TestDigestPDFGeneratorRender(unittest.TestCase):
    """Jinja2 şablon render testleri."""

    def test_render_latex_produces_output(self):
        generator = DigestPDFGenerator(
            output_dir="/tmp/test_pdf_output",
            template_name="digest_bulletin",
        )
        context = {
            "report_title": "Monthly Research Bulletin",
            "period": "monthly",
            "period_label": "September 2026",
            "month_str": "September 2026",
            "generation_date": "2026-09-13 10:00",
            "profiles": ["Scientific ML", "Control Systems"],
            "score_min": "72.0",
            "score_max": "85.0",
            "sections": {
                "trends": "Trend analysis here.",
                "comparison": "Comparison here.",
                "critical": "Critical picks here.",
            },
            "papers": [
                {
                    "arxiv_id": "2310.12345",
                    "title": "Test Paper",
                    "summary": "Short summary.",
                    "summary_short": "Short summary.",
                    "similarity_score": 0.85,
                    "score_display": "85.0\\%",
                    "profile_name": "Scientific ML",
                    "primary_category": "cs.LG",
                    "published": "2023-10-15",
                    "entry_id": "http://arxiv.org/abs/2310.12345v1",
                    "pdf_url": "https://arxiv.org/pdf/2310.12345v1",
                    "raw_entry_id": "http://arxiv.org/abs/2310.12345v1",
                    "raw_pdf_url": "https://arxiv.org/pdf/2310.12345v1",
                },
            ],
            "papers_by_profile": [
                {
                    "profile_name": "Scientific ML",
                    "papers": [
                        {
                            "arxiv_id": "2310.12345",
                            "title": "Test Paper",
                            "summary": "Short summary.",
                            "summary_short": "Short summary.",
                            "similarity_score": 0.85,
                            "score_display": "85.0\\%",
                            "profile_name": "Scientific ML",
                            "primary_category": "cs.LG",
                            "published": "2023-10-15",
                            "entry_id": "http://arxiv.org/abs/2310.12345v1",
                            "pdf_url": "https://arxiv.org/pdf/2310.12345v1",
                            "raw_entry_id": "http://arxiv.org/abs/2310.12345v1",
                            "raw_pdf_url": "https://arxiv.org/pdf/2310.12345v1",
                        },
                    ],
                }
            ],
        }

        rendered = generator._render_latex(context)
        self.assertIn("\\documentclass", rendered)
        self.assertIn("\\begin{document}", rendered)
        self.assertIn("\\end{document}", rendered)
        self.assertIn("September 2026", rendered)
        self.assertIn("Test Paper", rendered)
        self.assertIn("Trend analysis here.", rendered)
        self.assertIn("2310.12345", rendered)


def _latex_engine_works() -> bool:
    """Return True only if a LaTeX engine exists AND can compile a minimal document."""
    import subprocess
    import tempfile

    from arxiv_radar.pdf_generator import resolve_latex_engine

    engine = resolve_latex_engine()
    if engine is None:
        return False
    name, cmd = engine
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "probe.tex"
        tex.write_text(
            "\\documentclass{article}\\usepackage[T1]{fontenc}"
            "\\begin{document}\\textbf{probe}\\end{document}\n",
            encoding="utf-8",
        )
        args = [cmd, "probe.tex"] if name == "tectonic" else [
            cmd, "-interaction=nonstopmode", "-halt-on-error", "probe.tex"
        ]
        try:
            res = subprocess.run(args, cwd=tmp, capture_output=True, timeout=180)
        except Exception:
            return False
        return res.returncode == 0 and (Path(tmp) / "probe.pdf").exists()


@pytest.mark.integration
class TestDigestPDFGeneratorIntegration(unittest.TestCase):
    """Uçtan uca PDF üretim testi (pdflatex kurulu olmalıdır)."""

    def setUp(self):
        self.test_output_dir = Path("/tmp/test_pdf_integration")
        self.test_output_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if self.test_output_dir.exists():
            shutil.rmtree(self.test_output_dir, ignore_errors=True)

    @unittest.skipUnless(
        _latex_engine_works(),
        "No working LaTeX engine (tectonic/pdflatex); skipping integration test.",
    )
    def test_generate_pdf_end_to_end(self):
        """pdflatex kuruluysa tam bir PDF üretimi gerçekleştirir."""
        generator = DigestPDFGenerator(
            output_dir=str(self.test_output_dir),
            template_name="digest_bulletin",
        )

        papers = [
            {
                "arxiv_id": "2310.12345",
                "title": "Test Paper for Integration",
                "summary": "This is a test summary for the integration test.",
                "similarity_score": 0.85,
                "profile_name": "Test Profile",
                "primary_category": "cs.LG",
                "published": "2023-10-15",
                "entry_id": "http://arxiv.org/abs/2310.12345v1",
                "pdf_url": "https://arxiv.org/pdf/2310.12345v1",
            },
        ]
        sections = {
            "trends": "Test trend analysis.",
            "comparison": "Test comparison.",
            "critical": "Test critical pick.",
        }

        pdf_path = generator.generate(
            papers=papers,
            sections=sections,
            month_str="Ekim 2023",
            output_filename="test_integration_bulten",
        )

        self.assertTrue(pdf_path.exists())
        self.assertTrue(pdf_path.suffix == ".pdf")
        self.assertTrue(pdf_path.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
