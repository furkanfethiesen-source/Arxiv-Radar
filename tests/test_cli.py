import io
import sys
import types
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

# Mock third-party dependencies only if running without them installed
try:
    import arxiv  # noqa: F401
except ImportError:
    sys.modules["arxiv"] = types.ModuleType("arxiv")

try:
    import numpy as np  # noqa: F401
except ImportError:
    np_mock = types.ModuleType("numpy")
    np_mock.ndarray = list
    sys.modules["numpy"] = np_mock

try:
    import fastembed  # noqa: F401
except ImportError:
    fe_mock = types.ModuleType("fastembed")
    fe_mock.TextEmbedding = MagicMock
    sys.modules["fastembed"] = fe_mock

from arxiv_radar.cli import print_paper_card
from arxiv_radar.fetcher import Paper
from arxiv_radar.scorer import ScoredPaper


class TestCLI(unittest.TestCase):
    def test_print_paper_card_output(self):
        paper = Paper(
            arxiv_id="2401.00001",
            raw_id="http://arxiv.org/abs/2401.00001v1",
            title="Sample GNN Paper",
            summary="This is a summary of the paper for testing the CLI card printer.",
            published=datetime(2024, 1, 15, tzinfo=timezone.utc),
            updated=datetime(2024, 1, 15, tzinfo=timezone.utc),
            authors=["Alice", "Bob", "Charlie", "David"],
            pdf_url="http://arxiv.org/pdf/2401.00001",
            entry_id="http://arxiv.org/abs/2401.00001",
            primary_category="cs.AI",
        )
        sp = ScoredPaper(paper=paper, similarity_score=0.785)

        captured = io.StringIO()
        with patch("sys.stdout", captured):
            print_paper_card(1, sp, show_summary=True)

        output = captured.getvalue()
        self.assertIn("#1 [cs.AI] Sample GNN Paper", output)
        self.assertIn("78.5%", output)
        self.assertIn("(0.785)", output)
        self.assertIn("ID: 2401.00001", output)
        self.assertIn("(+1 others)", output)
        self.assertIn("Abstract: This is a summary", output)


if __name__ == "__main__":
    unittest.main()
