import unittest
from datetime import datetime, timezone

import numpy as np

from arxiv_radar.fetcher import Paper
from arxiv_radar.scorer import (
    calculate_similarity_scores,
    filter_and_rank_papers,
    score_all_papers,
)


def _create_dummy_paper(paper_id: str, title: str) -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=paper_id,
        raw_id=f"http://arxiv.org/abs/{paper_id}v1",
        title=title,
        summary="Dummy summary",
        published=now,
        updated=now,
        authors=["Author One"],
        pdf_url=f"http://arxiv.org/pdf/{paper_id}",
        entry_id=f"http://arxiv.org/abs/{paper_id}v1",
        primary_category="cs.AI",
    )


class TestScorer(unittest.TestCase):
    def test_calculate_similarity_scores(self):
        # 2 normalize vektör: biri tam aynı, biri ortogonal
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        paper_vectors = np.vstack([v1, v2])
        scores = calculate_similarity_scores(paper_vectors, ref)

        self.assertAlmostEqual(scores[0], 1.0, places=5)
        self.assertAlmostEqual(scores[1], 0.0, places=5)

    def test_score_all_papers_ordering(self):
        p1 = _create_dummy_paper("2401.00001", "Paper Low")
        p2 = _create_dummy_paper("2401.00002", "Paper High")

        # p2 daha yüksek skora sahip olacak
        v1 = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        v2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        scored = score_all_papers([p1, p2], np.vstack([v1, v2]), ref)
        self.assertEqual(len(scored), 2)
        self.assertEqual(scored[0].paper.arxiv_id, "2401.00002")
        self.assertEqual(scored[1].paper.arxiv_id, "2401.00001")

    def test_filter_and_rank_with_threshold_and_top_k(self):
        papers = [_create_dummy_paper(f"2401.0000{i}", f"Paper {i}") for i in range(3)]
        # Skorlar sırasıyla 0.9, 0.7, 0.4 olsun
        vectors = np.array([
            [0.9, 0.0],
            [0.7, 0.0],
            [0.4, 0.0],
        ], dtype=np.float32)
        ref = np.array([1.0, 0.0], dtype=np.float32)

        # Eşik: 0.65 -> 0.9 ve 0.7 geçmeli (2 makale)
        passed = filter_and_rank_papers(papers, vectors, ref, threshold=0.65)
        self.assertEqual(len(passed), 2)
        self.assertEqual(passed[0].paper.arxiv_id, "2401.00000")
        self.assertEqual(passed[1].paper.arxiv_id, "2401.00001")

        # top_k = 1 -> sadece en yüksek skorlu (0.9) dönmeli
        passed_top1 = filter_and_rank_papers(papers, vectors, ref, threshold=0.65, top_k=1)
        self.assertEqual(len(passed_top1), 1)
        self.assertEqual(passed_top1[0].paper.arxiv_id, "2401.00000")

    def test_observation_mode(self):
        papers = [_create_dummy_paper(f"2401.0000{i}", f"Paper {i}") for i in range(3)]
        vectors = np.array([
            [0.9, 0.0],
            [0.7, 0.0],
            [0.4, 0.0],
        ], dtype=np.float32)
        ref = np.array([1.0, 0.0], dtype=np.float32)

        # Gözlem modu açıkken eşik 0.85 olsa bile 3 makale de dönmeli
        results = filter_and_rank_papers(
            papers,
            vectors,
            ref,
            threshold=0.85,
            observation_mode=True,
        )
        self.assertEqual(len(results), 3)


if __name__ == "__main__":
    unittest.main()
