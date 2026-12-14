"""Similarity Scorer and Filter Module.

Computes cosine similarity between L2-normalized paper embeddings and a profile
reference vector via a vectorized dot product, ranks papers by descending score,
and filters them by `similarity_threshold` and `top_k`. Observation mode skips the
threshold filter and logs score statistics for threshold calibration.

Usage:
    - Standalone test: `uv run python -m arxiv_radar.scorer`
    - As a module: `from arxiv_radar.scorer import filter_and_rank_papers, score_all_papers, ScoredPaper`
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from arxiv_radar.fetcher import Paper

logger = logging.getLogger(__name__)


@dataclass
class ScoredPaper:
    paper: Paper
    similarity_score: float


def calculate_similarity_scores(
    paper_vectors: np.ndarray,
    reference_vector: np.ndarray,
) -> np.ndarray:
    """Return cosine similarity between normalized paper vectors and the reference vector.

    paper_vectors: shape (N, D)
    reference_vector: shape (D,) or (1, D)
    Returns: shape (N,) similarity scores in [-1.0, 1.0]
    """
    if paper_vectors.size == 0:
        return np.array([], dtype=np.float32)

    ref = reference_vector.flatten()
    # For normalized vectors, dot product == cosine similarity
    scores = np.dot(paper_vectors, ref)
    return scores


def score_all_papers(
    papers: list[Paper],
    paper_vectors: np.ndarray,
    reference_vector: np.ndarray,
) -> list[ScoredPaper]:
    """Score all papers against the reference profile, sorted by descending score.

    Applies no threshold filter (base function for observation mode and analysis).
    """
    if len(papers) != len(paper_vectors):
        raise ValueError(
            f"Paper count ({len(papers)}) does not match vector count ({len(paper_vectors)})."
        )

    if not papers:
        return []

    scores = calculate_similarity_scores(paper_vectors, reference_vector)

    scored_papers = [
        ScoredPaper(paper=paper, similarity_score=float(score))
        for paper, score in zip(papers, scores)
    ]

    # Sort descending by score
    scored_papers.sort(key=lambda sp: sp.similarity_score, reverse=True)
    return scored_papers


def filter_and_rank_papers(
    papers: list[Paper],
    paper_vectors: np.ndarray,
    reference_vector: np.ndarray,
    threshold: float = 0.65,
    top_k: Optional[int] = None,
    observation_mode: bool = False,
) -> list[ScoredPaper]:
    """Score papers, optionally filter by threshold, and rank from highest to lowest.

    If `observation_mode=True`, the threshold filter is skipped: all papers are
    returned with their scores and the score distribution is logged (recommended
    for threshold calibration).
    """
    all_scored = score_all_papers(papers, paper_vectors, reference_vector)

    if not all_scored:
        return []

    if observation_mode:
        highest_score = all_scored[0].similarity_score
        lowest_score = all_scored[-1].similarity_score
        passing_count = sum(1 for sp in all_scored if sp.similarity_score >= threshold)

        logger.info(
            f"[OBSERVATION MODE] Scored {len(all_scored)} papers; threshold filter skipped. "
            f"Highest: {highest_score:.4f}, Lowest: {lowest_score:.4f}, "
            f"Passing threshold ({threshold}): {passing_count}"
        )

        selected = all_scored
    else:
        selected = [sp for sp in all_scored if sp.similarity_score >= threshold]
        logger.info(
            f"{len(selected)} of {len(papers)} papers passed the threshold ({threshold:.2f})."
        )

    if top_k is not None and top_k > 0:
        selected = selected[:top_k]

    return selected


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Mathematical sanity check and observation-mode demo
    np.random.seed(42)
    fake_papers_vec = np.random.randn(5, 384).astype(np.float32)
    fake_papers_vec /= np.linalg.norm(fake_papers_vec, axis=1, keepdims=True)

    fake_ref_vec = np.random.randn(384).astype(np.float32)
    fake_ref_vec /= np.linalg.norm(fake_ref_vec)

    test_scores = calculate_similarity_scores(fake_papers_vec, fake_ref_vec)
    print("Test kosinüs skorları:", np.round(test_scores, 4))