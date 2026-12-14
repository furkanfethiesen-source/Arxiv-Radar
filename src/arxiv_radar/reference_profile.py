"""Reference Profile Manager Module.

Computes L2-normalized centroid embedding vectors from user interest `seed_texts`.
When `seed_texts` are provided, `ensure_profile_vector` always computes a fresh
centroid vector (which takes only milliseconds with ONNX fastembed) so edits to
`seed_texts` or the embedding model immediately take effect without stale `.npy`
cache issues.

Usage:
    - Standalone test: `uv run python -m arxiv_radar.reference_profile`
    - As a module: `from arxiv_radar.reference_profile import ReferenceProfileManager, ensure_profile_vector`
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

from arxiv_radar.embedder import Embedder

logger = logging.getLogger(__name__)


class ReferenceProfileManager:
    """Builds, saves, and loads reference interest embedding vectors."""

    def __init__(self, embedding_path: Union[str, Path] = "data/reference_embedding.npy"):
        self.embedding_path = Path(embedding_path)

    def build_profile(
        self,
        seed_texts: list[str],
        embedder: Embedder,
    ) -> np.ndarray:
        """Compute L2-normalized mean embedding vector from seed texts in memory."""
        if not seed_texts:
            raise ValueError("At least one seed text is required to build a reference profile.")

        vectors = embedder.embed_texts(seed_texts)
        mean_vector = np.mean(vectors, axis=0)

        norm = np.linalg.norm(mean_vector)
        if norm > 0:
            normalized_profile = mean_vector / norm
        else:
            normalized_profile = mean_vector

        return normalized_profile.astype(np.float32)

    def build_and_save_profile(
        self,
        seed_texts: list[str],
        embedder: Embedder,
    ) -> np.ndarray:
        """Compute L2-normalized mean embedding vector and persist it as `.npy`."""
        logger.info(
            f"Building reference vector from {len(seed_texts)} seed texts: {self.embedding_path}"
        )
        normalized_profile = self.build_profile(seed_texts, embedder)

        self.embedding_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embedding_path, normalized_profile)
        logger.info(f"Reference vector saved: {self.embedding_path}")

        return normalized_profile

    def load_profile(self) -> Optional[np.ndarray]:
        """Load a previously persisted reference embedding vector from disk."""
        if not self.embedding_path.exists():
            logger.warning(f"Reference vector file not found: {self.embedding_path}")
            return None

        profile = np.load(self.embedding_path)
        logger.info(f"Reference vector loaded: {self.embedding_path} (Shape: {profile.shape})")
        return profile


def ensure_profile_vector(
    embedding_path: Union[str, Path],
    seed_texts: list[str],
    embedder: Embedder,
) -> Optional[np.ndarray]:
    """Return a fresh profile vector from `seed_texts`, or fall back to disk `.npy`.

    Recomputing from `seed_texts` guarantees that changes to profile descriptions
    or the embedding model are never masked by a stale cached `.npy` file.
    """
    manager = ReferenceProfileManager(embedding_path=embedding_path)

    if seed_texts:
        return manager.build_profile(seed_texts, embedder)

    vector = manager.load_profile()
    if vector is not None:
        return vector

    logger.error(f"No seed_texts provided and no saved profile found at: {embedding_path}")
    return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    sample_seeds = [
        "Machine learning methods for detector data analysis, particle tracking, and noise filtering in scientific experiments.",
        "Deep learning approaches for high-dimensional scientific data processing, anomaly detection, and physics event reconstruction.",
    ]

    embedder_instance = Embedder()
    manager = ReferenceProfileManager("data/profiles/test_profile.npy")

    manager.build_and_save_profile(sample_seeds, embedder_instance)

    loaded_vector = manager.load_profile()
    if loaded_vector is not None:
        print(f"Loaded profile norm: {np.linalg.norm(loaded_vector):.4f}")
