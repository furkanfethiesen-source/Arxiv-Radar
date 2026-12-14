"""Semantic Text Embedder Module.

Uses ONNX Runtime via `fastembed` to generate L2-normalized dense embeddings
(default: `BAAI/bge-small-en-v1.5`, ~130 MB) without PyTorch dependencies.

Usage:
    - Standalone test: `uv run python -m arxiv_radar.embedder`
    - As a module: `from arxiv_radar.embedder import Embedder`
"""

import logging

import numpy as np
from fastembed import TextEmbedding

logger = logging.getLogger(__name__)


class Embedder:
    """Lightweight ONNX Runtime text embedder."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str = ".cache/fastembed",
    ):
        self.model_name = model_name
        self.cache_dir = cache_dir

        logger.info(f"Loading embedding model [{self.model_name}]...")

        self.model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=self.cache_dir,
        )
        self._embedding_dim: int | None = getattr(self.model, "embedding_size", None)

    def _get_embedding_dim(self) -> int:
        if self._embedding_dim is not None:
            return self._embedding_dim
        probe = np.array(list(self.model.embed(["probe"])), dtype=np.float32)
        self._embedding_dim = int(probe.shape[1]) if probe.ndim == 2 else 384
        return self._embedding_dim

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, self._get_embedding_dim()), dtype=np.float32)

        clean_texts = [" ".join(t.split()) for t in texts]

        embeddings_generator = self.model.embed(clean_texts, batch_size=batch_size)
        embeddings = np.array(list(embeddings_generator), dtype=np.float32)

        if embeddings.ndim == 2:
            self._embedding_dim = int(embeddings.shape[1])

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0.0] = 1e-12
        normalized_embeddings = embeddings / norms

        return normalized_embeddings

    def embed_single(self, text: str) -> np.ndarray:
        res = self.embed_texts([text])
        return res[0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    embedder = Embedder()
    sample_abstracts = [
        "Graph neural networks for particle track reconstruction in high energy physics detectors.",
        "A transformer-based language model for automated financial contract summarization.",
    ]

    vectors = embedder.embed_texts(sample_abstracts)
    print(f"\nVector matrix shape: {vectors.shape}")
    print(f"Norm check (should be ~1.0): {np.linalg.norm(vectors[0]):.4f}")
