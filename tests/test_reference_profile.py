import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from arxiv_radar.reference_profile import ReferenceProfileManager


class TestReferenceProfileManager(unittest.TestCase):
    def test_build_and_save_profile_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            emb_path = Path(tmpdir) / "sub" / "ref.npy"
            manager = ReferenceProfileManager(embedding_path=emb_path)

            mock_embedder = MagicMock()
            # 2 metin için (2, 3) boyutunda vektörler dönelim
            mock_embedder.embed_texts.return_value = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ], dtype=np.float32)

            profile = manager.build_and_save_profile(["text1", "text2"], mock_embedder)

            # Normun 1.0 (normalize) olduğunu doğrula
            self.assertAlmostEqual(float(np.linalg.norm(profile)), 1.0, places=5)
            self.assertTrue(emb_path.exists())

            # Tekrar yükleme testi
            loaded = manager.load_profile()
            self.assertIsNotNone(loaded)
            np.testing.assert_allclose(profile, loaded, rtol=1e-5)

    def test_empty_seed_texts_raises(self):
        manager = ReferenceProfileManager()
        mock_embedder = MagicMock()
        with self.assertRaises(ValueError):
            manager.build_and_save_profile([], mock_embedder)


if __name__ == "__main__":
    unittest.main()
