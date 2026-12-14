import tempfile
import unittest
from pathlib import Path

from arxiv_radar.config_loader import AppConfig, load_config


class TestConfigLoader(unittest.TestCase):
    def test_load_default_when_missing(self):
        config = load_config("non_existent_config.yaml")
        self.assertIsInstance(config, AppConfig)
        self.assertEqual(config.fetcher.max_results, 1000)
        self.assertEqual(config.fetcher.page_size, 200)
        self.assertEqual(config.fetcher.delay_seconds, 4.0)
        self.assertEqual(config.fetcher.max_retries, 4)
        self.assertEqual(config.fetcher.backoff_factor, 2.0)
        self.assertIn("arxiv-radar", config.fetcher.user_agent)
        self.assertEqual(config.scorer.similarity_threshold, 0.65)
        self.assertEqual(config.notifier.channel, "telegram")
        self.assertFalse(config.notifier.per_paper_messages)
        self.assertEqual(config.state.history_top_n, 20)
        self.assertEqual(config.digest.provider, "groq")
        self.assertEqual(config.digest.model_name, "openai/gpt-oss-120b")
        self.assertEqual(config.digest.fallback_provider, "gemini")

    def test_load_custom_yaml_with_profiles(self):
        yaml_content = """
fetcher:
  max_results: 500
  days_back: 3
profiles:
  test_prof:
    name: "Test Profile"
    categories:
      - "cs.RO"
      - "cs.AI"
    similarity_threshold: 0.75
    top_k: 3
    embedding_path: "data/profiles/test.npy"
    seed_texts:
      - "Robotics and artificial intelligence systems."
digest:
  provider: "groq"
  model_name: "openai/gpt-oss-120b"
  max_papers: 10
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            config = load_config(temp_path)
            self.assertEqual(config.fetcher.max_results, 500)
            self.assertEqual(config.fetcher.days_back, 3)
            self.assertIn("test_prof", config.profiles)
            self.assertEqual(config.profiles["test_prof"].name, "Test Profile")
            self.assertEqual(config.profiles["test_prof"].similarity_threshold, 0.75)
            self.assertEqual(config.profiles["test_prof"].top_k, 3)
            self.assertEqual(config.get_all_target_categories(), ["cs.AI", "cs.RO"])
            self.assertEqual(config.digest.provider, "groq")
            self.assertEqual(config.digest.max_papers, 10)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_backward_compatibility_fallback(self):
        yaml_content = """
fetcher:
  categories: ["cs.CV"]
reference_profile:
  embedding_path: "data/old_reference.npy"
  seed_texts: ["Old seed"]
scorer:
  similarity_threshold: 0.70
  top_k: 4
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            config = load_config(temp_path)
            self.assertIn("default", config.profiles)
            default_p = config.profiles["default"]
            self.assertEqual(default_p.categories, ["cs.CV"])
            self.assertEqual(default_p.similarity_threshold, 0.70)
            self.assertEqual(default_p.top_k, 4)
            self.assertEqual(default_p.embedding_path, "data/old_reference.npy")
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_actual_project_config(self):
        config = load_config("config/config.yaml")
        self.assertIsInstance(config, AppConfig)
        self.assertIn("scientific_industrial_ml", config.profiles)
        self.assertIn("control_avionics", config.profiles)
        self.assertIn("cs.LG", config.get_all_target_categories())
        self.assertIn("eess.SY", config.get_all_target_categories())
        self.assertEqual(config.fetcher.max_results, 750)
        self.assertEqual(config.digest.provider, "groq")
        self.assertEqual(config.digest.model_name, "openai/gpt-oss-120b")
        self.assertEqual(config.digest.fallback_provider, "gemini")
        self.assertTrue(config.digest.pdf_enabled)


if __name__ == "__main__":
    unittest.main()
