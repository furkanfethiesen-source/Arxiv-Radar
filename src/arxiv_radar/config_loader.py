"""Configuration Loader and Data Models (Config Loader).

Reads `config/config.yaml` into type-safe Pydantic models covering multi-profile
monitoring, embeddings, state persistence, Telegram notifications, and weekly/monthly
LLM synthesis digests (PDF + Markdown).

Usage:
    - Validate config: `uv run python -m arxiv_radar.config_loader`
    - As a module: `from arxiv_radar.config_loader import load_config, AppConfig, ProfileConfig`
"""

import logging
from pathlib import Path
from typing import Optional, Union

import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class FetcherConfig(BaseModel):
    categories: list[str] = Field(default_factory=list)
    keywords: Optional[list[str]] = None
    max_results: int = 1000
    page_size: int = 200
    delay_seconds: float = 4.0
    days_back: int = 7
    max_retries: int = 4
    backoff_factor: float = 2.0
    user_agent: str = "arxiv-radar/0.1.0 (autonomous research digest)"


class EmbeddingConfig(BaseModel):
    model_name: str = "BAAI/bge-small-en-v1.5"
    cache_dir: str = ".cache/fastembed"


class ReferenceProfileConfig(BaseModel):
    embedding_path: str = "data/reference_embedding.npy"
    seed_texts: list[str] = Field(default_factory=list)


class ProfileConfig(BaseModel):
    name: str
    categories: list[str] = Field(default_factory=list)
    similarity_threshold: float = 0.65
    top_k: int = 5
    embedding_path: str
    seed_texts: list[str] = Field(default_factory=list)


class ScorerConfig(BaseModel):
    similarity_threshold: float = 0.65
    top_k: int = 10
    observation_mode: bool = True


class StateConfig(BaseModel):
    seen_ids_path: str = "data/seen_ids.json"
    history_path: str = "data/notified_history.json"
    retention_days: int = 90
    history_top_n: int = 20


class TelegramConfig(BaseModel):
    bot_token_env: str = "TELEGRAM_BOT_TOKEN"
    chat_id_env: str = "TELEGRAM_CHAT_ID"


class NotifierConfig(BaseModel):
    channel: str = "telegram"
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    per_paper_messages: bool = False


class PeriodDigestConfig(BaseModel):
    max_papers_per_profile: int = 8


class DigestPeriodsConfig(BaseModel):
    weekly: PeriodDigestConfig = Field(
        default_factory=lambda: PeriodDigestConfig(max_papers_per_profile=8)
    )
    monthly: PeriodDigestConfig = Field(
        default_factory=lambda: PeriodDigestConfig(max_papers_per_profile=15)
    )


class DigestConfig(BaseModel):
    enabled: bool = True
    provider: str = "groq"
    model_name: str = "openai/gpt-oss-120b"
    api_key_env: str = "GROQ_API_KEY"
    fallback_provider: Optional[str] = "gemini"
    fallback_model_name: str = "gemini-2.5-flash"
    fallback_api_key_env: str = "GEMINI_API_KEY"
    max_papers: int = 15
    days_back: int = 30
    pdf_enabled: bool = True
    pdf_output_dir: str = "output/digests"
    pdf_template: str = "digest_bulletin"
    periods: DigestPeriodsConfig = Field(default_factory=DigestPeriodsConfig)


class AppConfig(BaseModel):
    fetcher: FetcherConfig = Field(default_factory=FetcherConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)
    reference_profile: Optional[ReferenceProfileConfig] = None
    scorer: ScorerConfig = Field(default_factory=ScorerConfig)
    state: StateConfig = Field(default_factory=StateConfig)
    notifier: NotifierConfig = Field(default_factory=NotifierConfig)
    digest: DigestConfig = Field(default_factory=DigestConfig)

    @model_validator(mode="after")
    def populate_profiles_fallback(self) -> "AppConfig":
        """Create a 'default' profile when legacy `reference_profile` is used without `profiles`."""
        if not self.profiles and self.reference_profile:
            self.profiles["default"] = ProfileConfig(
                name="Default Profile",
                categories=self.fetcher.categories or ["cs.AI", "cs.LG"],
                similarity_threshold=self.scorer.similarity_threshold,
                top_k=self.scorer.top_k,
                embedding_path=self.reference_profile.embedding_path,
                seed_texts=self.reference_profile.seed_texts,
            )
        return self

    def get_all_target_categories(self) -> list[str]:
        """Return sorted unique union of all fetcher and profile categories."""
        categories_set: set[str] = set()
        if self.fetcher.categories:
            categories_set.update(self.fetcher.categories)

        for profile in self.profiles.values():
            categories_set.update(profile.categories)

        return sorted(categories_set)


def load_config(config_path: Union[str, Path] = "config/config.yaml") -> AppConfig:
    """Load and validate YAML config into an AppConfig instance.

    Falls back to defaults if the file does not exist.
    """
    path_obj = Path(config_path)

    if not path_obj.exists():
        logger.warning(
            f"Configuration file not found ({config_path}). Using default settings."
        )
        return AppConfig()

    try:
        with open(path_obj, "r", encoding="utf-8") as f:
            raw_data = yaml.safe_load(f) or {}

        config = AppConfig.model_validate(raw_data)
        logger.info(f"Configuration loaded successfully: {config_path}")
        return config

    except Exception as e:
        logger.error(f"Error parsing configuration file:\n{e}")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n--- Validating Configuration File ---")
    loaded_cfg = load_config()
    print(f"Configured Profiles : {list(loaded_cfg.profiles.keys())}")
    for p_id, p_cfg in loaded_cfg.profiles.items():
        print(
            f"  [{p_id}] {p_cfg.name} -> Categories: {p_cfg.categories} | "
            f"Threshold: {p_cfg.similarity_threshold}"
        )
    print(f"Union Categories    : {loaded_cfg.get_all_target_categories()}")
    print(
        f"Digest LLM          : {loaded_cfg.digest.provider} ({loaded_cfg.digest.model_name}) "
        f"| Fallback: {loaded_cfg.digest.fallback_provider} ({loaded_cfg.digest.fallback_model_name})"
    )
    print(f"Notification Channel: {loaded_cfg.notifier.channel}")
    print("Configuration validated successfully.\n")
