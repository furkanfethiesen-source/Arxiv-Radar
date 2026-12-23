"""arXiv Radar Autonomous Multi-Profile Pipeline Module.

Executes the end-to-end monitoring pipeline from `config/config.yaml`:
    1. Fetches recent papers per profile from arXiv with date-cutoff early stopping
       and deduplicates across profiles.
    2. Batch-embeds all candidate papers once via FastEmbed ONNX.
    3. Matches each profile against papers whose categories intersect the profile's
       target categories, removes already-seen papers BEFORE applying top-k, and
       resolves cross-profile conflicts by highest similarity score (Option A).
    4. Persists up to `state.history_top_n` papers per profile into `notified_history.json`
       (so weekly and monthly digests have rich coverage) and marks processed papers
       in `seen_ids.json`.
    5. Optionally sends individual per-paper Telegram alerts (when `per_paper_messages`
       is enabled or `--per-paper` is passed).

Usage:
    - Standard scan (updates state/history for weekly digest):
      `uv run arxiv-scan --send --no-per-paper`
    - Scan with per-paper Telegram alerts:
      `uv run arxiv-scan --send --per-paper`
    - Dry run:
      `uv run arxiv-scan --dry-run`
    - Single profile:
      `uv run arxiv-scan -p control_avionics --dry-run`
"""

import argparse
import logging
import os
import sys
from collections import defaultdict
from typing import Optional

from dotenv import load_dotenv

from arxiv_radar.config_loader import AppConfig, load_config
from arxiv_radar.embedder import Embedder
from arxiv_radar.fetcher import fetch_papers_for_profiles
from arxiv_radar.notifier import get_notifier
from arxiv_radar.reference_profile import ensure_profile_vector
from arxiv_radar.scorer import ScoredPaper, filter_and_rank_papers
from arxiv_radar.state import StateManager

logger = logging.getLogger("arxiv_radar.pipeline")


def run_pipeline(
    config_path: str = "config/config.yaml",
    force_send: bool = False,
    dry_run: bool = False,
    query: Optional[str] = None,
    profile_filter: Optional[str] = None,
    per_paper: Optional[bool] = None,
    days_back: Optional[int] = None,
) -> dict[str, int]:
    """Run the multi-profile arXiv scanning pipeline end to end.

    Raises RuntimeError/ValueError on configuration, credential, or delivery errors
    so CLI callers and CI workflows exit with a non-zero status code.
    """
    load_dotenv()

    cfg: AppConfig = load_config(config_path)

    observation_mode = False if force_send else cfg.scorer.observation_mode
    send_per_paper = cfg.notifier.per_paper_messages if per_paper is None else per_paper
    active_days = days_back if days_back is not None else cfg.fetcher.days_back

    # Early Telegram credential check when per-paper sending is active
    telegram_bot_token = os.getenv(cfg.notifier.telegram.bot_token_env)
    telegram_chat_id = os.getenv(cfg.notifier.telegram.chat_id_env)
    if (
        not dry_run
        and not observation_mode
        and send_per_paper
        and (not telegram_bot_token or not telegram_chat_id)
    ):
        raise RuntimeError(
            f"Missing Telegram credentials: '{cfg.notifier.telegram.bot_token_env}' "
            f"or '{cfg.notifier.telegram.chat_id_env}' is not set."
        )

    # Select active profiles
    active_profiles = cfg.profiles
    if profile_filter:
        if profile_filter in active_profiles:
            active_profiles = {profile_filter: active_profiles[profile_filter]}
            logger.info(f"Profile filter active: running only '{profile_filter}'.")
        else:
            raise ValueError(
                f"Profile not found: '{profile_filter}'. "
                f"Available profiles: {list(active_profiles.keys())}"
            )

    if not active_profiles:
        raise ValueError("No profiles defined in config.yaml.")

    target_categories = sorted(
        {cat for p in active_profiles.values() for cat in p.categories}
    ) or cfg.get_all_target_categories()

    logger.info("=== Starting arXiv Radar Multi-Profile Pipeline ===")
    logger.info(
        f"Observation Mode: {observation_mode} | Per-Paper Telegram: {send_per_paper} | "
        f"Lookback: {active_days} days"
    )
    logger.info(f"Active Profiles ({len(active_profiles)}): {list(active_profiles.keys())}")
    logger.info(f"Category Union: {target_categories}")

    # Step 1: Fetch papers per profile and deduplicate
    logger.info("Step 1/5: Fetching recent papers from arXiv API...")
    papers = fetch_papers_for_profiles(
        profiles=active_profiles,
        keywords=cfg.fetcher.keywords,
        max_results_per_profile=cfg.fetcher.max_results,
        days_back=active_days,
        delay_seconds=cfg.fetcher.delay_seconds,
        page_size=cfg.fetcher.page_size,
        max_retries=cfg.fetcher.max_retries,
        backoff_factor=cfg.fetcher.backoff_factor,
        user_agent=cfg.fetcher.user_agent,
    )

    if not papers:
        logger.info("No recent papers found matching criteria. Pipeline finished.")
        return {"fetched": 0, "matched": 0, "recorded": 0, "sent": 0}

    logger.info(f"Collected {len(papers)} unique candidate papers.")

    # Step 2: Load state store and filter out already-seen papers before embedding
    logger.info("Step 2/5: Loading state store (seen_ids & history) and filtering unseen papers...")
    state_mgr = StateManager(
        state_file_path=cfg.state.seen_ids_path,
        history_file_path=cfg.state.history_path,
    )
    unseen_papers = [p for p in papers if not state_mgr.is_seen(p.arxiv_id)]
    if not unseen_papers:
        logger.info(
            f"All {len(papers)} fetched papers have already been seen. Skipping embedding."
        )
        return {"fetched": len(papers), "matched": 0, "recorded": 0, "sent": 0}

    logger.info(
        f"Filtered to {len(unseen_papers)} unseen candidate papers "
        f"(skipped {len(papers) - len(unseen_papers)} already-seen papers)."
    )

    # Step 3: Batch embed unseen candidate papers once
    logger.info("Step 3/5: Batch-embedding unseen candidate papers...")
    embedder = Embedder(model_name=cfg.embedding.model_name, cache_dir=cfg.embedding.cache_dir)
    texts_to_embed = [f"{p.title}. {p.summary}" for p in unseen_papers]
    paper_vectors = embedder.embed_texts(texts_to_embed)

    # Step 4: Per-profile scoring, pre-top-k unseen filtering, and conflict resolution (Option A)
    logger.info("Step 4/5: Scoring profiles and resolving cross-profile conflicts...")
    candidate_matches: dict[str, dict] = {}
    history_limit = max(cfg.state.history_top_n, 1)

    for p_id, p_cfg in active_profiles.items():
        logger.info(
            f"-> Scoring profile [{p_cfg.name}] "
            f"(Threshold: {p_cfg.similarity_threshold}, Top-K: {p_cfg.top_k}, History Top-N: {history_limit})"
        )

        if query and query.strip():
            query_text = f"Represent this sentence for searching relevant passages: {query.strip()}"
            ref_vector = embedder.embed_single(query_text)
        else:
            ref_vector = ensure_profile_vector(
                embedding_path=p_cfg.embedding_path,
                seed_texts=p_cfg.seed_texts,
                embedder=embedder,
            )

        if ref_vector is None:
            logger.warning(f"Could not build reference vector for profile '{p_id}'; skipping.")
            continue

        # Match unseen papers where ANY of the paper's categories intersects the profile's categories
        profile_cat_set = set(p_cfg.categories)
        relevant_indices = [
            idx
            for idx, p in enumerate(unseen_papers)
            if (
                not profile_cat_set
                or bool(set(p.categories or [p.primary_category]) & profile_cat_set)
            )
        ]

        if not relevant_indices:
            logger.info(f"No unseen papers matching categories for profile [{p_cfg.name}].")
            continue

        sub_papers = [unseen_papers[i] for i in relevant_indices]
        sub_vectors = paper_vectors[relevant_indices]

        # Keep up to max(top_k, history_top_n) unseen papers passing threshold
        effective_limit = max(p_cfg.top_k, history_limit)
        ranked_papers = filter_and_rank_papers(
            papers=sub_papers,
            paper_vectors=sub_vectors,
            reference_vector=ref_vector,
            threshold=p_cfg.similarity_threshold,
            top_k=effective_limit,
            observation_mode=observation_mode,
        )

        for sp in ranked_papers:
            aid = sp.paper.arxiv_id
            score = sp.similarity_score
            if aid not in candidate_matches or score > candidate_matches[aid]["score"]:
                candidate_matches[aid] = {
                    "scored_paper": sp,
                    "profile_id": p_id,
                    "profile_name": p_cfg.name,
                    "top_k": p_cfg.top_k,
                    "score": score,
                }

    if not candidate_matches:
        logger.info("No new papers passed the similarity threshold for any profile.")
        return {"fetched": len(papers), "matched": 0, "recorded": 0, "sent": 0}

    papers_by_profile: dict[str, list[ScoredPaper]] = defaultdict(list)
    profile_names: dict[str, str] = {}
    profile_top_k: dict[str, int] = {}

    for item in candidate_matches.values():
        pid = item["profile_id"]
        papers_by_profile[pid].append(item["scored_paper"])
        profile_names[pid] = item["profile_name"]
        profile_top_k[pid] = item["top_k"]

    for pid in papers_by_profile:
        papers_by_profile[pid].sort(key=lambda sp: sp.similarity_score, reverse=True)
        papers_by_profile[pid] = papers_by_profile[pid][:history_limit]

    total_unique_papers = sum(len(lst) for lst in papers_by_profile.values())
    logger.info(f"Assigned {total_unique_papers} unique unseen papers across profiles.")

    if observation_mode:
        logger.info("[Observation Mode Active] No notifications sent or state written.")
        for pid, p_papers in papers_by_profile.items():
            pname = profile_names[pid]
            logger.info(f"\n--- Profile: {pname} ({len(p_papers)} papers) ---")
            for idx, sp in enumerate(p_papers[: profile_top_k[pid]], 1):
                logger.info(
                    f"  #{idx} [{sp.similarity_score * 100:.1f}%] "
                    f"[{sp.paper.primary_category}] {sp.paper.title}"
                )
        return {"fetched": len(papers), "matched": total_unique_papers, "recorded": 0, "sent": 0}

    if dry_run:
        logger.info("[Dry Run] Simulated state update and notifications (nothing written/sent).")
        for pid, p_papers in papers_by_profile.items():
            pname = profile_names[pid]
            logger.info(f"\n[Dry Run] Profile: {pname} ({len(p_papers)} papers)")
            for idx, sp in enumerate(p_papers, 1):
                logger.info(f"  #{idx} [{sp.similarity_score * 100:.1f}%] {sp.paper.title}")
        return {"fetched": len(papers), "matched": total_unique_papers, "recorded": 0, "sent": 0}

    # Step 5: Persist history/state and optionally send per-paper Telegram alerts
    recorded_count = 0
    sent_count = 0
    delivery_failed = False

    if send_per_paper:
        logger.info("Step 5/5: Delivering per-paper alerts to Telegram and updating state...")
        notifier = get_notifier(
            channel="telegram",
            telegram_bot_token=telegram_bot_token,
            telegram_chat_id=telegram_chat_id,
        )

        for pid, p_papers in papers_by_profile.items():
            pname = profile_names[pid]
            to_notify = p_papers[: profile_top_k[pid]]
            logger.info(f"[{pname}] Sending {len(to_notify)} per-paper alerts to Telegram...")

            sent_papers = notifier.send_papers(to_notify, profile_name=pname)
            sent_count += len(sent_papers)

            if sent_papers:
                state_mgr.mark_many_as_seen(sent_papers)
                state_mgr.record_notified_papers(sent_papers, profile_name=pname)
                recorded_count += len(sent_papers)

            if len(sent_papers) < len(to_notify):
                delivery_failed = True
                logger.error(
                    f"[{pname}] Partial or failed Telegram delivery: "
                    f"sent {len(sent_papers)}/{len(to_notify)} papers."
                )
            else:
                # Also archive remaining threshold-passing papers (beyond top_k) into history
                extra_for_history = p_papers[profile_top_k[pid] :]
                if extra_for_history:
                    state_mgr.mark_many_as_seen(extra_for_history)
                    state_mgr.record_notified_papers(extra_for_history, profile_name=pname)
                    recorded_count += len(extra_for_history)
    else:
        logger.info(
            "Step 5/5: Per-paper Telegram messages disabled; recording papers into state/history "
            "for the weekly & monthly report files..."
        )
        for pid, p_papers in papers_by_profile.items():
            pname = profile_names[pid]
            state_mgr.mark_many_as_seen(p_papers)
            state_mgr.record_notified_papers(p_papers, profile_name=pname)
            recorded_count += len(p_papers)

    if recorded_count > 0:
        logger.info("Saving state store and pruning expired records...")
        state_mgr.save(auto_prune=True, retention_days=cfg.state.retention_days)

    if delivery_failed:
        raise RuntimeError(
            f"Telegram per-paper delivery partially failed ({sent_count} papers delivered before error)."
        )

    logger.info(
        f"=== Pipeline Completed (recorded={recorded_count}, sent_per_paper={sent_count}) ==="
    )
    return {
        "fetched": len(papers),
        "matched": total_unique_papers,
        "recorded": recorded_count,
        "sent": sent_count,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="arXiv Radar Multi-Profile Autonomous Pipeline")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--send",
        action="store_true",
        help="Override observation_mode to persist state and enable delivery",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate without network notification or writing state to disk",
    )
    parser.add_argument(
        "-p",
        "--profile",
        type=str,
        default=None,
        help="Run only a single profile by ID (e.g., control_avionics)",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Ad-hoc natural language query (overrides profile seed texts)",
    )
    parser.add_argument(
        "-d",
        "--days",
        type=int,
        default=None,
        help="Override lookback window in days (default: config.yaml)",
    )
    per_paper_group = parser.add_mutually_exclusive_group()
    per_paper_group.add_argument(
        "--per-paper",
        dest="per_paper",
        action="store_true",
        default=None,
        help="Send individual Telegram messages per paper",
    )
    per_paper_group.add_argument(
        "--no-per-paper",
        dest="per_paper",
        action="store_false",
        default=None,
        help="Skip individual Telegram messages; record papers for digest report files",
    )
    args = parser.parse_args()

    try:
        run_pipeline(
            config_path=args.config,
            force_send=args.send,
            dry_run=args.dry_run,
            profile_filter=args.profile,
            query=args.query,
            per_paper=args.per_paper,
            days_back=args.days,
        )
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        if os.getenv("GITHUB_ACTIONS") == "true":
            print(f"::error::Pipeline failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
