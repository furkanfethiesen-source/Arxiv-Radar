"""Interactive Command-Line Interface (CLI - Manual Mode).

Queries arXiv interactively using configured profiles or ad-hoc natural-language
queries, scores abstracts semantically, and prints formatted paper cards to the
terminal without modifying state files or sending Telegram messages.

Usage:
    - Profile search: `uv run arxiv-radar -p scientific_industrial_ml`
    - List profiles: `uv run arxiv-radar --list-profiles`
    - Ad-hoc query: `uv run arxiv-radar -q "physics-informed neural networks"`
    - Observation mode: `uv run arxiv-radar -p control_avionics --obs -k 15`
"""

import argparse
import logging
import sys

from arxiv_radar.config_loader import load_config
from arxiv_radar.embedder import Embedder
from arxiv_radar.fetcher import fetch_recent_papers
from arxiv_radar.reference_profile import ensure_profile_vector
from arxiv_radar.scorer import ScoredPaper, filter_and_rank_papers

logger = logging.getLogger("arxiv_radar_cli")


def print_paper_card(idx: int, sp: ScoredPaper, show_summary: bool = True) -> None:
    """Print a formatted paper card to stdout."""
    paper = sp.paper
    score_pct = sp.similarity_score * 100
    cat_tag = f"[{paper.primary_category}]" if paper.primary_category else ""
    date_str = paper.published.strftime("%Y-%m-%d")
    authors_str = ", ".join(paper.authors[:3])
    if len(paper.authors) > 3:
        authors_str += f" (+{len(paper.authors) - 3} others)"

    print("-" * 80)
    print(f"#{idx} {cat_tag} {paper.title}")
    print(
        f"   Score: {score_pct:.1f}% ({sp.similarity_score:.3f}) | Date: {date_str} | ID: {paper.arxiv_id}"
    )
    print(f"   Authors: {authors_str}")
    print(f"   PDF: {paper.pdf_url}")

    if show_summary:
        clean_summary = paper.summary
        if len(clean_summary) > 280:
            clean_summary = clean_summary[:277] + "..."
        print(f"   Abstract: {clean_summary}")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="arXiv Radar CLI: Search recent arXiv preprints with semantic similarity.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-p",
        "--profile",
        type=str,
        default=None,
        help="Profile ID to use (e.g., scientific_industrial_ml, control_avionics)",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List all profiles defined in config.yaml",
    )
    parser.add_argument(
        "-c",
        "--categories",
        nargs="+",
        default=None,
        help="arXiv categories to query (defaults to selected profile)",
    )
    parser.add_argument(
        "-d",
        "--days",
        type=int,
        default=7,
        help="Number of days to look back",
    )
    parser.add_argument(
        "-m",
        "--max-results",
        type=int,
        default=500,
        help="Maximum raw papers to fetch from arXiv",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        help="Cosine similarity threshold (0.0 - 1.0)",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=None,
        help="Maximum number of top-scoring papers to display",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Ad-hoc natural language query (overrides profile reference vector)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--hide-summary",
        action="store_true",
        help="Hide abstracts for a compact list",
    )
    parser.add_argument(
        "--obs",
        action="store_true",
        help="Observation mode: bypass threshold filter and inspect raw similarity scores",
    )

    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.list_profiles:
        print("\n--- Configured Profiles ---")
        for pid, p in cfg.profiles.items():
            print(f"  * {pid}: {p.name}")
            print(f"      Categories : {p.categories}")
            print(f"      Threshold  : {p.similarity_threshold} | Top-K: {p.top_k}")
        print()
        sys.exit(0)

    profile_cfg = None
    if args.profile:
        if args.profile in cfg.profiles:
            profile_cfg = cfg.profiles[args.profile]
        else:
            print(f"\nError: Profile '{args.profile}' not found.")
            print(f"Available profiles: {list(cfg.profiles.keys())}\n")
            sys.exit(1)
    elif cfg.profiles:
        first_key = next(iter(cfg.profiles.keys()))
        profile_cfg = cfg.profiles[first_key]

    categories = args.categories
    if categories is None:
        if profile_cfg:
            categories = profile_cfg.categories
        else:
            categories = cfg.get_all_target_categories() or ["cs.AI", "cs.LG"]

    threshold = args.threshold
    if threshold is None:
        threshold = profile_cfg.similarity_threshold if profile_cfg else 0.65

    top_k = args.top_k
    if top_k is None:
        top_k = profile_cfg.top_k if profile_cfg else 10

    print(f"\n[arXiv Radar CLI] Profile: {profile_cfg.name if profile_cfg else 'General'}")
    print(f"Categories: {', '.join(categories)} | Last {args.days} days | Threshold: {threshold}")

    print("Fetching papers from arXiv API...")
    papers = fetch_recent_papers(
        categories=categories,
        days_back=args.days,
        max_results=args.max_results,
        delay_seconds=cfg.fetcher.delay_seconds,
        page_size=cfg.fetcher.page_size,
        max_retries=cfg.fetcher.max_retries,
        backoff_factor=cfg.fetcher.backoff_factor,
        user_agent=cfg.fetcher.user_agent,
    )

    if not papers:
        print("No papers matched the criteria.\n")
        sys.exit(0)

    print(f"Fetched {len(papers)} papers. Loading embedding model...")

    embedder = Embedder(model_name=cfg.embedding.model_name, cache_dir=cfg.embedding.cache_dir)

    if args.query:
        query_text = f"Represent this sentence for searching relevant passages: {args.query.strip()}"
        print(f"Embedding ad-hoc query: '{args.query.strip()}'")
        ref_vector = embedder.embed_single(query_text)
    else:
        if profile_cfg:
            ref_vector = ensure_profile_vector(
                embedding_path=profile_cfg.embedding_path,
                seed_texts=profile_cfg.seed_texts,
                embedder=embedder,
            )
        else:
            ref_vector = None

        if ref_vector is None:
            print(
                "\nError: Could not build reference vector. Specify a valid profile or '-q'.\n"
            )
            sys.exit(1)

    print("Embedding paper titles and abstracts...")
    texts_to_embed = [f"{p.title}. {p.summary}" for p in papers]
    paper_vectors = embedder.embed_texts(texts_to_embed)

    ranked_papers = filter_and_rank_papers(
        papers=papers,
        paper_vectors=paper_vectors,
        reference_vector=ref_vector,
        threshold=threshold,
        top_k=top_k,
        observation_mode=args.obs,
    )

    if not ranked_papers:
        print(f"\nNo papers passed threshold ({threshold:.2f}).")
        print("Tip: Try lowering threshold (-t 0.50) or enabling observation mode (--obs).\n")
        sys.exit(0)

    print(f"\nResults ({len(ranked_papers)} matches):")
    for idx, sp in enumerate(ranked_papers, start=1):
        print_paper_card(idx, sp, show_summary=not args.hide_summary)

    print("-" * 80 + "\n")


if __name__ == "__main__":
    main()
