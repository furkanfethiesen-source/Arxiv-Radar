"""arXiv Paper Fetcher Module.

Fetches recent preprints from the arXiv API for configured categories and optional
keywords. Performs local date cutoff filtering (`days_back`) with early stopping on
descending `submittedDate` results, normalizes titles/summaries, strips version
suffixes (`v1`, `v2`), and retries transient HTTP 429/503/504 and empty-page errors
with exponential backoff.

Usage:
    - Standalone test: `uv run python -m arxiv_radar.fetcher`
    - As a module: `from arxiv_radar.fetcher import fetch_recent_papers, Paper`
"""

import logging
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import arxiv

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "arxiv-radar/0.1.0 (autonomous research digest)"


@dataclass
class Paper:
    arxiv_id: str
    raw_id: str
    title: str
    summary: str
    published: datetime
    updated: datetime
    authors: list[str]
    pdf_url: str
    entry_id: str
    primary_category: str
    categories: list[str] = field(default_factory=list)


def strip_arxiv_version(raw_id: str) -> str:
    """Strip arXiv version suffix and URL prefix to return the canonical root ID.

    Example: 'http://arxiv.org/abs/2310.12345v2' -> '2310.12345'
    """
    match = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", raw_id)
    if match:
        return match.group(1)

    # Legacy arXiv IDs (e.g. math/0501123v1)
    match_old = re.search(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?", raw_id)
    if match_old:
        return match_old.group(1)

    return raw_id.split("/")[-1]


def _configure_user_agent(client: arxiv.Client, user_agent: str) -> None:
    """Configure User-Agent header on the underlying HTTP session if supported."""
    session = getattr(client, "_session", None)
    if session is not None and hasattr(session, "headers"):
        session.headers["User-Agent"] = user_agent


def fetch_recent_papers(
    categories: list[str],
    keywords: Optional[list[str]] = None,
    max_results: int = 1000,
    client: Optional[arxiv.Client] = None,
    days_back: int = 7,
    delay_seconds: float = 4.0,
    page_size: int = 200,
    max_retries: int = 4,
    backoff_factor: float = 2.0,
    user_agent: Optional[str] = None,
    raise_on_error: bool = True,
) -> list[Paper]:
    """Fetch recent arXiv papers for the given categories within `days_back` days.

    Stops early once papers older than `cutoff_date` are encountered (results are
    ordered by `SubmittedDate` descending). Retries transient HTTP 429/503/504 and
    `UnexpectedEmptyPageError` failures with exponential backoff.
    """
    if not categories:
        logger.warning("Category list is empty; skipping fetch.")
        return []

    cat_query = " OR ".join([f"cat:{cat.strip()}" for cat in categories if cat.strip()])
    if not cat_query:
        logger.warning("No valid categories provided; skipping fetch.")
        return []

    if keywords:
        clean_keywords = [kw.strip() for kw in keywords if kw.strip()]
        if clean_keywords:
            kw_query = " OR ".join([f'"{kw}"' for kw in clean_keywords])
            query_str = f"({cat_query}) AND ({kw_query})"
        else:
            query_str = cat_query
    else:
        query_str = cat_query

    logger.info(f"Starting arXiv query...\nQuery: {query_str}\nMax Results: {max_results}")

    actual_user_agent = user_agent or DEFAULT_USER_AGENT
    effective_page_size = min(page_size, max_results) if page_size > 0 else max_results

    if client is None:
        client = arxiv.Client(
            page_size=effective_page_size,
            delay_seconds=delay_seconds,
            num_retries=3,
        )
        _configure_user_agent(client, actual_user_agent)

    search = arxiv.Search(
        query=query_str,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    cutoff_date = datetime.now(timezone.utc) - timedelta(days=days_back)

    for attempt in range(max_retries):
        filtered_papers: list[Paper] = []
        try:
            results = client.results(search)
            for result in results:
                if result.published < cutoff_date:
                    # Results are sorted by SubmittedDate descending; no newer papers follow.
                    break

                clean_id = strip_arxiv_version(result.entry_id)
                primary_cat = result.primary_category if result.primary_category else "Unknown"
                raw_cats = getattr(result, "categories", None)
                if raw_cats:
                    paper_categories = list(raw_cats)
                else:
                    paper_categories = [primary_cat] if primary_cat != "Unknown" else []

                paper = Paper(
                    arxiv_id=clean_id,
                    raw_id=result.entry_id,
                    title=" ".join(result.title.split()),
                    summary=" ".join(result.summary.split()),
                    published=result.published,
                    updated=result.updated,
                    authors=[author.name for author in result.authors],
                    pdf_url=result.pdf_url,
                    entry_id=result.entry_id,
                    primary_category=primary_cat,
                    categories=paper_categories,
                )

                filtered_papers.append(paper)

            logger.info(f"Found {len(filtered_papers)} papers within the last {days_back} days.")
            return filtered_papers

        except arxiv.UnexpectedEmptyPageError as err:
            if filtered_papers:
                logger.warning(
                    f"arXiv returned an unexpected empty page after collecting {len(filtered_papers)} "
                    "papers. Proceeding with collected papers."
                )
                return filtered_papers

            if attempt < max_retries - 1:
                wait_time = (delay_seconds * (backoff_factor ** attempt)) + random.uniform(1.0, 3.0)
                logger.warning(
                    f"arXiv UnexpectedEmptyPageError ({err}). Attempt {attempt + 1}/{max_retries}. "
                    f"Backing off for {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
                continue

            logger.error(
                f"arXiv UnexpectedEmptyPageError persisted after {max_retries} attempts."
            )
            if raise_on_error:
                raise RuntimeError(
                    f"arXiv UnexpectedEmptyPageError persisted after {max_retries} attempts."
                ) from err
            return []

        except arxiv.HTTPError as err:
            status_code = getattr(err, "status", None)
            if status_code in (429, 503, 504):
                if filtered_papers:
                    logger.warning(
                        f"arXiv API HTTP {status_code} encountered after collecting {len(filtered_papers)} "
                        "papers. Proceeding with collected papers."
                    )
                    return filtered_papers

                if attempt < max_retries - 1:
                    wait_time = (delay_seconds * (backoff_factor ** attempt)) + random.uniform(1.0, 3.0)
                    err_msg = "Rate Limit" if status_code == 429 else "Server Overload (503/504)"
                    logger.warning(
                        f"arXiv API HTTP {status_code} ({err_msg}). Attempt {attempt + 1}/{max_retries}. "
                        f"Backing off for {wait_time:.1f}s..."
                    )
                    time.sleep(wait_time)
                    continue

                logger.error(
                    f"arXiv API HTTP {status_code}: query failed after {max_retries} attempts."
                )
                if raise_on_error:
                    raise RuntimeError(
                        f"arXiv API HTTP {status_code}: query failed after {max_retries} attempts."
                    ) from err
                return []

            logger.error(f"arXiv API HTTP {status_code} error:\n{err}", exc_info=True)
            if raise_on_error:
                raise RuntimeError(f"arXiv API HTTP {status_code} error: {err}") from err
            return []

        except Exception as e:
            logger.error(f"Unexpected error fetching papers from arXiv API:\n{e}", exc_info=True)
            if raise_on_error:
                raise RuntimeError(f"Unexpected error fetching papers from arXiv API: {e}") from e
            return []

    return []


def fetch_papers_for_profiles(
    profiles: dict,
    keywords: Optional[list[str]] = None,
    max_results_per_profile: int = 750,
    days_back: int = 7,
    delay_seconds: float = 4.0,
    page_size: int = 200,
    max_retries: int = 4,
    backoff_factor: float = 2.0,
    user_agent: Optional[str] = None,
    client: Optional[arxiv.Client] = None,
    raise_on_error: bool = True,
) -> list[Paper]:
    """Query arXiv once per profile with its own result budget and deduplicate by arxiv_id."""
    if not profiles:
        logger.warning("No active profiles provided; skipping fetch.")
        return []

    seen_ids: set[str] = set()
    all_unique_papers: list[Paper] = []
    total_raw_results = 0
    queries_run = 0

    for p_id, p_cfg in profiles.items():
        profile_categories = sorted(
            {
                cat.strip()
                for cat in getattr(p_cfg, "categories", [])
                if cat and cat.strip()
            }
        )
        if not profile_categories:
            logger.warning(f"Profile '{p_id}' has no categories configured; skipping fetch.")
            continue

        if queries_run > 0 and delay_seconds > 0:
            logger.info(
                f"Sleeping {delay_seconds:.1f}s before next profile query to respect arXiv rate limits..."
            )
            time.sleep(delay_seconds)

        logger.info(
            f"Querying arXiv for profile '{p_id}' "
            f"(Categories: {profile_categories}, max_results={max_results_per_profile}, page_size={page_size})"
        )

        fetched_papers = fetch_recent_papers(
            categories=profile_categories,
            keywords=keywords,
            max_results=max_results_per_profile,
            client=client,
            days_back=days_back,
            delay_seconds=delay_seconds,
            page_size=page_size,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            user_agent=user_agent,
            raise_on_error=raise_on_error,
        )
        queries_run += 1
        total_raw_results += len(fetched_papers)

        for paper in fetched_papers:
            if paper.arxiv_id not in seen_ids:
                seen_ids.add(paper.arxiv_id)
                all_unique_papers.append(paper)

    logger.info(
        f"Per-profile fetch complete across {queries_run} profile(s). "
        f"Collected {len(all_unique_papers)} unique papers (from {total_raw_results} raw results)."
    )
    return all_unique_papers


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample_categories = ["cs.AI", "cs.CL"]
    papers = fetch_recent_papers(categories=sample_categories, days_back=3, max_results=20)

    for idx, p in enumerate(papers[:5], start=1):
        print(f"\n[{idx}] [{p.primary_category}] {p.arxiv_id} | {p.published.strftime('%Y-%m-%d')}")
        print(f"Title: {p.title}")
        print(f"Authors: {', '.join(p.authors[:3])}...")
        print(f"PDF: {p.pdf_url}")
