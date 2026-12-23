"""Weekly & Monthly LLM Research Digest Module.

Compiles top-scoring papers per subject profile for either:
    - `weekly`: last 7 days
    - `monthly`: previous calendar month (run on the 1st of each month)

Generates a structured English synthesis using Groq (`openai/gpt-oss-120b`) with
automatic Gemini fallback, saves BOTH a Markdown (`.md`) and a LaTeX PDF (`.pdf`)
report into `output/digests/`, and delivers the report file (PDF, falling back to
Markdown if PDF compilation fails) plus a concise TL;DR message to Telegram.

Usage:
    - Weekly report (PDF + Markdown -> Telegram):
      `uv run arxiv-digest --period weekly --pdf`
    - Monthly report (previous calendar month, PDF + Markdown -> Telegram):
      `uv run arxiv-digest --period monthly --pdf`
    - Dry run (print prompt only):
      `uv run arxiv-digest --period weekly --dry-run`
"""

import argparse
import logging
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import groq as groq_sdk
from dotenv import load_dotenv
from google import genai as genai_sdk
from google.genai import types as genai_types

from arxiv_radar.config_loader import AppConfig, load_config
from arxiv_radar.fetcher import strip_arxiv_version
from arxiv_radar.notifier import get_notifier
from arxiv_radar.state import StateManager

logger = logging.getLogger("arxiv_radar.digest")

ENGLISH_MONTHS = [
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def compute_period_window(
    period: str = "monthly",
    now: Optional[datetime] = None,
    days_override: Optional[int] = None,
) -> tuple[str, str, str, str]:
    """Compute `(start_date, end_date, period_label, file_stem)` for a report period.

    - `weekly`: rolling 7 days ending today (`YYYY-MM-DD`).
    - `monthly`: full previous calendar month (e.g., on Dec 1 -> Nov 1 .. Nov 30).
    - `days_override`: overrides start_date to `now - days_override`.
    """
    ref_now = now or datetime.now(timezone.utc)

    if days_override is not None:
        start_dt = ref_now - timedelta(days=days_override)
        start_str = start_dt.strftime("%Y-%m-%d")
        end_str = ref_now.strftime("%Y-%m-%d")
        label = f"Last {days_override} Days ({start_str} to {end_str})"
        stem = f"arxiv_radar_{period}_{ref_now.strftime('%Y_%m_%d')}"
        return start_str, end_str, label, stem

    if period == "weekly":
        # Inclusive 7-calendar-day window (e.g., Tue..Mon) so consecutive Monday runs do not overlap
        start_dt = ref_now - timedelta(days=6)
        start_str = start_dt.strftime("%Y-%m-%d")
        end_str = ref_now.strftime("%Y-%m-%d")
        iso_year, iso_week, _ = ref_now.isocalendar()
        label = f"Week {iso_week:02d}, {iso_year} ({start_str} to {end_str})"
        stem = f"arxiv_radar_weekly_{iso_year}_W{iso_week:02d}"
        return start_str, end_str, label, stem

    # Monthly: previous calendar month
    first_of_this_month = ref_now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    last_of_prev_month = first_of_this_month - timedelta(days=1)
    first_of_prev_month = last_of_prev_month.replace(day=1)

    start_str = first_of_prev_month.strftime("%Y-%m-%d")
    end_str = last_of_prev_month.strftime("%Y-%m-%d")
    month_name = ENGLISH_MONTHS[first_of_prev_month.month]
    label = f"{month_name} {first_of_prev_month.year}"
    stem = f"arxiv_radar_monthly_{first_of_prev_month.strftime('%Y_%m')}"
    return start_str, end_str, label, stem


def collect_digest_papers(
    state_mgr: StateManager,
    days_back: int = 30,
    max_papers: int = 15,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_papers_per_profile: Optional[int] = None,
    date_field: str = "notified_date",
) -> list[dict[str, Any]]:
    """Collect top-scoring papers from history for the target window.

    When `start_date` and `end_date` are provided, selects papers within that
    inclusive range using `date_field` (`notified_date` or `published`);
    otherwise uses `days_back` rolling lookback.
    """
    if start_date and end_date:
        recent = state_mgr.get_papers_between(start_date, end_date, date_field=date_field)
    else:
        recent = state_mgr.get_recent_notified_papers(days=days_back)

    if recent:
        if max_papers_per_profile is not None:
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for p in recent:
                grouped[p.get("profile_name", "General")].append(p)

            selected: list[dict[str, Any]] = []
            for prof in sorted(grouped.keys()):
                prof_sorted = sorted(
                    grouped[prof],
                    key=lambda x: x.get("similarity_score") if x.get("similarity_score") is not None else -1.0,
                    reverse=True,
                )
                selected.extend(prof_sorted[:max_papers_per_profile])
            return selected

        sorted_papers = sorted(
            recent,
            key=lambda x: x.get("similarity_score") if x.get("similarity_score") is not None else -1.0,
            reverse=True,
        )
        return sorted_papers[:max_papers]

    # Fallback: query arXiv API using seen_ids.json if history is empty
    logger.warning(
        "No records found in notified_history.json for the window. Falling back to seen_ids.json..."
    )
    if start_date and end_date:
        recent_ids = [
            aid
            for aid, date_str in state_mgr.seen_data.items()
            if start_date <= date_str <= end_date
        ]
        fallback_date = end_date
    else:
        cutoff_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
        recent_ids = [
            aid for aid, date_str in state_mgr.seen_data.items() if date_str >= cutoff_date
        ]
        fallback_date = cutoff_date

    if not recent_ids:
        logger.info("No papers found in seen_ids.json for the target window.")
        return []

    try:
        import arxiv

        client = arxiv.Client(page_size=min(len(recent_ids), 50), delay_seconds=2.0)
        search = arxiv.Search(id_list=recent_ids[:max_papers])
        fetched = []
        for result in client.results(search):
            clean_id = strip_arxiv_version(result.entry_id)
            fetched.append({
                "arxiv_id": clean_id,
                "title": " ".join(result.title.split()),
                "summary": " ".join(result.summary.split()),
                "similarity_score": None,
                "profile_name": "General Archive",
                "primary_category": result.primary_category or "Unknown",
                "published": result.published.strftime("%Y-%m-%d"),
                "notified_date": state_mgr.seen_data.get(clean_id, fallback_date),
                "entry_id": result.entry_id,
                "pdf_url": result.pdf_url,
            })
        return fetched
    except Exception as e:
        logger.error(f"arXiv API fallback query failed: {e}")
        return []


def build_digest_prompt(
    papers: list[dict[str, Any]],
    period: str = "monthly",
    period_label: str = "",
    max_abstract_chars: int = 1200,
) -> str:
    """Build a structured, hallucination-constrained English LLM prompt grouped by subject."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in papers:
        grouped[p.get("profile_name", "General")].append(p)

    paper_blocks: list[str] = []
    idx = 1
    for profile_name in sorted(grouped.keys()):
        paper_blocks.append(f"=== Subject: {profile_name} ===")
        for p in grouped[profile_name]:
            score_val = p.get("similarity_score")
            score_str = f" | Similarity: {float(score_val) * 100:.1f}%" if score_val is not None else ""
            cat_str = f" | Category: {p.get('primary_category', 'Unknown')}"
            raw_summary = str(p.get("summary") or "")
            if max_abstract_chars > 0 and len(raw_summary) > max_abstract_chars:
                summary_text = raw_summary[: max(1, max_abstract_chars - 3)].rstrip() + "..."
            else:
                summary_text = raw_summary
            block = (
                f"--- [Paper #{idx}] ---\n"
                f"Title: {p.get('title')}\n"
                f"arXiv ID: {p.get('arxiv_id')}{cat_str} | Subject: {profile_name}{score_str}\n"
                f"Abstract: {summary_text}\n"
            )
            paper_blocks.append(block)
            idx += 1

    joined_papers = "\n".join(paper_blocks)
    period_word = "weekly" if period == "weekly" else "monthly"
    period_context = f" ({period_label})" if period_label else ""

    prompt = f"""Below are the highest-relevance arXiv preprints selected for our {period_word} research digest{period_context}, grouped by subject:

{joined_papers}

Act as a senior researcher and write a concise, technically rigorous {period_word} research synthesis in English. You MUST place each section strictly between the exact tags below:

[TLDR_START]
Write 3 to 5 crisp bullet points summarizing the single most important takeaways across the subjects above (plain text, suitable for a short Telegram preview).
[TLDR_END]

[SECTION_1_START]
Organize by subject (use `### Subject Name` subheadings). Identify the dominant methodologies, architectures, mathematical formulations, and emerging technical trends across the provided papers.
[SECTION_1_END]

[SECTION_2_START]
Provide a comparative analysis highlighting complementary methods, trade-offs, or alternative approaches among the papers. You may include a compact Markdown table using plain ASCII hyphens or "vs." (avoid special Unicode arrows).
[SECTION_2_END]

[SECTION_3_START]
Select 2 to 3 standout papers for deep-dive reading (cite their exact title and arXiv ID) and explain why each matters technically.
[SECTION_3_END]

STRICT ANTI-HALLUCINATION RULE: Rely EXCLUSIVELY on the titles, arXiv IDs, categories, and abstracts explicitly provided above. Never invent papers, author names, benchmark metrics, equations, or claims not present in the source abstracts. If details are not stated in the abstract, say so explicitly.
FORMATTING RULE: Use clean standard Markdown (`###`, bold, bullet points, simple tables).
STRUCTURE RULE: Never omit, rename, or alter the `[TLDR_START]`, `[TLDR_END]`, `[SECTION_1_START]`, `[SECTION_1_END]`, `[SECTION_2_START]`, `[SECTION_2_END]`, `[SECTION_3_START]`, and `[SECTION_3_END]` tags.
"""
    return prompt.strip()


def parse_llm_sections(synthesis: str) -> dict[str, str]:
    """Extract `tldr`, `trends`, `comparison`, and `critical` sections from LLM output.

    Supports both English `[SECTION_X_START]` tags and legacy Turkish `[BÖLÜM_X_BAŞLANGIÇ]`
    tags, with heading-based fallbacks so content is never silently lost.
    """
    if not synthesis or not isinstance(synthesis, str):
        return {"tldr": "", "trends": "", "comparison": "", "critical": ""}

    sections: dict[str, str] = {
        "tldr": "",
        "trends": "",
        "comparison": "",
        "critical": "",
    }

    tldr_match = re.search(
        r"\[\s*TLDR[_\s]+START\s*\]\s*(.*?)\s*\[\s*TLDR[_\s]+END\s*\]",
        synthesis,
        re.DOTALL | re.IGNORECASE,
    )
    if tldr_match and tldr_match.group(1).strip():
        sections["tldr"] = tldr_match.group(1).strip()

    section_nums = [("1", "trends"), ("2", "comparison"), ("3", "critical")]

    # Stage 1: Exact English or Turkish start/end tag pairs
    for num, key in section_nums:
        en_pattern = (
            rf"\[\s*SECTION[_\s]+{num}[_\s]+START\s*\]\s*(.*?)\s*\[\s*SECTION[_\s]+{num}[_\s]+END\s*\]"
        )
        tr_pattern = (
            rf"\[\s*BÖLÜM[_\s]+{num}[_\s]+BAŞLANGIÇ\s*\]\s*(.*?)\s*\[\s*BÖLÜM[_\s]+{num}[_\s]+BİTİŞ\s*\]"
        )
        match = re.search(en_pattern, synthesis, re.DOTALL | re.IGNORECASE) or re.search(
            tr_pattern, synthesis, re.DOTALL | re.IGNORECASE
        )
        if match and match.group(1).strip():
            sections[key] = match.group(1).strip()

    # Stage 2: Slice by start tags if closing tags were omitted
    if not (sections["trends"] and sections["comparison"] and sections["critical"]):
        start_patterns = {
            "trends": r"\[\s*(?:SECTION|BÖLÜM)[_\s]+1[_\s]+(?:START|BAŞLANGIÇ)\s*\]",
            "comparison": r"\[\s*(?:SECTION|BÖLÜM)[_\s]+2[_\s]+(?:START|BAŞLANGIÇ)\s*\]",
            "critical": r"\[\s*(?:SECTION|BÖLÜM)[_\s]+3[_\s]+(?:START|BAŞLANGIÇ)\s*\]",
        }
        starts: dict[str, tuple[int, int]] = {}
        for key, pat in start_patterns.items():
            m = re.search(pat, synthesis, re.IGNORECASE)
            if m:
                starts[key] = (m.start(), m.end())

        if len(starts) >= 2:
            sorted_keys = sorted(starts.keys(), key=lambda k: starts[k][0])
            for idx, k in enumerate(sorted_keys):
                start_content = starts[k][1]
                end_content = (
                    starts[sorted_keys[idx + 1]][0]
                    if idx + 1 < len(sorted_keys)
                    else len(synthesis)
                )
                chunk = synthesis[start_content:end_content].strip()
                chunk = re.sub(
                    r"\[\s*(?:SECTION|BÖLÜM)[_\s]*\d*[_\s]*(?:END|BİTİŞ)\s*\]",
                    "",
                    chunk,
                    flags=re.IGNORECASE,
                ).strip()
                if chunk and not sections[k]:
                    sections[k] = chunk

    # Stage 3: Heading-based fallback (English & Turkish)
    if not (sections["trends"] and sections["comparison"] and sections["critical"]):
        heading_patterns = {
            "trends": r"(?:^|\n)(?:#+\s*)?(?:1[\.\)]\s*)?(?:Methodology\s+Trends|Aylık\s+Metodoloji\s+Eğilimleri)",
            "comparison": r"(?:^|\n)(?:#+\s*)?(?:2[\.\)]\s*)?(?:Comparative\s+Analysis|Karşılaştırmalı\s+Analiz)",
            "critical": r"(?:^|\n)(?:#+\s*)?(?:3[\.\)]\s*)?(?:Critical\s+Paper\s+(?:Picks|Selection)|Kritik\s+Makale\s+Seçimi)",
        }
        h_starts: dict[str, tuple[int, int]] = {}
        for key, pat in heading_patterns.items():
            m = re.search(pat, synthesis, re.IGNORECASE)
            if m:
                h_starts[key] = (m.start(), m.end())

        if len(h_starts) >= 2:
            sorted_h = sorted(h_starts.keys(), key=lambda k: h_starts[k][0])
            for idx, k in enumerate(sorted_h):
                start_content = h_starts[k][0]
                end_content = (
                    h_starts[sorted_h[idx + 1]][0]
                    if idx + 1 < len(sorted_h)
                    else len(synthesis)
                )
                chunk = synthesis[start_content:end_content].strip()
                chunk = re.sub(
                    r"\[\s*(?:SECTION|BÖLÜM|TLDR)[_\s]*\d*[_\s]*(?:START|END|BAŞLANGIÇ|BİTİŞ)\s*\]",
                    "",
                    chunk,
                    flags=re.IGNORECASE,
                ).strip()
                if chunk and not sections[k]:
                    sections[k] = chunk

    # Stage 4: Ultimate fallback so no output is lost
    if not (sections["trends"] or sections["comparison"] or sections["critical"]):
        logger.warning(
            "No section tags or headings detected in LLM output. Placing full output in 'trends'."
        )
        cleaned = re.sub(
            r"\[\s*(?:TLDR)[_\s]+START\s*\].*?\[\s*(?:TLDR)[_\s]+END\s*\]",
            "",
            synthesis,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()
        sections["trends"] = cleaned or synthesis.strip()

    missing = [k for k in ("trends", "comparison", "critical") if not sections[k]]
    if missing:
        logger.warning(f"Digest section parsing warning: missing sections {missing}")

    return sections


def call_llm_api(
    prompt: str,
    provider: str = "groq",
    model_name: str = "openai/gpt-oss-120b",
    api_key: Optional[str] = None,
    timeout: float = 120.0,
) -> str:
    """Call Groq or Google Gemini SDK to produce the research synthesis."""
    provider_norm = provider.lower().strip()

    if not api_key:
        raise ValueError(f"API key cannot be empty for provider '{provider.upper()}'.")

    system_prompt = (
        "You are a senior researcher in scientific machine learning, control systems, "
        "and aerospace engineering. You synthesize academic literature in clear, rigorous "
        "English without ever fabricating citations, results, or claims."
    )

    if provider_norm == "groq":
        client = groq_sdk.Groq(api_key=api_key, timeout=timeout)
        logger.info(f"Sending request to Groq SDK (Model: {model_name})...")
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                timeout=timeout,
            )
        except groq_sdk.AuthenticationError as e:
            logger.error(f"Groq authentication error: {e}")
            raise RuntimeError(f"Groq authentication error: {e}") from e
        except groq_sdk.RateLimitError as e:
            logger.error(f"Groq rate limit exceeded: {e}")
            raise RuntimeError(f"Groq rate limit exceeded: {e}") from e
        except groq_sdk.APIError as e:
            logger.error(f"Groq API error: {e}")
            raise RuntimeError(f"Groq API error: {e}") from e

        content = (
            completion.choices[0].message.content
            if completion.choices and completion.choices[0].message
            else None
        )
        if not content or not content.strip():
            raise RuntimeError("Groq returned empty or null message content.")
        return content

    if provider_norm == "gemini":
        client = genai_sdk.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(timeout=int(timeout * 1000)),
        )
        logger.info(f"Sending request to Google GenAI SDK (Model: {model_name})...")
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            )
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            raise RuntimeError(f"Gemini API error: {e}") from e

        if not response.text or not response.text.strip():
            raise RuntimeError("Gemini returned empty or null text.")
        return response.text

    raise ValueError(
        f"Unsupported LLM provider: '{provider}'. Supported options: 'groq', 'gemini'."
    )


def call_llm_with_fallback(
    prompt: str,
    provider: str,
    model_name: str,
    api_key: Optional[str],
    fallback_provider: Optional[str] = None,
    fallback_model_name: Optional[str] = None,
    fallback_api_key: Optional[str] = None,
    retry_delays: tuple[float, ...] = (5.0, 15.0),
) -> tuple[str, str, str]:
    """Call the primary LLM provider with backoff retries, then fall back to secondary provider.

    Each configured provider gets up to `max_attempts` (default 2) with backoff delays
    drawn from `retry_delays` between attempts.

    Returns `(synthesis_text, used_provider, used_model)`.
    """
    last_error: Optional[Exception] = None
    max_attempts = 2

    if api_key:
        for attempt in range(max_attempts):
            try:
                text = call_llm_api(
                    prompt=prompt,
                    provider=provider,
                    model_name=model_name,
                    api_key=api_key,
                )
                return text, provider, model_name
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Primary LLM ({provider}/{model_name}) attempt {attempt + 1}/{max_attempts} failed: {e}"
                )
                if attempt < max_attempts - 1 and attempt < len(retry_delays):
                    delay = retry_delays[attempt]
                    logger.info(f"Backing off {delay:.1f}s before retrying {provider}...")
                    time.sleep(delay)
    else:
        logger.warning(f"Primary LLM API key missing for '{provider}'; trying fallback...")

    if fallback_provider and fallback_model_name and fallback_api_key:
        logger.info(
            f"Falling back to secondary LLM provider: {fallback_provider} ({fallback_model_name})..."
        )
        for attempt in range(max_attempts):
            try:
                text = call_llm_api(
                    prompt=prompt,
                    provider=fallback_provider,
                    model_name=fallback_model_name,
                    api_key=fallback_api_key,
                )
                return text, fallback_provider, fallback_model_name
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Fallback LLM ({fallback_provider}/{fallback_model_name}) "
                    f"attempt {attempt + 1}/{max_attempts} failed: {e}"
                )
                if attempt < max_attempts - 1 and attempt < len(retry_delays):
                    delay = retry_delays[min(attempt + 1, len(retry_delays) - 1)]
                    logger.info(
                        f"Backing off {delay:.1f}s before retrying {fallback_provider}..."
                    )
                    time.sleep(delay)

    raise RuntimeError(
        f"LLM synthesis failed and no usable fallback provider was available. Last error: {last_error}"
    )


def write_markdown_report(
    papers: list[dict[str, Any]],
    sections: dict[str, str],
    period: str,
    period_label: str,
    output_dir: str,
    file_stem: str,
) -> Path:
    """Save the complete structured digest as a Markdown (`.md`) file for easy analysis."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{file_stem}.md"

    report_title = (
        "Weekly Research Bulletin" if period == "weekly" else "Monthly Research Bulletin"
    )
    gen_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scores: list[float] = []
    for p in papers:
        grouped[p.get("profile_name", "General")].append(p)
        if p.get("similarity_score") is not None:
            scores.append(float(p["similarity_score"]))

    score_range = (
        f"{min(scores) * 100:.1f}% – {max(scores) * 100:.1f}%" if scores else "N/A"
    )
    subjects_str = ", ".join(sorted(grouped.keys()))

    lines = [
        f"# arXiv Radar — {report_title}",
        f"**Period:** {period_label}  ",
        f"**Generated:** {gen_time}  ",
        f"**Total Papers:** {len(papers)} | **Subjects:** {subjects_str} | **Score Range:** {score_range}",
        "",
    ]

    if sections.get("tldr"):
        lines.extend(["## Executive TL;DR", "", sections["tldr"], ""])

    lines.extend([
        "## 1. Methodology Trends",
        "",
        sections.get("trends", "_No content generated._"),
        "",
        "## 2. Comparative Analysis",
        "",
        sections.get("comparison", "_No content generated._"),
        "",
        "## 3. Critical Paper Picks",
        "",
        sections.get("critical", "_No content generated._"),
        "",
        "## 4. Paper Catalogue by Subject",
        "",
    ])

    for prof in sorted(grouped.keys()):
        lines.append(f"### {prof}")
        lines.append("")
        for p in grouped[prof]:
            score_val = p.get("similarity_score")
            score_txt = f"{float(score_val) * 100:.1f}%" if score_val is not None else "N/A"
            aid = p.get("arxiv_id", "")
            entry_url = p.get("entry_id") or f"https://arxiv.org/abs/{aid}"
            pdf_url = p.get("pdf_url") or f"https://arxiv.org/pdf/{aid}"
            lines.extend([
                f"#### [{p.get('title', 'Untitled')}]({entry_url})",
                f"- **arXiv ID:** `{aid}` | **Category:** `{p.get('primary_category', 'Unknown')}` | "
                f"**Similarity:** {score_txt} | **Published:** {p.get('published', '')} | [PDF]({pdf_url})",
                f"- **Abstract:** {p.get('summary', '')}",
                "",
            ])

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Markdown report written: {md_path}")
    return md_path


def _build_tldr_message(
    papers: list[dict[str, Any]],
    sections: dict[str, str],
    period_label: str,
) -> str:
    """Build a concise Telegram TL;DR companion message."""
    grouped: dict[str, int] = defaultdict(int)
    for p in papers:
        grouped[p.get("profile_name", "General")] += 1

    counts_line = " | ".join(f"{prof}: {cnt}" for prof, cnt in sorted(grouped.items()))
    header_stats = f"Period: {period_label}\nPapers analyzed: {len(papers)} ({counts_line})"

    tldr = sections.get("tldr", "").strip()
    if tldr:
        return f"{header_stats}\n\nKey Takeaways:\n{tldr}"

    # Fallback if LLM omitted TLDR tags: list top 3 paper titles
    top_lines = [
        f"• [{p.get('profile_name', 'General')}] {p.get('title', '')} ({p.get('arxiv_id', '')})"
        for p in papers[:3]
    ]
    return f"{header_stats}\n\nTop Papers:\n" + "\n".join(top_lines)


def run_digest(
    config_path: str = "config/config.yaml",
    dry_run: bool = False,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    days_back: Optional[int] = None,
    generate_pdf: bool = False,
    output_dir: Optional[str] = None,
    period: str = "monthly",
) -> dict[str, Any]:
    """Run the weekly or monthly research digest end to end.

    Saves BOTH Markdown (`.md`) and PDF (`.pdf`, when enabled) to `output_dir`,
    then sends the PDF (falling back to `.md` if PDF compilation fails) plus a
    short TL;DR message to Telegram. Raises on fatal errors for non-zero CI exit.
    """
    load_dotenv()
    cfg: AppConfig = load_config(config_path)

    digest_cfg = cfg.digest
    active_provider = (provider or digest_cfg.provider).lower().strip()
    active_model = model or digest_cfg.model_name
    should_generate_pdf = generate_pdf or digest_cfg.pdf_enabled
    pdf_output_dir = output_dir or digest_cfg.pdf_output_dir

    period_norm = period.lower().strip()
    if period_norm not in ("weekly", "monthly"):
        raise ValueError(f"Unsupported period: '{period}'. Use 'weekly' or 'monthly'.")

    start_date, end_date, period_label, file_stem = compute_period_window(
        period=period_norm,
        days_override=days_back,
    )
    max_per_profile = (
        digest_cfg.periods.weekly.max_papers_per_profile
        if period_norm == "weekly"
        else digest_cfg.periods.monthly.max_papers_per_profile
    )

    primary_api_key = os.getenv(digest_cfg.api_key_env)
    fallback_api_key = (
        os.getenv(digest_cfg.fallback_api_key_env) if digest_cfg.fallback_provider else None
    )

    if not dry_run and not primary_api_key and not fallback_api_key:
        raise RuntimeError(
            f"No LLM API keys found. Set '{digest_cfg.api_key_env}' "
            f"(or fallback '{digest_cfg.fallback_api_key_env}')."
        )

    logger.info(f"=== Starting arXiv Radar {period_norm.capitalize()} Research Digest ===")
    logger.info(f"Window: {start_date} to {end_date} ({period_label})")
    logger.info(
        f"Primary LLM: {active_provider.upper()} ({active_model}) | "
        f"Fallback: {digest_cfg.fallback_provider or 'None'}"
    )
    logger.info(
        f"Max Papers/Profile: {max_per_profile} | PDF Enabled: {should_generate_pdf} | "
        f"Output Dir: {pdf_output_dir}"
    )

    # 1. Collect papers
    state_mgr = StateManager(
        state_file_path=cfg.state.seen_ids_path,
        history_file_path=cfg.state.history_path,
    )
    date_field = "published" if period_norm == "monthly" else "notified_date"
    papers = collect_digest_papers(
        state_mgr,
        days_back=days_back or digest_cfg.days_back,
        max_papers=digest_cfg.max_papers,
        start_date=start_date,
        end_date=end_date,
        max_papers_per_profile=max_per_profile,
        date_field=date_field,
    )

    if not papers:
        logger.warning(f"No papers found for window {start_date}..{end_date}. Skipping digest.")
        return {"papers": 0, "md_path": None, "pdf_path": None, "sent": False}

    logger.info(f"Selected {len(papers)} papers for synthesis.")

    # 2. Build English prompt
    prompt = build_digest_prompt(papers, period=period_norm, period_label=period_label)

    if dry_run:
        logger.info("[Dry Run] Digest prompt preview:")
        print("\n" + "=" * 80)
        print(prompt)
        print("=" * 80 + "\n")
        return {"papers": len(papers), "md_path": None, "pdf_path": None, "sent": False}

    # 3. Call LLM with automatic fallback (Groq -> Gemini)
    synthesis, used_provider, used_model = call_llm_with_fallback(
        prompt=prompt,
        provider=active_provider,
        model_name=active_model,
        api_key=primary_api_key,
        fallback_provider=digest_cfg.fallback_provider,
        fallback_model_name=digest_cfg.fallback_model_name,
        fallback_api_key=fallback_api_key,
    )
    logger.info(f"Synthesis generated via {used_provider.upper()} ({used_model}).")

    # 4. Parse sections
    sections = parse_llm_sections(synthesis)

    # 5. Always save Markdown report for easy analysis
    md_path = write_markdown_report(
        papers=papers,
        sections=sections,
        period=period_norm,
        period_label=period_label,
        output_dir=pdf_output_dir,
        file_stem=file_stem,
    )

    # 6. Build PDF report (if enabled)
    pdf_path: Optional[Path] = None
    if should_generate_pdf:
        logger.info("Building LaTeX PDF bulletin...")
        try:
            from arxiv_radar.pdf_generator import DigestPDFGenerator

            generator = DigestPDFGenerator(
                output_dir=pdf_output_dir,
                template_name=digest_cfg.pdf_template,
            )
            pdf_path = generator.generate(
                papers=papers,
                sections=sections,
                month_str=period_label,
                output_filename=file_stem,
                period=period_norm,
            )
            logger.info(f"PDF bulletin generated: {pdf_path}")
        except Exception as e:
            logger.error(f"PDF generation failed: {e}. Will fall back to Markdown file delivery.")

    # 7. Deliver file + concise TL;DR to Telegram
    report_kind = "Weekly" if period_norm == "weekly" else "Monthly"
    digest_title = f"📚 arXiv Radar {report_kind} Research Digest ({period_label})"

    telegram_bot_token = os.getenv(cfg.notifier.telegram.bot_token_env)
    telegram_chat_id = os.getenv(cfg.notifier.telegram.chat_id_env)
    notifier = get_notifier(
        channel="telegram",
        telegram_bot_token=telegram_bot_token,
        telegram_chat_id=telegram_chat_id,
    )

    file_to_send = pdf_path if (pdf_path and pdf_path.exists()) else md_path
    logger.info(f"Uploading report file to Telegram: {file_to_send.name}")
    file_sent = notifier.send_file(
        file_path=str(file_to_send),
        title=digest_title,
        message=f"Analyzed {len(papers)} papers across active subjects.",
    )
    if not file_sent:
        raise RuntimeError(f"Failed to deliver report file '{file_to_send.name}' to Telegram.")

    # Send concise TL;DR message as a quick companion summary
    tldr_text = _build_tldr_message(papers, sections, period_label)
    tldr_sent = notifier.send_digest(content=tldr_text, title=f"{digest_title} — TL;DR")
    if not tldr_sent:
        logger.warning("Report file was delivered, but the companion TL;DR message failed.")

    logger.info(f"=== {report_kind} Research Digest Delivered Successfully ===")
    return {
        "papers": len(papers),
        "md_path": str(md_path),
        "pdf_path": str(pdf_path) if pdf_path else None,
        "sent": True,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="arXiv Radar Weekly & Monthly LLM Research Digest (PDF + Markdown -> Telegram)"
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--period",
        choices=["weekly", "monthly"],
        default="monthly",
        help="Report period: 'weekly' (last 7 days) or 'monthly' (previous calendar month)",
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini"],
        default=None,
        help="Override primary LLM provider (groq or gemini)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override primary LLM model name (e.g. openai/gpt-oss-120b or gemini-2.5-flash)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Override lookback window in days (ignores calendar-month boundaries)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated LLM prompt without calling the LLM or Telegram",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Generate LaTeX PDF bulletin in addition to Markdown",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for generated .md and .pdf reports (default: output/digests)",
    )
    args = parser.parse_args()

    try:
        run_digest(
            config_path=args.config,
            dry_run=args.dry_run,
            provider=args.provider,
            model=args.model,
            days_back=args.days,
            generate_pdf=args.pdf,
            output_dir=args.output_dir,
            period=args.period,
        )
    except Exception as e:
        logger.error(f"Digest failed: {e}")
        if os.getenv("GITHUB_ACTIONS") == "true":
            print(f"::error::Digest failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
