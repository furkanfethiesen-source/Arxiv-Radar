# 📡 ArXiv Radar

> **Autonomous Semantic Literature Monitoring & AI Synthesis Engine**  
> Continuous discovery, multi-profile semantic scoring, duplicate suppression, and weekly/monthly English research bulletins (PDF + Markdown) delivered to Telegram — running 100% serverless on GitHub Actions.

---

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-DE5FE9.svg?logo=astral&logoColor=white)](https://github.com/astral-sh/uv)
[![Inference: FastEmbed ONNX](https://img.shields.io/badge/Embeddings-FastEmbed%20ONNX-orange.svg)](https://github.com/qdrant/fastembed)
[![CI/CD: GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-Weekly%20%26%20Monthly-2088FF.svg?logo=github-actions&logoColor=white)](.github/workflows/weekly-report.yml)
[![Notification: Telegram](https://img.shields.io/badge/Notifications-Telegram-26A5E4.svg?logo=telegram&logoColor=white)](https://core.telegram.org/bots/api)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg?logo=ruff&logoColor=white)](https://github.com/astral-sh/ruff)

---

## Table of Contents

- [Problem and Engineering Motivation](#problem-and-engineering-motivation)
  - [The arXiv Deluge](#the-arxiv-deluge)
  - [Why Existing Solutions and Naive LLM Pipelines Break](#why-existing-solutions-and-naive-llm-pipelines-break)
  - [Engineering Objectives of arXiv Radar](#engineering-objectives-of-arxiv-radar)
- [System Architecture and Data Flow](#system-architecture-and-data-flow)
  - [Execution Lifecycles](#execution-lifecycles)
- [Core Engineering Decisions (Decision Matrix)](#core-engineering-decisions-decision-matrix)
- [Target Audience](#target-audience)
- [Installation and Quick Start](#installation-and-quick-start)
  - [Prerequisites](#prerequisites)
  - [1. Clone and Install](#1-clone-and-install)
  - [2. Configure Environment Variables](#2-configure-environment-variables)
  - [3. Verify the Installation](#3-verify-the-installation)
- [Usage Scenarios (CLI \& Autonomous Pipeline)](#usage-scenarios-cli--autonomous-pipeline)
  - [CLI Quick Reference](#cli-quick-reference)
  - [Scenario 1: Interactive Terminal Exploration (CLI Mode)](#scenario-1-interactive-terminal-exploration-cli-mode)
    - [A. Run with a Pre-configured Profile](#a-run-with-a-pre-configured-profile)
    - [B. Free-form Natural Language Query](#b-free-form-natural-language-query)
    - [C. Threshold Calibration (Observation Mode)](#c-threshold-calibration-observation-mode)
    - [CLI Options Reference](#cli-options-reference)
  - [Scenario 2: Autonomous Multi-Profile Scanning (`arxiv-scan`)](#scenario-2-autonomous-multi-profile-scanning-arxiv-scan)
    - [Autonomous GitHub Actions Workflows](#autonomous-github-actions-workflows)
  - [Scenario 3: Weekly \& Monthly Executive AI Synthesis (`arxiv-digest`)](#scenario-3-weekly--monthly-executive-ai-synthesis-arxiv-digest)
    - [The Structured Output Format](#the-structured-output-format)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Problem and Engineering Motivation

### The arXiv Deluge
Every week, thousands of research preprints are submitted across high-velocity categories such as `cs.LG` (Machine Learning), `cs.AI` (Artificial Intelligence), `stat.ML`, `eess.SY` (Systems and Control), and `cs.RO` (Robotics). Researchers and engineering teams face a relentless information bottleneck:
- **Lexical Filter Fragility**: Simple keyword alerts (e.g., Google Scholar or arXiv email alerts) produce overwhelming noise or miss critical breakthroughs that express the same concept in different terminology (e.g., *Physics-Informed Neural Networks* vs. *Deep Operator Learning for Navier-Stokes equations*).
- **Context Deficit**: Keywords cannot model multi-sentence semantic interests, cross-disciplinary overlaps, or contextual nuances.
- **Alert Fatigue & Cognitive Overload**: Receiving hundreds of unstructured paper links without relevance ranking leads to notifications being ignored.

### Why Existing Solutions and Naive LLM Pipelines Break
1. **The PyTorch CI Bottleneck**: Deploying models like `bge-m3` or heavy transformer checkpoints requires full PyTorch builds (~2.2 GB), demanding 3–5 minutes just to spin up and embed 100 papers on standard 2-core GitHub Actions runners. This burns free CI minutes rapidly.
2. **State Persistence on Ephemeral Runners**: GitHub Actions environments discard all local state upon workflow completion. Committing binary databases (like SQLite) back into Git bloats repository history, produces unmergeable binary diffs, and risks database corruption on concurrent actions.
3. **Multi-Domain Alert Clashing**: Cross-domain papers (e.g., ML applied to UAV avionics) match multiple interest profiles, resulting in duplicate spam if not systematically deconflicted.
4. **LLM Hallucination in Literature Summaries**: Using off-the-shelf generative prompts to summarize papers often invents benchmarks, author claims, or methods absent from the source preprints.

### Engineering Objectives of arXiv Radar
- **Zero Operating Costs ($0/month)**: Operates entirely inside GitHub Actions free tiers without dedicated server or database hosting.
- **Microsecond ONNX Semantic Scoring**: Uses `fastembed` with `BAAI/bge-small-en-v1.5` (~130 MB, 384 dimensions) for ultra-fast, CPU-optimized batch embedding without PyTorch.
- **Deterministic Deduplication & Clean State**: Version-agnostic ID extraction (`strip_arxiv_version`) combined with Git-friendly, diff-clean JSON state stores (`seen_ids.json` and `notified_history.json`) and automated temporal pruning.
- **Conflict-Resolved Multi-Profile Routing**: Simultaneously monitors disparate research tracks and routes multi-matching preprints to their highest-scoring profile.
- **Grounded Executive Synthesis**: Low-temperature, hallucination-constrained weekly and monthly English research briefs (saved as both `.pdf` and `.md`) delivered directly to Telegram via Groq (`openai/gpt-oss-120b`) with automatic Google Gemini fallback.

---

## System Architecture and Data Flow

The platform follows a modular, feed-forward pipeline where core analytical primitives are shared seamlessly between the automated cron scanner and the ad-hoc interactive CLI.

```
                              ┌───────────────────────────┐
                              │     config/config.yaml    │
                              └─────────────┬─────────────┘
                                            │
                                            ▼
                              ┌───────────────────────────┐
                              │  Pydantic Config Loader   │
                              └─────────────┬─────────────┘
                                            │
                                            ▼
                              ┌───────────────────────────┐
                              │    arXiv API Fetcher      │ ◄─── Wide category union query +
                              │      (fetcher.py)         │      local date cutoff filtering
                              └─────────────┬─────────────┘
                                            │  List[Paper]
                                            ▼
                              ┌───────────────────────────┐
                              │   FastEmbed ONNX Engine   │ ◄─── BAAI/bge-small-en-v1.5
                              │       (embedder.py)       │      Batch L2-normalized 384-d vectors
                              └─────────────┬─────────────┘
                                            │  (N, 384) Matrix
                                            ▼
   ┌───────────────────────┐  ┌───────────────────────────┐
   │ Reference Profile Mgr │─►│  Cosine Scorer & Filter   │
   │ (.npy profile cache)  │  │       (scorer.py)         │
   └───────────────────────┘  └─────────────┬─────────────┘
                                            │
                                            ▼
                              ┌───────────────────────────┐
                              │ Multi-Profile Deconflict  │ ◄─── Option A: Assign winner by
                              │       (pipeline.py)       │      highest similarity score
                              └─────────────┬─────────────┘
                                            │
                                            ▼
                              ┌───────────────────────────┐
                              │ State Store & Dedup Check │ ◄─── O(1) seen_ids.json lookup +
                              │        (state.py)         │      notified_history.json logging
                              └─────────────┬─────────────┘
                                            │  Unseen High-Relevance Papers
                                            ▼
                              ┌─────────────────────────────┐
                              │    Telegram Bot Notifier    │
                              │ (PDF/MD Reports + TL;DR)    │
                              └─────────────┬───────────────┘
                                            │
                                            ▼ (Weekly & Monthly Cron)
                              ┌─────────────────────────────┐
                              │  Weekly / Monthly Digest    │ ◄─── Groq / Gemini SDK
                              │        (digest.py)          │      Strict zero-hallucination prompt
                              └─────────────────────────────┘
```

### Execution Lifecycles

| Mode | Trigger | State Persistence | Notification Dispatch | Target |
| :--- | :--- | :--- | :--- | :--- |
| **Autonomous Pipeline** | GitHub Actions Cron / Manual Dispatch | Reads & writes `seen_ids.json`, auto-prunes records $> 90$ days | Records top matches (optional per-paper Telegram alerts) | Production Channels |
| **Interactive CLI** | Local terminal command (`arxiv-radar`) | **Isolated (Read-only)**; never touches state files | Formatted terminal rich cards | Developer Screen |
| **Weekly & Monthly Digest** | GitHub Actions (Mondays & 1st of month) or CLI | Reads `notified_history.json` (top $K$ papers per profile) | Delivers PDF/Markdown bulletin + TL;DR to Telegram | Executive Review |

---

## Core Engineering Decisions (Decision Matrix)

| Architectural Axis | Selected Approach | Alternative Rejected | Engineering Trade-off & Justification |
| :--- | :--- | :--- | :--- |
| **Embedding Engine** | **FastEmbed (ONNX Runtime)** with `BAAI/bge-small-en-v1.5` (~130 MB) | Full PyTorch + `sentence-transformers` (`bge-m3`, ~2.2 GB) | **60–75% reduction in CI execution time**. PyTorch is an excessively heavy dependency for processing 100–200 abstracts per week on standard 2-core CPU runners. `bge-small-en-v1.5` produces high-fidelity 384-dimensional unit vectors with negligible memory overhead. |
| **State Storage** | **Flat JSON files** (`seen_ids.json` & `notified_history.json`) | SQLite database file committed to Git | **Git history health and merge safety**. Committing binary SQLite files introduces repo bloat, unreadable Git diffs, and catastrophic merge conflict corruption. Plain JSON is diff-friendly, human-auditable, and provides $O(1)$ key lookup. |
| **Conflict Resolution** | **Option A: Highest Score Assignment** | Option B: Multi-Channel Broadcast / Duplicate Fanout | **Eliminates notification spam**. Interdisciplinary preprints spanning both `scientific_industrial_ml` and `control_avionics` are assigned exclusively to the profile with the higher similarity score. |
| **arXiv Fetch Strategy** | **Wide category search + Local Python date filtering** | Strict arXiv query syntax (`submittedDate:[start TO end]`) | **Resilience against indexing latency**. arXiv search indices exhibit unpredictable ingest delays (up to several hours). Local filtering against `paper.published >= cutoff_date` provides a temporal buffer and handles missed cron runs gracefully. |
| **Deduplication Key** | **Version-agnostic arXiv ID** (`2310.12345`) | Raw full entry ID (`.../2310.12345v2`) | **Guards against revision spam**. When authors submit revised versions (`v2`, `v3`), users are not bombarded with repeat notifications for papers already consumed. |
| **Notification Engine** | **Direct REST Webhooks / Bot API** with exponential backoff | Heavy messaging queues (RabbitMQ / Celery / Kafka) | **Serverless simplicity**. Direct HTTP POST calls require zero daemon processes. Built-in inspection of HTTP `429` and `Retry-After` headers guarantees robust delivery within rate limits. |
| **LLM Digest Engine** | **Direct REST calls** (Groq / Gemini) with low temperature | Heavy orchestration frameworks (LangChain / LlamaIndex) | **Zero dependency bloat**. Plain HTTP POST calls with structured, low-temperature ($T=0.2$) prompts strictly prevent hallucinations without dozens of transitive dependencies. |

---

## Target Audience

- **AI & ML Researchers**: Keeping pace with foundational architectures, surrogate modeling, and PINNs without drowning in unrelated domain noise.
- **Control & Aerospace Engineers**: Monitoring state estimation, UAV navigation, telemetry, and robust adaptive control preprints across `eess.SY` and `cs.RO`.
- **R&D Engineering Teams**: Requiring an automated, zero-maintenance research radar delivered directly to Telegram.
- **Independent Scholars**: Seeking a lightweight, local CLI tool to query recent literature semantically using natural language queries.

---

## Installation and Quick Start

### Prerequisites
- Python `3.10` or higher (Python `3.11` recommended)
- [`uv`](https://github.com/astral-sh/uv) (Extremely fast Python package installer and resolver)

### 1. Clone and Install

```bash
# Clone the repository
git clone https://github.com/furkanfethiesen-source/arxiv-radar.git
cd arxiv-radar

# Create virtual environment and synchronize dependencies using uv
uv sync
```

*(Alternatively, with standard pip: `pip install -e .`)*

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and configure your notification and LLM credentials:

```bash
cp .env.example .env
```

Edit `.env`:
```ini
# --- Telegram Delivery (Required) ---
TELEGRAM_BOT_TOKEN="123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ"
TELEGRAM_CHAT_ID="your_telegram_chat_or_channel_id"

# --- Synthesis LLM (Primary + Automatic Fallback) ---
# Primary: Groq API (openai/gpt-oss-120b)
GROQ_API_KEY="gsk_your_groq_api_key"

# Fallback: Google Gemini API (gemini-2.5-flash)
GEMINI_API_KEY="AIzaSy_your_gemini_api_key"
```

### 3. Verify the Installation

```bash
# Verify configuration and list defined profiles
uv run arxiv-radar --list-profiles
```

---

## Usage Scenarios (CLI & Autonomous Pipeline)

### CLI Quick Reference

Look here first to see which command does what:

| Command | What It Does | Modifies State? | Sends to Telegram? |
| :--- | :--- | :---: | :---: |
| `uv run arxiv-radar --list-profiles` | List all research subject profiles defined in `config/config.yaml`. | No | No |
| `uv run arxiv-radar -p scientific_industrial_ml -d 7` | Search the last 7 days for a specific profile and print ranked papers in the terminal. | No | No |
| `uv run arxiv-radar -q "physics-informed neural networks" -d 10 -k 5` | Run an ad-hoc semantic search using any free-form English query. | No | No |
| `uv run arxiv-radar -p control_avionics --obs -k 15` | **Observation mode**: inspect raw similarity scores without threshold filtering. | No | No |
| `uv run arxiv-scan --dry-run` | Simulate the full multi-profile scan without writing state or sending messages. | No | No |
| `uv run arxiv-scan --send --no-per-paper` | Run the weekly scan, deduplicate papers, and save top matches to `data/notified_history.json` (ready for the digest file). | Yes | No |
| `uv run arxiv-scan --send --per-paper` | Run the scan, update state, **and** send individual Telegram cards per paper. | Yes | Yes |
| `uv run arxiv-digest --period weekly --dry-run` | Preview the weekly LLM synthesis prompt without calling any API. | No | No |
| `uv run arxiv-digest --period weekly --pdf` | Generate the **Weekly** English report (saves both `.pdf` & `.md` in `output/digests/`) and send the file + TL;DR to Telegram. | No | Yes |
| `uv run arxiv-digest --period monthly --pdf` | Generate the **Monthly** English report covering the **previous calendar month** (`.pdf` & `.md`) and send the file + TL;DR to Telegram. | No | Yes |
| `uv run arxiv-digest --period weekly --provider gemini --model gemini-2.5-flash --pdf` | Force a specific LLM provider/model instead of the default Groq (`openai/gpt-oss-120b`) + Gemini fallback. | No | Yes |
| `uv run python -m arxiv_radar.config_loader` | Validate `config/config.yaml` syntax and display resolved settings. | No | No |
| `uv run pytest -q` | Run the full unit test suite. | No | No |

---

### Scenario 1: Interactive Terminal Exploration (CLI Mode)

The interactive CLI (`arxiv-radar`) allows ad-hoc exploration directly in your terminal. It operates in **read-only mode**, meaning it will **never modify `seen_ids.json` or dispatch external notifications**.

#### A. Run with a Pre-configured Profile
Search arXiv against your profile's reference embedding:
```bash
# Search the last 7 days for the Scientific and Industrial ML profile
uv run arxiv-radar -p scientific_industrial_ml -d 7

# Search Control & Avionics with a custom score threshold (0.70)
uv run arxiv-radar -p control_avionics -t 0.70 -k 5
```

#### B. Free-form Natural Language Query
Search for concepts on-the-fly without defining a profile in `config.yaml`:
```bash
uv run arxiv-radar -q "reinforcement learning for quadrotor attitude control under wind turbulence" -d 10 -k 5
```

#### C. Threshold Calibration (Observation Mode)
Inspect all retrieved papers and their similarity scores without applying threshold cuts:
```bash
uv run arxiv-radar -p scientific_industrial_ml --obs -k 15
```

#### CLI Options Reference

| Flag | Long Flag | Description | Default |
| :--- | :--- | :--- | :--- |
| `-p` | `--profile` | Profile identifier defined in `config.yaml` | First profile |
| | `--list-profiles` | List all available profiles and exit | - |
| `-q` | `--query` | Ad-hoc natural language search string | None (Uses profile vector) |
| `-c` | `--categories` | Override target arXiv categories (`-c cs.AI cs.LG`) | Profile categories |
| `-d` | `--days` | Number of past days to search back | `7` |
| `-m` | `--max-results` | Maximum raw papers fetched from arXiv | `100` |
| `-t` | `--threshold` | Minimum cosine similarity threshold ($0.0 - 1.0$) | Profile threshold (`0.65`) |
| `-k` | `--top-k` | Maximum number of ranked papers to display | Profile top-k (`5`) |
| | `--obs` | **Observation Mode**: Disables threshold filter; outputs all scores | `False` |
| | `--hide-summary` | Displays a compact list without abstract paragraphs | `False` |
| | `--config` | Path to custom YAML configuration file | `config/config.yaml` |

---

### Scenario 2: Autonomous Multi-Profile Scanning (`arxiv-scan`)

The autonomous scanner (`arxiv-scan` or `python -m arxiv_radar.pipeline`) fetches up to 3,000 papers per profile with early date-cutoff stopping, removes already-seen papers before ranking, resolves cross-profile conflicts, and archives the top matches into `data/notified_history.json` for the weekly and monthly digests.

```bash
# Dry-run simulation (scores papers, logs results, writes no state, sends no messages)
uv run arxiv-scan --dry-run

# Standard weekly scan: updates seen_ids.json & notified_history.json (no per-paper spam)
uv run arxiv-scan --send --no-per-paper

# Scan and also send individual per-paper cards to Telegram
uv run arxiv-scan --send --per-paper

# Run only a specific profile
uv run arxiv-scan --profile control_avionics --send --no-per-paper
```

#### Autonomous GitHub Actions Workflows
Automation is split into three clean workflow files under `.github/workflows/`:
- **[`weekly-report.yml`](.github/workflows/weekly-report.yml)**: Runs every **Monday at 06:00 UTC** (`09:00 Europe/Istanbul`). Scans the last 7 days, updates state/history, builds the weekly English `.pdf` + `.md` bulletin, and sends the report file + TL;DR to Telegram.
- **[`monthly-report.yml`](.github/workflows/monthly-report.yml)**: Runs on the **1st of every month at 06:30 UTC** (`09:30 Europe/Istanbul`). Synthesizes all archived papers from the **previous calendar month** into a monthly `.pdf` + `.md` bulletin and sends it to Telegram.
- **[`_report.yml`](.github/workflows/_report.yml)**: Shared reusable workflow featuring:
  - **Concurrency locking** (`arxiv-radar-state`) and `git pull --rebase` to prevent push collisions.
  - **Tectonic** LaTeX engine + FastEmbed model caching for fast CI builds.
  - **Dual Artifacts**: Uploads both `.pdf` and `.md` reports as GitHub Actions artifacts (90-day retention).
  - **60-Day Heartbeat**: Updates `data/last_run.txt` so GitHub never auto-disables scheduled crons.
  - **Failure Alerts**: Sends a Telegram alert with a direct link to the failed run if any step fails.

**Required GitHub Repository Secrets** (`Settings → Secrets and variables → Actions`):
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`
- `GROQ_API_KEY`
- `GEMINI_API_KEY` *(used automatically if Groq fails or hits rate limits)*

---

### Scenario 3: Weekly & Monthly Executive AI Synthesis (`arxiv-digest`)

The digest generator compiles the highest-ranked papers per subject profile for either the last 7 days (`--period weekly`) or the previous calendar month (`--period monthly`), synthesizes an English report via Groq (`openai/gpt-oss-120b`) with automatic Gemini fallback (`gemini-2.5-flash`), saves **both `.md` and `.pdf`** in `output/digests/`, and uploads the PDF (or `.md` fallback) plus a concise TL;DR to Telegram.

```bash
# Preview the weekly prompt locally (Dry Run)
uv run arxiv-digest --period weekly --dry-run

# Generate & send the weekly English bulletin (PDF + Markdown)
uv run arxiv-digest --period weekly --pdf

# Generate & send the monthly English bulletin (previous calendar month, PDF + Markdown)
uv run arxiv-digest --period monthly --pdf

# Force Gemini instead of default Groq + Gemini fallback
uv run arxiv-digest --period monthly --provider gemini --model gemini-2.5-flash --pdf
```

#### The Structured Output Format
Each report (both `.pdf` and `.md`) is organized into:
1. **Executive TL;DR**: 3–5 crisp takeaways (also sent as a short companion Telegram message).
2. **Methodology Trends**: Dominant architectures, mathematical methods, and trends grouped by subject.
3. **Comparative Analysis**: Complementary approaches, trade-offs, and summary tables.
4. **Critical Paper Picks**: 2–3 standout papers recommended for deep-dive reading.
5. **Paper Catalogue by Subject**: Full per-subject listing with arXiv links, scores, and abstracts.

---

## Known Limitations

1. **arXiv API Ingestion Lag**: New submissions may take 4–8 hours to index in arXiv search. The fetcher mitigates this by fetching recent papers using descending sort and filtering against local timestamps.
2. **Abstract-Level Semantic Depth**: Embeddings are computed strictly on `f"{paper.title}. {paper.summary}"`. Mathematical theorems or experimental benchmarks buried in the PDF body are not represented in the vector score.
3. **Rate Limits & API Etiquette**: arXiv enforces a strict policy of no more than 1 request per 3 seconds. The fetcher strictly enforces `delay_seconds: 3.0` and 3 automatic retries with exponential backoff.
4. **Git State Concurrency**: Mitigated via GitHub Actions concurrency group (`arxiv-radar-state`) and `git pull --rebase`, though external parallel runs pushing simultaneously can still conflict.

---

## License

This project is licensed under the [MIT License](LICENSE).
