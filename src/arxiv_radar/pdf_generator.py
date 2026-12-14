"""LaTeX PDF Bulletin Generator Module.

Renders weekly and monthly research bulletins from Jinja2 LaTeX templates and
compiles them into publication-quality PDFs using Tectonic (preferred) or pdflatex.

Usage:
    - As a module: `from arxiv_radar.pdf_generator import DigestPDFGenerator`
    - Standalone test: `uv run python -m arxiv_radar.pdf_generator`
"""

import logging
import os
import re
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import jinja2

logger = logging.getLogger("arxiv_radar.pdf_generator")


def resolve_pdflatex_command() -> Optional[str]:
    """Locate `pdflatex` in PATH or common macOS/Linux TeX directories."""
    cmd = shutil.which("pdflatex")
    if cmd:
        return cmd

    known_paths = [
        "/Library/TeX/texbin/pdflatex",
        "/usr/local/bin/pdflatex",
        "/opt/homebrew/bin/pdflatex",
        "/usr/bin/pdflatex",
    ]
    for p in known_paths:
        path_obj = Path(p)
        if path_obj.is_file() and os.access(p, os.X_OK):
            parent_dir = str(path_obj.parent)
            current_path = os.environ.get("PATH", "")
            if parent_dir not in current_path.split(os.pathsep):
                os.environ["PATH"] = f"{parent_dir}{os.pathsep}{current_path}"
                logger.info(f"Detected pdflatex and added to PATH: {parent_dir}")
            return p

    return None


def resolve_tectonic_command() -> Optional[str]:
    """Locate `tectonic` in PATH or common installation locations."""
    cmd = shutil.which("tectonic")
    if cmd:
        return cmd

    known_paths = [
        "/usr/local/bin/tectonic",
        "/opt/homebrew/bin/tectonic",
        str(Path.home() / ".cargo" / "bin" / "tectonic"),
    ]
    for p in known_paths:
        path_obj = Path(p)
        if path_obj.is_file() and os.access(p, os.X_OK):
            return p

    return None


def resolve_latex_engine() -> Optional[tuple[str, str]]:
    """Return `(engine_name, executable_path)`, preferring Tectonic over pdflatex."""
    tectonic_cmd = resolve_tectonic_command()
    if tectonic_cmd:
        return ("tectonic", tectonic_cmd)

    pdflatex_cmd = resolve_pdflatex_command()
    if pdflatex_cmd:
        return ("pdflatex", pdflatex_cmd)

    return None


def verify_latex_installation() -> bool:
    """Return True if either `tectonic` or `pdflatex` is available."""
    engine = resolve_latex_engine()
    if engine is None:
        logger.error(
            "Neither tectonic nor pdflatex was found. Install Tectonic or TeX Live to build PDFs."
        )
        return False
    return True


def normalize_unicode_and_symbols(text: str) -> str:
    r"""Normalize common Unicode symbols, arrows, dashes, and quotes for LaTeX."""
    if not isinstance(text, str):
        return str(text)

    math_symbol_map = {
        "↔": "\x02LEFTRIGHTARROW\x02",
        "⇄": "\x02RIGHTLEFTHARPOONS\x02",
        "⇆": "\x02LEFTRIGHTHARPOONS\x02",
        "→": "\x02RIGHTARROW\x02",
        "←": "\x02LEFTARROW\x02",
        "⇒": "\x02DOUBLERIGHTARROW\x02",
        "⇐": "\x02DOUBLELEFTARROW\x02",
        "⇔": "\x02DOUBLELEFTRIGHTARROW\x02",
        "↑": "\x02UPARROW\x02",
        "↓": "\x02DOWNARROW\x02",
        "↗": "\x02NEARROW\x02",
        "↘": "\x02SEARROW\x02",
        "≤": "\x02LEQ\x02",
        "≥": "\x02GEQ\x02",
        "≠": "\x02NEQ\x02",
        "≈": "\x02APPROX\x02",
        "×": "\x02TIMES\x02",
        "÷": "\x02DIV\x02",
        "\u00b1": "\x02PM\x02",
        "\u2022": "\x02BULLET\x02",
    }
    for char, token in math_symbol_map.items():
        text = text.replace(char, token)

    unicode_replacements = {
        "\u202f": " ",
        "\u00a0": " ",
        "\u200b": "",
        "\u2011": "-",
        "\u2010": "-",
        "\u2012": "--",
        "\u2013": "--",
        "\u2014": "---",
        "\u2015": "---",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2026": "...",
        "\u2212": "-",
    }
    for uchar, ascii_rep in unicode_replacements.items():
        text = text.replace(uchar, ascii_rep)

    return text


def restore_math_and_symbol_tokens(text: str) -> str:
    """Restore tokenized math/symbol placeholders into LaTeX math commands."""
    token_map = {
        "\x02LEFTRIGHTARROW\x02": r" $\leftrightarrow$ ",
        "\x02RIGHTLEFTHARPOONS\x02": r" $\rightleftarrows$ ",
        "\x02LEFTRIGHTHARPOONS\x02": r" $\leftrightarrows$ ",
        "\x02RIGHTARROW\x02": r" $\rightarrow$ ",
        "\x02LEFTARROW\x02": r" $\leftarrow$ ",
        "\x02DOUBLERIGHTARROW\x02": r" $\Rightarrow$ ",
        "\x02DOUBLELEFTARROW\x02": r" $\Leftarrow$ ",
        "\x02DOUBLELEFTRIGHTARROW\x02": r" $\Leftrightarrow$ ",
        "\x02UPARROW\x02": r" $\uparrow$ ",
        "\x02DOWNARROW\x02": r" $\downarrow$ ",
        "\x02NEARROW\x02": r" $\nearrow$ ",
        "\x02SEARROW\x02": r" $\searrow$ ",
        "\x02LEQ\x02": r" $\le$ ",
        "\x02GEQ\x02": r" $\ge$ ",
        "\x02NEQ\x02": r" $\ne$ ",
        "\x02APPROX\x02": r" $\approx$ ",
        "\x02TIMES\x02": r" $\times$ ",
        "\x02DIV\x02": r" $\div$ ",
        "\x02PM\x02": r" $\pm$ ",
        "\x02BULLET\x02": r"\textbullet{} ",
    }
    for token, latex_cmd in token_map.items():
        text = text.replace(token, latex_cmd)
    return text


def _markdown_table_to_latex(text: str) -> str:
    """Convert Markdown pipe tables to LaTeX `tabularx` environments."""

    def parse_row(row_str: str) -> list[str]:
        inner = row_str.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        return [cell.strip() for cell in inner.split("|")]

    def latex_escape_cell(cell: str) -> str:
        cell = normalize_unicode_and_symbols(cell)
        cell = re.sub(r"<br\s*/?>", "\x02BRTOKEN\x02", cell, flags=re.IGNORECASE)
        cell = cell.replace("\x00BR\x00", "\x02BRTOKEN\x02")

        cell = re.sub(
            r"\*\*(.*?)\*\*",
            lambda m: f"\x00BOLD\x00{m.group(1)}\x00END\x00",
            cell,
        )
        cell = re.sub(
            r"\*(.*?)\*",
            lambda m: f"\x00ITALIC\x00{m.group(1)}\x00END\x00",
            cell,
        )
        for ch, rep in [
            ("\\", "\\textbackslash{}"),
            ("&", "\\&"),
            ("%", "\\%"),
            ("$", "\\$"),
            ("#", "\\#"),
            ("_", "\\_"),
            ("{", "\\{"),
            ("}", "\\}"),
            ("~", "\\textasciitilde{}"),
            ("^", "\\textasciicircum{}"),
        ]:
            cell = cell.replace(ch, rep)

        cell = re.sub(
            r"\x00BOLD\x00(.*?)\x00END\x00",
            lambda m: f"\\textbf{{{m.group(1)}}}",
            cell,
        )
        cell = re.sub(
            r"\x00ITALIC\x00(.*?)\x00END\x00",
            lambda m: f"\\textit{{{m.group(1)}}}",
            cell,
        )
        cell = cell.replace("\x02BRTOKEN\x02", "\\\\\n")
        cell = restore_math_and_symbol_tokens(cell)
        return cell

    lines = text.split("\n")
    result_lines: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2:
            table_lines = [line]
            j = i + 1
            while j < len(lines):
                s = lines[j].strip()
                if s.startswith("|") and s.endswith("|") and len(s) > 2:
                    table_lines.append(lines[j])
                    j += 1
                else:
                    break

            if len(table_lines) >= 2:
                sep_line = table_lines[1].strip()
                is_header_table = bool(re.match(r"^\|[\s\-\|:]+\|$", sep_line))

                if is_header_table:
                    header_row = table_lines[0]
                    data_rows = table_lines[2:]
                else:
                    header_row = None
                    data_rows = table_lines

                sample_row = header_row if header_row else data_rows[0]
                num_cols = len(parse_row(sample_row))
                col_spec = "|" + "|".join(["X"] * num_cols) + "|"

                latex_table_lines = [
                    "",
                    "\\begin{center}",
                    f"\\begin{{tabularx}}{{\\linewidth}}{{{col_spec}}}",
                    "\\hline",
                ]

                if header_row:
                    cells = parse_row(header_row)
                    escaped = [f"\\textbf{{{latex_escape_cell(c)}}}" for c in cells]
                    latex_table_lines.append(" & ".join(escaped) + " \\\\")
                    latex_table_lines.append("\\hline\\hline")

                for row in data_rows:
                    cells = parse_row(row)
                    # Pad or trim cells so column count always matches col_spec
                    if len(cells) < num_cols:
                        cells.extend([""] * (num_cols - len(cells)))
                    elif len(cells) > num_cols:
                        cells = cells[:num_cols]
                    escaped = [latex_escape_cell(c) for c in cells]
                    latex_table_lines.append(" & ".join(escaped) + " \\\\")
                    latex_table_lines.append("\\hline")

                latex_table_lines += ["\\end{tabularx}", "\\end{center}", ""]
                result_lines.extend(latex_table_lines)
                i = j
                continue

        result_lines.append(line)
        i += 1

    return "\n".join(result_lines)


def _extract_tables_as_placeholders(text: str) -> tuple[str, dict[str, str]]:
    """Extract Markdown pipe tables and replace them with safe placeholder tokens."""
    table_store: dict[str, str] = {}
    lines = text.split("\n")
    result_lines: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2:
            table_lines = [line]
            j = i + 1
            while j < len(lines):
                s = lines[j].strip()
                if s.startswith("|") and s.endswith("|") and len(s) > 2:
                    table_lines.append(lines[j])
                    j += 1
                else:
                    break

            if len(table_lines) >= 2:
                raw_table_text = "\n".join(table_lines)
                latex_code = _markdown_table_to_latex(raw_table_text)
                token = f"\x01T{len(table_store):04d}\x01"
                table_store[token] = latex_code
                result_lines.append(token)
                i = j
                continue

        result_lines.append(line)
        i += 1

    return "\n".join(result_lines), table_store


def sanitize_for_latex(text: str) -> str:
    """Escape LaTeX special characters and convert basic Markdown/HTML to LaTeX."""
    if not isinstance(text, str):
        return str(text)

    text = normalize_unicode_and_symbols(text)

    text = re.sub(r"<br\s*/?>", "\x00BR\x00", text, flags=re.IGNORECASE)
    text = re.sub(
        r"<(?:strong|b)>(.*?)</(?:strong|b)>",
        r"\\textbf{\1}",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<(?:em|i)>(.*?)</(?:em|i)>",
        r"\\textit{\1}",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"<p>(.*?)</p>", r"\1\n\n", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)

    text, table_store = _extract_tables_as_placeholders(text)

    text = re.sub(
        r"^### (.*?)$",
        lambda m: f"\x00SUBSEC\x00{m.group(1)}\x00END\x00",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^## (.*?)$",
        lambda m: f"\x00SEC2\x00{m.group(1)}\x00END\x00",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^# (.*?)$",
        lambda m: f"\x00SEC1\x00{m.group(1)}\x00END\x00",
        text,
        flags=re.MULTILINE,
    )

    text = re.sub(
        r"\*\*(.*?)\*\*",
        lambda m: f"\x00BOLD\x00{m.group(1)}\x00END\x00",
        text,
    )

    text = text.replace("\\", "\x00BACKSLASH\x00")

    replacements = {
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)

    text = text.replace("\x00BACKSLASH\x00", "\\textbackslash{}")
    text = re.sub(
        r"\x00SUBSEC\x00(.*?)\x00END\x00",
        lambda m: f"\\subsubsection*{{{m.group(1)}}}",
        text,
    )
    text = re.sub(
        r"\x00SEC2\x00(.*?)\x00END\x00",
        lambda m: f"\\subsection*{{{m.group(1)}}}",
        text,
    )
    text = re.sub(
        r"\x00SEC1\x00(.*?)\x00END\x00",
        lambda m: f"\\section*{{{m.group(1)}}}",
        text,
    )
    text = re.sub(
        r"\x00BOLD\x00(.*?)\x00END\x00",
        lambda m: f"\\textbf{{{m.group(1)}}}",
        text,
    )
    text = text.replace("\x00BR\x00", "\\\\\n")
    text = restore_math_and_symbol_tokens(text)

    text = re.sub(r"^\*\*\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\*\*\s*\n", "\n", text, flags=re.MULTILINE)
    text = re.sub(r"\n\s*\*\*\s*$", "", text)
    text = text.replace("**", "")

    for token, latex_code in table_store.items():
        text = text.replace(token, latex_code)

    return text


class DigestPDFGenerator:
    """Renders weekly/monthly digest data into LaTeX and compiles to PDF."""

    def __init__(self, output_dir: str = "output/digests", template_name: str = "digest_bulletin"):
        self.template_dir = Path(__file__).parent / "templates"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.template_name = template_name

        self.jinja_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(self.template_dir)),
            block_start_string="<%",
            block_end_string="%>",
            variable_start_string="<<",
            variable_end_string=">>",
            comment_start_string="<#",
            comment_end_string="#>",
            autoescape=False,
        )

    def _prepare_context(
        self,
        papers: list[dict[str, Any]],
        sections: dict[str, str],
        month_str: str,
        period: str = "monthly",
    ) -> dict[str, Any]:
        """Sanitize and structure template context, truncating raw text BEFORE LaTeX escaping."""
        sanitized_sections = {k: sanitize_for_latex(v) for k, v in sections.items()}

        profiles: set[str] = set()
        scores: list[float] = []
        sanitized_papers: list[dict[str, Any]] = []
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for p in papers:
            profile_name = p.get("profile_name", "General")
            profiles.add(profile_name)

            score = p.get("similarity_score")
            if score is not None:
                scores.append(float(score))

            raw_summary = str(p.get("summary", ""))
            # Truncate RAW summary BEFORE LaTeX escaping so commands/braces are never split (fixes H3)
            raw_summary_short = (
                raw_summary[:297] + "..." if len(raw_summary) > 300 else raw_summary
            )
            sanitized_summary = sanitize_for_latex(raw_summary)
            summary_short = sanitize_for_latex(raw_summary_short)

            score_display = f"{float(score) * 100:.1f}\\%" if score is not None else "N/A"

            paper_ctx = {
                "arxiv_id": sanitize_for_latex(str(p.get("arxiv_id", ""))),
                "title": sanitize_for_latex(str(p.get("title", ""))),
                "summary": sanitized_summary,
                "summary_short": summary_short,
                "similarity_score": score,
                "score_display": score_display,
                "profile_name": sanitize_for_latex(profile_name),
                "primary_category": sanitize_for_latex(str(p.get("primary_category", ""))),
                "published": sanitize_for_latex(str(p.get("published", ""))),
                "entry_id": sanitize_for_latex(str(p.get("entry_id", ""))),
                "pdf_url": sanitize_for_latex(str(p.get("pdf_url", ""))),
                "raw_entry_id": str(p.get("entry_id", "")),
                "raw_pdf_url": str(p.get("pdf_url", "")),
            }
            sanitized_papers.append(paper_ctx)
            grouped[profile_name].append(paper_ctx)

        min_score = min(scores) * 100 if scores else 0.0
        max_score = max(scores) * 100 if scores else 0.0
        report_title = (
            "Weekly Research Bulletin" if period == "weekly" else "Monthly Research Bulletin"
        )

        papers_by_profile = [
            {
                "profile_name": sanitize_for_latex(prof),
                "papers": grouped[prof],
            }
            for prof in sorted(grouped.keys())
        ]

        return {
            "report_title": report_title,
            "period": period,
            "period_label": sanitize_for_latex(month_str),
            "month_str": sanitize_for_latex(month_str),
            "generation_date": sanitize_for_latex(
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            ),
            "profiles": [sanitize_for_latex(p) for p in sorted(profiles)],
            "score_min": f"{min_score:.1f}",
            "score_max": f"{max_score:.1f}",
            "sections": sanitized_sections,
            "papers": sanitized_papers,
            "papers_by_profile": papers_by_profile,
        }

    def _render_latex(self, context: dict[str, Any]) -> str:
        """Render Jinja2 LaTeX template with sanitized context."""
        template = self.jinja_env.get_template(f"{self.template_name}.tex.j2")
        return template.render(**context)

    def _compile_pdf(self, tex_content: str, output_filename: str) -> Path:
        """Write `.tex` file and compile to `.pdf` via Tectonic or pdflatex."""
        tex_path = self.output_dir / f"{output_filename}.tex"
        pdf_path = self.output_dir / f"{output_filename}.pdf"

        try:
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(tex_content)
            logger.info(f"LaTeX file written: {tex_path}")
        except Exception as e:
            logger.error(f"Failed to write LaTeX file: {e}")
            raise RuntimeError(f"Failed to write LaTeX file: {e}") from e

        engine = resolve_latex_engine()
        if engine is None:
            raise RuntimeError("No LaTeX engine (tectonic or pdflatex) found.")

        engine_name, engine_cmd = engine

        if engine_name == "tectonic":
            logger.info(f"Compiling PDF with Tectonic ({engine_cmd})...")
            try:
                result = subprocess.run(
                    [engine_cmd, f"{output_filename}.tex"],
                    cwd=str(self.output_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=180,
                    env=os.environ.copy(),
                )
                if result.returncode != 0:
                    logger.error(f"Tectonic compilation failed:\n{result.stdout}\n{result.stderr}")
                    raise RuntimeError("Tectonic PDF compilation failed.")
            except subprocess.TimeoutExpired as e:
                logger.error("Tectonic compilation timed out.")
                raise RuntimeError("Tectonic compilation timed out.") from e
        else:
            for attempt in range(2):
                logger.info(f"Running pdflatex (Pass {attempt + 1}/2)...")
                try:
                    result = subprocess.run(
                        [engine_cmd, "-interaction=nonstopmode", f"{output_filename}.tex"],
                        cwd=str(self.output_dir),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=120,
                        env=os.environ.copy(),
                    )
                    if result.returncode != 0:
                        logger.error(f"pdflatex failed:\n{result.stdout}\n{result.stderr}")
                        raise RuntimeError("pdflatex compilation failed.")
                except subprocess.TimeoutExpired as e:
                    logger.error("pdflatex compilation timed out.")
                    raise RuntimeError("pdflatex compilation timed out.") from e

            for ext in (".aux", ".log", ".out", ".toc"):
                aux_file = self.output_dir / f"{output_filename}{ext}"
                if aux_file.exists():
                    aux_file.unlink()

        if not pdf_path.exists():
            raise RuntimeError("LaTeX compilation completed but PDF output file was not found.")

        return pdf_path

    def generate(
        self,
        papers: list[dict[str, Any]],
        sections: dict[str, str],
        month_str: str,
        output_filename: Optional[str] = None,
        period: str = "monthly",
    ) -> Path:
        """Render and compile the PDF bulletin."""
        logger.info(f"Generating {period} PDF bulletin for '{month_str}'...")

        if not verify_latex_installation():
            raise RuntimeError("LaTeX engine (tectonic or pdflatex) not found on system.")

        if output_filename is None:
            now = datetime.now(timezone.utc)
            if period == "weekly":
                iso_year, iso_week, _ = now.isocalendar()
                output_filename = f"arxiv_radar_weekly_{iso_year}_W{iso_week:02d}"
            else:
                output_filename = f"arxiv_radar_monthly_{now.strftime('%Y_%m')}"

        context = self._prepare_context(papers, sections, month_str, period=period)
        tex_content = self._render_latex(context)
        pdf_path = self._compile_pdf(tex_content, output_filename)

        logger.info(f"PDF bulletin generated: {pdf_path}")
        return pdf_path


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    test_papers = [
        {
            "arxiv_id": "2310.12345",
            "title": "A Novel Method for LLM Optimization",
            "summary": "This paper introduces a new approach to optimize **Large Language Models** by reducing memory usage by 40%...",
            "similarity_score": 0.895,
            "profile_name": "Scientific and Industrial ML",
            "primary_category": "cs.CL",
            "published": "2023-10-15",
            "entry_id": "https://arxiv.org/abs/2310.12345",
            "pdf_url": "https://arxiv.org/pdf/2310.12345.pdf",
        },
        {
            "arxiv_id": "2311.98765",
            "title": "Quantum Control Systems & Their Applications",
            "summary": "We explore #quantum #control systems with a focus on stability...",
            "similarity_score": 0.921,
            "profile_name": "Control Systems / Avionics",
            "primary_category": "eess.SY",
            "published": "2023-11-20",
            "entry_id": "https://arxiv.org/abs/2311.98765",
            "pdf_url": "https://arxiv.org/pdf/2311.98765.pdf",
        },
    ]

    test_sections = {
        "trends": "This month, **memory efficiency** in LLM optimization led key developments, with 40% improvements reported.",
        "comparison": "Quantum control approaches were compared against classical control theory using $x^2 + y^2 = z^2$.",
        "critical": "### 1. A Novel Method for LLM Optimization\nBreakthrough memory reduction.\n\n### 2. Quantum Control Systems\nAdvances stability analysis.",
    }

    generator = DigestPDFGenerator(output_dir="output/test_digests")
    try:
        pdf_file = generator.generate(
            papers=test_papers,
            sections=test_sections,
            month_str="October 2023",
            output_filename="test_bulletin",
            period="monthly",
        )
        print(f"Test succeeded. Generated file: {pdf_file}")
    except Exception as ex:
        print(f"Test failed: {ex}")
