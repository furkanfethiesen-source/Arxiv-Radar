"""Telegram Notification Service (Notifier) Module.

Delivers paper alerts, short TL;DR messages, and PDF/Markdown report files to
Telegram via the Bot API (`sendMessage` and `sendDocument`).

Usage:
    - As a module:
        `from arxiv_radar.notifier import TelegramNotifier, get_notifier`
"""

import html
import logging
import mimetypes
import time
from pathlib import Path
from typing import Optional, Union

import requests

from arxiv_radar.fetcher import Paper
from arxiv_radar.scorer import ScoredPaper

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LEN = 4096
TELEGRAM_MAX_CAPTION_LEN = 1024


def _truncate_raw(text: str, max_len: int) -> str:
    """Truncate raw text cleanly before HTML escaping so entities are never split."""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 3] + "..."


class TelegramNotifier:
    """Delivers paper alerts, text summaries, and document files via Telegram Bot API."""

    def __init__(self, bot_token: str, chat_id: str, parse_mode: str = "HTML"):
        if not bot_token or not bot_token.strip():
            raise ValueError("A valid Telegram Bot Token must be provided.")
        if not chat_id or not str(chat_id).strip():
            raise ValueError("A valid Telegram Chat ID must be provided.")

        self.bot_token = bot_token.strip()
        self.chat_id = str(chat_id).strip()
        self.parse_mode = parse_mode
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        self.send_doc_url = f"https://api.telegram.org/bot{self.bot_token}/sendDocument"

    def _build_message(
        self,
        item: Union[Paper, ScoredPaper],
        profile_name: Optional[str] = None,
    ) -> str:
        """Format a Paper or ScoredPaper as safe Telegram HTML."""
        if isinstance(item, ScoredPaper):
            paper = item.paper
            score = item.similarity_score
        else:
            paper = item
            score = None

        authors_list = [html.escape(a) for a in paper.authors[:3]]
        authors_str = ", ".join(authors_list)
        if len(paper.authors) > 3:
            authors_str += f" (+{len(paper.authors) - 3} others)"

        # Truncate raw text BEFORE HTML escaping to prevent splitting entities like &amp;
        raw_summary = _truncate_raw(paper.summary, 350)
        clean_summary = html.escape(raw_summary)

        cat_prefix = f"[{html.escape(paper.primary_category)}] " if paper.primary_category else ""
        escaped_title = html.escape(paper.title)

        if profile_name:
            header = f"<b>📌 [{html.escape(profile_name)}] {cat_prefix}{escaped_title}</b>"
        else:
            header = f"<b>{cat_prefix}{escaped_title}</b>"

        lines = [header, ""]

        if score is not None:
            lines.append(
                f"🎯 <b>Similarity Score:</b> {score * 100:.1f}% <code>({score:.3f})</code>"
            )

        lines.extend([
            f"👥 <b>Authors:</b> {authors_str or 'Unknown'}",
            f"📅 <b>Published:</b> {paper.published.strftime('%Y-%m-%d')} | <b>arXiv:</b> {html.escape(paper.arxiv_id)}",
            f'🔗 <a href="{html.escape(paper.entry_id, quote=True)}">arXiv Page</a> | '
            f'<a href="{html.escape(paper.pdf_url, quote=True)}">Download PDF</a>',
            "",
            f"📝 <b>Abstract:</b>\n{clean_summary}",
        ])

        return "\n".join(lines)

    def _post_with_retry(
        self,
        url: str,
        *,
        json_payload: Optional[dict] = None,
        data: Optional[dict] = None,
        file_path: Optional[Path] = None,
        mime_type: Optional[str] = None,
        timeout: int = 15,
        max_attempts: int = 3,
        retry_delays: tuple[float, ...] = (2.0, 5.0),
    ) -> requests.Response:
        """POST to Telegram API, retrying network errors, 429s, and 5xx responses with backoff."""
        last_exc: Optional[Exception] = None
        response: Optional[requests.Response] = None

        for attempt in range(max_attempts):
            try:
                if file_path is not None:
                    with open(file_path, "rb") as f:
                        files = {"document": (file_path.name, f, mime_type)}
                        response = requests.post(url, data=data, files=files, timeout=timeout)
                else:
                    response = requests.post(url, json=json_payload, timeout=timeout)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    delay = retry_delays[min(attempt, len(retry_delays) - 1)]
                    logger.warning(
                        f"Telegram network error (attempt {attempt + 1}/{max_attempts}): {exc}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    continue
                raise

            if response.status_code == 429 and attempt < max_attempts - 1:
                retry_after = 2.0
                try:
                    resp_json = response.json()
                    parameters = resp_json.get("parameters", {})
                    retry_after = float(
                        parameters.get("retry_after", response.headers.get("Retry-After", 2.0))
                    )
                except Exception:
                    pass
                logger.warning(f"Telegram rate limit hit; sleeping {retry_after}s...")
                time.sleep(retry_after)
                continue

            if 500 <= response.status_code < 600 and attempt < max_attempts - 1:
                delay = retry_delays[min(attempt, len(retry_delays) - 1)]
                logger.warning(
                    f"Telegram server error ({response.status_code}) "
                    f"(attempt {attempt + 1}/{max_attempts}); retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
                continue

            return response

        if response is not None:
            return response
        assert last_exc is not None
        raise last_exc

    def send_papers(
        self,
        items: list[Union[Paper, ScoredPaper]],
        rate_limit_delay: float = 1.0,
        profile_name: Optional[str] = None,
    ) -> list[Union[Paper, ScoredPaper]]:
        """Send papers individually to Telegram.

        Returns the list of items that were successfully delivered so callers can
        persist partial progress and avoid duplicate sends on retry.
        """
        if not items:
            logger.info("No papers to send.")
            return []

        logger.info(
            f"Sending {len(items)} papers to Telegram (Profile: {profile_name or 'General'})..."
        )
        sent_items: list[Union[Paper, ScoredPaper]] = []

        for item in items:
            text = self._build_message(item, profile_name=profile_name)
            payload = {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": self.parse_mode,
                "disable_web_page_preview": False,
            }

            try:
                response = self._post_with_retry(self.api_url, json_payload=payload, timeout=15)
                if response.status_code == 200:
                    sent_items.append(item)
                else:
                    logger.error(f"Telegram API error ({response.status_code}): {response.text}")
                    return sent_items

            except Exception as e:
                logger.error(f"Network error sending Telegram message: {e}")
                return sent_items

            if rate_limit_delay > 0:
                time.sleep(rate_limit_delay)

        logger.info(f"Delivered {len(sent_items)}/{len(items)} papers to Telegram.")
        return sent_items

    def send_digest(self, content: str, title: str = "📚 Research Digest") -> bool:
        """Send a text summary or TL;DR to Telegram, respecting the 4096-character limit."""
        if not content or not content.strip():
            logger.warning("Digest content is empty; nothing to send.")
            return False

        # Leave comfortable headroom for HTML entity expansion and header prefix
        chunks = _split_text_smartly(content.strip(), max_length=3000)
        total_chunks = len(chunks)

        for idx, chunk in enumerate(chunks, 1):
            if total_chunks > 1:
                prefix = f"<b>{html.escape(title)} ({idx}/{total_chunks})</b>\n\n"
            else:
                prefix = f"<b>{html.escape(title)}</b>\n\n"

            escaped_body = html.escape(chunk)
            max_body_len = TELEGRAM_MAX_MESSAGE_LEN - len(prefix)
            if len(escaped_body) > max_body_len:
                # Re-truncate raw text conservatively so escaped text fits within 4096 chars
                raw_limit = max(100, max_body_len - 200)
                escaped_body = html.escape(_truncate_raw(chunk, raw_limit))

            safe_text = prefix + escaped_body
            payload = {
                "chat_id": self.chat_id,
                "text": safe_text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }

            try:
                response = self._post_with_retry(self.api_url, json_payload=payload, timeout=15)
                if response.status_code != 200:
                    payload["parse_mode"] = ""
                    payload["text"] = f"{title}\n\n{chunk}"[:TELEGRAM_MAX_MESSAGE_LEN]
                    response = self._post_with_retry(self.api_url, json_payload=payload, timeout=15)
                    if response.status_code != 200:
                        logger.error(f"Telegram digest send error: {response.text}")
                        return False
            except Exception as e:
                logger.error(f"Network error sending Telegram digest: {e}")
                return False

            if idx < total_chunks:
                time.sleep(1.0)

        logger.info("Digest message delivered to Telegram.")
        return True

    def send_file(
        self,
        file_path: str,
        title: str = "📚 Research Digest",
        message: str = "",
    ) -> bool:
        """Send a PDF, Markdown, or other report file via Telegram `sendDocument`."""
        path = Path(file_path)
        if not path.exists():
            logger.error(f"File not found: {file_path}")
            return False

        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > 50:
            logger.error(
                f"File size exceeds Telegram 50 MB limit: {file_size_mb:.1f} MB"
            )
            return False

        escaped_title = html.escape(title)
        title_part = f"<b>{escaped_title}</b>"
        if message:
            max_msg_len = max(0, TELEGRAM_MAX_CAPTION_LEN - len(title_part) - 2)
            raw_msg = _truncate_raw(message, max_msg_len)
            escaped_msg = html.escape(raw_msg)
            while len(title_part) + 1 + len(escaped_msg) > TELEGRAM_MAX_CAPTION_LEN and len(raw_msg) > 10:
                raw_msg = _truncate_raw(raw_msg, len(raw_msg) - 50)
                escaped_msg = html.escape(raw_msg)
            caption = f"{title_part}\n{escaped_msg}"
        else:
            caption = title_part[:TELEGRAM_MAX_CAPTION_LEN]

        mime_type, _ = mimetypes.guess_type(path.name)
        if not mime_type:
            mime_type = "text/markdown" if path.suffix.lower() == ".md" else "application/octet-stream"

        data = {
            "chat_id": self.chat_id,
            "caption": caption,
            "parse_mode": "HTML",
        }

        try:
            response = self._post_with_retry(
                self.send_doc_url,
                data=data,
                file_path=path,
                mime_type=mime_type,
                timeout=30,
            )

            if response.status_code == 200:
                logger.info(f"File delivered to Telegram: {path.name}")
                return True

            logger.error(
                f"Telegram file upload error ({response.status_code}): {response.text}"
            )
            return False

        except Exception as e:
            logger.error(f"Network error uploading file to Telegram: {e}")
            return False


def _split_text_smartly(text: str, max_length: int = 3000) -> list[str]:
    """Split long text into chunks without breaking paragraphs where possible."""
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    paragraphs = text.split("\n\n")
    current_chunk = ""

    for p in paragraphs:
        if len(current_chunk) + len(p) + 2 <= max_length:
            current_chunk = f"{current_chunk}\n\n{p}" if current_chunk else p
        else:
            if current_chunk:
                chunks.append(current_chunk)
            if len(p) > max_length:
                for i in range(0, len(p), max_length):
                    chunks.append(p[i : i + max_length])
                current_chunk = ""
            else:
                current_chunk = p

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def get_notifier(
    channel: str = "telegram",
    telegram_bot_token: Optional[str] = None,
    telegram_chat_id: Optional[str] = None,
) -> TelegramNotifier:
    """Factory returning a configured `TelegramNotifier`."""
    channel_norm = channel.lower().strip()
    if channel_norm != "telegram":
        raise ValueError(
            f"Unsupported notification channel: '{channel}'. Only 'telegram' is supported."
        )
    if not telegram_bot_token or not telegram_chat_id:
        raise ValueError("Telegram requires both Bot Token and Chat ID.")
    return TelegramNotifier(bot_token=telegram_bot_token, chat_id=telegram_chat_id)
