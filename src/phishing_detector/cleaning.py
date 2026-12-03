"""Email text cleaning, source-leak removal, URL defanging, and normalization."""

from __future__ import annotations

import html
import re
from typing import Sequence

from bs4 import BeautifulSoup

HEADER_LINE_RE = re.compile(
    r"^(from|to|cc|bcc|sent|date|subject|reply-to|return-path|message-id|mime-version|content-type|x-[a-z0-9-]+)\s*:.*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
URL_RE = re.compile(r"(?:https?|hxxps?|ftp)://[^\s<>\"']+|www\.[^\s<>\"']+", flags=re.IGNORECASE)
DEFANGED_URL_RE = re.compile(
    r"(?:hxxps?|https?)://[^\s<>\"']*\[\.\][^\s<>\"']*", flags=re.IGNORECASE
)
EMAIL_ADDR_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    flags=re.IGNORECASE,
)

DEFAULT_LEAK_TOKENS = (
    "enron",
    "enron.com",
    "2001",
    "2000",
    "2002",
    "spamassassin",
    "nazario",
    "ceas",
    "trec",
)


def strip_html_tags(text: str) -> str:
    """Convert HTML email fragments into clean plain text."""
    if not text:
        return ""
    if "<" in text and ">" in text:
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(separator=" ")
    return html.unescape(text)


def defang_url(url: str) -> str:
    """Defang an HTTP/HTTPS URL so it is non-clickable in datasets and reports."""
    defanged = re.sub(r"^https://", "hxxps://", url, flags=re.IGNORECASE)
    defanged = re.sub(r"^http://", "hxxp://", defanged, flags=re.IGNORECASE)
    if defanged.lower().startswith("www."):
        defanged = "hxxp://" + defanged
    # Replace dots inside host portion only if not already defanged
    parts = defanged.split("://", 1)
    if len(parts) == 2:
        scheme, rest = parts
        host_and_path = rest.split("/", 1)
        host = host_and_path[0].replace("[.]", ".").replace(".", "[.]")
        if len(host_and_path) == 2:
            return f"{scheme}://{host}/{host_and_path[1]}"
        return f"{scheme}://{host}"
    return defanged


def defang_urls_in_text(text: str) -> str:
    """Find and defang all live or partially defanged URLs in text."""
    return URL_RE.sub(lambda m: defang_url(m.group(0)), text)


def clean_text(
    text: str,
    leak_tokens: Sequence[str] = DEFAULT_LEAK_TOKENS,
    email_placeholder: str = "[EMAIL_ADDR]",
) -> str:
    """Strip email headers, dates, source-leaking tokens, normalize emails/whitespace, and defang URLs."""
    if not text:
        return ""
    cleaned = strip_html_tags(text)
    cleaned = HEADER_LINE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\b(?:re|fw|fwd)\s*:\s*", " ", cleaned, flags=re.IGNORECASE)
    cleaned = DATE_RE.sub("[DATE]", cleaned)
    cleaned = EMAIL_ADDR_RE.sub(email_placeholder, cleaned)
    cleaned = defang_urls_in_text(cleaned)

    for tok in leak_tokens:
        pattern = re.compile(rf"\b{re.escape(tok)}\b", flags=re.IGNORECASE)
        cleaned = pattern.sub(" ", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def clean_email_fields(
    subject: str,
    body: str,
    leak_tokens: Sequence[str] = DEFAULT_LEAK_TOKENS,
) -> tuple[str, str]:
    """Clean subject and body independently while preserving semantic structure."""
    subj_clean = clean_text(subject or "", leak_tokens=leak_tokens)
    body_clean = clean_text(body or "", leak_tokens=leak_tokens)
    return subj_clean, body_clean


def build_combined_text(subject: str, body: str) -> str:
    """Format subject and body into a single standardized representation."""
    s = (subject or "").strip()
    b = (body or "").strip()
    if s and b:
        return f"Subject: {s}\n\n{b}"
    return s or b


def count_whitespace_tokens(text: str) -> int:
    """Count whitespace-separated tokens."""
    if not text:
        return 0
    return len(text.split())
