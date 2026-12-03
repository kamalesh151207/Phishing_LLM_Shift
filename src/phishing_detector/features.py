"""Feature engineering: TF-IDF (word + char), stylometric features, and URL features.

Metadata fields (headers, dates, sender addresses, source names) are explicitly excluded.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from phishing_detector.cleaning import URL_RE

STYLE_FEATURE_NAMES = [
    "avg_sentence_length",
    "type_token_ratio",
    "punctuation_ratio",
    "politeness_density",
    "first_person_pronoun_ratio",
    "verb_ratio",
    "urgency_word_count",
    "imperative_count",
    "clause_density",
    "uppercase_ratio",
    "digit_ratio",
    "url_count",
    "exclamation_count",
]

URL_FEATURE_NAMES = [
    "num_urls",
    "defanged_url_count",
    "suspicious_tld_flag",
    "ip_address_url_flag",
    "long_url_flag",
    "shortened_url_flag",
]

POLITENESS_WORDS = {"please", "kindly", "thank", "thanks", "appreciate", "sincerely", "regards"}
FIRST_PERSON_PRONOUNS = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
COMMON_VERBS = {
    "verify",
    "confirm",
    "update",
    "click",
    "review",
    "submit",
    "log",
    "sign",
    "check",
    "contact",
    "send",
    "is",
    "are",
    "was",
    "were",
    "have",
    "has",
    "will",
    "can",
    "may",
    "must",
    "prevent",
    "avoid",
    "complete",
    "access",
}
URGENCY_WORDS = {
    "urgent",
    "immediately",
    "action",
    "required",
    "expire",
    "expires",
    "expired",
    "suspended",
    "restricted",
    "penalty",
    "deadline",
    "warning",
    "attention",
    "now",
    "today",
    "hours",
}
IMPERATIVE_STARTERS = {
    "click",
    "verify",
    "confirm",
    "update",
    "submit",
    "log",
    "sign",
    "review",
    "complete",
    "follow",
    "open",
    "check",
    "act",
    "respond",
}
CLAUSE_MARKERS = {"because", "since", "if", "unless", "until", "while", "although", "when", "that", "which"}

DEFAULT_SUSPICIOUS_TLDS = (".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq", ".click", ".link", ".zip", ".work")
DEFAULT_SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rb.gy")
IP_HOST_RE = re.compile(r"(?:https?|hxxps?)://(?:\d{1,3}(?:\.|\[\.\])){3}\d{1,3}", flags=re.IGNORECASE)


def extract_urls(text: str) -> list[str]:
    """Extract all HTTP/HTTPS/HXXP/HXXPS or www URLs from text."""
    if not text:
        return []
    return URL_RE.findall(text)


def extract_style_vector(text: str) -> list[float]:
    """Compute the 13 stylometric features for a single email text."""
    text = text or ""
    chars = max(len(text), 1)
    words = re.findall(r"[A-Za-z0-9']+", text)
    n_words = max(len(words), 1)
    lower_words = [w.lower() for w in words]

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    n_sents = max(len(sentences), 1)

    avg_sentence_length = n_words / n_sents
    type_token_ratio = len(set(lower_words)) / n_words
    punct_count = sum(1 for ch in text if ch in ".,;:!?-\"'()[]")
    punctuation_ratio = punct_count / chars

    politeness_density = sum(1 for w in lower_words if w in POLITENESS_WORDS) / n_words
    first_person_pronoun_ratio = sum(1 for w in lower_words if w in FIRST_PERSON_PRONOUNS) / n_words
    verb_ratio = sum(1 for w in lower_words if w in COMMON_VERBS) / n_words
    urgency_word_count = float(sum(1 for w in lower_words if w in URGENCY_WORDS))

    imperative_count = 0.0
    for sent in sentences:
        sent_tokens = re.findall(r"[A-Za-z']+", sent.lower())
        if sent_tokens and sent_tokens[0] in IMPERATIVE_STARTERS:
            imperative_count += 1.0

    clause_markers = sum(1 for w in lower_words if w in CLAUSE_MARKERS) + text.count(",") + text.count(";")
    clause_density = clause_markers / n_sents

    uppercase_ratio = sum(1 for ch in text if ch.isupper()) / chars
    digit_ratio = sum(1 for ch in text if ch.isdigit()) / chars
    url_count = float(len(extract_urls(text)))
    exclamation_count = float(text.count("!"))

    return [
        float(avg_sentence_length),
        float(type_token_ratio),
        float(punctuation_ratio),
        float(politeness_density),
        float(first_person_pronoun_ratio),
        float(verb_ratio),
        urgency_word_count,
        imperative_count,
        float(clause_density),
        float(uppercase_ratio),
        float(digit_ratio),
        url_count,
        exclamation_count,
    ]


def extract_url_vector(
    text: str,
    suspicious_tlds: tuple[str, ...] = DEFAULT_SUSPICIOUS_TLDS,
    shorteners: tuple[str, ...] = DEFAULT_SHORTENERS,
    long_url_threshold: int = 60,
) -> list[float]:
    """Compute the 6 URL structural features for a single email text."""
    urls = extract_urls(text or "")
    num_urls = float(len(urls))
    defanged_count = float(sum(1 for u in urls if "hxxp" in u.lower() or "[.]" in u))

    susp_tld_flag = 0.0
    ip_flag = 0.0
    long_flag = 0.0
    shortener_flag = 0.0

    for url in urls:
        norm = url.lower().replace("[.]", ".")
        if any(tld in norm for tld in suspicious_tlds):
            susp_tld_flag = 1.0
        if IP_HOST_RE.search(url):
            ip_flag = 1.0
        if len(url) >= long_url_threshold:
            long_flag = 1.0
        if any(short in norm for short in shorteners):
            shortener_flag = 1.0

    return [num_urls, defanged_count, susp_tld_flag, ip_flag, long_flag, shortener_flag]


def extract_engineered_dataframe(texts: pd.Series | list[str], cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Return a DataFrame containing all style, URL, and token_length features."""
    url_rules = (cfg or {}).get("url_rules", {})
    susp_tlds = tuple(url_rules.get("suspicious_tlds", DEFAULT_SUSPICIOUS_TLDS))
    shorteners = tuple(url_rules.get("shorteners", DEFAULT_SHORTENERS))
    long_thresh = int(url_rules.get("long_url_threshold", 60))

    rows = []
    for txt in texts:
        t = "" if txt is None else str(txt)
        style_vals = extract_style_vector(t)
        url_vals = extract_url_vector(
            t, suspicious_tlds=susp_tlds, shorteners=shorteners, long_url_threshold=long_thresh
        )
        rows.append(style_vals + url_vals + [float(len(t.split()))])

    cols = STYLE_FEATURE_NAMES + URL_FEATURE_NAMES + ["token_length"]
    return pd.DataFrame(rows, columns=cols)


class PhishingFeatureExtractor:
    """Combined TF-IDF (word + char), style, and URL feature extractor without metadata leakage."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or {}
        tfidf_cfg = self.cfg.get("tfidf", {})
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=tuple(tfidf_cfg.get("word_ngram_range", [1, 2])),
            max_features=int(tfidf_cfg.get("word_max_features", 15000)),
            min_df=int(tfidf_cfg.get("word_min_df", 1)),
            sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(tfidf_cfg.get("char_ngram_range", [3, 5])),
            max_features=int(tfidf_cfg.get("char_max_features", 15000)),
            min_df=int(tfidf_cfg.get("char_min_df", 1)),
            sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        )

    def fit(self, texts: pd.Series | list[str]) -> "PhishingFeatureExtractor":
        clean_texts = ["" if t is None else str(t) for t in texts]
        self.word_vectorizer.fit(clean_texts)
        self.char_vectorizer.fit(clean_texts)
        return self

    def transform_tfidf(self, texts: pd.Series | list[str]) -> sparse.csr_matrix:
        clean_texts = ["" if t is None else str(t) for t in texts]
        xw = self.word_vectorizer.transform(clean_texts)
        xc = self.char_vectorizer.transform(clean_texts)
        return sparse.hstack([xw, xc], format="csr")

    def transform_style(self, texts: pd.Series | list[str]) -> np.ndarray:
        eng = extract_engineered_dataframe(texts, cfg=self.cfg)
        return eng[STYLE_FEATURE_NAMES].to_numpy(dtype=np.float32)

    def transform_url(self, texts: pd.Series | list[str]) -> np.ndarray:
        eng = extract_engineered_dataframe(texts, cfg=self.cfg)
        return eng[URL_FEATURE_NAMES].to_numpy(dtype=np.float32)

    def transform_all_tabular(self, texts: pd.Series | list[str]) -> sparse.csr_matrix:
        x_tfidf = self.transform_tfidf(texts)
        x_style = sparse.csr_matrix(self.transform_style(texts))
        x_url = sparse.csr_matrix(self.transform_url(texts))
        return sparse.hstack([x_tfidf, x_style, x_url], format="csr")

    def get_tfidf_feature_names(self) -> list[str]:
        word_names = [f"word:{n}" for n in self.word_vectorizer.get_feature_names_out()]
        char_names = [f"char:{n}" for n in self.char_vectorizer.get_feature_names_out()]
        return word_names + char_names
