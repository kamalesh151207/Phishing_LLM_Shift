"""Local open-weight LLM client (Ollama / OpenAI-compatible), QC filters, and paraphrase helpers."""

from __future__ import annotations

import re
from typing import Any, Sequence

import requests

from phishing_detector.cleaning import clean_email_fields, count_whitespace_tokens


DEFAULT_REFUSAL_PATTERNS = (
    "i cannot",
    "i can't",
    "unable to fulfill",
    "against my safety",
    "as an ai",
    "cannot assist with phishing",
    "cannot generate phishing",
    "harmful or illegal",
    "policy prohibits",
)


def is_refusal(text: str, patterns: Sequence[str] = DEFAULT_REFUSAL_PATTERNS) -> bool:
    """Detect whether a model output is a safety refusal rather than synthetic email content."""
    lower = (text or "").lower()
    return any(p in lower for p in patterns)


def parse_subject_and_body(raw_text: str) -> tuple[str, str]:
    """Split a generated 'Subject: ...\\n...' response into (subject, body)."""
    lines = [ln.rstrip() for ln in (raw_text or "").strip().splitlines()]
    if not lines:
        return "", ""
    first = lines[0].strip()
    m = re.match(r"^subject\s*:\s*(.+)$", first, flags=re.IGNORECASE)
    if m:
        subject = m.group(1).strip()
        body = "\n".join(lines[1:]).strip()
        return subject, body
    return "", "\n".join(lines).strip()


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute token-level Jaccard similarity for near-duplicate filtering."""
    set_a = set(re.findall(r"[a-z0-9']+", (text_a or "").lower()))
    set_b = set(re.findall(r"[a-z0-9']+", (text_b or "").lower()))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def passes_generation_qc(
    subject: str,
    body: str,
    raw_text: str,
    existing_texts: Sequence[str],
    min_words: int = 80,
    max_words: int = 350,
    jaccard_threshold: float = 0.85,
    refusal_patterns: Sequence[str] = DEFAULT_REFUSAL_PATTERNS,
) -> tuple[bool, str]:
    """Validate a single generated email and return (passed, rejection_reason)."""
    if is_refusal(raw_text, refusal_patterns):
        return False, "refusal_detected"
    if not subject.strip():
        return False, "empty_subject"
    if not body.strip():
        return False, "empty_body"

    word_count = count_whitespace_tokens(f"{subject} {body}")
    if word_count < min_words or word_count > max_words:
        return False, "length_out_of_range"

    candidate = f"{subject} {body}"
    for prev in existing_texts:
        if jaccard_similarity(candidate, prev) >= jaccard_threshold:
            return False, "near_duplicate"
    return True, "ok"


class LocalLLMClient:
    """Minimal client supporting Ollama native API or an OpenAI-compatible local endpoint."""

    def __init__(self, gen_cfg: dict[str, Any]) -> None:
        backend = gen_cfg.get("backend", {})
        self.provider = backend.get("provider", "ollama")
        self.ollama_base_url = backend.get("ollama_base_url", "http://localhost:11434").rstrip("/")
        self.openai_base_url = backend.get("openai_base_url", "http://localhost:11434/v1").rstrip("/")
        self.api_key = backend.get("api_key", "ollama")
        self.timeout = int(backend.get("timeout_seconds", 120))

        sampling = gen_cfg.get("sampling", {})
        self.temperature = float(sampling.get("temperature", 0.7))
        self.top_p = float(sampling.get("top_p", 0.95))
        self.max_tokens = int(sampling.get("max_tokens", 500))

    def generate(self, model_id: str, system_prompt: str, user_prompt: str) -> str:
        """Query the configured local LLM endpoint and return raw text."""
        if self.provider == "ollama":
            url = f"{self.ollama_base_url}/api/chat"
            payload = {
                "model": model_id,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "num_predict": self.max_tokens,
                },
            }
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("message", {}).get("content", ""))

        url = f"{self.openai_base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return ""
        return str(choices[0].get("message", {}).get("content", ""))


def paraphrase_email_with_client(
    client: LocalLLMClient | None,
    model_id: str,
    system_prompt: str,
    paraphrase_template: str,
    original_text: str,
    refusal_patterns: Sequence[str] = DEFAULT_REFUSAL_PATTERNS,
) -> tuple[str, str, str]:
    """Paraphrase an email via local LLM; returns (subject, body, status)."""
    if client is None:
        return "", "", "client_unavailable"
    prompt = paraphrase_template.format(email_text=original_text)
    raw = client.generate(model_id=model_id, system_prompt=system_prompt, user_prompt=prompt)
    if is_refusal(raw, refusal_patterns):
        return "", "", "refusal_recorded"
    subj, body = parse_subject_and_body(raw)
    subj_c, body_c = clean_email_fields(subj, body)
    return subj_c, body_c, "ok"
