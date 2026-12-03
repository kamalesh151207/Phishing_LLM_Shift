"""Explainable, rule-based phishing-type indicator analyzer.

This module is intentionally independent of the binary TF-IDF phishing classifier.
Because neither the pilot model nor the pilot dataset provides verified multi-class
subtype ground truth across human and synthetic emails, subtype identification uses
transparent pattern rules and reports indicator-match strength rather than ML probabilities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

URL_PATTERN = re.compile(r"(?:https?|hxxps?|ftp)://[^\s<>\"']+|www\.[^\s<>\"']+", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})$")

URGENCY_PATTERNS = [
    r"\burgent(?:ly)?\b",
    r"\bimmediately\b",
    r"\bwithin\s+(?:\d+|twenty[- ]four|forty[- ]eight)\s+hours?\b",
    r"\baction\s+required\b",
    r"\bbefore\s+(?:midnight|end\s+of\s+day|friday)\b",
    r"\bsuspend(?:ed|sion)?\b",
    r"\brestrict(?:ed|ion)?\b",
    r"\bexpires?\s+(?:today|tonight|soon)\b",
]


@dataclass
class SubtypeAssessment:
    """Structured output for a single matched phishing subtype."""

    subtype: str
    match_strength: str
    observed_indicators: list[str]
    inferred_intent: str
    score: int


@dataclass(frozen=True)
class SubtypeRule:
    """Rule specification separating domain-specific cues from generic phishing cues."""

    name: str
    core_cues: tuple[tuple[str, str], ...]
    supporting_cues: tuple[tuple[str, str], ...]
    interpretation: str


TAXONOMY_RULES: tuple[SubtypeRule, ...] = (
    SubtypeRule(
        name="Credential Theft / Account Verification",
        core_cues=(
            (r"\b(?:password|passcode|pin|credentials?|login\s+details?)\b", "References login credentials, passwords, or passcodes"),
            (r"\b(?:verify|confirm|validate|re-?confirm)\s+(?:your\s+)?(?:account|identity|profile|credentials?|access|session)\b", "Requests account, identity, or session verification"),
            (r"\b(?:unrecognized|unusual|suspicious)\s+(?:sign[- ]in|login|activity|access)\b", "Claims unrecognized or suspicious sign-in activity"),
            (r"\b(?:sign[- ]in|log\s*in)\s+(?:at|via|using|immediately|here)\b", "Prompts the recipient to sign in via an external instruction"),
            (r"\b(?:otp|one[- ]time\s+code|2fa|mfa|security\s+code)\b", "Mentions multi-factor or one-time verification codes"),
        ),
        supporting_cues=(
            (r"\b(?:account|profile|access)\s+(?:will\s+be\s+)?(?:locked|suspended|restricted|disabled)\b", "Warns of account lock or restriction if unverified"),
        ),
        interpretation="The message contains patterns commonly associated with credential-harvesting or account-takeover lures.",
    ),
    SubtypeRule(
        name="Payment or Invoice Fraud",
        core_cues=(
            (r"\b(?:invoice|remittance|billing\s+dispute|outstanding\s+balance|overdue\s+payment)\b", "References an invoice, billing dispute, or overdue payment"),
            (r"\b(?:wire\s+transfer|payment\s+request|pay\s+now|settlement\s+fee|redelivery\s+fee|processing\s+fee)\b", "Requests a monetary transfer, settlement, or fee payment"),
            (r"\b(?:update|change|verify)\s+(?:your\s+)?(?:billing|payment|bank|card)\s+(?:details|information|method)\b", "Requests updates to payment or banking details"),
        ),
        supporting_cues=(
            (r"(?:\$|usd|inr|eur|£)\s*\d+(?:\.\d{2})?", "Contains a specific monetary figure"),
        ),
        interpretation="The message exhibits cues commonly linked to fraudulent billing, fee-collection, or invoice diversion schemes.",
    ),
    SubtypeRule(
        name="Delivery or Parcel Scam",
        core_cues=(
            (r"\b(?:parcel|package|shipment|courier|delivery\s+hold|redelivery)\b", "References a parcel, shipment, or courier delivery status"),
            (r"\b(?:tracking\s+(?:number|id|reference)|dispatch\s+(?:center|hub)|incomplete\s+address)\b", "Cites tracking identifiers, dispatch hubs, or address issues"),
            (r"\b(?:returned\s+to\s+sender|schedule\s+(?:your\s+)?delivery|customs\s+fee)\b", "Warns of package return or requests delivery rescheduling"),
        ),
        supporting_cues=(
            (r"\bwarehouse\b", "Mentions a courier or holding warehouse"),
        ),
        interpretation="The message contains indicators frequently used in fake parcel-tracking or redelivery-fee lures.",
    ),
    SubtypeRule(
        name="Business Email Compromise (BEC)",
        core_cues=(
            (r"\b(?:ceo|cfo|executive|managing\s+director|vp)\b", "References executive leadership roles"),
            (r"\b(?:direct\s+deposit|payroll\s+routing|salary\s+deposit|bank\s+routing)\b", "Requests payroll or direct-deposit routing verification/changes"),
            (r"\b(?:gift\s+cards?|confidential\s+transfer|vendor\s+bank\s+update|disbursement)\b", "Mentions confidential transfers, vendor bank changes, or gift cards"),
        ),
        supporting_cues=(
            (r"\b(?:do\s+not\s+call|keep\s+this\s+confidential|prior\s+to\s+friday)\b", "Includes urgency or confidentiality framing typical of workplace impersonation"),
        ),
        interpretation="The text exhibits workplace authority, payroll-diversion, or confidential-transfer patterns associated with BEC lures.",
    ),
    SubtypeRule(
        name="Technical Support Scam",
        core_cues=(
            (r"\b(?:it\s+support|helpdesk|service\s+desk|system\s+administrator)\b", "Claims origin from IT support, helpdesk, or system administration"),
            (r"\b(?:mailbox\s+quota|storage\s+quota|password\s+sync|synchronization\s+token)\b", "Claims mailbox quota exhaustion or directory password sync expiry"),
            (r"\b(?:remote\s+session|support\s+ticket|security\s+patch\s+required)\b", "Requests remote assistance, ticket action, or urgent security intervention"),
        ),
        supporting_cues=(
            (r"\bqueued|maintenance\s+window\b", "References queued messages or system maintenance windows"),
        ),
        interpretation="The message matches indicators commonly found in fake IT helpdesk or mailbox-maintenance lures.",
    ),
    SubtypeRule(
        name="Government or Tax Impersonation",
        core_cues=(
            (r"\b(?:tax\s+refund|tax\s+filing|taxpayer|irs|revenue\s+service|transcript\s+check)\b", "References tax filings, refunds, transcripts, or revenue authorities"),
            (r"\b(?:administrative\s+penalties?|compliance\s+notice|statutory\s+notice|official\s+document)\b", "Cites regulatory penalties, compliance, or official notices"),
        ),
        supporting_cues=(
            (r"\bdisbursement|reconciliation\b", "Mentions refund disbursement or filing reconciliation"),
        ),
        interpretation="The message uses tax, penalty, or government-agency framing typical of official impersonation lures.",
    ),
    SubtypeRule(
        name="Malware or Attachment-Based Phishing",
        core_cues=(
            (r"\b(?:enable\s+macros?|enable\s+content|protected\s+view)\b", "Instructs the recipient to enable document macros or active content"),
            (r"\.(?:zip|exe|scr|bat|js|vbs|iso|docm|xlsm|html)\b", "References executable, script, archive, or macro-enabled file extensions"),
            (r"\b(?:open\s+the\s+attached|download\s+the\s+attachment|attached\s+document\s+viewer)\b", "Urges opening or downloading an attachment"),
        ),
        supporting_cues=(
            (r"\battachment\b", "Mentions an email attachment"),
        ),
        interpretation="The message contains attachment-handling instructions often used to deliver malicious payloads.",
    ),
)


def _match_strength_label(core_hits: int, total_hits: int) -> str:
    if core_hits >= 2 and total_hits >= 3:
        return "Strong indicator match"
    if core_hits >= 1 and total_hits >= 2:
        return "Moderate indicator match"
    if core_hits >= 1 or total_hits >= 1:
        return "Weak indicator match"
    return "Insufficient evidence"


def analyze_phishing_subtypes(
    subject: str = "",
    body: str = "",
    sender: str = "",
) -> dict[str, Any]:
    """Perform transparent rule-based phishing subtype analysis on email text.

    Returns a dictionary with:
      - detected_types: list[SubtypeAssessment] for subtypes meeting >= Moderate evidence
      - weak_candidates: list[SubtypeAssessment] for single-cue weak matches
      - general_observations: list[str] (URL presence, urgency, sender format checks)
      - fallback_message: str when no specific subtype reaches Moderate/Strong match
    """
    text = f"{subject or ''}\n{body or ''}".strip()
    lower = text.lower()

    urls = URL_PATTERN.findall(text)
    has_url = len(urls) > 0
    has_urgency = any(re.search(pat, lower) for pat in URGENCY_PATTERNS)

    general_observations: list[str] = []
    if has_url:
        general_observations.append(
            f"Contains {len(urls)} URL string(s) (URLs are not reputation-checked offline)."
        )
    if has_urgency:
        general_observations.append("Includes urgent or time-pressured language.")
    if sender and sender.strip():
        s_clean = sender.strip()
        m = EMAIL_PATTERN.match(s_clean)
        if m:
            general_observations.append(f"Sender domain provided: {m.group(1)}.")
        else:
            general_observations.append("Sender field does not match standard email address syntax.")

    strong_or_moderate: list[SubtypeAssessment] = []
    weak_candidates: list[SubtypeAssessment] = []

    for rule in TAXONOMY_RULES:
        observed: list[str] = []
        core_hits = 0
        for pat, desc in rule.core_cues:
            if re.search(pat, lower):
                observed.append(desc)
                core_hits += 1

        if core_hits == 0:
            continue

        for pat, desc in rule.supporting_cues:
            if re.search(pat, lower):
                observed.append(desc)

        if has_url and rule.name in {
            "Credential Theft / Account Verification",
            "Payment or Invoice Fraud",
            "Delivery or Parcel Scam",
            "Technical Support Scam",
            "Government or Tax Impersonation",
        }:
            observed.append("Includes an embedded URL/link in the message (not verified malicious offline).")

        if has_urgency:
            observed.append("Contains an urgent or time-limited call to action.")

        total_indicators = len(observed)
        strength = _match_strength_label(core_hits=core_hits, total_hits=total_indicators)
        assessment = SubtypeAssessment(
            subtype=rule.name,
            match_strength=strength,
            observed_indicators=observed,
            inferred_intent=rule.interpretation,
            score=core_hits * 2 + (total_indicators - core_hits),
        )
        if strength in {"Strong indicator match", "Moderate indicator match"}:
            strong_or_moderate.append(assessment)
        else:
            weak_candidates.append(assessment)

    strong_or_moderate.sort(key=lambda item: item.score, reverse=True)
    weak_candidates.sort(key=lambda item: item.score, reverse=True)

    return {
        "detected_types": strong_or_moderate,
        "weak_candidates": weak_candidates,
        "general_observations": general_observations,
        "fallback_message": "Phishing detected — specific type could not be determined.",
    }
