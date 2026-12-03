"""Separate, explainable rule-based phishing-type analysis.

This module is strictly independent of the binary ML classifier probability.
Because the current dataset lacks verified multi-class phishing subtype labels,
subtype identification is pattern-based and reports indicator-match strength
rather than machine-learning probabilities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from phishing_detector.cleaning import URL_RE


@dataclass
class SubtypeFinding:
    """One inferred phishing subtype supported by observed textual indicators."""

    subtype: str
    match_strength: str
    short_description: str
    observed_indicators: list[str]
    interpretation: str
    score: int


@dataclass
class SubtypeAnalysisResult:
    """Structured output of the rule-based phishing-type analyzer."""

    is_determined: bool
    summary_message: str
    findings: list[SubtypeFinding] = field(default_factory=list)
    general_cues: list[str] = field(default_factory=list)
    sender_note: str | None = None


_SUBTYPE_RULES: list[dict[str, object]] = [
    {
        "subtype": "Credential Theft",
        "short_description": "Attempts to capture account passwords, login credentials, or verification tokens.",
        "interpretation": (
            "The message contains indicators commonly associated with credential-harvesting attempts. "
            "This assessment is pattern-based and independent of the binary ML model probability."
        ),
        "core_patterns": [
            (r"\b(verify|confirm|validate|update|reactivate)\b.{0,35}\b(account|profile|identity|credentials|login|details)\b", "Requests account or credential verification"),
            (r"\b(password|passcode|pin|login|sign[- ]?in|two[- ]factor|2fa|otp)\b", "References login credentials, passwords, or authentication codes"),
            (r"\b(account|access)\b.{0,30}\b(suspend|suspended|locked|restricted|disabled|terminated)\b", "Warns of account suspension, restriction, or lock"),
        ],
        "support_patterns": [
            (r"\b(unusual|unrecognized|unauthorized|suspicious)\b.{0,25}\b(sign[- ]?in|login|attempt|activity)\b", "Claims unrecognized or suspicious login activity"),
        ],
    },
    {
        "subtype": "Payment or Invoice Fraud",
        "short_description": "Uses fabricated billing notices, overdue invoices, or payment redirection cues.",
        "interpretation": (
            "The message includes financial billing or payment-request patterns often observed in invoice or payment fraud lures."
        ),
        "core_patterns": [
            (r"\b(invoice|billing|statement|remittance|receipt|overdue|past due)\b", "References an invoice, billing dispute, or overdue balance"),
            (r"\b(wire transfer|bank routing|payment|pay\s+\$?\d+|refund fee|transaction failed)\b", "Requests a payment, transfer, or fee settlement"),
            (r"\b(billing|payment)\b.{0,25}\b(update|confirm|dispute|declined|expired)\b", "Prompts action on a declined or unverified payment method"),
        ],
        "support_patterns": [
            (r"[\$€£]\s*\d+(?:\.\d{2})?", "Mentions a specific monetary fee or charge amount"),
        ],
    },
    {
        "subtype": "Delivery or Parcel Scam",
        "short_description": "Impersonates courier or postal notifications to trigger fee payments or address confirmation.",
        "interpretation": (
            "The text exhibits courier and shipment-hold cues typical of delivery-themed phishing lures."
        ),
        "core_patterns": [
            (r"\b(parcel|package|shipment|courier|delivery|dispatch|redelivery|customs)\b", "References a parcel, shipment, or courier delivery"),
            (r"\b(tracking|waybill|consignment)\b.{0,20}\b(number|id|code|status)\b", "Mentions a shipment tracking identifier"),
            (r"\b(incomplete address|address confirmation|delivery hold|could not deliver|redelivery fee)\b", "Claims a delivery hold, incomplete address, or redelivery requirement"),
        ],
        "support_patterns": [
            (r"\b(warehouse|returned to sender|scheduled delivery)\b", "Uses courier-dispatch urgency framing"),
        ],
    },
    {
        "subtype": "Business Email Compromise (BEC)",
        "short_description": "Mimics internal executives, HR, or payroll instructions requesting urgent confidential transfers.",
        "interpretation": (
            "The message reflects workplace impersonation or payroll/wire-redirection cues associated with BEC lures."
        ),
        "core_patterns": [
            (r"\b(ceo|cfo|executive|director|managing partner|president)\b.{0,35}\b(request|urgent|favor|transfer|confidential)\b", "Combines executive framing with an urgent or confidential request"),
            (r"\b(direct deposit|payroll|salary|bank routing|vendor bank)\b.{0,30}\b(update|change|verify|audit)\b", "Requests payroll, direct-deposit, or vendor bank-routing changes"),
            (r"\b(confidential|keep this private|do not call|between us|gift card)\b", "Uses secrecy, off-channel avoidance, or gift-card cues"),
        ],
        "support_patterns": [
            (r"\b(hr|human resources|finance desk|payroll desk)\b", "References internal HR or finance administration"),
        ],
    },
    {
        "subtype": "Technical Support Scam",
        "short_description": "Simulates IT helpdesk alerts regarding mailbox quotas, password sync, or device security.",
        "interpretation": (
            "The wording aligns with internal IT-support or security-helpdesk impersonation patterns."
        ),
        "core_patterns": [
            (r"\b(helpdesk|it support|service desk|system administrator|security team)\b", "Claims to originate from IT support or a system administrator"),
            (r"\b(mailbox|storage quota|email quota|password sync|synchronization token|vpn)\b", "References mailbox quota, password sync, or access tokens"),
            (r"\b(security patch|system alert|remote session|support ticket)\b", "Cites a technical alert, remote assistance, or support ticket"),
        ],
        "support_patterns": [
            (r"\b(maintenance window|server upgrade|directory)\b", "Uses technical infrastructure terminology"),
        ],
    },
    {
        "subtype": "Government or Tax Impersonation",
        "short_description": "Mimics tax authorities or statutory agencies with refund claims or filing-discrepancy notices.",
        "interpretation": (
            "The message contains tax or official-notice indicators commonly found in government impersonation lures."
        ),
        "core_patterns": [
            (r"\b(tax|irs|revenue|taxpayer|filing|transcript|refund disbursement)\b", "References tax filings, refunds, or revenue authorities"),
            (r"\b(administrative penalt|compliance notice|audit notice|official notice|legal action)\b", "Mentions statutory penalties, audits, or compliance warnings"),
        ],
        "support_patterns": [
            (r"\b(reconciliation|annual filing|discrepancy)\b", "References filing reconciliation or discrepancy notices"),
        ],
    },
    {
        "subtype": "Malware or Attachment-Based Phishing",
        "short_description": "Encourages opening attachments, enabling macros, or downloading executable/archive files.",
        "interpretation": (
            "The message instructs the recipient to open an attachment or download a file, which is consistent with payload-delivery lures."
        ),
        "core_patterns": [
            (r"\b(enable macros|enable content|enable editing|protected view)\b", "Prompts the user to enable document macros or editing"),
            (r"\b(attached|attachment|enclosed file|download)\b.{0,35}\b(\.zip|\.exe|\.scr|\.iso|\.docm|\.xlsm|\.html|viewer|patch|document)\b", "References downloading or opening an executable, archive, or scripted attachment"),
            (r"\b(open the attached|see attached)\b.{0,25}\b(invoice|form|document|report)\b", "Directs the user to open an attached document"),
        ],
        "support_patterns": [],
    },
]

_URGENCY_RE = re.compile(
    r"\b(urgent|immediately|within\s+\d+\s*(hours?|hrs?|h)|today|before midnight|right away|deadline|action required|expires?)\b",
    flags=re.IGNORECASE,
)


def extract_general_cues(subject: str, body: str) -> list[str]:
    """Extract neutral, non-accusatory structural cues observed in email text."""
    combined = f"{subject}\n{body}".strip()
    cues: list[str] = []
    urls = URL_RE.findall(combined)
    if urls:
        cues.append(f"Contains {len(urls)} URL(s) (URLs are not reputation-checked in offline Phase I mode).")
    if _URGENCY_RE.search(combined):
        cues.append("Contains urgent timeframe or immediate-action wording.")
    if re.search(r"\b(verify|confirm|password|login|invoice|payment)\b", combined, flags=re.IGNORECASE):
        cues.append("Contains account, login, or financial action terms.")
    return cues


def check_sender_observation(sender: str) -> str | None:
    """Return a cautious observation about an optional sender address without fabricating reputation."""
    s = (sender or "").strip()
    if not s:
        return None
    if "@" not in s or "." not in s.split("@")[-1]:
        return "The optional sender field does not resemble a standard email address format."
    domain = s.split("@")[-1].lower()
    free_webmail = ("gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "proton.me")
    if domain in free_webmail:
        return f"Sender uses a consumer webmail domain ({domain}); verify carefully if claiming institutional authority."
    return f"Sender domain observed: {domain} (not externally authenticated in offline mode)."


def analyze_phishing_subtypes(subject: str, body: str, sender: str = "") -> SubtypeAnalysisResult:
    """Run independent rule-based subtype inference on email text.

    Never claims ML probability; returns indicator-match strength labels.
    """
    combined = f"{subject or ''}\n{body or ''}".strip()
    general_cues = extract_general_cues(subject or "", body or "")
    sender_note = check_sender_observation(sender)
    has_url = bool(URL_RE.search(combined))
    has_urgency = bool(_URGENCY_RE.search(combined))

    findings: list[SubtypeFinding] = []
    for rule in _SUBTYPE_RULES:
        observed: list[str] = []
        core_hits = 0

        for pat, desc in rule["core_patterns"]:  # type: ignore[index]
            if re.search(pat, combined, flags=re.IGNORECASE):
                observed.append(desc)
                core_hits += 1

        for pat, desc in rule["support_patterns"]:  # type: ignore[index]
            if re.search(pat, combined, flags=re.IGNORECASE):
                observed.append(desc)

        if core_hits == 0:
            continue

        # Add contextual structural observations only when domain cues already fired
        if has_urgency and len(observed) >= 1:
            observed.append("Contains an urgent action timeframe")
        if has_url and rule["subtype"] in {
            "Credential Theft",
            "Delivery or Parcel Scam",
            "Technical Support Scam",
            "Government or Tax Impersonation",
            "Payment or Invoice Fraud",
        }:
            observed.append("Includes a URL in the message (not reputation-checked offline)")

        total_score = core_hits * 2 + (len(observed) - core_hits)
        if core_hits >= 2 and len(observed) >= 3:
            strength = "Strong indicator match"
        elif core_hits >= 1 and len(observed) >= 2:
            strength = "Moderate indicator match"
        else:
            strength = "Weak indicator match"

        findings.append(
            SubtypeFinding(
                subtype=str(rule["subtype"]),
                match_strength=strength,
                short_description=str(rule["short_description"]),
                observed_indicators=observed,
                interpretation=str(rule["interpretation"]),
                score=total_score,
            )
        )

    findings.sort(key=lambda f: f.score, reverse=True)

    # Require at least one Moderate/Strong match or >=2 indicators; otherwise avoid forcing a category
    strong_or_mod = [f for f in findings if f.match_strength in {"Strong indicator match", "Moderate indicator match"}]
    if strong_or_mod:
        return SubtypeAnalysisResult(
            is_determined=True,
            summary_message="Pattern-based subtype indicators identified.",
            findings=strong_or_mod[:3],
            general_cues=general_cues,
            sender_note=sender_note,
        )

    if findings:
        return SubtypeAnalysisResult(
            is_determined=True,
            summary_message="Only weak subtype indicators were observed; treat subtype inference cautiously.",
            findings=findings[:2],
            general_cues=general_cues,
            sender_note=sender_note,
        )

    return SubtypeAnalysisResult(
        is_determined=False,
        summary_message="Phishing detected — specific type could not be determined reliably.",
        findings=[],
        general_cues=general_cues,
        sender_note=sender_note,
    )
