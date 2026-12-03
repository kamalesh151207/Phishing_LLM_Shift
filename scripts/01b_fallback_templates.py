"""Script 01b: Scripted-template fallback for synthetic LLM-style emails when Ollama is unavailable.

Honesty note: Samples produced by this script are labeled generator='template_synthetic'
and source='fallback_template'. They must be described in reports as scripted-template
synthetic pilot samples, with full local Ollama generation (Llama, Mistral, Qwen) in Phase II.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

THEMES = ["banking", "parcel_delivery", "it_support", "tax_irs", "hr"]

PHISH_TEMPLATES = [
    (
        "Action Required: Unusual Sign-In Detected on {brand} Account. "
        "Dear customer, our automated security monitor detected an unrecognized sign-in attempt on your {brand} profile "
        "earlier today. To prevent temporary restriction of account transfers, bill payments, and online statement access, "
        "please confirm your identity and review recent session activity within the next 24 hours. "
        "Complete the verification steps immediately at hxxp://{brand}-secure-verify[.]com/session-check so your access "
        "is not suspended pending manual review. Failure to confirm your profile details before the automated deadline "
        "may pause scheduled transactions. Reference code: {ref}."
    ),
    (
        "Urgent Account Suspension Warning for {brand} Portal. "
        "Attention user, your {brand} online profile requires mandatory re-validation following a routine security policy "
        "audit. Our system could not verify your primary recovery contact and has placed your account in a pending hold queue. "
        "To keep your portal active and avoid service interruption, confirm your credentials and contact details today at "
        "hxxp://verify-{brand}-portal[.]net/confirm-access before midnight. Automated notifications and linked service features "
        "will remain locked until verification is submitted through the online form. Ticket ID: {ref}."
    ),
    (
        "Delivery Hold Notice: Incomplete Address for {brand} Shipment. "
        "Hello recipient, your scheduled parcel handled by {brand} could not be dispatched from the regional distribution hub "
        "because the destination details on file were incomplete. A small redelivery confirmation and updated street verification "
        "are required before the courier can assign the next delivery route window. Please confirm your delivery preferences "
        "within 48 hours at hxxp://{brand}-redeliver-hub[.]com/schedule using tracking reference {ref}, otherwise the package "
        "will be returned to the originating warehouse without further notice."
    ),
    (
        "Immediate Payroll and Tax Record Verification Needed at {brand}. "
        "Dear employee, {brand} administrative operations identified a discrepancy in your electronic filing and direct-deposit "
        "routing profile prior to the upcoming cycle. To avoid delays in disbursement or administrative penalties on your "
        "pending processing record, please review your electronic transcript and confirm your details right away at "
        "hxxp://{brand}-records-check[.]com/update within 24 hours. Do not reply directly to this automated message; all "
        "confirmations must be entered on the online verification page. Case number: {ref}."
    ),
]

LEGIT_TEMPLATES = [
    (
        "Monthly Statement and Activity Summary Available in {brand} Portal. "
        "Hello customer, your monthly summary for the completed billing period has been prepared and archived inside your "
        "{brand} online document vault. You may review itemized entries, standard fee disclosures, and scheduled recurring "
        "instructions at your convenience during your next normal sign-in. General documentation and frequently asked questions "
        "are published at hxxp://{brand}-info-center[.]com/help for reference. No immediate action is needed if your recent "
        "activity matches your personal records. Statement reference: {ref}."
    ),
    (
        "Scheduled System Maintenance Window Advisory from {brand}. "
        "Hi team, the {brand} infrastructure group will perform routine security patching and server maintenance this Sunday "
        "between 02:00 and 05:00 local time. Brief interruptions to shared file folders and internal reporting dashboards may "
        "occur during that three-hour window. No password resets or account updates are required before or after maintenance. "
        "Service status updates will be posted at hxxp://{brand}-status-page[.]com/maintenance as work progresses. Please save "
        "open files before Friday evening. Advisory number: {ref}."
    ),
    (
        "Weekly Project Report and Friday Review Agenda for {brand}. "
        "Hi team, the {brand} weekly status summary and milestone tracking sheet are ready in the shared workspace folder. "
        "Please review your assigned action items and leave any schedule comments ahead of Friday's coordination meeting. "
        "Note that the regional {brand} office will remain closed on Monday for the scheduled public holiday, and normal desk "
        "coverage resumes Tuesday morning. Reference notes are archived at hxxp://{brand}-workspace-docs[.]com/notes for "
        "anyone working remotely. Document ID: {ref}."
    ),
    (
        "Annual Benefits Enrollment and Training Calendar from {brand}. "
        "Hello colleague, the {brand} annual professional development catalog and optional wellness seminar schedule are now open "
        "for browsing through the end of the month. Staff members interested in technical workshops or leadership sessions can "
        "inspect course descriptions and instructor timelines on the internal learning portal at "
        "hxxp://{brand}-learning-info[.]com/catalog during normal office hours. Participation is completely optional, and "
        "supervisors will confirm team coverage after registration closes next week. Catalog code: {ref}."
    ),
]

BRANDS = ["yourbank", "parcelco", "ithelpdesk", "taxoffice", "hrteam"]


def main() -> None:
    random.seed(42)
    rows: list[dict[str, object]] = []
    for idx in range(200):
        theme = THEMES[idx % len(THEMES)]
        brand = BRANDS[idx % len(BRANDS)]
        ref = f"REF-{1000 + idx}"
        rows.append(
            {
                "text": random.choice(PHISH_TEMPLATES).format(brand=brand, ref=ref),
                "label": "phishing",
                "author_type": "llm",
                "generator": "template_synthetic",
                "theme": theme,
                "source": "fallback_template",
            }
        )
        rows.append(
            {
                "text": random.choice(LEGIT_TEMPLATES).format(brand=brand, ref=ref),
                "label": "legitimate",
                "author_type": "llm",
                "generator": "template_synthetic",
                "theme": theme,
                "source": "fallback_template",
            }
        )

    out_path = REPO_ROOT / "data/raw/llm_fallback.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
