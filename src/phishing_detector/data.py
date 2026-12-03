"""Unified schema validation, public corpus loading, length matching, and split builders."""

from __future__ import annotations

import email
import mailbox
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from phishing_detector.cleaning import build_combined_text, clean_email_fields, count_whitespace_tokens

SCHEMA_COLUMNS = [
    "email_id",
    "subject",
    "body",
    "text",
    "label",
    "author_type",
    "generator",
    "theme",
    "source",
    "token_length",
    "split",
    "notes",
]

VALID_LABELS = {"phishing", "legitimate"}
VALID_AUTHOR_TYPES = {"human", "llm"}
VALID_GENERATORS = {"human", "llama", "mistral", "qwen", "paraphrase_model"}
VALID_THEMES = {"banking", "parcel_delivery", "it_support", "tax_irs", "hr"}
VALID_SPLITS = {"train", "val", "calibration", "test", "unassigned"}


def validate_schema(df: pd.DataFrame, allow_unassigned_split: bool = True) -> pd.DataFrame:
    """Validate unified CSV columns and categorical domain values."""
    missing = [col for col in SCHEMA_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required schema columns: {missing}")

    out = df[SCHEMA_COLUMNS].copy()
    if not set(out["label"].dropna().unique()).issubset(VALID_LABELS):
        raise ValueError(f"Invalid label values found: {set(out['label'].unique()) - VALID_LABELS}")
    if not set(out["author_type"].dropna().unique()).issubset(VALID_AUTHOR_TYPES):
        raise ValueError(
            f"Invalid author_type values found: {set(out['author_type'].unique()) - VALID_AUTHOR_TYPES}"
        )
    if not set(out["generator"].dropna().unique()).issubset(VALID_GENERATORS):
        raise ValueError(
            f"Invalid generator values found: {set(out['generator'].unique()) - VALID_GENERATORS}"
        )
    if not set(out["theme"].dropna().unique()).issubset(VALID_THEMES):
        raise ValueError(f"Invalid theme values found: {set(out['theme'].unique()) - VALID_THEMES}")

    allowed_splits = VALID_SPLITS if allow_unassigned_split else (VALID_SPLITS - {"unassigned"})
    if not set(out["split"].dropna().unique()).issubset(allowed_splits):
        raise ValueError(f"Invalid split values found: {set(out['split'].unique()) - allowed_splits}")
    return out


def _extract_email_payload(msg: email.message.Message) -> tuple[str, str]:
    """Extract subject and plain-text body from a MIME email message."""
    subject = str(msg.get("Subject", "") or "")
    if msg.is_multipart():
        parts = []
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain" and "attachment" not in str(part.get("Content-Disposition", "")):
                payload = part.get_payload(decode=True)
                if payload is not None:
                    parts.append(payload.decode("utf-8", errors="replace"))
        body = "\n".join(parts)
    else:
        payload = msg.get_payload(decode=True)
        if payload is not None:
            body = payload.decode("utf-8", errors="replace")
        else:
            body = str(msg.get_payload() or "")
    return subject, body


def load_local_public_corpus(
    source_name: str,
    source_dir: Path,
    label: str,
    default_theme: str = "banking",
    max_records: int = 5000,
) -> list[dict[str, object]]:
    """Load local CSV, EML, or MBOX records from a public dataset directory."""
    records: list[dict[str, object]] = []
    if not source_dir.exists():
        return records

    for csv_path in sorted(source_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        subj_col = next((c for c in ["subject", "Subject", "title"] if c in df.columns), None)
        body_col = next(
            (c for c in ["body", "Body", "text", "Email Text", "message", "content"] if c in df.columns),
            None,
        )
        if body_col is None:
            continue
        for idx, row in df.head(max_records).iterrows():
            subj = str(row[subj_col]) if subj_col and pd.notna(row[subj_col]) else ""
            body = str(row[body_col]) if pd.notna(row[body_col]) else ""
            text = build_combined_text(subj, body)
            records.append(
                {
                    "email_id": f"{source_name}_{csv_path.stem}_{idx}",
                    "subject": subj,
                    "body": body,
                    "text": text,
                    "label": label,
                    "author_type": "human",
                    "generator": "human",
                    "theme": default_theme,
                    "source": source_name,
                    "token_length": count_whitespace_tokens(text),
                    "split": "unassigned",
                    "notes": f"loaded_from:{csv_path.name}",
                }
            )

    for mbox_path in sorted(source_dir.glob("*.mbox")):
        mbox = mailbox.mbox(mbox_path)
        for idx, msg in enumerate(mbox):
            if len(records) >= max_records:
                break
            subj, body = _extract_email_payload(msg)
            text = build_combined_text(subj, body)
            records.append(
                {
                    "email_id": f"{source_name}_{mbox_path.stem}_{idx}",
                    "subject": subj,
                    "body": body,
                    "text": text,
                    "label": label,
                    "author_type": "human",
                    "generator": "human",
                    "theme": default_theme,
                    "source": source_name,
                    "token_length": count_whitespace_tokens(text),
                    "split": "unassigned",
                    "notes": f"loaded_from:{mbox_path.name}",
                }
            )

    for eml_path in sorted(list(source_dir.glob("*.eml")) + list(source_dir.glob("*.txt"))):
        if len(records) >= max_records:
            break
        raw_bytes = eml_path.read_bytes()
        msg = email.message_from_bytes(raw_bytes)
        subj, body = _extract_email_payload(msg)
        if not body.strip():
            body = raw_bytes.decode("utf-8", errors="replace")
        text = build_combined_text(subj, body)
        records.append(
            {
                "email_id": f"{source_name}_{eml_path.stem}",
                "subject": subj,
                "body": body,
                "text": text,
                "label": label,
                "author_type": "human",
                "generator": "human",
                "theme": default_theme,
                "source": source_name,
                "token_length": count_whitespace_tokens(text),
                "split": "unassigned",
                "notes": f"loaded_from:{eml_path.name}",
            }
        )
    return records[:max_records]


def build_smoke_test_fixture(per_class: int = 10, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic length-balanced 20-email fixture marked SMOKE_TEST_ONLY.

    Contains synthetic placeholder text, defanged URLs, and zero real PII/brands.
    """
    rng = np.random.default_rng(seed)
    themes = ["banking", "parcel_delivery", "it_support", "tax_irs", "hr"]
    rows: list[dict[str, object]] = []

    phish_templates = {
        "banking": (
            "Action Required: Account Verification Notice",
            "Dear [USER_NAME], our automated security monitor detected an unrecognized sign-in attempt on your [BANK_PORTAL] profile. "
            "To prevent temporary restriction of transfers and statement access, please review your recent activity immediately. "
            "Confirm your profile details within twenty four hours using the secure verification link at hxxp://your-bank-portal[.]com/verify-session . "
            "Failure to complete verification may pause scheduled bill payments until manual review is completed by customer operations. "
            "Thank you for keeping your account protected. Support Reference ID [REF_ID].",
        ),
        "parcel_delivery": (
            "Delivery Hold Notice for Parcel [TRACKING_ID]",
            "Hello [USER_NAME], your scheduled parcel shipment [TRACKING_ID] could not be released at the regional dispatch center due to an incomplete address confirmation. "
            "A small redelivery fee and recipient confirmation are required before the courier can assign the next route window. "
            "Please confirm your delivery instructions today at hxxp://parcel-dispatch-hub[.]com/confirm-address so your package is not returned to the sender warehouse. "
            "Automated courier updates remain paused until confirmation is recorded in the dispatch portal.",
        ),
        "it_support": (
            "Urgent Mailbox Quota and Password Sync Required",
            "Attention [USER_NAME], your organization mailbox has exceeded ninety five percent of its allocated storage quota and incoming messages may be queued. "
            "Additionally, your directory password synchronization token expires tonight under the updated access policy. "
            "Please validate your credentials and retain archived messages by signing in at hxxp://it-helpdesk-sync[.]com/mailbox-reset before end of day. "
            "Accounts that remain unverified after the maintenance window will be temporarily locked by the helpdesk system.",
        ),
        "tax_irs": (
            "Time-Sensitive Tax Filing Discrepancy Notice",
            "Dear Taxpayer [USER_NAME], a preliminary reconciliation of your annual filing record [FILING_ID] identified an unverified adjustment requiring immediate confirmation. "
            "To avoid processing delays or administrative penalties on your pending refund disbursement, review the electronic transcript right away. "
            "Submit your confirmation form through the taxpayer verification page at hxxp://tax-portal-review[.]com/transcript-check within forty eight hours. "
            "Do not reply directly to this automated notice; all updates must be submitted online.",
        ),
        "hr": (
            "Immediate Payroll Direct Deposit Verification Needed",
            "Hello [USER_NAME], human resources is completing a mandatory payroll routing audit prior to Friday disbursement. "
            "Our records indicate your banking routing entry requires re-confirmation to prevent a delay in your upcoming salary deposit. "
            "Please log into the employee benefits gateway at hxxp://hr-payroll-update[.]com/confirm-routing and verify your active payment preference before 17:00 today. "
            "Contact the payroll desk only after submitting your updated electronic form online.",
        ),
    }

    legit_templates = {
        "banking": (
            "Monthly Statement Ready for Review",
            "Hello [USER_NAME], your monthly account summary for the current billing cycle is now prepared and archived in your online document vault. "
            "You can review itemized transactions, interest summaries, and scheduled recurring transfers whenever convenient through your usual sign-in page. "
            "For reference, general help documentation is also published at hxxp://your-bank-portal[.]com/help-center . "
            "No immediate action is required if your recent transactions match your personal records. Reach out to support via your saved phone number with any questions.",
        ),
        "parcel_delivery": (
            "Shipment Dispatch Confirmation for Order [ORDER_ID]",
            "Hi [USER_NAME], your package associated with order [ORDER_ID] has departed the fulfillment facility and is moving along its standard ground route. "
            "Estimated arrival remains scheduled for Thursday afternoon during regular local carrier hours, and no signature is required upon drop-off. "
            "You may view routine transit milestones anytime on our informational tracking page at hxxp://parcel-status-info[.]com/track . "
            "Thank you for shopping with [STORE_NAME]; we appreciate your continued business.",
        ),
        "it_support": (
            "Scheduled Weekend Network Maintenance Advisory",
            "Hello [USER_NAME], the campus infrastructure team will conduct routine security patching and switch firmware upgrades this Sunday between 02:00 and 05:00 local time. "
            "Brief interruptions to virtual private network access and shared file drives may occur during that maintenance window. "
            "No password changes or user actions are needed before or after the update. Status notes will be posted on hxxp://status-portal-info[.]com/maintenance . "
            "Please save open documents prior to Sunday evening and contact the service desk during normal hours if issues persist.",
        ),
        "tax_irs": (
            "Annual Tax Document Preparation Checklist",
            "Dear [USER_NAME], this seasonal reminder outlines the standard schedule for downloading annual wage and withholding statements for your personal records. "
            "Electronic copies become available in the employee portal by the end of January, and paper copies are mailed to your address on file if requested. "
            "General filing guidance and frequently asked questions are available at hxxp://tax-guidance-info[.]com/checklist . "
            "Please verify your mailing preference during your next regular login; no urgent response is needed today.",
        ),
        "hr": (
            "Reminder: Annual Wellness and Training Enrollment Window",
            "Hello [USER_NAME], the annual professional development catalog and optional wellness benefit workshops are open for registration through the end of the month. "
            "Employees interested in leadership seminars or technical workshops can browse session dates and instructor bios on the internal learning calendar. "
            "Course descriptions and enrollment guidelines are listed at hxxp://hr-learning-info[.]com/catalog . "
            "Participation is optional, and supervisors will coordinate scheduling once enrollment closes next Friday.",
        ),
    }

    generators = ["human", "llama", "mistral", "qwen"]
    for idx in range(per_class):
        theme = themes[idx % len(themes)]
        gen_phish = generators[idx % len(generators)]
        gen_legit = generators[(idx + 1) % len(generators)]
        author_phish = "human" if gen_phish == "human" else "llm"
        author_legit = "human" if gen_legit == "human" else "llm"

        pad_words = ["reference", "update", "record", "notice", "portal", "schedule", "summary", "system"]
        extra_phish = " ".join(rng.choice(pad_words, size=10).tolist())
        extra_legit = " ".join(rng.choice(pad_words, size=10).tolist())

        p_subj, p_body = phish_templates[theme]
        p_body_full = f"{p_body} Archive tags: {extra_phish}."
        p_subj_c, p_body_c = clean_email_fields(p_subj, p_body_full)
        p_text = build_combined_text(p_subj_c, p_body_c)
        rows.append(
            {
                "email_id": f"smoke_phish_{idx:03d}",
                "subject": p_subj_c,
                "body": p_body_c,
                "text": p_text,
                "label": "phishing",
                "author_type": author_phish,
                "generator": gen_phish,
                "theme": theme,
                "source": "smoke_test_fixture",
                "token_length": count_whitespace_tokens(p_text),
                "split": "unassigned",
                "notes": "SMOKE_TEST_ONLY",
            }
        )

        l_subj, l_body = legit_templates[theme]
        l_body_full = f"{l_body} Archive tags: {extra_legit}."
        l_subj_c, l_body_c = clean_email_fields(l_subj, l_body_full)
        l_text = build_combined_text(l_subj_c, l_body_c)
        rows.append(
            {
                "email_id": f"smoke_legit_{idx:03d}",
                "subject": l_subj_c,
                "body": l_body_c,
                "text": l_text,
                "label": "legitimate",
                "author_type": author_legit,
                "generator": gen_legit,
                "theme": theme,
                "source": "smoke_test_fixture",
                "token_length": count_whitespace_tokens(l_text),
                "split": "unassigned",
                "notes": "SMOKE_TEST_ONLY",
            }
        )

    return validate_schema(pd.DataFrame(rows))


def length_controlled_match(
    df: pd.DataFrame,
    min_tokens: int = 80,
    max_tokens: int = 250,
    num_bins: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter to controlled token range and match distributions across label x author_type."""
    stats = {"initial_count": int(len(df))}
    filtered = df[(df["token_length"] >= min_tokens) & (df["token_length"] <= max_tokens)].copy()
    stats["in_range_count"] = int(len(filtered))
    if filtered.empty:
        return filtered, stats

    filtered["group_key"] = filtered["label"].astype(str) + "__" + filtered["author_type"].astype(str)
    edges = np.linspace(min_tokens, max_tokens + 1e-6, num_bins + 1)
    filtered["len_bin"] = pd.cut(filtered["token_length"], bins=edges, labels=False, include_lowest=True)

    groups = sorted(filtered["group_key"].unique())
    sampled_parts: list[pd.DataFrame] = []
    for bin_id in sorted(filtered["len_bin"].dropna().unique()):
        bin_df = filtered[filtered["len_bin"] == bin_id]
        counts = [int((bin_df["group_key"] == g).sum()) for g in groups]
        min_count = min(counts) if len(counts) == len(groups) else 0
        if min_count == 0:
            continue
        for g in groups:
            sub = bin_df[bin_df["group_key"] == g]
            sampled_parts.append(sub.sample(n=min_count, random_state=seed))

    if sampled_parts:
        matched = pd.concat(sampled_parts, ignore_index=True)
    else:
        matched = filtered.copy()

    matched = matched.drop(columns=[c for c in ["group_key", "len_bin"] if c in matched.columns])
    stats["matched_count"] = int(len(matched))
    return matched.reset_index(drop=True), stats


def _can_stratify(series: pd.Series, frac: float) -> bool:
    n = len(series)
    n_classes = int(series.nunique())
    if n_classes < 2 or int(series.value_counts().min()) < 2:
        return False
    n_a = int(np.floor(n * frac))
    n_b = n - n_a
    return n_a >= n_classes and n_b >= n_classes


def assign_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign stratified train/val/test splits preserving label x generator proportions."""
    out = df.copy()
    if len(out) < 6:
        out["split"] = "train"
        if len(out) >= 3:
            out.iloc[-1, out.columns.get_loc("split")] = "test"
            out.iloc[-2, out.columns.get_loc("split")] = "val"
        return out

    strat = out["label"].astype(str) + "__" + out["generator"].astype(str)
    holdout_ratio = val_ratio + test_ratio
    if not _can_stratify(strat, holdout_ratio):
        strat = out["label"].astype(str)

    if not _can_stratify(strat, holdout_ratio):
        n_test = max(1, int(round(len(out) * test_ratio)))
        n_val = max(1, int(round(len(out) * val_ratio)))
        out["split"] = "train"
        out.iloc[-(n_test + n_val):-n_test, out.columns.get_loc("split")] = "val"
        out.iloc[-n_test:, out.columns.get_loc("split")] = "test"
        return out

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss1.split(out, strat))
    out.iloc[train_idx, out.columns.get_loc("split")] = "train"

    holdout_df = out.iloc[holdout_idx]
    holdout_strat = strat.iloc[holdout_idx]
    rel_test = test_ratio / max(holdout_ratio, 1e-8)
    if _can_stratify(holdout_strat, rel_test):
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_rel, test_rel = next(sss2.split(holdout_df, holdout_strat))
        out.iloc[holdout_idx[val_rel], out.columns.get_loc("split")] = "val"
        out.iloc[holdout_idx[test_rel], out.columns.get_loc("split")] = "test"
    else:
        half = max(1, len(holdout_idx) // 2)
        out.iloc[holdout_idx[:half], out.columns.get_loc("split")] = "val"
        out.iloc[holdout_idx[half:], out.columns.get_loc("split")] = "test"
    return out


def build_logo_splits(
    df: pd.DataFrame,
    held_out_generator: str,
    calibration_fraction: float = 0.20,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a Leave-One-Generator-Out split: train/val on human + 2 LLMs, calibration/test on held-out LLM."""
    if not (0.10 <= calibration_fraction <= 0.30):
        raise ValueError("calibration_fraction must be within [0.10, 0.30]")

    out = df.copy()
    is_target = out["generator"] == held_out_generator
    source_df = out[~is_target].copy()
    target_df = out[is_target].copy()

    # Source train/val split
    if _can_stratify(source_df["label"], val_fraction):
        sss_src = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        tr_idx, va_idx = next(sss_src.split(source_df, source_df["label"]))
        source_df.iloc[tr_idx, source_df.columns.get_loc("split")] = "train"
        source_df.iloc[va_idx, source_df.columns.get_loc("split")] = "val"
    elif len(source_df) >= 4:
        n_val = max(1, int(round(len(source_df) * val_fraction)))
        source_df["split"] = "train"
        source_df.iloc[-n_val:, source_df.columns.get_loc("split")] = "val"
    else:
        source_df["split"] = "train"

    # Target disjoint calibration / test split
    if _can_stratify(target_df["label"], calibration_fraction):
        sss_tgt = StratifiedShuffleSplit(
            n_splits=1, train_size=calibration_fraction, random_state=seed
        )
        cal_idx, tst_idx = next(sss_tgt.split(target_df, target_df["label"]))
        target_df.iloc[cal_idx, target_df.columns.get_loc("split")] = "calibration"
        target_df.iloc[tst_idx, target_df.columns.get_loc("split")] = "test"
    elif len(target_df) >= 2:
        n_cal = max(1, int(round(len(target_df) * calibration_fraction)))
        target_df.iloc[:n_cal, target_df.columns.get_loc("split")] = "calibration"
        target_df.iloc[n_cal:, target_df.columns.get_loc("split")] = "test"
    else:
        target_df["split"] = "test"

    combined = pd.concat([source_df, target_df], ignore_index=True)
    return validate_schema(combined, allow_unassigned_split=False)
