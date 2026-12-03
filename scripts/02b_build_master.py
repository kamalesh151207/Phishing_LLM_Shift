"""Script 02b: Build length-bounded master.csv from Nazario/phishing + SpamAssassin/Enron ham + LLM/fallback."""

from __future__ import annotations

import email
import glob
import mailbox
import os
import random
import re
import sys
import tarfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.cleaning import clean_text


def _extract_body_from_message(msg: email.message.Message) -> str:
    """Extract plain text (or stripped HTML) from a MIME email message."""
    subj = str(msg.get("Subject", "") or "")
    plain_parts: list[str] = []
    html_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition", "") or "")
            if "attachment" in disp:
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            decoded = payload.decode("utf-8", errors="ignore")
            if ctype == "text/plain":
                plain_parts.append(decoded)
            elif ctype == "text/html":
                html_parts.append(decoded)
    else:
        payload = msg.get_payload(decode=True)
        decoded = payload.decode("utf-8", errors="ignore") if payload is not None else str(msg.get_payload() or "")
        if msg.get_content_type() == "text/html":
            html_parts.append(decoded)
        else:
            plain_parts.append(decoded)

    raw_body = "\n".join(plain_parts) if plain_parts else "\n".join(html_parts)
    combined = f"{subj}\n\n{raw_body}" if subj.strip() else raw_body
    return clean_text(combined)


def _load_email_dir_or_mbox(search_dirs: list[Path], label: str, source: str, limit: int = 400) -> list[dict[str, object]]:
    """Load emails from directories of individual files or .mbox archives."""
    rows: list[dict[str, object]] = []
    files: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            files.extend([p for p in d.rglob("*") if p.is_file()])
    random.shuffle(files)

    for fpath in files:
        if len(rows) >= limit:
            break
        if fpath.suffix.lower() in {".gz", ".bz2", ".tar", ".zip"}:
            continue
        try:
            # Handle mbox files if multiple From_ separators appear
            head_bytes = fpath.read_bytes()[:256]
            if fpath.suffix.lower() == ".mbox" or head_bytes.startswith(b"From "):
                try:
                    mbox = mailbox.mbox(fpath)
                    if len(mbox) > 1:
                        for msg in mbox:
                            if len(rows) >= limit:
                                break
                            text = _extract_body_from_message(msg)
                            n_tok = len(text.split())
                            if 80 <= n_tok <= 400:
                                rows.append(
                                    {
                                        "text": text,
                                        "label": label,
                                        "author_type": "human",
                                        "generator": "human",
                                        "theme": "unknown",
                                        "source": source,
                                    }
                                )
                        continue
                except Exception:
                    pass

            with fpath.open("rb") as fh:
                msg = email.message_from_binary_file(fh)
            text = _extract_body_from_message(msg)
            n_tok = len(text.split())
            if 80 <= n_tok <= 400:
                rows.append(
                    {
                        "text": text,
                        "label": label,
                        "author_type": "human",
                        "generator": "human",
                        "theme": "unknown",
                        "source": source,
                    }
                )
        except Exception:
            continue
    return rows


def main() -> None:
    random.seed(42)
    raw_dir = REPO_ROOT / "data/raw"
    rows: list[dict[str, object]] = []

    # Try extracting tarballs if present and not yet extracted
    for tar_name in ["nazario.tar.gz", "spamassassin.tar.bz2", "spamassassin.tar.gz"]:
        tar_path = raw_dir / tar_name
        if tar_path.exists():
            try:
                with tarfile.open(tar_path, "r:*") as tf:
                    tf.extractall(raw_dir)
            except Exception as exc:
                print(f"Warning: could not extract {tar_path}: {exc}")

    # ---- Human phishing (Nazario or CSV fallback) ----
    phish_dirs = [p for p in raw_dir.glob("*phishing*") if p.is_dir()] + [raw_dir / "nazario"]
    phish_rows = _load_email_dir_or_mbox(phish_dirs, label="phishing", source="nazario", limit=400)
    if not phish_rows and (raw_dir / "phishing.csv").exists():
        pdf = pd.read_csv(raw_dir / "phishing.csv")
        text_col = next((c for c in ["text", "Email Text", "body", "email"] if c in pdf.columns), None)
        if text_col:
            for txt in pdf[text_col].dropna().astype(str).tolist()[:400]:
                cleaned = clean_text(txt)
                if 40 <= len(cleaned.split()) <= 400:
                    phish_rows.append(
                        {
                            "text": cleaned,
                            "label": "phishing",
                            "author_type": "human",
                            "generator": "human",
                            "theme": "unknown",
                            "source": "phishing_csv",
                        }
                    )
    rows.extend(phish_rows)

    # ---- Human legitimate (SpamAssassin easy_ham / Enron) ----
    ham_dirs = [raw_dir / "easy_ham", raw_dir / "spamassassin"] + [
        p for p in raw_dir.glob("*easy_ham*") if p.is_dir()
    ]
    ham_rows = _load_email_dir_or_mbox(ham_dirs, label="legitimate", source="easy_ham", limit=400)
    rows.extend(ham_rows)

    # ---- LLM fallback or Ollama output ----
    for fname in ["llm_fallback.csv", "llm_ollama.csv"]:
        fpath = raw_dir / fname
        if fpath.exists():
            ldf = pd.read_csv(fpath)
            for rec in ldf.to_dict("records"):
                rec["text"] = clean_text(str(rec.get("text", "")))
                rows.append(rec)

    if not rows:
        raise RuntimeError("Zero rows collected. Download human corpora or run 01b_fallback_templates.py.")

    df = pd.DataFrame(rows)
    df = df[df["text"].astype(str).str.strip().astype(bool)].copy()
    df["email_id"] = range(len(df))
    df["token_length"] = df["text"].astype(str).str.split().str.len()
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    out_path = REPO_ROOT / "data/processed/master.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(df.groupby(["label", "author_type"]).size())


if __name__ == "__main__":
    main()
