"""Script 13b: Build Phase_I_Report.docx with embedded pilot metrics and evidence figures."""

from __future__ import annotations

import json
import os
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    os.chdir(REPO_ROOT)
    metrics_path = Path("reports/metrics.json")
    if not metrics_path.exists():
        raise FileNotFoundError("reports/metrics.json not found. Run scripts/05b_train_real.py first.")

    with metrics_path.open(encoding="utf-8") as fh:
        m = json.load(fh)
    lr = m["logreg"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 1.5

    # ---------- Cover ----------
    for text, size, bold in [
        ("A PROJECT REPORT", 16, True),
        ("PHASE I", 14, True),
        ("", 10, False),
        (
            "Robust Phishing Detection under LLM Generator Shift\n"
            "and Paraphrase Attacks: A Length-Controlled,\n"
            "False-Positive-Focused Evaluation",
            14,
            True,
        ),
        ("", 12, False),
        ("Submitted by", 11, False),
        ("PETCHIAMMAL N\n(Register No: 25202005)", 12, True),
        ("", 11, False),
        ("in partial fulfillment for the award of the degree of", 11, False),
        ("MASTER OF ENGINEERING\nin\nBIOMETRICS AND CYBERSECURITY", 12, True),
        ("Department of ME-BCS | Guide: Dr. S. Kousalyadevi", 11, False),
        ("", 10, False),
        ("RATHINAM TECHNICAL CAMPUS, COIMBATORE\n(AUTONOMOUS)", 12, True),
        ("ANNA UNIVERSITY: CHENNAI – 600 025", 12, True),
        ("DECEMBER 2026", 12, True),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold

    doc.add_page_break()

    # ---------- Abstract ----------
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Phishing remains a primary vector for credential theft, and large language models "
        "(LLMs) have lowered the cost of producing fluent, context-aware phishing emails. "
        "The base paper by Gutierrez et al. (2026) reports a 28.0 percentage-point F1 drop "
        "when a stylometric detector is trained on one LLM and evaluated on another, while "
        "the area under the ROC curve stays above 0.96 — indicating a threshold-calibration "
        "problem rather than a loss of discriminative signal. However, the base paper's task "
        "is human-phishing versus LLM-phishing; it does not include legitimate email, does "
        "not control for length, and does not test paraphrase attacks. Phase I delivers a "
        "validated pipeline and pilot results; the full three-generator matrix, "
        "paraphrase-attack test, and DistilBERT evaluation are Phase II. On the pilot test set "
        f"of {lr['n_test']} emails, Logistic Regression on TF-IDF features achieved "
        f"F1 = {lr['f1']:.3f}, AUC = {lr['auc']:.3f}, and FPR = {lr['fpr_at_95_recall']:.3f} "
        "at 95% recall. DistilBERT and hybrid fusion are planned for Phase II."
    )
    doc.add_paragraph(
        "Keywords: phishing detection, LLM-generated text, TF-IDF, "
        "logistic regression, false positive rate, threshold calibration."
    )

    doc.add_page_break()

    # ---------- 1 Introduction ----------
    doc.add_heading("1 Introduction", level=1)
    doc.add_paragraph(
        "Phishing continues to dominate credential-theft and initial-access incidents. "
        "LLMs now allow adversaries to produce grammatically correct, contextually coherent "
        "phishing emails at scale, degrading the effectiveness of filters tuned against the "
        "surface anomalies of earlier campaigns."
    )

    # ---------- 2 Related Work ----------
    doc.add_heading("2 Related Work", level=1)
    doc.add_paragraph(
        "Gutierrez et al. (2026) assemble 9,986 phishing emails (4,986 LLM-generated across "
        "GPT-4.1, DeepSeek 3.2, and Llama 3.3 70B, and 5,000 human-written from public corpora), "
        "extract 17 stylometric features, and evaluate Logistic Regression and XGBoost under "
        "intra-model, cross-model, threshold-recalibrated, and pooled conditions. Intra-model "
        "F1 reaches 0.999; cross-model F1 drops by 28.0 percentage points at the default 0.5 "
        "threshold; AUC remains above 0.96 in every off-diagonal cell; recalibration on a small "
        "target slice reduces the gap to 4.0 percentage points; pooled training reaches F1 = 0.997. "
        "The work does not include legitimate emails, does not control for length, and identifies "
        "paraphrase attacks as future work."
    )

    # ---------- 3 Gap ----------
    doc.add_heading("3 Gap and Position of This Project", level=1)
    t = doc.add_table(rows=1, cols=3)
    t.style = "Table Grid"
    hdr = t.rows[0].cells
    hdr[0].text = "Dimension"
    hdr[1].text = "Base paper"
    hdr[2].text = "This project"
    for row in [
        ("Task", "Human phishing vs LLM phishing", "Phishing vs legitimate"),
        ("Legitimate class", "Absent", "Present (human + LLM)"),
        ("Length control", "Not controlled", "Length-controlled"),
        ("Features", "17 stylometric", "TF-IDF + style + URL (Phase II)"),
        ("Models", "LR, XGBoost", "TF-IDF + LR / SVM"),
        ("Attack test", "Future work", "Paraphrase attack (Phase II)"),
        ("Primary metric", "F1 / AUC", "FPR at 95% recall, plus F1 / AUC"),
        ("Demo", "None", "Streamlit dashboard"),
    ]:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = v

    doc.add_paragraph(
        "This project is an extension of Gutierrez et al. (2026), not a claim of precedence. "
        "The contribution of Phase I is the design and pilot validation of a deployment-focused, "
        "length-controlled, false-positive-aware evaluation."
    )

    # ---------- 4 Methodology ----------
    doc.add_heading("4 Methodology (Phase I Pilot)", level=1)
    doc.add_paragraph(
        "The pilot corpus combines human phishing, human legitimate, and scripted-template "
        "synthetic LLM-style emails across five themes (banking, parcel delivery, IT support, "
        "tax/IRS, HR). Emails are cleaned (headers, dates, and source-specific tokens removed), "
        "length-bounded to 80–400 whitespace tokens, and split into 80/20 stratified train/test. "
        "Two models are trained: Logistic Regression and Calibrated Linear SVM, both on TF-IDF "
        "word 1–2-grams (min_df=2, max 20,000 features). The primary metric is false positive "
        "rate at 95% recall, because blocking legitimate email is the operational failure that "
        "users experience directly."
    )

    # ---------- 5 Results with images ----------
    doc.add_heading("5 Pilot Results", level=1)
    doc.add_paragraph(
        "All numbers below are from actual runs on the pilot corpus and are reproducible via "
        "scripts 02b_build_master.py and 05b_train_real.py. Note that high in-distribution "
        "scores (AUC = 1.000) reflect two pilot artifacts: distinct historical phrasing between "
        "Nazario and SpamAssassin, and repeated template structures in the 400 scripted-template "
        "samples. Phase II cross-generator leave-one-out evaluation, Ollama generation, and "
        "shortcut diagnostics address these effects directly."
    )

    t = doc.add_table(rows=1, cols=5)
    t.style = "Table Grid"
    for i, h in enumerate(["Model", "F1", "AUC", "FPR @ 95% recall", "Test size"]):
        t.rows[0].cells[i].text = h
    for name in ["logreg", "svm"]:
        r = m[name]
        cells = t.add_row().cells
        cells[0].text = name
        cells[1].text = f"{r['f1']:.3f}"
        cells[2].text = f"{r['auc']:.3f}"
        cells[3].text = f"{r['fpr_at_95_recall']:.3f}"
        cells[4].text = str(r["n_test"])

    for heading, img_path in [
        ("Figure 1 — Confusion matrix (Logistic Regression)", "reports/figures/confusion_logreg.png"),
        ("Figure 2 — ROC curve (Logistic Regression)", "reports/figures/roc_logreg.png"),
        ("Figure 3 — Precision–Recall curve (Logistic Regression)", "reports/figures/pr_logreg.png"),
        ("Figure 4 — Confusion matrix (Linear SVM)", "reports/figures/confusion_svm.png"),
        ("Figure 5 — ROC curve (Linear SVM)", "reports/figures/roc_svm.png"),
    ]:
        doc.add_heading(heading, level=2)
        if Path(img_path).exists():
            doc.add_picture(img_path, width=Inches(4.5))

    # ---------- 6 Dashboard ----------
    doc.add_heading("6 Dashboard", level=1)
    doc.add_paragraph(
        "A Streamlit dashboard (app/dashboard.py) allows an analyst to paste an email and "
        "receive a PHISHING or LEGITIMATE label with a confidence score and the top contributing "
        "words. The dashboard also displays the metrics table and the confusion matrix. "
        "It reads trained artifacts from models/ and must not be used with untrained placeholders."
    )

    # ---------- 7 Limitations ----------
    doc.add_heading("7 Limitations and Phase II Plan", level=1)
    doc.add_paragraph(
        "Phase I delivers a validated pipeline and pilot numbers, not the full evaluation. "
        "Where local LLM generation was unavailable during the Phase I pilot, LLM-side samples "
        "were produced via a scripted template and are labelled accordingly; full Ollama-based "
        "generation with Llama 3.1, Mistral 7B, and Qwen 2.5 is scheduled for Phase II. "
        "Additional limitations: (i) the pilot corpus is smaller than the base paper's 9,986-email "
        "corpus; (ii) cross-generator leave-one-out evaluation and paraphrase attacks are Phase II; "
        "and (iii) DistilBERT and hybrid fusion are planned for Phase II."
    )

    # ---------- 8 Ethics ----------
    doc.add_heading("8 Ethics and Safety", level=1)
    doc.add_paragraph(
        "All synthetic emails use placeholder brands, defanged URLs (e.g., hxxp://example[.]com), "
        "and no real recipients. Generation is confined to a declared defensive-research framing. "
        "Public corpora are used under their respective licenses and are not redistributed. "
        "No prompt-injection or guardrail-circumvention technique is used. Model refusals, if any, "
        "are recorded and not bypassed. The project has guide approval."
    )

    # ---------- 9 Conclusion ----------
    doc.add_heading("9 Conclusion", level=1)
    doc.add_paragraph(
        "This project is an extension of Gutierrez et al. (2026). It does not claim originality "
        "or precedence; it extends the base paper to the legitimate-inclusive filtering task with "
        "an explicit false-positive focus. All reported numbers are from actual pilot runs; full "
        "three-generator and paraphrase-attack evaluation is scheduled for Phase II."
    )

    # ---------- References ----------
    doc.add_heading("References", level=1)
    for ref in [
        "Gutierrez, R., Villegas-Ch, W., and Govea, J. (2026). Cross-model evaluation of phishing "
        "detectors against LLM-generated emails. Frontiers in Big Data 9:1883452. "
        "doi:10.3389/fdata.2026.1883452.",
        "Nazario, J. (2007). Phishing corpus. monkey.org/~jose/phishing/.",
        "Apache SpamAssassin (2003). Public mail corpus. spamassassin.apache.org/old/publiccorpus/.",
    ]:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.3)

    doc.save("reports/Phase_I_Report.docx")
    print("Wrote reports/Phase_I_Report.docx")


if __name__ == "__main__":
    main()
