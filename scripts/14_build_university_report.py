"""Script 14: Build university-standard Phase I Project Report (DOCX + PDF).

Transfers the structure, cover hierarchy, Bonafide Certificate, Acknowledgement,
preliminary pages, heading styles, captions, and Roman/Arabic pagination from
the reference template onto Petchiammal N's phishing detection Phase I project.

Outputs:
  - reports/Phase_I_Report.docx
  - reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT.docx
  - reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT.pdf
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    PageBreak,
    PageTemplate,
    Paragraph as RLParagraph,
    Spacer,
    Table as RLTable,
    TableStyle as RLTableStyle,
    NextPageTemplate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

PROJECT_TITLE = (
    "Robust Phishing Detection under LLM Generator Shift and Paraphrase Attacks: "
    "A Length-Controlled, False-Positive-Focused Evaluation"
)
STUDENT_NAME = "PETCHIAMMAL N"
REGISTER_NO = "25202005"
SUPERVISOR_NAME = "DR. KOUSALYADEVI S"
HOD_NAME = "Dr. D. SELVA PANDIAN M.E., Ph.D.,"


def load_pilot_metrics() -> dict[str, Any]:
    metrics_path = REPO_ROOT / "reports/metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}. Run scripts/05b_train_real.py first.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def build_report_content(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return structured, verified content free of unexecuted placeholders or forbidden claims."""
    lr = metrics["logreg"]
    svm = metrics["svm"]

    abstract_paras = [
        (
            "Phishing remains one of the primary initial-access vectors for credential theft and "
            "enterprise compromise. Recent advances in Large Language Models (LLMs) have lowered the "
            "linguistic and operational barrier for adversaries to produce fluent, contextually coherent "
            "phishing emails across diverse lures. Prior cross-model evaluation by Gutierrez et al. (2026) "
            "demonstrated that stylometric detectors trained on one LLM phishing generator suffer a "
            "28.0 percentage-point F1 drop when evaluated on an unseen generator at the default 0.50 "
            "decision threshold, even while the Area Under the ROC Curve (AUC) remains above 0.96, "
            "indicating threshold miscalibration rather than total loss of discriminative signal. "
            "However, that benchmark classifies human-written phishing versus LLM-generated phishing, "
            "omits legitimate email traffic, does not enforce token-length control, and leaves paraphrase "
            "evasion testing to future work."
        ),
        (
            "This Phase I project extends Gutierrez et al. (2026) toward the operational filtering task "
            "of classifying PHISHING versus LEGITIMATE email across both human-written and synthetic "
            "LLM-style traffic, with False Positive Rate (FPR) at 95% recall designated as the primary "
            "deployment metric. During the Phase I pilot, a reproducible repository was implemented and "
            "validated on a four-bucket corpus of 1,200 emails (400 human phishing from Nazario, 400 human "
            "legitimate from SpamAssassin easy_ham, and 400 scripted-template synthetic LLM-style samples). "
            f"On the held-out stratified pilot test set of {lr['n_test']} emails, TF-IDF (word 1–2-grams) "
            f"paired with Logistic Regression achieved F1 = {lr['f1']:.3f}, AUC = {lr['auc']:.3f}, and "
            f"FPR = {lr['fpr_at_95_recall']:.3f} at 95% recall, while Calibrated Linear SVM achieved "
            f"F1 = {svm['f1']:.3f}, AUC = {svm['auc']:.3f}, and FPR = {svm['fpr_at_95_recall']:.3f} at "
            "95% recall. An interactive Streamlit dashboard (app/dashboard.py) was also built to inspect "
            "predictions and contributing lexical features. Full three-generator local LLM generation "
            "(Llama, Mistral, Qwen), leave-one-generator-out evaluation, paraphrase-attack testing, "
            "DistilBERT fine-tuning, and hybrid fusion are planned for Phase II."
        ),
    ]

    comparison_rows = [
        ["Dimension", "Base Paper (Gutierrez et al., 2026)", "This Project (Extension)"],
        ["Classification Task", "Human phishing vs. LLM phishing", "Phishing vs. legitimate (operational filter)"],
        ["Legitimate Email Class", "Absent (phishing-only corpus)", "Included (human and LLM/synthetic)"],
        ["LLM Generators", "GPT-4.1, DeepSeek 3.2, Llama 3.3 70B (API)", "Llama, Mistral, Qwen (local open-weight, Phase II); scripted template pilot"],
        ["Length Control", "Not controlled", "Length-bounded pilot (80–400 tokens); quantile matching in Phase II"],
        ["Feature Set", "17 stylometric features", "TF-IDF (word 1–2-grams); style + URL features in Phase II"],
        ["Model Families", "Logistic Regression, XGBoost", "TF-IDF + LR / Linear SVM (Phase I); DistilBERT + hybrid fusion (Phase II)"],
        ["Adversarial Attack Test", "Deferred to future work", "LLM paraphrase attack & evasion rate (Phase II)"],
        ["Primary Metric", "F1 and AUC", "FPR at 95% recall (primary), plus F1 and AUC"],
        ["Interactive Demo", "None", "Streamlit dashboard (app/dashboard.py)"],
    ]

    dataset_rows = [
        ["Class (Label)", "Author Type", "Generator / Source", "Count", "Token Length Constraint"],
        ["Legitimate", "Human", "SpamAssassin easy_ham", "400", "80–400 whitespace tokens"],
        ["Phishing", "Human", "Nazario (phishing2.mbox)", "400", "80–400 whitespace tokens"],
        ["Legitimate", "Synthetic LLM-style", "Scripted template (fallback_template)", "200", "80–400 whitespace tokens"],
        ["Phishing", "Synthetic LLM-style", "Scripted template (fallback_template)", "200", "80–400 whitespace tokens"],
        ["Total Corpus", "Balanced (600 Phish / 600 Legit)", "data/processed/master.csv", "1,200", "80/20 stratified (960 train / 240 test)"],
    ]

    results_rows = [
        ["Model", "F1 Score", "AUC", "FPR @ 0.50", "FPR @ 95% Recall", "Recall Achieved", "Test Size"],
        [
            "TF-IDF + Logistic Regression",
            f"{lr['f1']:.3f}",
            f"{lr['auc']:.3f}",
            f"{lr['fpr_at_default']:.3f}",
            f"{lr['fpr_at_95_recall']:.3f}",
            f"{lr['recall_at_95_fpr']:.3f}",
            str(lr["n_test"]),
        ],
        [
            "TF-IDF + Calibrated Linear SVM",
            f"{svm['f1']:.3f}",
            f"{svm['auc']:.3f}",
            f"{svm['fpr_at_default']:.3f}",
            f"{svm['fpr_at_95_recall']:.3f}",
            f"{svm['recall_at_95_fpr']:.3f}",
            str(svm["n_test"]),
        ],
    ]

    return {
        "abstract": abstract_paras,
        "comparison_rows": comparison_rows,
        "dataset_rows": dataset_rows,
        "results_rows": results_rows,
        "chapters": [
            {
                "num": "1",
                "title": "INTRODUCTION",
                "sections": [
                    (
                        "1.1",
                        "GENERAL",
                        [
                            "Phishing remains a dominant threat vector for credential theft, business email compromise, "
                            "and unauthorized network intrusion. Historically, automated spam and phishing filters "
                            "exploited surface-level cues such as spelling errors, broken grammar, malformed templates, "
                            "and blacklisted sender headers. With the widespread availability of instruction-tuned Large "
                            "Language Models (LLMs), adversaries can generate grammatically polished, context-adapted "
                            "lures across banking, parcel delivery, IT helpdesk, tax administration, and human resources "
                            "themes at negligible cost.",
                            "When LLM-crafted phishing messages mimic routine organizational correspondence, surface "
                            "anomalies diminish. Consequently, modern email detectors must separate phishing intent from "
                            "legitimate traffic without triggering excessive false alarms on benign messages—whether "
                            "written by humans or drafted with LLM writing assistants.",
                        ],
                    ),
                    (
                        "1.2",
                        "NEED FOR THE STUDY",
                        [
                            "A recent benchmark by Gutierrez, Villegas-Ch, and Govea (2026) evaluated cross-model "
                            "generalization across 9,986 phishing emails consisting of 4,986 LLM-generated phishing "
                            "emails (produced with GPT-4.1, DeepSeek 3.2, and Llama 3.3 70B across five themes) and "
                            "5,000 human-written phishing emails from public corpora. Using 17 stylometric features with "
                            "Logistic Regression and XGBoost, the study reported intra-model F1 of 0.96 under stratified "
                            "cross-validation and 0.999 on held-out splits. Under cross-model transfer at the default "
                            "0.50 threshold, however, F1 fell by 28.0 percentage points, even though AUC remained above "
                            "0.96 in every off-diagonal pair. Recalibrating the threshold on a small target-generator "
                            "subset reduced the cross-model F1 gap to 4.0 percentage points (an 86% reduction), while an "
                            "aggregated multi-generator detector reached F1 = 0.997.",
                            "Despite these valuable findings, Gutierrez et al. (2026) examine human-written phishing "
                            "versus LLM-generated phishing and omit legitimate emails altogether. Furthermore, their "
                            "evaluation does not control for token length, defers paraphrase and rewrite attacks to future "
                            "work, and provides no interactive demonstration system. Addressing these gaps is essential "
                            "before deploying detectors in operational email gateways, where false positives on valid "
                            "emails disrupt user workflows and erode trust.",
                        ],
                    ),
                    (
                        "1.3",
                        "OBJECTIVES OF THE STUDY",
                        [
                            "This project is designed as a systematic extension of Gutierrez et al. (2026), without "
                            "claiming priority or methodological precedence. The Phase I and Phase II objectives are:",
                            "1. Construct a balanced, four-bucket email corpus covering human phishing, human legitimate, "
                            "LLM phishing, and LLM legitimate messages with explicit length bounds and cleaning rules.",
                            "2. Implement and benchmark lexical baselines (TF-IDF with Logistic Regression and Calibrated "
                            "Linear SVM) during the Phase I pilot, establishing a reproducible baseline pipeline.",
                            "3. Evaluate operational safety using False Positive Rate (FPR) at 95% recall as the primary "
                            "metric alongside F1, ROC-AUC, and precision-recall diagnostics.",
                            "4. Deliver an interactive Streamlit pilot dashboard (app/dashboard.py) for real-time email "
                            "inspection and lexical feature attribution.",
                            "5. Prepare the modular infrastructure for Phase II full-scale evaluation across local "
                            "open-weight LLMs (Llama, Mistral, Qwen), leave-one-generator-out transfer, threshold "
                            "recalibration, paraphrase-attack evasion, DistilBERT fine-tuning, and hybrid fusion.",
                        ],
                    ),
                ],
            },
            {
                "num": "2",
                "title": "REVIEW OF LITERATURE",
                "sections": [
                    (
                        "2.1",
                        "INTRODUCTION",
                        [
                            "Automated phishing detection spans lexical filtering, stylometric authorship analysis, "
                            "deep contextual language models, and adversarial robustness testing. This chapter reviews "
                            "core literature underpinning the transition from classical spam filtering to LLM-resilient "
                            "email classification."
                        ],
                    ),
                    (
                        "2.2",
                        "TRADITIONAL PHISHING AND SPAM DETECTION",
                        [
                            "Supervised text classifiers trained on public email benchmarks—including the Nazario "
                            "phishing corpus (Nazario, 2007), Apache SpamAssassin ham/spam archives (Apache "
                            "SpamAssassin, 2003), TREC-07 (Cormack and Lynam, 2007), and the Enron corpus (Klimt and "
                            "Yang, 2004)—established bag-of-words and TF-IDF n-grams paired with Logistic Regression "
                            "and Support Vector Machines (Cortes and Vapnik, 1995) as reliable linear baselines. When "
                            "email headers, timestamps, and corpus-identifying tokens are carefully stripped, TF-IDF "
                            "models capture persuasive vocabulary and call-to-action phrasing efficiently on CPU hardware."
                        ],
                    ),
                    (
                        "2.3",
                        "LLM-GENERATED PHISHING AND STYLOMETRIC DETECTION",
                        [
                            "As instruction-tuned LLMs eliminated overt grammatical defects, researchers turned to "
                            "stylometric indicators—sentence length distributions, lexical diversity, politeness markers, "
                            "imperative frequency, and punctuation ratios—to detect synthetic phishing. Gutierrez et al. "
                            "(2026) demonstrated that 17 stylometric features paired with Logistic Regression and XGBoost "
                            "(Chen and Guestrin, 2016) separate human phishing from LLM phishing with high accuracy "
                            "within a single generator family."
                        ],
                    ),
                    (
                        "2.4",
                        "CROSS-MODEL SHIFT, PARAPHRASE EVASION, AND RESEARCH GAP",
                        [
                            "Gutierrez et al. (2026) revealed that cross-generator evaluation causes substantial F1 "
                            "degradation (28.0 percentage points at threshold 0.50) despite strong ROC-AUC (> 0.96), "
                            "highlighting score-calibration drift across LLM families. Two additional threats remain "
                            "under-explored in prior work: (i) paraphrase evasion, where an attacker rewrites a "
                            "phishing email with a secondary LLM to alter surface style while preserving intent, and "
                            "(ii) shortcut learning, where classifiers exploit token-length differences or corpus "
                            "artifacts rather than genuine phishing semantics.",
                            "Table 2.1 summarizes how this project extends the base paper to address these gaps.",
                        ],
                        "TABLE_2_1",
                    ),
                ],
            },
            {
                "num": "3",
                "title": "METHODOLOGY AND SYSTEM DESIGN (PHASE I PILOT)",
                "sections": [
                    (
                        "3.1",
                        "SYSTEM ARCHITECTURE OVERVIEW",
                        [
                            "The implemented Phase I system follows a modular pipeline: (1) corpus ingestion and "
                            "synthetic generation, (2) text cleaning, URL defanging, and token-length bounding, "
                            "(3) TF-IDF feature extraction and linear model training (Logistic Regression and Calibrated "
                            "Linear SVM), (4) FPR-focused evaluation with diagnostic plotting, and (5) interactive "
                            "inference via a Streamlit dashboard. Transformer fine-tuning (DistilBERT; Sanh et al., 2019) "
                            "and late hybrid fusion are scaffolded in the repository for Phase II execution."
                        ],
                    ),
                    (
                        "3.2",
                        "PILOT DATASET CONSTRUCTION",
                        [
                            "To evaluate the operational phishing-versus-legitimate task across both human and "
                            "synthetic authors, script 02b_build_master.py assembles data/processed/master.csv from "
                            "public human corpora and scripted-template synthetic samples across five themes (banking, "
                            "parcel delivery, IT support, tax/IRS, and HR). Email headers, MIME boundaries, dates, "
                            "and source-identifying strings are stripped, URLs are defanged (e.g., hxxp://example[.]com), "
                            "and messages are constrained to 80–400 whitespace tokens.",
                            "Where local Ollama execution was unavailable during the Phase I pilot, 400 LLM-style "
                            "samples (200 phishing and 200 legitimate) were produced via a scripted template "
                            "(scripts/01b_fallback_templates.py) and explicitly labeled generator='template_synthetic' "
                            "and source='fallback_template'. Full Ollama-based generation using Llama 3.1 8B, Mistral 7B, "
                            "and Qwen 2.5 7B is scheduled for Phase II.",
                        ],
                        "TABLE_3_1",
                    ),
                    (
                        "3.3",
                        "FEATURE EXTRACTION, MODELS, AND DEPLOYMENT METRICS",
                        [
                            "Both pilot classifiers use a scikit-learn Pipeline (Pedregosa et al., 2011) consisting of "
                            "a TfidfVectorizer (word 1–2-grams, min_df=2, maximum 20,000 features) followed by either "
                            "Logistic Regression (max_iter=1000, C=1.0, class_weight='balanced') or Calibrated Linear "
                            "SVM (LinearSVC wrapped with 3-fold CalibratedClassifierCV). Stratified 80/20 splitting "
                            "(random_state=42) yields 960 training emails and 240 held-out test emails.",
                            "Because blocking legitimate correspondence causes immediate operational harm in email "
                            "gateways, False Positive Rate (FPR = FP / (FP + TN)) at 95% recall is tracked as the "
                            "primary evaluation metric alongside FPR at default 0.50 threshold, F1 score, ROC-AUC, "
                            "and precision-recall curves.",
                        ],
                    ),
                    (
                        "3.4",
                        "STREAMLIT PILOT DASHBOARD",
                        [
                            "An interactive Streamlit application (app/dashboard.py) loads the serialized Logistic "
                            "Regression pipeline (models/logreg.pkl), the recorded evaluation metrics "
                            "(reports/metrics.json), and the pilot dataset summary. In the Detect tab, an analyst can "
                            "paste any email body to obtain a PHISHING or LEGITIMATE prediction, probability confidence, "
                            "and the top 10 contributing TF-IDF n-grams pushing the score toward phishing or legitimate. "
                            "The Metrics and Dataset tabs render the evaluation table, ROC curve, class-author counts, "
                            "and confusion matrix directly from verified run artifacts."
                        ],
                    ),
                ],
            },
            {
                "num": "4",
                "title": "PILOT IMPLEMENTATION, RESULTS, AND DISCUSSION",
                "sections": [
                    (
                        "4.1",
                        "EXPERIMENTAL SETUP",
                        [
                            "Pilot training and evaluation were executed via scripts/05b_train_real.py in a dedicated "
                            "Python virtual environment using scikit-learn, pandas, numpy, and matplotlib. All reported "
                            "metrics are recorded automatically in reports/metrics.json and plotted in reports/figures/. "
                            "As a functional check of the serialized Logistic Regression artifact, a synthetic phishing "
                            "sentence ('Dear customer, your account will be suspended. Verify at hxxp://fake-bank[.]com') "
                            "produced P(phishing) = 0.7057 (PHISHING), whereas a benign meeting notice ('Hi team, the "
                            "weekly meeting has been moved to 3 PM in room 4 on Friday.') produced P(phishing) = 0.1653 "
                            "(LEGITIMATE)."
                        ],
                    ),
                    (
                        "4.2",
                        "PILOT CLASSIFICATION RESULTS AND VISUAL EVIDENCE",
                        [
                            "Table 4.1 summarizes the quantitative results on the 240-email stratified pilot test set. "
                            "Both TF-IDF + Logistic Regression and TF-IDF + Calibrated Linear SVM achieved zero false "
                            "positives at 95% recall (FPR = 0.000), with Logistic Regression recording one false negative "
                            "(TN = 120, FP = 0, FN = 1, TP = 119; F1 = 0.996, AUC = 1.000) and Linear SVM recording "
                            "F1 = 1.000 and AUC = 1.000.",
                        ],
                        "TABLE_4_1",
                        "FIGURES_4",
                    ),
                    (
                        "4.3",
                        "DISCUSSION AND LIMITATIONS",
                        [
                            "While the pilot metrics confirm that the end-to-end ingestion, training, evaluation, and "
                            "dashboard pipeline operates reliably, the near-perfect in-distribution scores (AUC = 1.000) "
                            "must be interpreted cautiously. Two structural characteristics of the pilot corpus explain "
                            "this ease of separation: (i) the human phishing (Nazario) and human legitimate "
                            "(SpamAssassin) corpora originate from distinct historical periods and domain contexts, "
                            "providing strong lexical cues within a single split, and (ii) the 400 synthetic LLM-style "
                            "samples generated by the scripted-template fallback share repeated structural templates "
                            "across training and test folds.",
                            "Additional Phase I limitations include: (i) total corpus size (1,200 emails) is smaller "
                            "than the 9,986-email benchmark of Gutierrez et al. (2026); (ii) cross-generator "
                            "leave-one-generator-out transfer and threshold recalibration require three distinct "
                            "local LLM generators and are scheduled for Phase II; (iii) paraphrase-attack evasion "
                            "evaluation is scheduled for Phase II; and (iv) DistilBERT fine-tuning and hybrid late "
                            "fusion are planned for Phase II on GPU-accelerated hardware.",
                        ],
                    ),
                    (
                        "4.4",
                        "ETHICS AND SAFETY",
                        [
                            "All synthetic email generation and testing in this project are confined strictly to "
                            "defensive academic research under supervisor guidance. Synthetic templates and LLM prompts "
                            "mandate generic fictional placeholders, prohibit real company names, real domains, phone "
                            "numbers, and personal data, and require defanged URLs (e.g., hxxp://example[.]com). "
                            "Public datasets (Nazario and SpamAssassin) are processed locally without redistribution. "
                            "No emails are transmitted over any network, no prompt-injection or guardrail-circumvention "
                            "techniques are employed, and any model safety refusals during Phase II generation will be "
                            "logged transparently rather than bypassed."
                        ],
                    ),
                ],
            },
            {
                "num": "5",
                "title": "CONCLUSION AND WORK SCHEDULE FOR PHASE II",
                "sections": [
                    (
                        "5.1",
                        "CONCLUSION",
                        [
                            "This Phase I project establishes a reproducible engineering foundation, pilot dataset, "
                            "verified baseline classifiers, evidence plots, and an interactive Streamlit dashboard "
                            "for phishing-versus-legitimate email detection. Extending Gutierrez et al. (2026) to "
                            "include legitimate traffic, length constraints, and False Positive Rate at 95% recall "
                            "aligns evaluation directly with operational mail-filter requirements. On the 240-email "
                            "pilot test set, TF-IDF + Logistic Regression achieved F1 = 0.996, AUC = 1.000, and "
                            "FPR = 0.000 at 95% recall, while Calibrated Linear SVM achieved F1 = 1.000 and AUC = 1.000. "
                            "This work does not claim originality or precedence; rather, it provides a transparent, "
                            "empirically grounded baseline ready for rigorous cross-generator and adversarial testing "
                            "in Phase II."
                        ],
                    ),
                    (
                        "5.2",
                        "WORK SCHEDULE FOR PHASE II",
                        [
                            "Phase II will execute the complete experimental protocol already scaffolded in scripts/00–12:",
                            "Month 1 (Data & Local LLMs): Expand human phishing and legitimate corpora (Nazario, CEAS-08, "
                            "TREC-07, Enron, SpamAssassin) and generate balanced phishing and legitimate emails via "
                            "Ollama using Llama 3.1 8B, Mistral 7B, and Qwen 2.5 7B.",
                            "Month 2 (Length Control & Deep Models): Apply strict 80–250 token quantile length matching, "
                            "extract stylometric and URL structural features, fine-tune DistilBERT, and train hybrid "
                            "late fusion.",
                            "Month 3 (Shift, Calibration & Attacks): Execute leave-one-generator-out transfer (E2), "
                            "small-slice threshold recalibration targeting FPR <= 1% at >= 95% recall (E3), LLM "
                            "paraphrase-attack evasion testing (E4), and shortcut diagnostic audits (E5).",
                            "Month 4 (Synthesis & Final Thesis): Perform error analysis on false positives across "
                            "human and LLM legitimate emails, finalize the dashboard, and prepare the Phase II thesis.",
                        ],
                    ),
                ],
            },
        ],
        "references": [
            "Apache SpamAssassin (2003). Public mail corpus (easy_ham). Apache Software Foundation. https://spamassassin.apache.org/old/publiccorpus/",
            "Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16), pp. 785–794.",
            "Cormack, G. V., and Lynam, T. R. (2007). Online supervised spam filter evaluation. ACM Transactions on Information and System Security (TOIS), 10(3), 11.",
            "Cortes, C., and Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273–297.",
            "Gutierrez, R., Villegas-Ch, W., and Govea, J. (2026). Cross-model evaluation of phishing detectors against LLM-generated emails. Frontiers in Big Data, 9:1883452. doi:10.3389/fdata.2026.1883452.",
            "Klimt, B., and Yang, Y. (2004). The Enron corpus: A new dataset for email classification research. In European Conference on Machine Learning (ECML 2004), pp. 217–226.",
            "Nazario, J. (2007). Phishing corpus (phishing2.mbox). https://monkey.org/~jose/phishing/",
            "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
            "Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv preprint arXiv:1910.01108.",
        ],
    }


# ---------------------------------------------------------------------------
# PDF generation with dynamic two-pass TOC, List of Tables, List of Figures
# ---------------------------------------------------------------------------

class ReportPDFDocTemplate(BaseDocTemplate):
    """Two-pass ReportLab template supporting Roman front-matter and Arabic body pages."""

    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        self.toc_entries: list[tuple[str, str, int, str]] = []
        self.table_entries: list[tuple[str, str, str]] = []
        self.figure_entries: list[tuple[str, str, str]] = []
        self._prelim_start_page = 999
        self._body_start_page = 999

    def afterFlowable(self, flowable: Any) -> None:
        if isinstance(flowable, RLParagraph):
            marker = getattr(flowable, "_toc_marker", None)
            if marker:
                kind, num, title, level = marker
                phys_page = self.page
                if kind == "prelim":
                    if phys_page < self._prelim_start_page:
                        self._prelim_start_page = phys_page
                    roman = _to_roman(max(1, phys_page - self._prelim_start_page + 1))
                    self.toc_entries.append((num, title, level, roman))
                elif kind == "chapter":
                    if phys_page < self._body_start_page:
                        self._body_start_page = phys_page
                    arabic = str(phys_page - self._body_start_page + 1)
                    self.toc_entries.append((num, title, level, arabic))
                elif kind == "section":
                    arabic = str(max(1, phys_page - self._body_start_page + 1))
                    self.toc_entries.append((num, title, level, arabic))
                elif kind == "table_cap":
                    arabic = str(max(1, phys_page - self._body_start_page + 1))
                    self.table_entries.append((num, title, arabic))
                elif kind == "fig_cap":
                    arabic = str(max(1, phys_page - self._body_start_page + 1))
                    self.figure_entries.append((num, title, arabic))


def _to_roman(num: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    res = []
    for v, sym in vals:
        while num >= v:
            res.append(sym)
            num -= v
    return "".join(res)


def _draw_no_num(canvas: Any, doc: Any) -> None:
    pass


def _draw_roman_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Times-Roman", 11)
    roman = _to_roman(max(1, doc.page - doc._prelim_start_page + 1))
    canvas.drawCentredString(A4[0] / 2.0, 0.55 * inch, roman)
    canvas.restoreState()


def _draw_arabic_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Times-Roman", 11)
    arabic = str(max(1, doc.page - doc._body_start_page + 1))
    canvas.drawCentredString(A4[0] / 2.0, 0.55 * inch, arabic)
    canvas.restoreState()


def build_pdf_report(content: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    """Build the formatted PDF report and return exact page numbers for TOC/LOT/LOF."""
    styles = getSampleStyleSheet()
    s_center_bold = lambda sz, lead=1.35: ParagraphStyle(
        f"cb_{sz}", parent=styles["Normal"], fontName="Times-Bold", fontSize=sz, leading=sz * lead, alignment=TA_CENTER
    )
    s_center = lambda sz, lead=1.35: ParagraphStyle(
        f"c_{sz}", parent=styles["Normal"], fontName="Times-Roman", fontSize=sz, leading=sz * lead, alignment=TA_CENTER
    )
    s_body = ParagraphStyle(
        "body", parent=styles["Normal"], fontName="Times-Roman", fontSize=12, leading=18, alignment=TA_JUSTIFY, spaceAfter=8
    )
    s_bonafide = ParagraphStyle(
        "bonafide", parent=styles["Normal"], fontName="Times-Roman", fontSize=12.5, leading=20, alignment=TA_JUSTIFY, spaceAfter=10
    )
    s_h1 = ParagraphStyle(
        "h1", parent=styles["Normal"], fontName="Times-Bold", fontSize=15, leading=21, alignment=TA_CENTER, spaceAfter=12
    )
    s_h2 = ParagraphStyle(
        "h2", parent=styles["Normal"], fontName="Times-Bold", fontSize=12.5, leading=18, alignment=TA_LEFT, spaceBefore=10, spaceAfter=6, keepWithNext=True
    )
    s_caption = ParagraphStyle(
        "cap", parent=styles["Normal"], fontName="Times-Bold", fontSize=10.5, leading=14, alignment=TA_CENTER, spaceBefore=4, spaceAfter=10
    )
    s_tbl = ParagraphStyle("tbl", parent=styles["Normal"], fontName="Times-Roman", fontSize=9.5, leading=12.5, alignment=TA_LEFT)
    s_tbl_hdr = ParagraphStyle("tblh", parent=styles["Normal"], fontName="Times-Bold", fontSize=9.5, leading=12.5, alignment=TA_LEFT)
    s_ref = ParagraphStyle("ref", parent=styles["Normal"], fontName="Times-Roman", fontSize=11.5, leading=17, alignment=TA_JUSTIFY, leftIndent=24, firstLineIndent=-24, spaceAfter=6)

    banner_path = REPO_ROOT / "reports/ref_assets/image1.jpeg"
    anna_path = REPO_ROOT / "reports/ref_assets/image2.png"

    def make_story(toc_rows: list[list[str]], lot_rows: list[list[str]], lof_rows: list[list[str]]) -> list[Any]:
        story: list[Any] = []

        # --- Cover Page (FrontMatter template: no footer) ---
        if banner_path.exists() and anna_path.exists():
            logo_tbl = RLTable(
                [[RLImage(str(banner_path), width=5.35 * inch, height=0.76 * inch),
                  RLImage(str(anna_path), width=0.62 * inch, height=0.61 * inch)]],
                colWidths=[5.45 * inch, 0.80 * inch],
            )
            logo_tbl.setStyle(RLTableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]))
            story.append(logo_tbl)
            story.append(Spacer(1, 0.35 * inch))

        story.append(RLParagraph(PROJECT_TITLE.upper(), s_center_bold(15, 1.45)))
        story.append(Spacer(1, 0.25 * inch))
        story.append(RLParagraph("A PROJECT REPORT", s_center_bold(14)))
        story.append(RLParagraph("PHASE I", s_center_bold(14)))
        story.append(Spacer(1, 0.25 * inch))
        story.append(RLParagraph("Submitted by", s_center_bold(13)))
        story.append(Spacer(1, 0.08 * inch))
        story.append(RLParagraph(STUDENT_NAME, s_center_bold(15)))
        story.append(RLParagraph(f"Register No: {REGISTER_NO}", s_center_bold(13)))
        story.append(Spacer(1, 0.25 * inch))
        story.append(RLParagraph("in partial fulfillment for the award of the degree of", s_center_bold(12.5)))
        story.append(Spacer(1, 0.08 * inch))
        story.append(RLParagraph("MASTER OF ENGINEERING", s_center_bold(15)))
        story.append(RLParagraph("in", s_center_bold(12.5)))
        story.append(RLParagraph("BIOMETRICS AND CYBERSECURITY", s_center_bold(15)))
        story.append(Spacer(1, 0.45 * inch))
        story.append(RLParagraph("RATHINAM TECHNICAL CAMPUS, COIMBATORE", s_center_bold(14)))
        story.append(RLParagraph("(AUTONOMOUS)", s_center_bold(13)))
        story.append(RLParagraph("ANNA UNIVERSITY: CHENNAI – 600 025", s_center_bold(14)))
        story.append(Spacer(1, 0.12 * inch))
        story.append(RLParagraph("DECEMBER 2026", s_center_bold(14)))
        story.append(PageBreak())

        # --- Page 2: Bonafide Certificate ---
        story.append(RLParagraph("BONAFIDE CERTIFICATE", s_h1))
        story.append(Spacer(1, 0.25 * inch))
        bonafide_txt = (
            f'Certified that this Report titled <b>“{PROJECT_TITLE.upper()}”</b> is the bonafide work of '
            f'<b>{STUDENT_NAME}</b> (Register No. <b>{REGISTER_NO}</b>) who carried out the work under my '
            "supervision. Certified further that to the best of my knowledge the work reported herein does "
            "not form part of any other thesis or dissertation on the basis of which a degree or award was "
            "conferred on an earlier occasion on this or any other candidate."
        )
        story.append(RLParagraph(bonafide_txt, s_bonafide))
        story.append(Spacer(1, 1.05 * inch))

        sig_left = RLParagraph(
            "<b>SIGNATURE</b><br/><br/><br/>"
            f"<b>{HOD_NAME}</b><br/>"
            "<b>HEAD OF DEPARTMENT</b><br/>"
            "Department of Computer Science and Engineering<br/>"
            "Rathinam Technical Campus<br/>"
            "Coimbatore - 641021",
            ParagraphStyle("sl", fontName="Times-Roman", fontSize=11, leading=15),
        )
        sig_right = RLParagraph(
            "<b>SIGNATURE</b><br/><br/><br/>"
            f"<b>{SUPERVISOR_NAME}</b><br/>"
            "<b>SUPERVISOR</b><br/>"
            "Rathinam Technical Campus<br/>"
            "Coimbatore - 641021",
            ParagraphStyle("sr", fontName="Times-Roman", fontSize=11, leading=15),
        )
        sig_tbl = RLTable([[sig_left, sig_right]], colWidths=[3.25 * inch, 3.00 * inch])
        sig_tbl.setStyle(RLTableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(sig_tbl)
        story.append(Spacer(1, 0.65 * inch))
        story.append(RLParagraph("Submitted for viva-voce held on ______________________", s_body))
        story.append(Spacer(1, 0.85 * inch))
        ex_tbl = RLTable(
            [[RLParagraph("<b>INTERNAL EXAMINER</b>", ParagraphStyle("el", fontName="Times-Bold", fontSize=11.5)),
              RLParagraph("<b>EXTERNAL EXAMINER</b>", ParagraphStyle("er", fontName="Times-Bold", fontSize=11.5, alignment=TA_CENTER))]],
            colWidths=[3.25 * inch, 3.00 * inch],
        )
        story.append(ex_tbl)
        story.append(PageBreak())

        # --- Page 3: Acknowledgement ---
        story.append(RLParagraph("ACKNOWLEDGEMENT", s_h1))
        story.append(Spacer(1, 0.15 * inch))
        ack_paras = [
            "I would like to express my deepest gratitude to <b>Dr. Madan A. Sendhil</b>, Founder of Rathinam Technical Campus, Coimbatore, for providing an excellent academic environment and continuous encouragement throughout my studies.",
            "I extend my sincere appreciation to <b>Dr. K. Geetha</b>, Principal, for her invaluable support and guidance, which played a significant role in shaping my academic experience.",
            "My heartfelt thanks go to <b>Dr. P. Rajavel</b>, Associate Dean, School of Computing, for his constant motivation and leadership, which contributed significantly to my research endeavours.",
            "I am also deeply grateful to <b>Dr. D. Selva Pandian</b>, Head of the Department, Computer Science and Engineering, for his unwavering support, insightful guidance, and encouragement.",
            f"A special note of appreciation goes to my supervisor, <b>{SUPERVISOR_NAME}</b>, for dedicated mentorship, continuous encouragement, and invaluable time devoted to guiding this Phase I project.",
            "Finally, I extend my gratitude to the Management, Faculty Members, and staff of Rathinam Technical Campus, as well as my family and friends, for their constant support and encouragement.",
        ]
        for ap in ack_paras:
            story.append(RLParagraph(ap, s_body))
        story.append(PageBreak())

        # --- Page 4: Table of Contents (still unnumbered front matter, then switch to Roman at Abstract) ---
        story.append(RLParagraph("TABLE OF CONTENTS", s_h1))
        story.append(Spacer(1, 0.1 * inch))
        toc_data = [["CHAPTER NO.", "TITLE", "PAGE NO."]] + toc_rows
        t_toc = RLTable(
            [[RLParagraph(c, s_tbl_hdr if ri == 0 else s_tbl) for c in row] for ri, row in enumerate(toc_data)],
            colWidths=[1.10 * inch, 4.35 * inch, 0.80 * inch],
            repeatRows=1,
        )
        t_toc.setStyle(RLTableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.90, 0.93, 0.97)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t_toc)
        story.append(NextPageTemplate("Prelim"))
        story.append(PageBreak())

        # --- Preliminary Section (Roman numerals: Abstract, LOT, LOF, Abbreviations) ---
        p_abs = RLParagraph("ABSTRACT", s_h1)
        p_abs._toc_marker = ("prelim", "", "ABSTRACT", 1)
        story.append(p_abs)
        story.append(Spacer(1, 0.1 * inch))
        for ap in content["abstract"]:
            story.append(RLParagraph(ap, s_body))
        story.append(RLParagraph(
            "<b>Keywords:</b> phishing detection, LLM generator shift, length control, false positive rate, "
            "TF-IDF, logistic regression, threshold calibration.",
            s_body,
        ))
        story.append(PageBreak())

        p_lot = RLParagraph("LIST OF TABLES", s_h1)
        p_lot._toc_marker = ("prelim", "", "LIST OF TABLES", 1)
        story.append(p_lot)
        lot_data = [["TABLE NO.", "TITLE", "PAGE NO."]] + lot_rows
        t_lot = RLTable(
            [[RLParagraph(c, s_tbl_hdr if ri == 0 else s_tbl) for c in row] for ri, row in enumerate(lot_data)],
            colWidths=[1.10 * inch, 4.35 * inch, 0.80 * inch],
        )
        t_lot.setStyle(RLTableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.90, 0.93, 0.97)),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t_lot)
        story.append(Spacer(1, 0.25 * inch))

        p_lof = RLParagraph("LIST OF FIGURES", s_h1)
        p_lof._toc_marker = ("prelim", "", "LIST OF FIGURES", 1)
        story.append(p_lof)
        lof_data = [["FIGURE NO.", "TITLE", "PAGE NO."]] + lof_rows
        t_lof = RLTable(
            [[RLParagraph(c, s_tbl_hdr if ri == 0 else s_tbl) for c in row] for ri, row in enumerate(lof_data)],
            colWidths=[1.10 * inch, 4.35 * inch, 0.80 * inch],
        )
        t_lof.setStyle(RLTableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.90, 0.93, 0.97)),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t_lof)
        story.append(PageBreak())

        p_abbr = RLParagraph("LIST OF SYMBOLS AND ABBREVIATIONS", s_h1)
        p_abbr._toc_marker = ("prelim", "", "LIST OF SYMBOLS AND ABBREVIATIONS", 1)
        story.append(p_abbr)
        abbr_rows = [
            ["Abbreviation", "Full Form"],
            ["AUC", "Area Under the Receiver Operating Characteristic Curve"],
            ["FPR", "False Positive Rate"],
            ["FN / FP", "False Negative / False Positive"],
            ["LLM", "Large Language Model"],
            ["LOGO", "Leave-One-Generator-Out"],
            ["LR", "Logistic Regression"],
            ["PR", "Precision–Recall"],
            ["ROC", "Receiver Operating Characteristic"],
            ["SVM", "Support Vector Machine"],
            ["TF-IDF", "Term Frequency–Inverse Document Frequency"],
            ["TN / TP", "True Negative / True Positive"],
        ]
        t_abbr = RLTable(
            [[RLParagraph(c, s_tbl_hdr if ri == 0 else s_tbl) for c in row] for ri, row in enumerate(abbr_rows)],
            colWidths=[1.50 * inch, 4.75 * inch],
        )
        t_abbr.setStyle(RLTableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.90, 0.93, 0.97)),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t_abbr)
        story.append(NextPageTemplate("Body"))
        story.append(PageBreak())

        # --- Body Chapters (Arabic page numbers starting at 1) ---
        def add_styled_table(rows: list[list[str]], col_widths: list[float], cap_num: str, cap_title: str) -> None:
            cap_p = RLParagraph(f"Table {cap_num}: {cap_title}", s_caption)
            cap_p._toc_marker = ("table_cap", cap_num, cap_title, 1)
            story.append(cap_p)
            t = RLTable(
                [[RLParagraph(c, s_tbl_hdr if ri == 0 else s_tbl) for c in row] for ri, row in enumerate(rows)],
                colWidths=col_widths,
                repeatRows=1,
            )
            t.setStyle(RLTableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.90, 0.93, 0.97)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(t)
            story.append(Spacer(1, 0.12 * inch))

        for ch_idx, ch in enumerate(content["chapters"]):
            if ch_idx > 0:
                story.append(PageBreak())
            ch_p = RLParagraph(f"CHAPTER {ch['num']}<br/>{ch['title']}", s_h1)
            ch_p._toc_marker = ("chapter", ch["num"], ch["title"], 1)
            story.append(ch_p)
            story.append(Spacer(1, 0.1 * inch))

            for sec in ch["sections"]:
                sec_num, sec_title, paras = sec[0], sec[1], sec[2]
                extras = sec[3:]
                sec_p = RLParagraph(f"{sec_num} {sec_title}", s_h2)
                sec_p._toc_marker = ("section", sec_num, sec_title, 2)
                story.append(sec_p)
                for para in paras:
                    story.append(RLParagraph(para, s_body))
                for ex in extras:
                    if ex == "TABLE_2_1":
                        add_styled_table(
                            content["comparison_rows"],
                            [1.45 * inch, 2.25 * inch, 2.55 * inch],
                            "2.1",
                            "Comparison Between Base Paper (Gutierrez et al., 2026) and This Project",
                        )
                    elif ex == "TABLE_3_1":
                        add_styled_table(
                            content["dataset_rows"],
                            [1.00 * inch, 1.15 * inch, 1.75 * inch, 0.65 * inch, 1.70 * inch],
                            "3.1",
                            "Phase I Pilot Dataset Composition (data/processed/master.csv)",
                        )
                    elif ex == "TABLE_4_1":
                        add_styled_table(
                            content["results_rows"],
                            [1.65 * inch, 0.65 * inch, 0.70 * inch, 0.75 * inch, 0.95 * inch, 0.85 * inch, 0.70 * inch],
                            "4.1",
                            "Phase I Pilot Evaluation Metrics on Held-Out Stratified Test Set (n = 240)",
                        )
                    elif ex == "FIGURES_4":
                        figs = [
                            ("4.1", "Confusion Matrix — Logistic Regression (threshold = 0.50)", "reports/figures/confusion_logreg.png"),
                            ("4.2", "ROC Curve — Logistic Regression", "reports/figures/roc_logreg.png"),
                            ("4.3", "Precision–Recall Curve — Logistic Regression", "reports/figures/pr_logreg.png"),
                            ("4.4", "Confusion Matrix — Calibrated Linear SVM (threshold = 0.50)", "reports/figures/confusion_svm.png"),
                            ("4.5", "ROC Curve — Calibrated Linear SVM", "reports/figures/roc_svm.png"),
                            ("4.6", "Precision–Recall Curve — Calibrated Linear SVM", "reports/figures/pr_svm.png"),
                        ]
                        for f_num, f_title, f_rel in figs:
                            fpath = REPO_ROOT / f_rel
                            if fpath.exists():
                                img = RLImage(str(fpath), width=4.15 * inch, height=3.32 * inch)
                                img.hAlign = "CENTER"
                                story.append(img)
                                fc = RLParagraph(f"Figure {f_num}: {f_title}", s_caption)
                                fc._toc_marker = ("fig_cap", f_num, f_title, 1)
                                story.append(fc)

        # --- References ---
        story.append(PageBreak())
        ref_p = RLParagraph("REFERENCES", s_h1)
        ref_p._toc_marker = ("chapter", "", "REFERENCES", 1)
        story.append(ref_p)
        story.append(Spacer(1, 0.1 * inch))
        for ref in content["references"]:
            story.append(RLParagraph(ref, s_ref))

        return story

    def make_doc(path: Path) -> ReportPDFDocTemplate:
        doc = ReportPDFDocTemplate(
            str(path),
            pagesize=A4,
            leftMargin=1.0 * inch,
            rightMargin=1.0 * inch,
            topMargin=1.0 * inch,
            bottomMargin=1.0 * inch,
        )
        frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
        doc.addPageTemplates([
            PageTemplate(id="FrontMatter", frames=[frame], onPage=_draw_no_num),
            PageTemplate(id="Prelim", frames=[frame], onPage=_draw_roman_footer),
            PageTemplate(id="Body", frames=[frame], onPage=_draw_arabic_footer),
        ])
        return doc

    # Pass 1: discover exact physical page numbers
    pass1_doc = make_doc(out_pdf)
    pass1_doc.build(make_story([["", "Populating...", ""]], [["", "Populating...", ""]], [["", "Populating...", ""]]))

    toc_rows = [[num, title if lvl == 1 else f"  {title}", pg] for num, title, lvl, pg in pass1_doc.toc_entries]
    lot_rows = [[num, title, pg] for num, title, pg in pass1_doc.table_entries]
    lof_rows = [[num, title, pg] for num, title, pg in pass1_doc.figure_entries]

    # Pass 2: render final PDF with exact page numbers
    pass2_doc = make_doc(out_pdf)
    pass2_doc._prelim_start_page = pass1_doc._prelim_start_page
    pass2_doc._body_start_page = pass1_doc._body_start_page
    pass2_doc.build(make_story(toc_rows, lot_rows, lof_rows))

    return {
        "toc_rows": toc_rows,
        "lot_rows": lot_rows,
        "lof_rows": lof_rows,
        "total_pdf_pages": pass2_doc.page,
    }


# ---------------------------------------------------------------------------
# DOCX generation matching the reference template & exact typography
# ---------------------------------------------------------------------------

def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    cell._tc.get_or_add_tcPr().append(shd)


def _set_table_borderless(table: Any) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_page_number_footer(section: Any, fmt: str = "decimal", start: int | None = None) -> None:
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    run._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w")))
    run._r.append(parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w")))
    run._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")))

    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNumType.set(qn("w:start"), str(start))


def _enable_update_fields_on_open(doc: Document) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)


def _add_word_toc_field(doc: Document, toc_rows: list[list[str]]) -> None:
    """Insert an automatic Word TOC SDT field pre-populated with exact entries."""
    p_fld = doc.add_paragraph()
    r = p_fld.add_run()
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="begin" w:dirty="true"/>' % nsdecls("w")))
    r._r.append(parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-2" \h \z \u </w:instrText>' % nsdecls("w")))
    r._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w")))
    r._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")))

    # Clean structured summary table right below for immediate visual fidelity in any viewer
    data = [["CHAPTER NO.", "TITLE", "PAGE NO."]] + toc_rows
    tbl = doc.add_table(rows=len(data), cols=3)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Inches(1.1), Inches(4.3), Inches(0.85)]
    for ri, row in enumerate(data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.width = widths[ci]
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(10.5)
            if ri == 0:
                run.bold = True
                _set_cell_shading(cell, "E6ECF5")


def build_docx_report(content: dict[str, Any], pagination: dict[str, Any], out_docx: Path) -> None:
    """Generate the polished M.E. Phase I DOCX report matching reference formatting."""
    doc = Document()
    _enable_update_fields_on_open(doc)

    # Configure base styles (A4, 1-inch margins, Times New Roman 12pt, 1.5 spacing)
    sec0 = doc.sections[0]
    sec0.page_width = Inches(8.27)
    sec0.page_height = Inches(11.69)
    sec0.top_margin = Inches(1.0)
    sec0.bottom_margin = Inches(1.0)
    sec0.left_margin = Inches(1.0)
    sec0.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.5

    h1_style = doc.styles["Heading 1"]
    h1_style.font.name = "Times New Roman"
    h1_style.font.size = Pt(16)
    h1_style.font.bold = True
    h1_style.font.color.rgb = RGBColor(0, 0, 0)
    h1_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1_style.paragraph_format.space_before = Pt(6)
    h1_style.paragraph_format.space_after = Pt(10)

    h2_style = doc.styles["Heading 2"]
    h2_style.font.name = "Times New Roman"
    h2_style.font.size = Pt(13)
    h2_style.font.bold = True
    h2_style.font.color.rgb = RGBColor(0, 0, 0)
    h2_style.paragraph_format.space_before = Pt(10)
    h2_style.paragraph_format.space_after = Pt(4)
    h2_style.paragraph_format.keep_with_next = True

    def add_centered(text: str, size: float, bold: bool = False, space_after: float = 4, ls: float = 1.5) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = ls
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold

    def add_justified(text: str, size: float = 12, bold: bool = False, space_after: float = 6) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold

    def add_table(rows: list[list[str]], col_widths_in: list[float], cap_num: str, cap_title: str) -> None:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(6)
        cap.paragraph_format.space_after = Pt(4)
        rc = cap.add_run(f"Table {cap_num}: {cap_title}")
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(11)
        rc.bold = True

        tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = tbl.cell(ri, ci)
                cell.width = Inches(col_widths_in[ci])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(2)
                run = p.add_run(val)
                run.font.name = "Times New Roman"
                run.font.size = Pt(10)
                if ri == 0:
                    run.bold = True
                    _set_cell_shading(cell, "E6ECF5")

    # --- Cover Page ---
    banner_path = REPO_ROOT / "reports/ref_assets/image1.jpeg"
    anna_path = REPO_ROOT / "reports/ref_assets/image2.png"
    if banner_path.exists() and anna_path.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_after = Pt(16)
        p_img.add_run().add_picture(str(banner_path), width=Inches(5.40))
        p_img.add_run(" ")
        p_img.add_run().add_picture(str(anna_path), width=Inches(0.60))

    add_centered(PROJECT_TITLE.upper(), 16, bold=True, space_after=14, ls=1.4)
    add_centered("A PROJECT REPORT", 14, bold=True, space_after=2)
    add_centered("PHASE I", 14, bold=True, space_after=16)
    add_centered("Submitted by", 13, bold=True, space_after=6)
    add_centered(STUDENT_NAME, 15, bold=True, space_after=2)
    add_centered(f"Register No: {REGISTER_NO}", 13, bold=True, space_after=14)
    add_centered("in partial fulfillment for the award of the degree of", 12.5, bold=True, space_after=6)
    add_centered("MASTER OF ENGINEERING", 15, bold=True, space_after=2)
    add_centered("in", 12.5, bold=True, space_after=2)
    add_centered("BIOMETRICS AND CYBERSECURITY", 15, bold=True, space_after=26)
    add_centered("RATHINAM TECHNICAL CAMPUS, COIMBATORE", 14, bold=True, space_after=2)
    add_centered("(AUTONOMOUS)", 13, bold=True, space_after=2)
    add_centered("ANNA UNIVERSITY: CHENNAI – 600 025", 14, bold=True, space_after=8)
    add_centered("DECEMBER 2026", 14, bold=True, space_after=0)
    doc.add_page_break()

    # --- Page 2: Bonafide Certificate ---
    add_centered("BONAFIDE CERTIFICATE", 16, bold=True, space_after=18)
    p_bon = doc.add_paragraph()
    p_bon.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_bon.paragraph_format.line_spacing = 1.5
    p_bon.paragraph_format.space_after = Pt(48)
    for txt, is_b in [
        ("Certified that this Report titled ", False),
        (f"“{PROJECT_TITLE.upper()}”", True),
        (" is the bonafide work of ", False),
        (STUDENT_NAME, True),
        (f" (Register No. {REGISTER_NO}) who carried out the work under my supervision. ", False),
        ("Certified further that to the best of my knowledge the work reported herein does not form "
         "part of any other thesis or dissertation on the basis of which a degree or award was "
         "conferred on an earlier occasion on this or any other candidate.", False),
    ]:
        r = p_bon.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12.5)
        r.bold = is_b

    sig_tbl = doc.add_table(rows=1, cols=2)
    sig_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borderless(sig_tbl)
    left_lines = [
        ("SIGNATURE\n\n\n", True),
        (f"{HOD_NAME}\n", True),
        ("HEAD OF DEPARTMENT\n", True),
        ("Department of Computer Science and Engineering\n", False),
        ("Rathinam Technical Campus\n", False),
        ("Coimbatore - 641021", False),
    ]
    right_lines = [
        ("SIGNATURE\n\n\n", True),
        (f"{SUPERVISOR_NAME}\n", True),
        ("SUPERVISOR\n", True),
        ("Rathinam Technical Campus\n", False),
        ("Coimbatore - 641021", False),
    ]
    for ci, lines_spec in enumerate([left_lines, right_lines]):
        cell = sig_tbl.cell(0, ci)
        cell.width = Inches(3.1)
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing = 1.3
        for txt, b in lines_spec:
            r = p.add_run(txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.bold = b

    p_viva = doc.add_paragraph()
    p_viva.paragraph_format.space_before = Pt(36)
    p_viva.paragraph_format.space_after = Pt(42)
    rv = p_viva.add_run("Submitted for viva-voce held on ______________________")
    rv.font.name = "Times New Roman"
    rv.font.size = Pt(12)

    ex_tbl = doc.add_table(rows=1, cols=2)
    ex_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borderless(ex_tbl)
    for ci, lbl in enumerate(["INTERNAL EXAMINER", "EXTERNAL EXAMINER"]):
        cell = ex_tbl.cell(0, ci)
        cell.width = Inches(3.1)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.RIGHT
        r = p.add_run(lbl)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.bold = True
    doc.add_page_break()

    # --- Page 3: Acknowledgement ---
    add_centered("ACKNOWLEDGEMENT", 16, bold=True, space_after=14)
    for ap in [
        "I would like to express my deepest gratitude to Dr. Madan A. Sendhil, Founder of Rathinam Technical Campus, Coimbatore, for providing an excellent academic environment and continuous encouragement throughout my studies.",
        "I extend my sincere appreciation to Dr. K. Geetha, Principal, for her invaluable support and guidance, which played a significant role in shaping my academic experience.",
        "My heartfelt thanks go to Dr. P. Rajavel, Associate Dean, School of Computing, for his constant motivation and leadership, which contributed significantly to my research endeavours.",
        "I am also deeply grateful to Dr. D. Selva Pandian, Head of the Department, Computer Science and Engineering, for his unwavering support, insightful guidance, and encouragement.",
        f"A special note of appreciation goes to my supervisor, {SUPERVISOR_NAME}, for dedicated mentorship, continuous encouragement, and invaluable time devoted to guiding this Phase I project.",
        "Finally, I extend my gratitude to the Management, Faculty Members, and staff of Rathinam Technical Campus, as well as my family and friends, for their constant support and encouragement.",
    ]:
        add_justified(ap, size=12, space_after=8)
    doc.add_page_break()

    # --- Page 4: Table of Contents ---
    add_centered("TABLE OF CONTENTS", 16, bold=True, space_after=10)
    _add_word_toc_field(doc, pagination["toc_rows"])

    # --- Section 1: Preliminary Pages (lowerRoman page numbers starting at 'i') ---
    sec1 = doc.add_section(WD_SECTION.NEW_PAGE)
    sec1.page_width = Inches(8.27)
    sec1.page_height = Inches(11.69)
    sec1.top_margin = Inches(1.0)
    sec1.bottom_margin = Inches(1.0)
    sec1.left_margin = Inches(1.0)
    sec1.right_margin = Inches(1.0)
    _add_page_number_footer(sec1, fmt="lowerRoman", start=1)

    doc.add_heading("ABSTRACT", level=1)
    for ap in content["abstract"]:
        add_justified(ap, size=12, space_after=8)
    add_justified(
        "Keywords: phishing detection, LLM generator shift, length control, false positive rate, "
        "TF-IDF, logistic regression, threshold calibration.",
        size=12,
        bold=False,
    )
    doc.add_page_break()

    doc.add_heading("LIST OF TABLES", level=1)
    lot_data = [["TABLE NO.", "TITLE", "PAGE NO."]] + pagination["lot_rows"]

    def add_plain_grid(rows: list[list[str]], col_widths_in: list[float]) -> None:
        tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = tbl.cell(ri, ci)
                cell.width = Inches(col_widths_in[ci])
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.15
                run = p.add_run(val)
                run.font.name = "Times New Roman"
                run.font.size = Pt(10.5)
                if ri == 0:
                    run.bold = True
                    _set_cell_shading(cell, "E6ECF5")

    add_plain_grid(lot_data, [1.1, 4.3, 0.85])

    doc.add_heading("LIST OF FIGURES", level=1)
    lof_data = [["FIGURE NO.", "TITLE", "PAGE NO."]] + pagination["lof_rows"]
    add_plain_grid(lof_data, [1.1, 4.3, 0.85])
    doc.add_page_break()

    doc.add_heading("LIST OF SYMBOLS AND ABBREVIATIONS", level=1)
    add_plain_grid(
        [
            ["Abbreviation", "Full Form"],
            ["AUC", "Area Under the Receiver Operating Characteristic Curve"],
            ["FPR", "False Positive Rate"],
            ["FN / FP", "False Negative / False Positive"],
            ["LLM", "Large Language Model"],
            ["LOGO", "Leave-One-Generator-Out"],
            ["LR", "Logistic Regression"],
            ["PR", "Precision–Recall"],
            ["ROC", "Receiver Operating Characteristic"],
            ["SVM", "Support Vector Machine"],
            ["TF-IDF", "Term Frequency–Inverse Document Frequency"],
            ["TN / TP", "True Negative / True Positive"],
        ],
        [1.5, 4.75],
    )

    # --- Section 2: Main Chapters (Arabic page numbers starting at 1) ---
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    sec2.page_width = Inches(8.27)
    sec2.page_height = Inches(11.69)
    sec2.top_margin = Inches(1.0)
    sec2.bottom_margin = Inches(1.0)
    sec2.left_margin = Inches(1.0)
    sec2.right_margin = Inches(1.0)
    _add_page_number_footer(sec2, fmt="decimal", start=1)

    for ch_idx, ch in enumerate(content["chapters"]):
        if ch_idx > 0:
            doc.add_page_break()
        doc.add_heading(f"CHAPTER {ch['num']}\n{ch['title']}", level=1)

        for sec in ch["sections"]:
            sec_num, sec_title, paras = sec[0], sec[1], sec[2]
            extras = sec[3:]
            doc.add_heading(f"{sec_num} {sec_title}", level=2)
            for para in paras:
                add_justified(para, size=12, space_after=6)
            for ex in extras:
                if ex == "TABLE_2_1":
                    add_table(
                        content["comparison_rows"],
                        [1.45, 2.25, 2.55],
                        "2.1",
                        "Comparison Between Base Paper (Gutierrez et al., 2026) and This Project",
                    )
                elif ex == "TABLE_3_1":
                    add_table(
                        content["dataset_rows"],
                        [1.0, 1.15, 1.75, 0.65, 1.7],
                        "3.1",
                        "Phase I Pilot Dataset Composition (data/processed/master.csv)",
                    )
                elif ex == "TABLE_4_1":
                    add_table(
                        content["results_rows"],
                        [1.65, 0.65, 0.7, 0.75, 0.95, 0.85, 0.7],
                        "4.1",
                        "Phase I Pilot Evaluation Metrics on Held-Out Stratified Test Set (n = 240)",
                    )
                elif ex == "FIGURES_4":
                    figs = [
                        ("4.1", "Confusion Matrix — Logistic Regression (threshold = 0.50)", "reports/figures/confusion_logreg.png"),
                        ("4.2", "ROC Curve — Logistic Regression", "reports/figures/roc_logreg.png"),
                        ("4.3", "Precision–Recall Curve — Logistic Regression", "reports/figures/pr_logreg.png"),
                        ("4.4", "Confusion Matrix — Calibrated Linear SVM (threshold = 0.50)", "reports/figures/confusion_svm.png"),
                        ("4.5", "ROC Curve — Calibrated Linear SVM", "reports/figures/roc_svm.png"),
                        ("4.6", "Precision–Recall Curve — Calibrated Linear SVM", "reports/figures/pr_svm.png"),
                    ]
                    for f_num, f_title, f_rel in figs:
                        fpath = REPO_ROOT / f_rel
                        if fpath.exists():
                            p_fig = doc.add_paragraph()
                            p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            p_fig.paragraph_format.space_before = Pt(6)
                            p_fig.paragraph_format.space_after = Pt(2)
                            p_fig.add_run().add_picture(str(fpath), width=Inches(4.35))

                            p_cap = doc.add_paragraph()
                            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            p_cap.paragraph_format.space_after = Pt(10)
                            rc = p_cap.add_run(f"Figure {f_num}: {f_title}")
                            rc.font.name = "Times New Roman"
                            rc.font.size = Pt(11)
                            rc.bold = True

    # --- References ---
    doc.add_page_break()
    doc.add_heading("REFERENCES", level=1)
    for ref in content["references"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))


def main() -> None:
    os.chdir(REPO_ROOT)
    metrics = load_pilot_metrics()
    content = build_report_content(metrics)

    pdf_out = REPO_ROOT / "reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT.pdf"
    docx_named_out = REPO_ROOT / "reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT.docx"
    docx_phase_out = REPO_ROOT / "reports/Phase_I_Report.docx"

    pagination = build_pdf_report(content, pdf_out)
    build_docx_report(content, pagination, docx_named_out)
    shutil.copyfile(docx_named_out, docx_phase_out)

    print(f"Built PDF:  {pdf_out} ({pagination['total_pdf_pages']} pages)")
    print(f"Built DOCX: {docx_named_out}")
    print(f"Updated:    {docx_phase_out}")


if __name__ == "__main__":
    main()
