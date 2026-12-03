"""Script 16: Build the finalized, publication-grade Phase I M.E. Project Report (DOCX + PDF).

Updates:
  - reports/Phase_I_Report.docx
  - reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT.docx
  - reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.docx
  - reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.pdf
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
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph as RLParagraph,
    Spacer,
    Table as RLTable,
    TableStyle as RLTableStyle,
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

NAVY_HEX = "1B365D"
ROW_ALT_HEX = "F4F7FB"
SUBHDR_HEX = "E6EEF7"
BORDER_HEX = "C5D0DC"

RL_NAVY = colors.HexColor("#1B365D")
RL_ROW_ALT = colors.HexColor("#F4F7FB")
RL_SUBHDR = colors.HexColor("#E6EEF7")
RL_BORDER = colors.HexColor("#C5D0DC")


def load_pilot_metrics() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "reports/metrics.json").read_text(encoding="utf-8"))


def build_report_content(metrics: dict[str, Any]) -> dict[str, Any]:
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
            "This Phase I project extends Gutierrez et al. (2026) toward the operational email filtering "
            "task of separating PHISHING from LEGITIMATE correspondence across both human-written and "
            "synthetic LLM-style traffic, designating False Positive Rate (FPR) at 95% recall as the "
            "primary deployment metric. During Phase I, a modular repository was engineered and evaluated "
            "on a four-bucket pilot corpus of 1,200 emails comprising 400 human phishing messages from "
            "Nazario, 400 human legitimate messages from SpamAssassin easy_ham, and 400 scripted-template "
            "synthetic LLM-style messages (200 phishing and 200 legitimate). On the stratified held-out "
            f"pilot test set of {lr['n_test']} emails, TF-IDF (word 1–2-grams) with Logistic Regression "
            f"achieved F1 = {lr['f1']:.3f}, AUC = {lr['auc']:.3f}, and FPR = {lr['fpr_at_95_recall']:.3f} "
            f"at 95% recall, while Calibrated Linear SVM achieved F1 = {svm['f1']:.3f}, AUC = "
            f"{svm['auc']:.3f}, and FPR = {svm['fpr_at_95_recall']:.3f} at 95% recall. An interactive "
            "Streamlit pilot dashboard (app/dashboard.py) was also delivered to inspect live scores and "
            "top lexical features. Full three-generator local LLM generation (Llama, Mistral, Qwen), "
            "quantile length matching, leave-one-generator-out transfer, paraphrase-attack testing, "
            "DistilBERT fine-tuning, and hybrid fusion are planned for Phase II."
        ),
    ]

    comparison_rows = [
        ["Research Dimension", "Base Paper (Gutierrez et al., 2026)", "Proposed Project (Systematic Extension)"],
        ["Classification Task", "Human phishing vs. LLM phishing", "Phishing vs. legitimate (operational mail-filter task)"],
        ["Legitimate Email Class", "Absent (phishing-only corpus, 9,986 emails)", "Included across both human and LLM/synthetic sources"],
        ["LLM Generators", "GPT-4.1, DeepSeek 3.2, Llama 3.3 70B (paid/API)", "Llama 3.1, Mistral, Qwen (local/free in Phase II); scripted template pilot"],
        ["Length Control", "Not controlled across groups", "80–400 token pilot filter; 80–250 quantile matching in Phase II"],
        ["Feature Representation", "17 stylometric descriptors", "TF-IDF (word 1–2-grams in pilot); TF-IDF + 13 style + 6 URL in Phase II"],
        ["Model Families", "Logistic Regression, XGBoost", "TF-IDF + LR & Calibrated SVM (Phase I); DistilBERT + hybrid fusion (Phase II)"],
        ["Adversarial Evaluation", "Paraphrase/rewrite deferred to future work", "Meaning-preserving LLM paraphrase attack & evasion rate (Phase II)"],
        ["Primary Metric", "F1 score and ROC-AUC", "FPR at 95% recall (primary) & FPR@0.50, alongside F1 and AUC"],
        ["Interactive System", "No working demonstration interface", "Interactive Streamlit dashboard with lexical attribution (app/dashboard.py)"],
    ]

    dataset_rows = [
        ["Class Label", "Author Type", "Generator / Source", "Emails", "Token-Length Range (Mean)"],
        ["Legitimate", "Human", "SpamAssassin easy_ham", "400", "80–399 tokens (mean 175.4)"],
        ["Phishing", "Human", "Nazario (phishing2.mbox)", "400", "81–397 tokens (mean 208.3)"],
        ["Legitimate", "Synthetic LLM-style", "Scripted template (fallback_template)", "200", "77–79 tokens (mean 78.1)"],
        ["Phishing", "Synthetic LLM-style", "Scripted template (fallback_template)", "200", "80–85 tokens (mean 81.5)"],
        ["Total Corpus", "Balanced (600 Legit / 600 Phish)", "data/processed/master.csv", "1,200", "960 Train (80%) / 240 Test (20%)"],
    ]

    results_rows = [
        ["Model", "F1 Score", "ROC-AUC", "FPR @ 0.50", "FPR @ 95% Recall", "Recall Achieved", "Test Size"],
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

    schedule_rows = [
        ["Phase II Timeline", "Primary Activities", "Key Deliverables (Planned)"],
        ["Month 1", "Expand human corpora (Nazario, CEAS-08, TREC-07, Enron, SpamAssassin) and generate 3,000 raw LLM emails via Ollama (Llama 3.1 8B, Mistral 7B, Qwen 2.5 7B).", "Cleaned multi-source corpus & generation QC/refusal logs"],
        ["Month 2", "Apply quantile token-length matching (80–250 tokens), extract 13 style + 6 URL features, fine-tune DistilBERT, and build hybrid late fusion.", "Trained DistilBERT checkpoints & hybrid fusion artifact"],
        ["Month 3", "Execute leave-one-generator-out shift (E2), small-slice threshold recalibration targeting FPR <= 1% at >= 95% recall (E3), paraphrase attack (E4), and shortcut audits (E5).", "Populated evaluation matrices (reports/tables/*.csv)"],
        ["Month 4", "Conduct error analysis on false positives across human and LLM legitimate emails, update dashboard artifacts, and compile final thesis.", "Finalized dashboard, error analysis & Phase II report"],
    ]

    return {
        "abstract": abstract_paras,
        "comparison_rows": comparison_rows,
        "dataset_rows": dataset_rows,
        "results_rows": results_rows,
        "schedule_rows": schedule_rows,
        "chapters": [
            {
                "num": "1",
                "title": "INTRODUCTION",
                "sections": [
                    (
                        "1.1",
                        "GENERAL",
                        [
                            "Phishing remains a dominant initial-access vector for credential theft, financial fraud, "
                            "and enterprise network compromise. Traditional spam and phishing defenses historically "
                            "relied on surface anomalies—such as spelling errors, broken syntax, rigid HTML templates, "
                            "and sender reputation lists—to flag malicious correspondence. With the broad adoption of "
                            "instruction-tuned Large Language Models (LLMs), attackers can now synthesize fluent, "
                            "grammatically sound, and context-aware lures across banking, parcel delivery, IT support, "
                            "tax administration, and human resources scenarios at negligible cost.",
                            "At the same time, legitimate workplace communication increasingly incorporates LLM-assisted "
                            "drafting tools for routine notifications, status reports, and customer updates. Consequently, "
                            "a practical email filter cannot rely on detecting whether text was written by an LLM; it "
                            "must reliably distinguish malicious phishing intent from benign correspondence regardless "
                            "of whether either message was written by a human or generated by a language model. "
                            "Furthermore, attackers may vary generators or paraphrase existing phishing templates to "
                            "evade lexical signatures, while operational mail gateways must keep False Positive Rates "
                            "(FPR) minimal so valid business and personal emails are not wrongly quarantined.",
                        ],
                    ),
                    (
                        "1.2",
                        "NEED FOR THE STUDY",
                        [
                            "Gutierrez, Villegas-Ch, and Govea (2026) conducted a comprehensive cross-model evaluation "
                            "using 9,986 phishing emails—4,986 generated by GPT-4.1, DeepSeek 3.2, and Llama 3.3 70B "
                            "across five themes, combined with 5,000 human-written phishing emails from public corpora. "
                            "Training Logistic Regression and XGBoost on 17 stylometric descriptors, their study "
                            "achieved intra-model F1 of 0.96 under stratified cross-validation and 0.999 on held-out "
                            "splits. Under cross-model transfer at the default 0.50 threshold, however, F1 dropped by "
                            "28.0 percentage points even though ROC-AUC remained above 0.96 in every off-diagonal pair. "
                            "Threshold recalibration on a small target-model subset reduced the F1 gap to 4.0 percentage "
                            "points (an 86% reduction), and an aggregated detector reached F1 = 0.997.",
                            "While these results demonstrate that cross-model failure stems largely from probability "
                            "calibration drift, the base study leaves critical operational gaps: (1) its task is human "
                            "phishing versus LLM phishing with no legitimate email class; (2) it does not control for "
                            "token length, leaving detectors vulnerable to verbosity shortcuts; (3) it defers paraphrase "
                            "and rewrite attacks to future work; (4) it prioritizes F1 and AUC rather than false-positive "
                            "control at high recall; and (5) it relies on commercial models without providing an "
                            "interactive system. Addressing these gaps motivates this Phase I and Phase II investigation.",
                        ],
                    ),
                    (
                        "1.3",
                        "OBJECTIVES OF THE STUDY",
                        [
                            "Positioned strictly as a systematic extension of Gutierrez et al. (2026) without claiming "
                            "precedence or originality, this project pursues five technical objectives across Phase I "
                            "and Phase II:",
                            "1. Construct a balanced four-bucket dataset encompassing human phishing, human legitimate, "
                            "LLM/synthetic phishing, and LLM/synthetic legitimate emails with header stripping, URL "
                            "defanging, and explicit token-length constraints.",
                            "2. Establish reproducible Phase I baseline detectors using TF-IDF (word 1–2-grams) paired "
                            "with Logistic Regression and Calibrated Linear SVM.",
                            "3. Designate False Positive Rate (FPR) at 95% recall as the primary operational metric, "
                            "reported alongside FPR at default 0.50 threshold, F1 score, ROC-AUC, and precision-recall "
                            "diagnostics.",
                            "4. Build an interactive Streamlit pilot dashboard (app/dashboard.py) enabling live message "
                            "scoring and inspection of top contributing n-gram weights.",
                            "5. Prepare the complete modular codebase and experimental protocol for Phase II evaluation "
                            "using local open-weight LLMs (Llama, Mistral, Qwen), leave-one-generator-out transfer, "
                            "threshold recalibration, paraphrase attacks, DistilBERT, and hybrid fusion.",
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
                            "Automated email security has evolved from static rule lists and bag-of-words spam filters "
                            "to stylometric authorship classifiers, transformer encoders, and adversarial robustness "
                            "benchmarks. This chapter synthesizes the foundational literature framing this extension."
                        ],
                    ),
                    (
                        "2.2",
                        "TRADITIONAL PHISHING AND SPAM DETECTION",
                        [
                            "Foundational email benchmarks such as the Nazario phishing archive (Nazario, 2007), "
                            "Apache SpamAssassin public corpus (Apache SpamAssassin, 2003), TREC-07 (Cormack and "
                            "Lynam, 2007), and the Enron corpus (Klimt and Yang, 2004) enabled reproducible evaluation "
                            "of supervised text classifiers. Linear models—specifically Logistic Regression and Support "
                            "Vector Machines (Cortes and Vapnik, 1995)—applied to TF-IDF n-gram representations remain "
                            "interpretable, computationally lightweight baselines when metadata headers and corpus-leaking "
                            "tokens are systematically removed."
                        ],
                    ),
                    (
                        "2.3",
                        "LLM-GENERATED PHISHING AND STYLOMETRIC DETECTION",
                        [
                            "Because modern LLMs eliminate typographical and grammatical cues, detection research has "
                            "increasingly investigated stylometric descriptors—including sentence length, lexical "
                            "diversity, politeness density, pronoun ratios, and imperative phrasing. Gutierrez et al. "
                            "(2026) evaluated 17 such stylometric features with Logistic Regression and XGBoost (Chen "
                            "and Guestrin, 2016), showing high separability within a known generator distribution."
                        ],
                    ),
                    (
                        "2.4",
                        "CROSS-MODEL SHIFT, SHORTCUTS, AND RESEARCH GAP",
                        [
                            "When classifiers trained on one LLM family are applied to an unseen generator, output "
                            "probability distributions shift even while ranking order remains strong (AUC > 0.96). "
                            "Furthermore, two threats remain insufficiently tested in phishing benchmarks: meaning-preserving "
                            "paraphrase attacks (where a secondary LLM rewrites lures to alter surface style) and "
                            "shortcut learning (where classifiers exploit message length or corpus formatting rather "
                            "than malicious intent). Table 2.1 contrasts the base paper directly with this project's "
                            "design, clarifying how each operational gap is addressed across Phase I and Phase II.",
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
                            "As illustrated in Figure 3.1, the Phase I system implements an end-to-end six-stage "
                            "pipeline: (1) multi-source dataset ingestion, (2) text cleaning, URL defanging, and "
                            "length filtering, (3) TF-IDF n-gram extraction, (4) Logistic Regression and Calibrated "
                            "Linear SVM training, (5) FPR-focused evaluation and visualization, and (6) live inference "
                            "through a Streamlit dashboard. Planned Phase II extensions—local Ollama generation, "
                            "quantile length matching, stylometric/URL features, DistilBERT (Sanh et al., 2019), "
                            "hybrid fusion, and adversarial/shift experiments—are depicted in the lower dashed tier "
                            "to separate completed Phase I work from future Phase II execution.",
                        ],
                        "FIG_3_1",
                    ),
                    (
                        "3.2",
                        "PILOT DATASET CONSTRUCTION AND TOKEN-LENGTH ANALYSIS",
                        [
                            "To construct a balanced four-bucket dataset for the phishing-versus-legitimate task, "
                            "scripts/02b_build_master.py consolidates public human corpora with synthetic fallback "
                            "samples into data/processed/master.csv. Human phishing messages (400 emails) are drawn "
                            "from Nazario (phishing2.mbox) and human legitimate messages (400 emails) from "
                            "SpamAssassin easy_ham. Email headers, MIME boundaries, dates, and source identifiers "
                            "are removed via clean_text(), all URLs are defanged (e.g., hxxp://example[.]com), "
                            "and human messages are bounded to 80–400 whitespace tokens.",
                            "Because local Ollama generation was unavailable during the Phase I pilot, 400 synthetic "
                            "LLM-style samples (200 phishing and 200 legitimate across banking, parcel delivery, IT "
                            "support, tax/IRS, and HR themes) were generated using a scripted template "
                            "(scripts/01b_fallback_templates.py) and explicitly labeled generator='template_synthetic' "
                            "and source='fallback_template'. Table 3.1 and Figure 3.2 summarize the 1,200-email "
                            "corpus and its 80/20 stratified train/test partition (960 train, 240 test).",
                        ],
                        "TABLE_3_1",
                        "FIG_3_2",
                        "TOKEN_DIST_BLOCK",
                    ),
                    (
                        "3.3",
                        "FEATURE EXTRACTION AND CLASSIFICATION MODELS",
                        [
                            "Each classifier is implemented as a scikit-learn Pipeline (Pedregosa et al., 2011) "
                            "combining TfidfVectorizer (word 1–2-grams, min_df=2, capped at 20,000 features) with "
                            "balanced linear classification:",
                            "1. TF-IDF + Logistic Regression: Uses L2-regularized LogisticRegression (C=1.0, "
                            "max_iter=1000, class_weight='balanced', random_state=42), outputting calibrated "
                            "class probabilities directly and exposing interpretable per-feature coefficients.",
                            "2. TF-IDF + Calibrated Linear SVM: Uses LinearSVC (class_weight='balanced', "
                            "random_state=42) wrapped in 3-fold CalibratedClassifierCV (sigmoid calibration) so "
                            "decision margins map cleanly to probabilities for ROC, PR, and threshold analysis.",
                        ],
                    ),
                    (
                        "3.4",
                        "EVALUATION PROTOCOL AND STREAMLIT DASHBOARD",
                        [
                            "In operational email gateways, benign messages vastly outnumber phishing attempts, so "
                            "blocking legitimate mail causes immediate disruption. Accordingly, FPR = FP / (FP + TN) "
                            "at 95% recall is elevated as the primary metric alongside FPR at default threshold 0.50, "
                            "F1 score, ROC-AUC, and precision-recall curves. The Streamlit dashboard (app/dashboard.py) "
                            "loads models/logreg.pkl, reports/metrics.json, and data/processed/master.csv across "
                            "three tabs (Detect, Metrics, and Dataset), returning a PHISHING or LEGITIMATE verdict, "
                            "confidence score, and top 10 contributing n-grams for any pasted text.",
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
                        "EXPERIMENTAL SETUP AND FUNCTIONAL CHECK",
                        [
                            "All pilot experiments were executed via scripts/05b_train_real.py in a dedicated Python "
                            "virtual environment (random_state=42, 960 training emails, 240 stratified test emails "
                            "consisting of 120 legitimate and 120 phishing messages). All outputs are persisted in "
                            "reports/metrics.json and reports/figures/. Functional verification of models/logreg.pkl "
                            "confirmed expected directional behavior: a synthetic phishing prompt ('Dear customer, your "
                            "account will be suspended. Verify at hxxp://fake-bank[.]com') yielded P(phishing) = "
                            "0.7057 (PHISHING), whereas a benign notice ('Hi team, the weekly meeting has been moved "
                            "to 3 PM in room 4 on Friday.') yielded P(phishing) = 0.1653 (LEGITIMATE).",
                        ],
                    ),
                    (
                        "4.2",
                        "QUANTITATIVE PILOT RESULTS AND VISUAL EVIDENCE",
                        [
                            "Table 4.1 reports the exact pilot test metrics on the 240-email held-out set, and "
                            "Figure 4.1 compares F1 score, ROC-AUC, and achieved recall across both classifiers. "
                            "TF-IDF + Logistic Regression achieved F1 = 0.996 and AUC = 1.000, while TF-IDF + "
                            "Calibrated Linear SVM achieved F1 = 1.000 and AUC = 1.000. Because the two models differ "
                            "by only one test example out of 240, these pilot scores indicate comparable baseline "
                            "competence on this simplified split rather than general superiority of either algorithm.",
                        ],
                        "TABLE_4_1",
                        "FIG_4_1",
                        "FPR_AND_EVAL_FIGS",
                    ),
                    (
                        "4.3",
                        "DISCUSSION AND LIMITATIONS",
                        [
                            "The near-perfect pilot scores (AUC = 1.000, FPR = 0.000) demonstrate that the ingestion, "
                            "TF-IDF pipeline, metric computation, and dashboard operate correctly, but they must be "
                            "interpreted with strict methodological caution. As shown earlier in Figure 3.3 and Table 3.1, "
                            "two pilot corpus artifacts make separation unusually easy within the single split: "
                            "(i) human phishing (Nazario) and human legitimate (SpamAssassin) originate from distinct "
                            "historical periods and domain vocabularies, and (ii) the 400 scripted-template fallback "
                            "samples share repeated template skeletons between training and test splits while remaining "
                            "shorter (77–85 tokens) than human emails (80–399 tokens).",
                            "Accordingly, these pilot results establish pipeline readiness rather than cross-generator "
                            "robustness. Specifically, the Phase I pilot does not yet establish: (a) generalization "
                            "to unseen open-weight LLM generators (Llama, Mistral, Qwen), (b) robustness under "
                            "quantile-matched token lengths (80–250 tokens), (c) resilience against meaning-preserving "
                            "paraphrase attacks, or (d) performance of transformer (DistilBERT) and hybrid fusion models. "
                            "All four evaluations remain scheduled for Phase II.",
                        ],
                    ),
                    (
                        "4.4",
                        "ETHICS AND SAFETY",
                        [
                            "All work in this project is conducted exclusively for defensive academic research under "
                            "supervisor oversight. Synthetic templates and planned LLM prompts mandate generic "
                            "placeholders, prohibit real brands, domains, phone numbers, or personal data, and "
                            "defang all URLs (hxxp://example[.]com). Public datasets are stored and processed locally "
                            "without redistribution. No messages are transmitted over any network, no prompt-injection "
                            "or guardrail-bypass techniques are used, and any LLM safety refusals in Phase II will be "
                            "recorded transparently without circumvention.",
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
                            "Phase I delivers a complete, reproducible pilot pipeline extending Gutierrez et al. (2026) "
                            "to the operational phishing-versus-legitimate classification task with False Positive Rate "
                            "at 95% recall as the primary metric. Using a 1,200-email balanced pilot corpus and a "
                            "240-email stratified test set, TF-IDF + Logistic Regression achieved F1 = 0.996, "
                            "AUC = 1.000, and FPR = 0.000 at 95% recall, while Calibrated Linear SVM achieved "
                            "F1 = 1.000, AUC = 1.000, and FPR = 0.000 at 95% recall, alongside a functional Streamlit "
                            "dashboard and verified evidence plots. This work does not claim originality or precedence; "
                            "it establishes a transparent engineering baseline ready for rigorous Phase II testing.",
                        ],
                    ),
                    (
                        "5.2",
                        "PLANNED WORK SCHEDULE FOR PHASE II",
                        [
                            "Phase II will execute the full-scale experimental protocol already modularized in "
                            "scripts/00–12 across four planned months, as summarized in Table 5.1 and illustrated in "
                            "Figure 5.1. None of the Phase II extensions listed below have been executed yet.",
                        ],
                        "TABLE_5_1",
                        "FIG_5_1",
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
# ReportLab PDF builder (two-pass exact pagination + restrained navy palette)
# ---------------------------------------------------------------------------

class FinalPDFTemplate(BaseDocTemplate):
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
                phys = self.page
                if kind == "prelim":
                    if phys < self._prelim_start_page:
                        self._prelim_start_page = phys
                    roman = _to_roman(max(1, phys - self._prelim_start_page + 1))
                    self.toc_entries.append((num, title, level, roman))
                elif kind == "chapter":
                    if phys < self._body_start_page:
                        self._body_start_page = phys
                    arabic = str(phys - self._body_start_page + 1)
                    self.toc_entries.append((num, title, level, arabic))
                elif kind == "section":
                    arabic = str(max(1, phys - self._body_start_page + 1))
                    self.toc_entries.append((num, title, level, arabic))
                elif kind == "table_cap":
                    arabic = str(max(1, phys - self._body_start_page + 1))
                    self.table_entries.append((num, title, arabic))
                elif kind == "fig_cap":
                    arabic = str(max(1, phys - self._body_start_page + 1))
                    self.figure_entries.append((num, title, arabic))


def _to_roman(num: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = []
    for v, sym in vals:
        while num >= v:
            out.append(sym)
            num -= v
    return "".join(out)


def _draw_none(canvas: Any, doc: Any) -> None:
    pass


def _draw_roman(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Times-Roman", 10.5)
    canvas.setFillColor(colors.HexColor("#444444"))
    canvas.drawCentredString(A4[0] / 2.0, 0.55 * inch, _to_roman(max(1, doc.page - doc._prelim_start_page + 1)))
    canvas.restoreState()


def _draw_arabic(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Times-Roman", 10.5)
    canvas.setFillColor(colors.HexColor("#444444"))
    canvas.drawCentredString(A4[0] / 2.0, 0.55 * inch, str(max(1, doc.page - doc._body_start_page + 1)))
    canvas.restoreState()


def _rl_table(
    rows: list[list[str]],
    col_widths: list[float],
    align_cols: list[int] | None = None,
    highlight_last: bool = False,
    bold_rows: set[int] | None = None,
    font_size: float = 9.5,
) -> RLTable:
    styles = getSampleStyleSheet()
    s_hdr = ParagraphStyle("th", parent=styles["Normal"], fontName="Times-Bold", fontSize=font_size, leading=font_size + 3, textColor=colors.white, alignment=TA_LEFT)
    s_hdr_c = ParagraphStyle("thc", parent=s_hdr, alignment=TA_CENTER)

    cell_matrix = []
    for ri, row in enumerate(rows):
        row_cells = []
        for ci, val in enumerate(row):
            al = align_cols[ci] if align_cols else TA_LEFT
            if ri == 0:
                st = s_hdr_c if al in (TA_CENTER, TA_RIGHT) else s_hdr
            else:
                is_b = (highlight_last and ri == len(rows) - 1) or (bold_rows is not None and ri in bold_rows)
                st = ParagraphStyle(
                    f"td_{ri}_{ci}",
                    parent=styles["Normal"],
                    fontName="Times-Bold" if is_b else "Times-Roman",
                    fontSize=font_size,
                    leading=font_size + 3.2,
                    textColor=colors.HexColor("#1F2937"),
                    alignment=al,
                )
            row_cells.append(RLParagraph(val, st))
        cell_matrix.append(row_cells)

    tbl = RLTable(cell_matrix, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), RL_NAVY),
        ("GRID", (0, 0), (-1, -1), 0.5, RL_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    for ri in range(1, len(rows)):
        if highlight_last and ri == len(rows) - 1:
            cmds.append(("BACKGROUND", (0, ri), (-1, ri), RL_SUBHDR))
        elif bold_rows is not None and ri in bold_rows:
            cmds.append(("BACKGROUND", (0, ri), (-1, ri), RL_SUBHDR))
        elif ri % 2 == 0:
            cmds.append(("BACKGROUND", (0, ri), (-1, ri), RL_ROW_ALT))
        else:
            cmds.append(("BACKGROUND", (0, ri), (-1, ri), colors.white))
    tbl.setStyle(RLTableStyle(cmds))
    return tbl


def build_pdf(content: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    styles = getSampleStyleSheet()
    s_cb = lambda sz, lead=1.35: ParagraphStyle(f"cb{sz}", parent=styles["Normal"], fontName="Times-Bold", fontSize=sz, leading=sz * lead, alignment=TA_CENTER, textColor=colors.HexColor("#111827"))
    s_body = ParagraphStyle("b", parent=styles["Normal"], fontName="Times-Roman", fontSize=11.5, leading=17.5, alignment=TA_JUSTIFY, spaceAfter=7, textColor=colors.HexColor("#1F2937"))
    s_bon = ParagraphStyle("bon", parent=styles["Normal"], fontName="Times-Roman", fontSize=12, leading=19.5, alignment=TA_JUSTIFY, spaceAfter=10)
    s_h1 = ParagraphStyle("h1", parent=styles["Normal"], fontName="Times-Bold", fontSize=14.5, leading=20, alignment=TA_CENTER, spaceAfter=10, textColor=RL_NAVY)
    s_h2 = ParagraphStyle("h2", parent=styles["Normal"], fontName="Times-Bold", fontSize=12, leading=17, alignment=TA_LEFT, spaceBefore=10, spaceAfter=5, keepWithNext=True, textColor=RL_NAVY)
    s_cap = ParagraphStyle("cap", parent=styles["Normal"], fontName="Times-Bold", fontSize=10, leading=13.5, alignment=TA_CENTER, spaceBefore=4, spaceAfter=8, textColor=RL_NAVY)
    s_ref = ParagraphStyle("ref", parent=styles["Normal"], fontName="Times-Roman", fontSize=11, leading=16.5, alignment=TA_JUSTIFY, leftIndent=22, firstLineIndent=-22, spaceAfter=6)

    banner_path = REPO_ROOT / "reports/ref_assets/image1.jpeg"
    anna_path = REPO_ROOT / "reports/ref_assets/image2.png"

    def make_story(toc_rows: list[list[str]], toc_bold_idx: set[int], lot_rows: list[list[str]], lof_rows: list[list[str]]) -> list[Any]:
        story: list[Any] = []

        # Page 1: Cover
        if banner_path.exists() and anna_path.exists():
            lt = RLTable(
                [[RLImage(str(banner_path), width=5.35 * inch, height=0.76 * inch),
                  RLImage(str(anna_path), width=0.62 * inch, height=0.61 * inch)]],
                colWidths=[5.45 * inch, 0.80 * inch],
            )
            lt.setStyle(RLTableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(lt)
            story.append(Spacer(1, 0.35 * inch))

        story.append(RLParagraph(PROJECT_TITLE.upper(), s_cb(15, 1.45)))
        story.append(Spacer(1, 0.25 * inch))
        story.append(RLParagraph("A PROJECT REPORT", s_cb(14)))
        story.append(RLParagraph("PHASE I", s_cb(14)))
        story.append(Spacer(1, 0.25 * inch))
        story.append(RLParagraph("Submitted by", s_cb(13)))
        story.append(Spacer(1, 0.08 * inch))
        story.append(RLParagraph(STUDENT_NAME, s_cb(15)))
        story.append(RLParagraph(f"Register No: {REGISTER_NO}", s_cb(13)))
        story.append(Spacer(1, 0.25 * inch))
        story.append(RLParagraph("in partial fulfillment for the award of the degree of", s_cb(12.5)))
        story.append(Spacer(1, 0.08 * inch))
        story.append(RLParagraph("MASTER OF ENGINEERING", s_cb(15)))
        story.append(RLParagraph("in", s_cb(12.5)))
        story.append(RLParagraph("BIOMETRICS AND CYBERSECURITY", s_cb(15)))
        story.append(Spacer(1, 0.45 * inch))
        story.append(RLParagraph("RATHINAM TECHNICAL CAMPUS, COIMBATORE", s_cb(14)))
        story.append(RLParagraph("(AUTONOMOUS)", s_cb(13)))
        story.append(RLParagraph("ANNA UNIVERSITY: CHENNAI – 600 025", s_cb(14)))
        story.append(Spacer(1, 0.12 * inch))
        story.append(RLParagraph("DECEMBER 2026", s_cb(14)))
        story.append(PageBreak())

        # Page 2: Bonafide Certificate
        story.append(RLParagraph("BONAFIDE CERTIFICATE", s_h1))
        story.append(Spacer(1, 0.22 * inch))
        story.append(RLParagraph(
            f'Certified that this Report titled <b>“{PROJECT_TITLE.upper()}”</b> is the bonafide work of '
            f'<b>{STUDENT_NAME}</b> (Register No. <b>{REGISTER_NO}</b>) who carried out the work under my '
            "supervision. Certified further that to the best of my knowledge the work reported herein does "
            "not form part of any other thesis or dissertation on the basis of which a degree or award was "
            "conferred on an earlier occasion on this or any other candidate.",
            s_bon,
        ))
        story.append(Spacer(1, 1.0 * inch))
        sig_l = RLParagraph(
            f"<b>SIGNATURE</b><br/><br/><br/><b>{HOD_NAME}</b><br/><b>HEAD OF DEPARTMENT</b><br/>"
            "Department of Computer Science and Engineering<br/>Rathinam Technical Campus<br/>Coimbatore - 641021",
            ParagraphStyle("sl", fontName="Times-Roman", fontSize=11, leading=15),
        )
        sig_r = RLParagraph(
            f"<b>SIGNATURE</b><br/><br/><br/><b>{SUPERVISOR_NAME}</b><br/><b>SUPERVISOR</b><br/>"
            "Rathinam Technical Campus<br/>Coimbatore - 641021",
            ParagraphStyle("sr", fontName="Times-Roman", fontSize=11, leading=15),
        )
        story.append(RLTable([[sig_l, sig_r]], colWidths=[3.25 * inch, 3.0 * inch], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(Spacer(1, 0.65 * inch))
        story.append(RLParagraph("Submitted for viva-voce held on ______________________", s_body))
        story.append(Spacer(1, 0.85 * inch))
        story.append(RLTable(
            [[RLParagraph("<b>INTERNAL EXAMINER</b>", ParagraphStyle("el", fontName="Times-Bold", fontSize=11.5)),
              RLParagraph("<b>EXTERNAL EXAMINER</b>", ParagraphStyle("er", fontName="Times-Bold", fontSize=11.5, alignment=TA_RIGHT))]],
            colWidths=[3.25 * inch, 3.0 * inch],
        ))
        story.append(PageBreak())

        # Page 3: Acknowledgement
        story.append(RLParagraph("ACKNOWLEDGEMENT", s_h1))
        story.append(Spacer(1, 0.15 * inch))
        for ap in [
            "I would like to express my deepest gratitude to <b>Dr. Madan A. Sendhil</b>, Founder of Rathinam Technical Campus, Coimbatore, for providing an excellent academic environment and continuous encouragement throughout my studies.",
            "I extend my sincere appreciation to <b>Dr. K. Geetha</b>, Principal, for her invaluable support and guidance, which played a significant role in shaping my academic experience.",
            "My heartfelt thanks go to <b>Dr. P. Rajavel</b>, Associate Dean, School of Computing, for his constant motivation and leadership, which contributed significantly to my research endeavours.",
            "I am also deeply grateful to <b>Dr. D. Selva Pandian</b>, Head of the Department, Computer Science and Engineering, for his unwavering support, insightful guidance, and encouragement.",
            f"A special note of appreciation goes to my supervisor, <b>{SUPERVISOR_NAME}</b>, for dedicated mentorship, continuous encouragement, and invaluable time devoted to guiding this Phase I project.",
            "Finally, I extend my gratitude to the Management, Faculty Members, and staff of Rathinam Technical Campus, as well as my family and friends, for their constant support and encouragement.",
        ]:
            story.append(RLParagraph(ap, s_body))
        story.append(PageBreak())

        # Page 4: Redesigned Table of Contents
        story.append(RLParagraph("TABLE OF CONTENTS", s_h1))
        story.append(Spacer(1, 0.08 * inch))
        toc_data = [["CHAPTER NO.", "TITLE", "PAGE NO."]] + toc_rows
        story.append(_rl_table(
            toc_data,
            [0.95 * inch, 4.50 * inch, 0.82 * inch],
            align_cols=[TA_CENTER, TA_LEFT, TA_CENTER],
            bold_rows=toc_bold_idx,
            font_size=9.2,
        ))
        story.append(NextPageTemplate("Prelim"))
        story.append(PageBreak())

        # Preliminary Pages (Roman)
        p_abs = RLParagraph("ABSTRACT", s_h1)
        p_abs._toc_marker = ("prelim", "", "ABSTRACT", 1)
        story.append(p_abs)
        story.append(Spacer(1, 0.08 * inch))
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
        story.append(_rl_table([["TABLE NO.", "TITLE", "PAGE NO."]] + lot_rows, [0.95 * inch, 4.50 * inch, 0.82 * inch], [TA_CENTER, TA_LEFT, TA_CENTER], font_size=9.5))
        story.append(Spacer(1, 0.25 * inch))

        p_lof = RLParagraph("LIST OF FIGURES", s_h1)
        p_lof._toc_marker = ("prelim", "", "LIST OF FIGURES", 1)
        story.append(p_lof)
        story.append(_rl_table([["FIGURE NO.", "TITLE", "PAGE NO."]] + lof_rows, [0.95 * inch, 4.50 * inch, 0.82 * inch], [TA_CENTER, TA_LEFT, TA_CENTER], font_size=9.5))
        story.append(PageBreak())

        p_abbr = RLParagraph("LIST OF SYMBOLS AND ABBREVIATIONS", s_h1)
        p_abbr._toc_marker = ("prelim", "", "LIST OF SYMBOLS AND ABBREVIATIONS", 1)
        story.append(p_abbr)
        story.append(_rl_table([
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
        ], [1.45 * inch, 4.82 * inch], [TA_CENTER, TA_LEFT], font_size=9.5))
        story.append(NextPageTemplate("Body"))
        story.append(PageBreak())

        def add_fig_block(f_num: str, f_title: str, rel_path: str, w_in: float, h_in: float) -> None:
            fpath = REPO_ROOT / rel_path
            if not fpath.exists():
                return
            img = RLImage(str(fpath), width=w_in * inch, height=h_in * inch)
            img.hAlign = "CENTER"
            cap = RLParagraph(f"Figure {f_num}: {f_title}", s_cap)
            cap._toc_marker = ("fig_cap", f_num, f_title, 1)
            story.append(KeepTogether([img, Spacer(1, 0.04 * inch), cap]))

        def add_tbl_block(rows: list[list[str]], widths: list[float], aligns: list[int], t_num: str, t_title: str, highlight_last: bool = False) -> None:
            cap = RLParagraph(f"Table {t_num}: {t_title}", s_cap)
            cap._toc_marker = ("table_cap", t_num, t_title, 1)
            tbl = _rl_table(rows, widths, align_cols=aligns, highlight_last=highlight_last, font_size=9.2)
            story.append(KeepTogether([cap, tbl, Spacer(1, 0.10 * inch)]))

        # Chapters 1-5
        for ch_idx, ch in enumerate(content["chapters"]):
            if ch_idx > 0:
                story.append(PageBreak())
            ch_p = RLParagraph(f"CHAPTER {ch['num']}<br/>{ch['title']}", s_h1)
            ch_p._toc_marker = ("chapter", ch["num"], ch["title"], 1)
            story.append(ch_p)
            story.append(Spacer(1, 0.06 * inch))

            for sec in ch["sections"]:
                sec_num, sec_title, paras = sec[0], sec[1], sec[2]
                extras = sec[3:]
                sec_p = RLParagraph(f"{sec_num} {sec_title}", s_h2)
                sec_p._toc_marker = ("section", sec_num, sec_title, 2)
                story.append(sec_p)
                for ptxt in paras:
                    story.append(RLParagraph(ptxt, s_body))
                for ex in extras:
                    if ex == "TABLE_2_1":
                        add_tbl_block(
                            content["comparison_rows"],
                            [1.45 * inch, 2.25 * inch, 2.57 * inch],
                            [TA_LEFT, TA_LEFT, TA_LEFT],
                            "2.1",
                            "Comparison Between Base Paper (Gutierrez et al., 2026) and Proposed Project",
                        )
                    elif ex == "FIG_3_1":
                        add_fig_block(
                            "3.1",
                            "End-to-End Phase I Implemented Pipeline and Planned Phase II Extensions",
                            "reports/figures/fig_architecture.png",
                            6.20,
                            2.84,
                        )
                    elif ex == "TABLE_3_1":
                        add_tbl_block(
                            content["dataset_rows"],
                            [0.95 * inch, 1.15 * inch, 1.85 * inch, 0.65 * inch, 1.67 * inch],
                            [TA_LEFT, TA_LEFT, TA_LEFT, TA_CENTER, TA_LEFT],
                            "3.1",
                            "Phase I Pilot Dataset Composition (data/processed/master.csv)",
                            highlight_last=True,
                        )
                    elif ex == "FIG_3_2":
                        add_fig_block(
                            "3.2",
                            "Pilot Dataset Composition Across Human and Scripted-Template Subgroups (n = 1,200)",
                            "reports/figures/fig_dataset_composition.png",
                            5.20,
                            3.25,
                        )
                    elif ex == "TOKEN_DIST_BLOCK":
                        story.append(RLParagraph(
                            "Inspecting actual whitespace token-length distributions in master.csv (Figure 3.3) "
                            "reveals an important empirical contrast: human legitimate emails average 175.4 tokens "
                            "(range 80–399) and human phishing emails average 208.3 tokens (range 81–397), whereas "
                            "the scripted-template synthetic samples average 78.1 tokens (legitimate) and 81.5 tokens "
                            "(phishing). This length gap demonstrates why Phase II enforces quantile length matching "
                            "within the 80–250 token window and conducts explicit length-only shortcut audits.",
                            s_body,
                        ))
                        add_fig_block(
                            "3.3",
                            "Whitespace Token-Length Distribution Across Pilot Subgroups (master.csv)",
                            "reports/figures/fig_token_length_dist.png",
                            5.30,
                            3.28,
                        )
                    elif ex == "TABLE_4_1":
                        add_tbl_block(
                            content["results_rows"],
                            [1.55 * inch, 0.70 * inch, 0.85 * inch, 0.78 * inch, 0.92 * inch, 0.80 * inch, 0.67 * inch],
                            [TA_LEFT, TA_CENTER, TA_CENTER, TA_CENTER, TA_CENTER, TA_CENTER, TA_CENTER],
                            "4.1",
                            "Phase I Pilot Evaluation Metrics on Held-Out Stratified Test Set (n = 240)",
                        )
                    elif ex == "FIG_4_1":
                        add_fig_block(
                            "4.1",
                            "Pilot Model Performance Comparison (F1 Score, ROC-AUC, and Achieved Recall)",
                            "reports/figures/fig_model_comparison.png",
                            5.25,
                            3.20,
                        )
                    elif ex == "FPR_AND_EVAL_FIGS":
                        story.append(RLParagraph(
                            "Figure 4.2 isolates False Positive Rate across both the default 0.50 decision threshold "
                            "and the 95%-recall operating threshold (t = 0.427 for Logistic Regression; t = 0.913 for "
                            "Calibrated Linear SVM). Both classifiers recorded 0 false positives out of 120 legitimate "
                            "test messages (FPR = 0.000), well within the planned Phase II operational target cap "
                            "of FPR <= 0.010.",
                            s_body,
                        ))
                        add_fig_block(
                            "4.2",
                            "False-Positive Rate Comparison Across Default and 95%-Recall Operating Thresholds",
                            "reports/figures/fig_fpr_analysis.png",
                            5.25,
                            3.12,
                        )
                        story.append(PageBreak())
                        story.append(RLParagraph(
                            "Figures 4.3 and 4.4 present the confusion matrices at the 0.50 threshold. Logistic "
                            "Regression correctly identified 120/120 legitimate emails and 119/120 phishing emails "
                            "(1 false negative), while Calibrated Linear SVM classified all 240 held-out test emails "
                            "correctly on this pilot split.",
                            s_body,
                        ))
                        add_fig_block("4.3", "Confusion Matrix — TF-IDF + Logistic Regression (n = 240)", "reports/figures/confusion_logreg.png", 4.15, 3.32)
                        add_fig_block("4.4", "Confusion Matrix — TF-IDF + Calibrated Linear SVM (n = 240)", "reports/figures/confusion_svm.png", 4.15, 3.32)

                        story.append(PageBreak())
                        story.append(RLParagraph(
                            "Figures 4.5 and 4.6 display the ROC curves for both classifiers (AUC = 1.000), confirming "
                            "complete rank separation on the pilot test set, while Figures 4.7 and 4.8 show the "
                            "corresponding Precision–Recall curves relative to the 95% recall threshold.",
                            s_body,
                        ))
                        add_fig_block("4.5", "ROC Curve — TF-IDF + Logistic Regression", "reports/figures/roc_logreg.png", 4.15, 3.32)
                        add_fig_block("4.6", "ROC Curve — TF-IDF + Calibrated Linear SVM", "reports/figures/roc_svm.png", 4.15, 3.32)
                        story.append(PageBreak())
                        add_fig_block("4.7", "Precision–Recall Curve — TF-IDF + Logistic Regression", "reports/figures/pr_logreg.png", 4.15, 3.32)
                        add_fig_block("4.8", "Precision–Recall Curve — TF-IDF + Calibrated Linear SVM", "reports/figures/pr_svm.png", 4.15, 3.32)
                    elif ex == "TABLE_5_1":
                        add_tbl_block(
                            content["schedule_rows"],
                            [1.15 * inch, 3.35 * inch, 1.77 * inch],
                            [TA_CENTER, TA_LEFT, TA_LEFT],
                            "5.1",
                            "Planned Phase II Four-Month Work Schedule (Future Work)",
                        )
                    elif ex == "FIG_5_1":
                        add_fig_block(
                            "5.1",
                            "Planned Phase II Four-Month Execution Timeline (Not Yet Executed)",
                            "reports/figures/fig_phase2_timeline.png",
                            6.15,
                            2.30,
                        )
                        story.append(RLParagraph(
                            "As shown in Figure 5.1, the sequential dependency structure ensures that local LLM "
                            "generation and quality-control logging (Month 1) precede quantile length matching and "
                            "neural feature extraction (Month 2), which in turn supply clean, length-balanced splits "
                            "for cross-generator, calibration, paraphrase, and shortcut experiments (Month 3) before "
                            "final false-positive error analysis and thesis synthesis (Month 4).",
                            s_body,
                        ))

        story.append(PageBreak())
        ref_p = RLParagraph("REFERENCES", s_h1)
        ref_p._toc_marker = ("chapter", "", "REFERENCES", 1)
        story.append(ref_p)
        story.append(Spacer(1, 0.08 * inch))
        for ref in content["references"]:
            story.append(RLParagraph(ref, s_ref))

        return story

    def make_doc(path: Path) -> FinalPDFTemplate:
        doc = FinalPDFTemplate(
            str(path),
            pagesize=A4,
            leftMargin=1.0 * inch,
            rightMargin=1.0 * inch,
            topMargin=1.0 * inch,
            bottomMargin=1.0 * inch,
        )
        frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
        doc.addPageTemplates([
            PageTemplate(id="FrontMatter", frames=[frame], onPage=_draw_none),
            PageTemplate(id="Prelim", frames=[frame], onPage=_draw_roman),
            PageTemplate(id="Body", frames=[frame], onPage=_draw_arabic),
        ])
        return doc

    pass1 = make_doc(out_pdf)
    pass1.build(make_story([["", "Populating", ""]], set(), [["", "Populating", ""]], [["", "Populating", ""]]))

    toc_rows: list[list[str]] = []
    toc_bold_idx: set[int] = set()
    for idx, (num, title, lvl, pg) in enumerate(pass1.toc_entries, start=1):
        disp_title = title if lvl == 1 else f"    {title}"
        toc_rows.append([num, disp_title, pg])
        if lvl == 1:
            toc_bold_idx.add(idx)

    lot_rows = [[num, title, pg] for num, title, pg in pass1.table_entries]
    lof_rows = [[num, title, pg] for num, title, pg in pass1.figure_entries]

    pass2 = make_doc(out_pdf)
    pass2._prelim_start_page = pass1._prelim_start_page
    pass2._body_start_page = pass1._body_start_page
    pass2.build(make_story(toc_rows, toc_bold_idx, lot_rows, lof_rows))

    return {
        "toc_rows": toc_rows,
        "toc_bold_idx": toc_bold_idx,
        "lot_rows": lot_rows,
        "lof_rows": lof_rows,
        "total_pdf_pages": pass2.page,
    }


# ---------------------------------------------------------------------------
# Word DOCX builder (matching publication palette, styles, cantSplit, TOC)
# ---------------------------------------------------------------------------

def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    cell._tc.get_or_add_tcPr().append(shd)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for edge, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_row_cant_split(row: Any, is_header: bool = False) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if is_header:
        trPr.append(OxmlElement("w:tblHeader"))


def _set_table_borders(table: Any, border_hex: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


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
    run.font.size = Pt(10.5)
    run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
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


def build_docx(content: dict[str, Any], pagination: dict[str, Any], out_docx: Path) -> None:
    doc = Document()
    _enable_update_fields_on_open(doc)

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
    normal.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
    normal.paragraph_format.line_spacing = 1.5

    h1 = doc.styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1.font.size = Pt(15)
    h1.font.bold = True
    h1.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.space_before = Pt(4)
    h1.paragraph_format.space_after = Pt(10)

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2.font.size = Pt(12.5)
    h2.font.bold = True
    h2.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(4)
    h2.paragraph_format.keep_with_next = True

    def add_centered(text: str, size: float, bold: bool = False, space_after: float = 4, ls: float = 1.45, color: tuple[int, int, int] = (0x11, 0x18, 0x27)) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = ls
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.font.color.rgb = RGBColor(*color)

    def add_justified(text: str, size: float = 12, space_after: float = 7) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)

    def add_styled_table(
        rows: list[list[str]],
        col_widths_in: list[float],
        col_aligns: list[int] | None = None,
        highlight_last: bool = False,
        bold_rows: set[int] | None = None,
        font_pt: float = 9.5,
    ) -> None:
        tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tbl)
        for ri, row_data in enumerate(rows):
            row_obj = tbl.rows[ri]
            _set_row_cant_split(row_obj, is_header=(ri == 0))
            for ci, val in enumerate(row_data):
                cell = row_obj.cells[ci]
                cell.width = Inches(col_widths_in[ci])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_margins(cell, top=75, bottom=75, left=100, right=100)
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.18
                p.paragraph_format.space_after = Pt(0)
                al = col_aligns[ci] if col_aligns else WD_ALIGN_PARAGRAPH.LEFT
                p.alignment = al
                run = p.add_run(val)
                run.font.name = "Times New Roman"
                run.font.size = Pt(font_pt)
                if ri == 0:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    _set_cell_shading(cell, NAVY_HEX)
                elif (highlight_last and ri == len(rows) - 1) or (bold_rows is not None and ri in bold_rows):
                    run.bold = True
                    run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
                    _set_cell_shading(cell, SUBHDR_HEX)
                elif ri % 2 == 0:
                    _set_cell_shading(cell, ROW_ALT_HEX)

    def add_table_with_caption(t_num: str, t_title: str, rows: list[list[str]], widths: list[float], aligns: list[int], highlight_last: bool = False) -> None:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(8)
        cap.paragraph_format.space_after = Pt(4)
        cap.paragraph_format.keep_with_next = True
        rc = cap.add_run(f"Table {t_num}: {t_title}")
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(10.5)
        rc.bold = True
        rc.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
        add_styled_table(rows, widths, aligns, highlight_last=highlight_last, font_pt=9.5)
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_after = Pt(4)

    def add_figure_with_caption(f_num: str, f_title: str, rel_path: str, width_in: float) -> None:
        fpath = REPO_ROOT / rel_path
        if not fpath.exists():
            return
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(fpath), width=Inches(width_in))

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(10)
        rc = p_cap.add_run(f"Figure {f_num}: {f_title}")
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(10.5)
        rc.bold = True
        rc.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    # --- Cover Page ---
    banner_path = REPO_ROOT / "reports/ref_assets/image1.jpeg"
    anna_path = REPO_ROOT / "reports/ref_assets/image2.png"
    if banner_path.exists() and anna_path.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_after = Pt(18)
        p_img.add_run().add_picture(str(banner_path), width=Inches(5.40))
        p_img.add_run(" ")
        p_img.add_run().add_picture(str(anna_path), width=Inches(0.60))

    add_centered(PROJECT_TITLE.upper(), 15.5, bold=True, space_after=14, ls=1.4)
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
    add_centered("BONAFIDE CERTIFICATE", 15.5, bold=True, space_after=18, color=(0x1B, 0x36, 0x5D))
    p_bon = doc.add_paragraph()
    p_bon.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_bon.paragraph_format.line_spacing = 1.5
    p_bon.paragraph_format.space_after = Pt(46)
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
    for ci, lines_spec in enumerate([
        [("SIGNATURE\n\n\n", True), (f"{HOD_NAME}\n", True), ("HEAD OF DEPARTMENT\n", True),
         ("Department of Computer Science and Engineering\n", False), ("Rathinam Technical Campus\n", False), ("Coimbatore - 641021", False)],
        [("SIGNATURE\n\n\n", True), (f"{SUPERVISOR_NAME}\n", True), ("SUPERVISOR\n", True),
         ("Rathinam Technical Campus\n", False), ("Coimbatore - 641021", False)],
    ]):
        cell = sig_tbl.cell(0, ci)
        cell.width = Inches(3.1)
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing = 1.3
        for txt, b in lines_spec:
            r = p.add_run(txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.bold = b

    p_v = doc.add_paragraph()
    p_v.paragraph_format.space_before = Pt(36)
    p_v.paragraph_format.space_after = Pt(42)
    rv = p_v.add_run("Submitted for viva-voce held on ______________________")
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
    add_centered("ACKNOWLEDGEMENT", 15.5, bold=True, space_after=14, color=(0x1B, 0x36, 0x5D))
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
    add_centered("TABLE OF CONTENTS", 15.5, bold=True, space_after=10, color=(0x1B, 0x36, 0x5D))
    p_fld = doc.add_paragraph()
    p_fld.paragraph_format.space_after = Pt(2)
    r_f = p_fld.add_run()
    r_f.font.name = "Times New Roman"
    r_f.font.size = Pt(8)
    r_f._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="begin" w:dirty="true"/>' % nsdecls("w")))
    r_f._r.append(parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-2" \h \z \u </w:instrText>' % nsdecls("w")))
    r_f._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w")))
    r_f._r.append(parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")))

    add_styled_table(
        [["CHAPTER NO.", "TITLE", "PAGE NO."]] + pagination["toc_rows"],
        [0.95, 4.50, 0.82],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        bold_rows=pagination["toc_bold_idx"],
        font_pt=9.2,
    )

    # --- Section 1: Preliminary Pages (lowerRoman) ---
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
    )
    doc.add_page_break()

    doc.add_heading("LIST OF TABLES", level=1)
    add_styled_table(
        [["TABLE NO.", "TITLE", "PAGE NO."]] + pagination["lot_rows"],
        [0.95, 4.50, 0.82],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        font_pt=9.5,
    )

    doc.add_heading("LIST OF FIGURES", level=1)
    add_styled_table(
        [["FIGURE NO.", "TITLE", "PAGE NO."]] + pagination["lof_rows"],
        [0.95, 4.50, 0.82],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        font_pt=9.5,
    )
    doc.add_page_break()

    doc.add_heading("LIST OF SYMBOLS AND ABBREVIATIONS", level=1)
    add_styled_table(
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
        [1.45, 4.82],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        font_pt=9.5,
    )

    # --- Section 2: Chapters 1-5 + References (Arabic starting at 1) ---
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
                    add_table_with_caption(
                        "2.1",
                        "Comparison Between Base Paper (Gutierrez et al., 2026) and Proposed Project",
                        content["comparison_rows"],
                        [1.45, 2.25, 2.57],
                        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
                    )
                elif ex == "FIG_3_1":
                    add_figure_with_caption(
                        "3.1",
                        "End-to-End Phase I Implemented Pipeline and Planned Phase II Extensions",
                        "reports/figures/fig_architecture.png",
                        6.20,
                    )
                elif ex == "TABLE_3_1":
                    add_table_with_caption(
                        "3.1",
                        "Phase I Pilot Dataset Composition (data/processed/master.csv)",
                        content["dataset_rows"],
                        [0.95, 1.15, 1.85, 0.65, 1.67],
                        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
                        highlight_last=True,
                    )
                elif ex == "FIG_3_2":
                    add_figure_with_caption(
                        "3.2",
                        "Pilot Dataset Composition Across Human and Scripted-Template Subgroups (n = 1,200)",
                        "reports/figures/fig_dataset_composition.png",
                        5.20,
                    )
                elif ex == "TOKEN_DIST_BLOCK":
                    add_justified(
                        "Inspecting actual whitespace token-length distributions in master.csv (Figure 3.3) "
                        "reveals an important empirical contrast: human legitimate emails average 175.4 tokens "
                        "(range 80–399) and human phishing emails average 208.3 tokens (range 81–397), whereas "
                        "the scripted-template synthetic samples average 78.1 tokens (legitimate) and 81.5 tokens "
                        "(phishing). This length gap demonstrates why Phase II enforces quantile length matching "
                        "within the 80–250 token window and conducts explicit length-only shortcut audits."
                    )
                    add_figure_with_caption(
                        "3.3",
                        "Whitespace Token-Length Distribution Across Pilot Subgroups (master.csv)",
                        "reports/figures/fig_token_length_dist.png",
                        5.30,
                    )
                elif ex == "TABLE_4_1":
                    add_table_with_caption(
                        "4.1",
                        "Phase I Pilot Evaluation Metrics on Held-Out Stratified Test Set (n = 240)",
                        content["results_rows"],
                        [1.55, 0.70, 0.85, 0.78, 0.92, 0.80, 0.67],
                        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
                    )
                elif ex == "FIG_4_1":
                    add_figure_with_caption(
                        "4.1",
                        "Pilot Model Performance Comparison (F1 Score, ROC-AUC, and Achieved Recall)",
                        "reports/figures/fig_model_comparison.png",
                        5.25,
                    )
                elif ex == "FPR_AND_EVAL_FIGS":
                    add_justified(
                        "Figure 4.2 isolates False Positive Rate across both the default 0.50 decision threshold "
                        "and the 95%-recall operating threshold (t = 0.427 for Logistic Regression; t = 0.913 for "
                        "Calibrated Linear SVM). Both classifiers recorded 0 false positives out of 120 legitimate "
                        "test messages (FPR = 0.000), well within the planned Phase II operational target cap "
                        "of FPR <= 0.010."
                    )
                    add_figure_with_caption(
                        "4.2",
                        "False-Positive Rate Comparison Across Default and 95%-Recall Operating Thresholds",
                        "reports/figures/fig_fpr_analysis.png",
                        5.25,
                    )
                    doc.add_page_break()
                    add_justified(
                        "Figures 4.3 and 4.4 present the confusion matrices at the 0.50 threshold. Logistic "
                        "Regression correctly identified 120/120 legitimate emails and 119/120 phishing emails "
                        "(1 false negative), while Calibrated Linear SVM classified all 240 held-out test emails "
                        "correctly on this pilot split."
                    )
                    add_figure_with_caption("4.3", "Confusion Matrix — TF-IDF + Logistic Regression (n = 240)", "reports/figures/confusion_logreg.png", 4.15)
                    add_figure_with_caption("4.4", "Confusion Matrix — TF-IDF + Calibrated Linear SVM (n = 240)", "reports/figures/confusion_svm.png", 4.15)
                    doc.add_page_break()
                    add_justified(
                        "Figures 4.5 and 4.6 display the ROC curves for both classifiers (AUC = 1.000), confirming "
                        "complete rank separation on the pilot test set, while Figures 4.7 and 4.8 show the "
                        "corresponding Precision–Recall curves relative to the 95% recall threshold."
                    )
                    add_figure_with_caption("4.5", "ROC Curve — TF-IDF + Logistic Regression", "reports/figures/roc_logreg.png", 4.15)
                    add_figure_with_caption("4.6", "ROC Curve — TF-IDF + Calibrated Linear SVM", "reports/figures/roc_svm.png", 4.15)
                    doc.add_page_break()
                    add_figure_with_caption("4.7", "Precision–Recall Curve — TF-IDF + Logistic Regression", "reports/figures/pr_logreg.png", 4.15)
                    add_figure_with_caption("4.8", "Precision–Recall Curve — TF-IDF + Calibrated Linear SVM", "reports/figures/pr_svm.png", 4.15)
                elif ex == "TABLE_5_1":
                    add_table_with_caption(
                        "5.1",
                        "Planned Phase II Four-Month Work Schedule (Future Work)",
                        content["schedule_rows"],
                        [1.15, 3.35, 1.77],
                        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
                    )
                elif ex == "FIG_5_1":
                    add_figure_with_caption(
                        "5.1",
                        "Planned Phase II Four-Month Execution Timeline (Not Yet Executed)",
                        "reports/figures/fig_phase2_timeline.png",
                        6.15,
                    )
                    add_justified(
                        "As shown in Figure 5.1, the sequential dependency structure ensures that local LLM "
                        "generation and quality-control logging (Month 1) precede quantile length matching and "
                        "neural feature extraction (Month 2), which in turn supply clean, length-balanced splits "
                        "for cross-generator, calibration, paraphrase, and shortcut experiments (Month 3) before "
                        "final false-positive error analysis and thesis synthesis (Month 4)."
                    )

    doc.add_page_break()
    doc.add_heading("REFERENCES", level=1)
    for ref in content["references"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)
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

    final_pdf = REPO_ROOT / "reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.pdf"
    final_docx = REPO_ROOT / "reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT_FINAL.docx"
    named_docx = REPO_ROOT / "reports/PETCHIAMMAL_N_PHASE_I_PROJECT_REPORT.docx"
    phase_docx = REPO_ROOT / "reports/Phase_I_Report.docx"

    pagination = build_pdf(content, final_pdf)
    build_docx(content, pagination, final_docx)
    shutil.copyfile(final_docx, named_docx)
    shutil.copyfile(final_docx, phase_docx)

    print(f"Built FINAL PDF:  {final_pdf} ({pagination['total_pdf_pages']} pages)")
    print(f"Built FINAL DOCX: {final_docx}")
    print(f"Updated DOCX:     {named_docx}")
    print(f"Updated DOCX:     {phase_docx}")


if __name__ == "__main__":
    main()
