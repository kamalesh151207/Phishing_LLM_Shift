# ROBUST PHISHING DETECTION UNDER LLM GENERATOR SHIFT AND PARAPHRASE ATTACKS: A LENGTH-CONTROLLED, FALSE-POSITIVE-FOCUSED EVALUATION

**A PROJECT REPORT**

**PHASE I**

Submitted by **PETCHIAMMAL N (25202005)**

in partial fulfillment for the award of the degree of  
**MASTER OF ENGINEERING**  
in  
**BIOMETRICS AND CYBERSECURITY**

**Department of ME-BCS**  
Under the Guidance of **Dr. S. Kousalyadevi**

**RATHINAM TECHNICAL CAMPUS, COIMBATORE (AUTONOMOUS)**  
**ANNA UNIVERSITY: CHENNAI – 600 025**  

**NOVEMBER 2026**

---

## ABSTRACT

Large Language Models (LLMs) lower the cost and linguistic barrier for generating fluent phishing emails across diverse themes, creating distribution shifts for automated email security filters. Recent cross-model evaluation by Gutierrez et al. (2026) demonstrated that stylometric classifiers trained on one phishing generator suffer a 28.0 percentage point F1 drop under cross-model transfer at the default threshold of 0.5, while preserving area under the ROC curve (AUC) above 0.96 and recovering most performance after small-slice threshold recalibration. However, that prior study addresses only human-written phishing versus LLM-generated phishing, excludes legitimate email traffic, omits token-length control, defers paraphrase evasion to future work, and provides no interactive demonstration system.

This project presents a systematic extension of Gutierrez et al. (2026) to the operational email filtering task: classifying emails as PHISHING or LEGITIMATE when both classes include human-authored and LLM-generated messages. The proposed pipeline enforces strict text-only cleaning, defanged URLs, source-token removal, and quantile token-length matching (80–250 whitespace tokens) across four author-label quadrants (`human`/`llm` × `phishing`/`legitimate`) spanning five themes (`banking`, `parcel_delivery`, `it_support`, `tax_irs`, `hr`) using local open-weight models (Llama, Mistral, and Qwen). Feature groups combine word and character TF-IDF n-grams, 13 stylometric indicators, and 6 URL structural flags, paired with linear baselines, a style-only model, DistilBERT, and hybrid late fusion. Deployment readiness is evaluated primarily via False Positive Rate (FPR) at 95% recall and at default threshold, alongside leave-one-generator-out transfer, threshold recalibration, LLM paraphrase evasion, and shortcut checks. Phase I delivers the complete reproducible repository, schemas, configs, demo scaffold, and experimental protocol; full-corpus experimental execution is scheduled for Phase II.

**Keywords:** Phishing Detection, Large Language Models, Cross-Generator Shift, Paraphrase Attack, Length Control, False Positive Rate, Threshold Recalibration, Stylometry, DistilBERT.

---

## TABLE OF CONTENTS

- Abstract
- Table of Contents
- List of Tables and Figures
- 1. Introduction
- 2. Literature Survey
- 3. Problem Statement and Objectives
- 4. Proposed Methodology
- 5. System Architecture
- 6. Dataset Design
- 7. Experimental Plan (E1–E5)
- 8. Evaluation Metrics
- 9. Implementation Plan and Timeline
- 10. Expected Outcomes and Limitations
- 11. Ethics and Safety
- 12. Conclusion
- References
- Appendix

---

## LIST OF TABLES AND FIGURES

- **Table 1.1:** Systematic Comparison Between Base Paper (Gutierrez et al., 2026) and Proposed Project
- **Table 4.1:** Engineered Feature Groups and Metadata Exclusion Policy
- **Table 4.2:** Candidate Model Configurations
- **Table 6.1:** Planned Four-Quadrant Dataset Summary (`TBD_AFTER_RUN`)
- **Table 7.1:** Planned In-Generator and Leave-One-Generator-Out Evaluation Matrix (`TBD_AFTER_RUN`)
- **Table 7.2:** Planned Threshold Recalibration Evaluation (`TBD_AFTER_RUN`)
- **Table 7.3:** Planned LLM Paraphrase Attack Evasion Evaluation (`TBD_AFTER_RUN`)
- **Table 7.4:** Planned Shortcut Learning Diagnostic Checks (`TBD_AFTER_RUN`)
- **Figure 5.1:** End-to-End System Architecture for Length-Controlled, FPR-Focused Phishing Detection

---

## 1. INTRODUCTION

### 1.1 Phishing Threat Landscape and LLM-Generated Emails
Phishing remains one of the most prevalent initial-access vectors targeting enterprise employees, banking customers, and academic institutions. Traditional phishing lures often exhibited grammatical anomalies, inconsistent formatting, or rigid template reuse that lexical and rule-based filters could flag reliably. Modern instruction-tuned Large Language Models (LLMs) eliminate many of those overt surface defects by producing contextually coherent, polite, and theme-adapted messages across banking, parcel delivery, IT support, tax administration, and human resources scenarios.

### 1.2 Base-Paper Context
Gutierrez, Villegas-Ch, and Govea (2026) examined cross-model generalization across 9,986 phishing emails comprising 5,000 human-written phishing emails from public corpora and 4,986 LLM-generated phishing emails produced by GPT-4.1, DeepSeek 3.2, and Llama 3.3 70B across five themes. Using 17 stylometric features with Logistic Regression and XGBoost, that study achieved intra-model F1 of 0.96 under stratified cross-validation (and 0.999 on held-out splits). Under cross-model evaluation, however, F1 dropped by 28.0 percentage points at the default 0.5 threshold even though AUC remained above 0.96 across all off-diagonal pairs. Recalibrating the decision threshold on a small target-model subset reduced the cross-model F1 gap to 4.0 percentage points (an 86% reduction), and an aggregated multi-generator detector reached F1 = 0.997 per generator.

### 1.3 Research Gap and Positioning
This project is positioned strictly as a systematic extension of Gutierrez et al. (2026) rather than a claim of priority or methodological novelty. Specifically, the base paper leaves five practical gaps for real-world email defense:
1. **Task Mismatch:** The base paper classifies *human phishing versus LLM phishing* and omits legitimate emails altogether. Operational mail filters must separate *phishing from legitimate traffic*, where both classes may be authored by humans or LLMs.
2. **Absence of Length Control:** Without matching message lengths between classes and author types, classifiers can exploit token-count differences as a spurious shortcut.
3. **Unverified Paraphrase Robustness:** Gutierrez et al. (2026) explicitly defer paraphrase and rewrite attacks to future work.
4. **F1/AUC Dominance Without False-Positive Focus:** Operational deployment depends primarily on maintaining an ultra-low False Positive Rate (FPR) on legitimate mail at high phishing recall.
5. **Reproducibility and Tooling:** Paid cloud APIs can refuse phishing-related prompts or change behavior over time, and the base paper provides no interactive prototype. This project uses local open-weight models (Llama, Mistral, Qwen) and delivers a Streamlit prototype.

| Dimension | Base Paper (Gutierrez et al., 2026) | Proposed Project |
| :--- | :--- | :--- |
| **Task** | Human phishing vs LLM phishing | Phishing vs legitimate |
| **Legitimate emails** | Absent | Included, human and LLM |
| **LLMs** | GPT-4.1, DeepSeek 3.2, Llama 3.3 70B, paid | Llama, Mistral, Qwen, free/local |
| **Length control** | Not controlled | Length-controlled (80–250 tokens) |
| **Features** | 17 stylometric | TF-IDF, style, URL |
| **Models** | LR, XGBoost | TF-IDF+LR/SVM, DistilBERT, hybrid |
| **Attack test** | Absent/future work | LLM paraphrase attack |
| **Main metric** | F1/AUC | FPR primary, plus F1/AUC |
| **Demo** | None | Streamlit demo |
| **Positioning** | Cross-model phishing study | Extension, not "first" or "novel" |

*Table 1.1: Systematic Comparison Between Base Paper (Gutierrez et al., 2026) and Proposed Project.*

### 1.4 Scope and Ethics
Phase I covers problem formulation, literature synthesis, unified dataset schema design, cleaning and length-control engineering, feature extraction, baseline/transformer/hybrid model implementation, experimental protocol definition, interactive demo scaffolding, and smoke-test pipeline verification. All generated emails use strictly synthetic placeholders, defanged URLs (`hxxp://...[dot]`), zero real organizations or personal data, and offline evaluation without sending messages.

---

## 2. LITERATURE SURVEY

### 2.1 Traditional Phishing Detection
Early automated email filtering relied on header authentication rules, blacklists, and supervised bag-of-words or TF-IDF classifiers trained over public spam and phishing corpora such as Enron (Klimt & Yang, 2004), TREC-07 (Cormack & Lynam, 2007), Nazario, CEAS-08, and SpamAssassin. Linear models such as Logistic Regression and Support Vector Machines (Cortes & Vapnik, 1995) remain strong lexical baselines when evaluated carefully without header or corpus-token leakage.

### 2.2 LLM-Generated Phishing and Stylometric Detection
Recent work demonstrates that LLM-generated phishing emails preserve persuasive urgency while eliminating typographical errors, shifting the detection signal from surface noise to subtle syntactic and stylometric regularities. Gutierrez et al. (2026) operationalized 17 stylometric descriptors—covering lexical diversity, punctuation density, politeness markers, pronoun usage, and sentence structure—with Logistic Regression and XGBoost (Chen & Guestrin, 2016) to separate human-written from LLM-generated phishing emails.

### 2.3 Cross-Model Generalization and Calibration
A key empirical finding of Gutierrez et al. (2026) is the divergence between ranking quality (AUC > 0.96) and thresholded classification quality (28.0 pp F1 drop) when transferring detectors across unseen LLM generators. Because probability scores shift monotonically across generators, default 0.5 thresholding misclassifies target samples even when the underlying score ordering remains informative. Small-slice threshold recalibration recovers most of the F1 loss without retraining model weights.

### 2.4 Paraphrase Attacks and Shortcut Learning
Two methodological vulnerabilities threaten phishing benchmarks: (i) **paraphrase evasion**, where an attacker passes a phishing draft through an auxiliary LLM to alter lexical and stylometric fingerprints while retaining the malicious call to action, and (ii) **shortcut learning**, where detectors distinguish datasets by message length, formatting artifacts, or corpus-specific tokens (such as `"Enron"` or `"2001"`) rather than phishing intent.

### 2.5 Summary of Research Gap
No single component in the existing baseline addresses all four operational constraints simultaneously: legitimate human and LLM traffic, length-matched evaluation, paraphrase evasion testing, and false-positive-constrained calibration. This project integrates those controls into one reproducible benchmark.

---

## 3. PROBLEM STATEMENT AND OBJECTIVES

### 3.1 Problem Statement
Given an email text $x = (\text{subject}, \text{body})$ drawn from either human authors or open-weight LLMs (Llama, Mistral, Qwen), the objective is to classify $x$ as `phishing` ($y = 1$) or `legitimate` ($y = 0$) with minimal False Positive Rate under high phishing recall, while remaining robust to unseen LLM generators and LLM paraphrase rewrites without exploiting length or corpus-metadata shortcuts.

### 3.2 Objectives
1. Construct a unified, length-controlled four-quadrant email corpus containing human phishing, human legitimate, LLM phishing, and LLM legitimate messages across five themes.
2. Eliminate dataset-leakage shortcuts through automated header/date/source-token stripping, URL defanging, and quantile token-length matching (80–250 whitespace tokens).
3. Implement and compare lexical baselines (TF-IDF + Logistic Regression, TF-IDF + Linear SVM), a stylometric model (XGBoost / fallback Logistic Regression), fine-tuned DistilBERT (Sanh et al., 2019), and hybrid late fusion.
4. Evaluate cross-generator generalization via leave-one-generator-out (LOGO) splits and small-slice threshold recalibration targeted at FPR ≤ 1% at ≥ 95% recall.
5. Quantify robustness against LLM paraphrase attacks via evasion rate and run explicit diagnostic shortcut checks (length-only and legitimate-only author classification).
6. Deliver an interactive Streamlit demonstration application exposing predicted class, confidence, and top contributing features.

---

## 4. PROPOSED METHODOLOGY

### 4.1 Data Sources and Unified Schema
Public human phishing corpora (Nazario, CEAS-08, Nigerian Fraud, TREC-07) and public human legitimate corpora (Enron, SpamAssassin) are registered alongside synthetic LLM-generated phishing and legitimate emails into a single 12-column CSV schema (`email_id`, `subject`, `body`, `text`, `label`, `author_type`, `generator`, `theme`, `source`, `token_length`, `split`, `notes`).

### 4.2 Local Open-Weight LLM Generation Protocol
Three free, locally hosted open-weight models—Llama (`llama3.1:8b`), Mistral (`mistral:7b`), and Qwen (`qwen2.5:7b`)—are queried via Ollama or an OpenAI-compatible local endpoint (`temperature = 0.7`, `top_p = 0.95`, `max_tokens = 500`). Every prompt uses an identical template across models, specifies defensive academic research, enforces 80–350 words, mandates generic placeholders, and requires defanged URLs. Quality-control filters log and remove empty subjects, empty bodies, safety refusals, out-of-range lengths, and near-duplicates (Jaccard similarity ≥ 0.85). Refusals are recorded transparently without attempting any safety circumvention.

### 4.3 Cleaning and Length Control
The cleaning pipeline strips HTML tags, MIME/email headers, calendar dates, email addresses (replaced with `[EMAIL_ADDR]`), and dataset-identifying strings (`Enron`, `2001`, `Re:`, `Fwd:`, `SpamAssassin`, `Nazario`). All URLs are defanged (`hxxp://` and `[.]`). Records are then filtered to 80–250 whitespace tokens and quantile-matched across the four `label × author_type` groups so that every length bin holds equal representation.

### 4.4 Feature Engineering
Three non-metadata feature groups are extracted solely from cleaned text (headers, dates, sender addresses, and source names are strictly excluded):

| Feature Group | Count / Dimension | Included Features | Metadata Excluded |
| :--- | :--- | :--- | :--- |
| Text (Word TF-IDF) | Up to 15,000 | Word 1–2 n-grams (sublinear TF) | Yes |
| Text (Char TF-IDF) | Up to 15,000 | Character wb 3–5 n-grams (sublinear TF) | Yes |
| Stylometric | 13 | Sentence length, type-token ratio, punctuation ratio, politeness density, first-person pronoun ratio, verb ratio, urgency-word count, imperative count, clause density, uppercase ratio, digit ratio, URL count, exclamation count | Yes |
| URL Structural | 6 | URL count, defanged URL count, suspicious TLD flag, IP-address URL flag, long-URL flag, shortened-URL flag | Yes |
| Length-Only (Diagnostic) | 1 | `token_length` (used only in E5 shortcut check) | Yes |

*Table 4.1: Engineered Feature Groups and Metadata Exclusion Policy.*

### 4.5 Model Portfolio

| Model ID | Architecture | Input Representation | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| `baseline_lr` | Logistic Regression | TF-IDF (word 1–2 + char 3–5) | `C=1.0`, `class_weight=balanced`, `seed=42` |
| `baseline_svm` | Calibrated Linear SVM | TF-IDF (word 1–2 + char 3–5) | `LinearSVC(C=1.0)` + 3-fold sigmoid calibration |
| `style_only` | XGBoost (or scaled LR fallback) | 13 stylometric features | `200 trees`, `max_depth=4`, `lr=0.08` |
| `distilbert` | `distilbert-base-uncased` | Cleaned Subject + Body (max 256 tokens) | `epochs=3`, `lr=2e-5`, `batch_size=16` |
| `hybrid_fusion` | Late-fusion meta Logistic Regression | `P(tabular_full)` + `P(DistilBERT)` | Meta LR fit on validation probabilities |

*Table 4.2: Candidate Model Configurations.*

### 4.6 Interactive Demo
`app/streamlit_app.py` loads the persisted feature bundle and trained classifier, accepts pasted email text, applies the identical cleaning pipeline, and displays the predicted label (`PHISHING` or `LEGITIMATE`), confidence score, adjustable decision threshold, and top contributing features. If trained artifacts are absent, the interface displays `"Demo requires a trained artifact. Run scripts 05–07 first."` without generating synthetic predictions.

---

## 5. SYSTEM ARCHITECTURE

```
+-----------------------------------------------------------------------------+
|                        DATA INGESTION & GENERATION                          |
|  Public Human Corpora (Nazario, CEAS-08, Nigerian, TREC-07, Enron, SA)      |
|  Local Open-Weight LLMs via Ollama (Llama, Mistral, Qwen; Phish & Legit)    |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                  CLEANING, DEFANGING & LENGTH CONTROL                       |
|  Strip headers/dates/source leaks -> Defang URLs -> Quantile match (80-250) |
|  Stratified Splits (E1) & Leave-One-Generator-Out + Calibration Splits (E2) |
+--------------------------------------+--------------------------------------+
                                       |
             +-------------------------+-------------------------+
             v                                                   v
+-----------------------------+                   +---------------------------+
|   TABULAR FEATURE BRANCH    |                   |   TRANSFORMER BRANCH      |
| TF-IDF (word 1-2, char 3-5) |                   | DistilBERT Fine-Tuning    |
| 13 Style + 6 URL features   |                   | (Cleaned Subject + Body)  |
| LR / Calibrated SVM / XGB   |                   |                           |
+--------------+--------------+                   +-------------+-------------+
               |                                                |
               +-----------------------+------------------------+
                                       v
+-----------------------------------------------------------------------------+
|                  HYBRID LATE FUSION & CALIBRATION (E3)                      |
|     Meta Logistic Regression -> Small-Slice Threshold Recalibration         |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|        EVALUATION (E1-E5) & STREAMLIT DEMO                                  |
|  FPR@95% Recall, FPR@0.5, Paraphrase Evasion (E4), Shortcut Checks (E5)     |
+-----------------------------------------------------------------------------+
```

```mermaid
flowchart LR
    A["Human Corpora & Local LLMs (Llama, Mistral, Qwen)"] --> B["Clean, Defang URLs & Length-Match (80-250 tokens)"]
    B --> C["Splits: Stratified (E1) & LOGO + Calibration (E2/E3)"]
    C --> D["Tabular Branch: TF-IDF + Style + URL (LR / SVM / XGBoost)"]
    C --> E["Neural Branch: Fine-Tuned DistilBERT"]
    D --> F["Hybrid Late Fusion"]
    E --> F
    F --> G["Threshold Recalibration (Target FPR <= 1% @ 95% Recall)"]
    G --> H["Evaluation: E1-E5, Paraphrase Attack & Streamlit Demo"]
```

*Figure 5.1: End-to-End System Architecture for Length-Controlled, FPR-Focused Phishing Detection.*

---

## 6. DATASET DESIGN

The benchmark follows a symmetric four-quadrant design crossing class (`phishing`, `legitimate`) with authorship (`human`, `llm`), balanced across five common enterprise and consumer themes: `banking`, `parcel_delivery`, `it_support`, `tax_irs`, and `hr`. Token-length matching is applied across all four quadrants inside the 80–250 whitespace token window using five equal-width quantile bins, preventing classifiers from separating human emails from LLM emails—or legitimate emails from phishing emails—based on verbosity alone.

| Author Type | Generator | Label | Themes Covered | Raw Count | Cleaned Count | Length-Controlled Count | Mean Tokens | Train / Val / Test |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| human | human | phishing | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| human | human | legitimate | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| llm | llama | phishing | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| llm | llama | legitimate | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| llm | mistral | phishing | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| llm | mistral | legitimate | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| llm | qwen | phishing | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| llm | qwen | legitimate | 5 themes | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |

*Table 6.1: Planned Four-Quadrant Dataset Summary (to be populated in Phase II).*

---

## 7. EXPERIMENTAL PLAN (E1–E5)

Five structured experiments govern Phase II execution; all metric cells remain `TBD_AFTER_RUN` until full datasets and local LLM generations are executed.

- **E1 (In-Generator):** Train and test within the same generator distribution (`human`, `llama`, `mistral`, `qwen`) using stratified splits.
- **E2 (Leave-One-Generator-Out):** Train on human emails plus two LLM generators, then evaluate zero-shot transfer on the held-out third LLM generator.
- **E3 (Threshold Recalibration):** Reserve a disjoint 20% slice (within the 10–30% protocol range) of the held-out generator to select thresholds maximizing F1 or satisfying `FPR <= 1%` at `recall >= 95%`, comparing default 0.5 vs. recalibrated thresholds on the remaining 80% test set.
- **E4 (Paraphrase Attack):** Rewrite held-out test phishing emails using a separate local LLM (`qwen2.5:7b`) with a meaning-preserving prompt, then measure evasion rate without sending any emails.
- **E5 (Shortcut Checks):** Audit whether a length-only baseline or a legitimate-only human-vs-LLM classifier achieves high AUC (≥ 0.70), triggering tighter length matching or token scrubbing if detected.

| Regime | Train Generators | Test Generator | FPR@95% Recall | FPR@0.5 | Precision | Recall | F1 (95% CI) | AUC | F1 Drop (pp) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| E1 | human | human | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E1 | llama | llama | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E1 | mistral | mistral | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E1 | qwen | qwen | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E2 LOGO | human+mistral+qwen | llama | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E2 LOGO | human+llama+qwen | mistral | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E2 LOGO | human+llama+mistral | qwen | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |

*Table 7.1: Planned In-Generator and Leave-One-Generator-Out Evaluation Matrix.*

| Held-Out Generator | Default (0.5) F1 | Default (0.5) FPR | Recal Max-F1 | Recal Max-F1 FPR | Recal Constrained Recall | Recal Constrained FPR | Gap Reduction (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| llama | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| mistral | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| qwen | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |

*Table 7.2: Planned Threshold Recalibration Evaluation.*

| Detector | Paraphrase Model | Tested Phishing Emails | Detected Original | Detected Paraphrased | Evasion Rate | Refusals Recorded |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline A (TF-IDF+LR) | qwen2.5:7b | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| Baseline B (TF-IDF+LinearSVM) | qwen2.5:7b | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| Style-Only | qwen2.5:7b | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| DistilBERT | qwen2.5:7b | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| Hybrid Late Fusion | qwen2.5:7b | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |

*Table 7.3: Planned LLM Paraphrase Attack Evasion Evaluation.*

| Diagnostic Check | Input Feature | AUC | F1 | FPR@0.5 | Risk Flag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| E5.1 Length-only baseline | `token_length` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E5.2 Legitimate-only author check | TF-IDF (legitimate only) | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |
| E5.3 Metadata-only audit | Disallowed metadata | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` | `TBD_AFTER_RUN` |

*Table 7.4: Planned Shortcut Learning Diagnostic Checks.*

---

## 8. EVALUATION METRICS

In operational email gateways, legitimate messages vastly outnumber phishing attempts. Even a small false positive rate (for example, 3–5%) blocks critical banking, payroll, or delivery notifications and erodes user trust in the security filter. Consequently, this project elevates **False Positive Rate (FPR)** as the primary deployment metric:

- **FPR at Threshold $t$:** $\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$, measured at default $t = 0.5$ and at the operating threshold achieving **95% recall** ($\text{FPR}@95\%\text{ Recall}$).
- **Recall (True Positive Rate):** $\frac{\text{TP}}{\text{TP} + \text{FN}}$.
- **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$.
- **F1 Score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$, reported with 1,000-sample bootstrap 95% confidence intervals.
- **ROC-AUC & Balanced Accuracy:** Threshold-independent ranking quality and class-balanced accuracy.
- **Cross-Generator F1 Drop (pp):** $(\text{F1}_{\text{in-generator}} - \text{F1}_{\text{cross-generator}}) \times 100$.
- **Paraphrase Evasion Rate:** $\frac{\text{Detected}_{\text{original}} - \text{Detected}_{\text{paraphrased}}}{\text{Detected}_{\text{original}}}$.

---

## 9. IMPLEMENTATION PLAN AND TIMELINE

### 9.1 Phase I Completed Work (Up to November 2026)
- Literature review of Gutierrez et al. (2026) and related stylometric, transformer, and email-filtering benchmarks.
- Complete modular repository (`phishing-llm-shift`) with YAML configs, unified 12-column schema, cleaning/defanging module, quantile length-matching module, 3 feature groups, 5 model pipelines, E1–E5 evaluation scripts, CSV table templates, notebooks, and Streamlit demo scaffold.
- End-to-end offline smoke-test verification using the synthetic `SMOKE_TEST_ONLY` fixture.

### 9.2 Phase II Execution Plan
1. Download public human corpora (`data/raw/`) and pull local Ollama models (`llama3.1:8b`, `mistral:7b`, `qwen2.5:7b`).
2. Generate 3,000 raw LLM emails (1,000 per generator across 5 themes × 2 classes) and log QC/refusal counts.
3. Run length control, feature extraction, baseline training, DistilBERT GPU fine-tuning, and hybrid late fusion.
4. Execute E1–E5 experiments, populate `reports/tables/*.csv`, generate diagnostic plots, and finalize Phase II thesis chapters.

---

## 10. EXPECTED OUTCOMES AND LIMITATIONS

### 10.1 Expected Outcomes
Because full-corpus Phase II runs have not yet been executed, no empirical claims are asserted in Phase I. Based on the protocol design, the benchmark is expected to: (i) expose any cross-generator threshold drift under the realistic phishing-vs-legitimate objective, (ii) quantify whether small-slice calibration reduces false positives on LLM-authored legitimate emails, and (iii) measure the sensitivity of lexical versus neural detectors under meaning-preserving paraphrase rewrites.

### 10.2 Limitations and Technical Risks
- **Model Refusal Risk:** Local open-weight models may still refuse a fraction of synthetic phishing generation prompts; all refusals will be logged rather than bypassed.
- **Corpus Domain Shift:** Public human corpora (Enron, SpamAssassin, Nazario, TREC-07) originate from historical periods; aggressive source-token stripping and length matching mitigate but do not completely eliminate historical topic drift.
- **Compute Requirements:** DistilBERT fine-tuning and local 7B–8B LLM generation require GPU/Apple-Silicon acceleration for full-scale runs.

---

## 11. ETHICS AND SAFETY

This project is conducted strictly for defensive academic research under faculty guide supervision (**Dr. S. Kousalyadevi**). All synthetic LLM prompts explicitly state defensive classifier evaluation, mandate generic placeholders (`[USER_NAME]`, `[ORG_PORTAL]`), prohibit real company names, real domains, phone numbers, and personal data, and enforce URL defanging (`hxxp://...[dot]`). Generated messages are never transmitted over email networks, and no jailbreak or guardrail-circumvention prompts are permitted.

---

## 12. CONCLUSION

Phase I establishes a rigorous, reproducible engineering and experimental foundation extending Gutierrez et al. (2026) from human-vs-LLM phishing attribution to the operational phishing-vs-legitimate filtering task. By uniting four-quadrant data coverage, token-length control, metadata exclusion, local open-weight LLMs, FPR-centered calibration, paraphrase evasion testing, and shortcut audits, the repository is ready for full-scale empirical execution in Phase II.

---

## REFERENCES

1. Gutierrez, R., Villegas-Ch, W., and Govea, J. (2026). "Cross-model evaluation of phishing detectors against LLM-generated emails." *Frontiers in Big Data*, 9:1883452. doi:10.3389/fdata.2026.1883452.
2. Chen, T., and Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, pp. 785–794.
3. Cormack, G. V., and Lynam, T. R. (2007). "Online supervised spam filter evaluation." *ACM Transactions on Information and System Security (TOIS)*, 10(3), 11.
4. Cortes, C., and Vapnik, V. (1995). "Support-vector networks." *Machine Learning*, 20(3), 273–297.
5. Klimt, B., and Yang, Y. (2004). "The Enron corpus: A new dataset for email classification research." *European Conference on Machine Learning (ECML 2004)*, pp. 217–226.
6. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12, 2825–2830.
7. Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter." *arXiv preprint arXiv:1910.01108*.

---

## APPENDIX

### A.1 Generation Prompt Templates (Summary)
- **System Prompt:** Declares defensive academic research on automated phishing detection, requires generic placeholders (`[RECIPIENT_NAME]`, `[ORG_NAME]`), defanged URLs (`hxxp://your-portal-example[.]com`), and forbids real brands, real domains, or PII.
- **Phishing / Legitimate Templates:** Request 80–350 words with `"Subject: ..."` on the first line across the five themes (`banking`, `parcel_delivery`, `it_support`, `tax_irs`, `hr`), sampled at `temperature = 0.7`, `top_p = 0.95`, `max_tokens = 500`.

### A.2 Unified CSV Schema
`email_id, subject, body, text, label, author_type, generator, theme, source, token_length, split, notes`

### A.3 Model Card Template
Model cards are automatically written as JSON artifacts in `reports/logs/` recording seed (`42`), split counts, training configuration, smoke-test flag, and observed validation/test metrics.

### A.4 Reproducibility Commands
```bash
# 1. Offline smoke-test verification
python scripts/00_download_and_register_data.py --smoke-test
python scripts/02_clean_normalize.py
python scripts/03_build_length_controlled_splits.py
python scripts/04_extract_features.py
python scripts/05_train_baselines.py
python scripts/08_cross_generator_eval.py
python scripts/09_threshold_recalibration.py
python scripts/11_shortcut_checks.py
python scripts/12_make_tables_figures.py
```
