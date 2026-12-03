# Review 1 Presentation Outline (5–7 Minutes)

**Title:** Robust Phishing Detection under LLM Generator Shift and Paraphrase Attacks: A Length-Controlled, False-Positive-Focused Evaluation  
**Presenter:** Petchiammal N (25202005) — ME-BCS  
**Guide:** Dr. S. Kousalyadevi  
**Institution:** Rathinam Technical Campus, Coimbatore (Autonomous) | Anna University: Chennai – 600 025  
**Review Date Context:** 13/11/2026  

---

## Slide 1 — Title & Context (0:00 – 0:30 | 30 sec)
- Project title, student details (`Petchiammal N`, Reg. No. `25202005`), department (`ME-BCS`), guide (`Dr. S. Kousalyadevi`).
- Positioning: Phase I design and reproducible pilot extending Gutierrez et al. (2026) (*Frontiers in Big Data*).

## Slide 2 — The Operational Problem (0:30 – 1:30 | 1 min)
- LLMs generate fluent, error-free phishing lures across banking, delivery, IT support, tax, and HR themes.
- **Synthetic Example Phishing Email (Defanged & Safe):**
  > **Subject:** Urgent Account Verification Notice  
  > Dear `[USER_NAME]`, our monitor flagged an unrecognized sign-in on your `[BANK_PORTAL]` profile. Confirm details within 24 hours at `hxxp://your-bank-portal[.]com/verify-session` to avoid transfer restrictions.
- Real email filters must block phishing **without** falsely blocking legitimate emails (both human-written and LLM-assisted).

## Slide 3 — Base Paper Summary: Gutierrez et al. (2026) (1:30 – 2:30 | 1 min)
- Dataset: **9,986 phishing emails** (4,986 from GPT-4.1, DeepSeek 3.2, Llama 3.3 70B + 5,000 human phishing emails).
- Method: 17 stylometric features with Logistic Regression and XGBoost.
- Key findings:
  - Intra-model F1 = **0.96** (stratified CV) / **0.999** (held-out split).
  - Cross-model F1 dropped by **28.0 percentage points** at default threshold `0.5`.
  - Off-diagonal **AUC remained > 0.96**.
  - Small-slice threshold recalibration cut the F1 gap to **4.0 percentage points** (**86% reduction**); aggregated detector hit F1 = **0.997**.

## Slide 4 — Research Gap & Project Positioning (2:30 – 3:30 | 1 min)
- Base paper classifies *human phishing vs. LLM phishing* — **no legitimate class**.
- **No token-length control** (risk of length shortcut learning).
- **No paraphrase/rewrite attack testing** (explicitly listed as future work).
- **No interactive demo** and relies on paid APIs.
- **This Project's Positioning:** A systematic extension (not claimed as "first" or "novel") covering:
  - Phishing vs. legitimate (with human & LLM in both classes)
  - Length-controlled splits (`80–250` tokens)
  - Free/local open-weight LLMs (Llama, Mistral, Qwen)
  - FPR as the primary deployment metric + Streamlit demo

## Slide 5 — Left-to-Right System Architecture (3:30 – 5:00 | 1.5 min)
- **Left:** Public Human Corpora (Nazario, CEAS-08, Nigerian Fraud, TREC-07, Enron, SpamAssassin) + Local Ollama LLMs (Llama, Mistral, Qwen).
- **Middle-Left:** Cleaning (strip headers/dates/source leaks), URL defanging, quantile length matching (`80–250` tokens), LOGO + calibration splits.
- **Middle-Right:** Dual-branch modeling — Tabular branch (`TF-IDF word 1–2 & char 3–5` + `13 style` + `6 URL` features with LR/LinearSVM/XGBoost) + Neural branch (`DistilBERT`).
- **Right:** Hybrid Late Fusion → Threshold Recalibration (`FPR ≤ 1% @ ≥ 95% recall`) → E1–E5 Evaluation & Streamlit Demo.

## Slide 6 — Experimental Plan (E1–E5) (5:00 – 6:00 | 1 min)
- **E1 In-Generator:** Same-generator train/test baselines.
- **E2 Leave-One-Generator-Out (LOGO):** Train on human + 2 LLMs, test on unseen 3rd LLM.
- **E3 Threshold Recalibration:** Tune threshold on disjoint 20% target slice; compare `0.5` vs. recalibrated.
- **E4 Paraphrase Attack:** Rewrite test phishing emails via held-out local LLM; measure evasion rate.
- **E5 Shortcut Checks:** Length-only baseline and human-vs-LLM classification on legitimate-only data.

## Slide 7 — Current Status (6:00 – 6:30 | 30 sec)
- **Phase I Completed:** Literature synthesis, unified 12-column schema, full modular repository (`phishing-llm-shift`), configs, scripts `00–13`, demo scaffold, and offline smoke-test check.
- **Phase II Planned:** Full dataset download, local LLM generation (3,000 raw emails), DistilBERT fine-tuning, E1–E5 runs, and result tables (`TBD_AFTER_RUN` until executed).

## Slide 8 — Close & Questions (6:30 – 7:00 | 30 sec)
- Emphasize ethical safeguards (synthetic placeholders, defanged URLs, zero real recipients, guide approval).
- Open floor for panel questions.
