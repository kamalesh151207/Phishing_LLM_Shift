# Robust Phishing Detection under LLM Generator Shift and Paraphrase Attacks

**A Length-Controlled, False-Positive-Focused Evaluation (ME-BCS Phase I Project)**

This repository implements a reproducible research pipeline extending Gutierrez et al. (2026) (*Frontiers in Big Data*, `doi:10.3389/fdata.2026.1883452`) from *human phishing vs. LLM phishing* to the operational *phishing vs. legitimate* email filtering task across both human-written and LLM-generated emails.

> **Phase I Status:** Complete codebase, unified schema, YAML configs, report templates, Streamlit demo scaffold, and offline smoke-test support. All experimental result cells in `reports/tables/` remain `TBD_AFTER_RUN` until full Phase II datasets and local LLM runs are executed.

---

## 1. Repository Structure

```text
phishing-llm-shift/
  configs/             # YAML configurations (data, generation, features, models, experiments)
  data/raw/            # Raw public corpora instructions (not redistributed)
  data/processed/      # Cleaned, length-controlled datasets and feature bundles
  data/splits/         # Stratified (E1) and Leave-One-Generator-Out (E2/E3) splits
  scripts/             # End-to-end numbered pipeline scripts (00 through 13)
  src/phishing_detector/ # Core Python package
  app/streamlit_app.py # Interactive Streamlit classification & feature-attribution demo
  notebooks/           # EDA, feature analysis, and error analysis notebooks
  reports/             # Phase I Report (MD + DOCX), tables/, figures/, logs/
  slides/              # Review 1 presentation outline and Viva Q&A
```

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Web app / inference runtime (lightweight prebuilt wheels)
pip install -r requirements.txt

# Optional: full offline training, LLM generation, notebooks, and DOCX/PDF reporting
pip install -r requirements-train.txt
```

### Streamlit Community Cloud Deployment

- **Repository:** `https://github.com/kamalesh151207/Phishing_LLM_Shift` (`main` branch)
- **Main file path:** `app/streamlit_app.py` (or `app/dashboard.py`)
- **Python version:** `3.12` (pinned via `.python-version`)
- **Runtime dependencies:** `requirements.txt` (lightweight prebuilt binary wheels; excludes `torch`, `transformers`, `xgboost`, `matplotlib`, `seaborn`, and `jupyter`)
- **Included deployment models:** `models/logreg.pkl` and `models/svm.pkl` (raw/processed email datasets remain excluded via `.gitignore`)

---

## 3. Data Access Instructions

Do not redistribute third-party datasets. Place downloaded public corpora under `data/raw/` as documented in [data/raw/README.md](data/raw/README.md):
- **Phishing:** `data/raw/nazario/`, `data/raw/ceas08/`, `data/raw/nigerian_fraud/`, `data/raw/trec07/`
- **Legitimate:** `data/raw/enron/`, `data/raw/spamassassin/`

---

## 4. Local Open-Weight LLM Setup (Ollama)

Install [Ollama](https://ollama.com/) and pull the three local open-weight models plus optional paraphrase model:

```bash
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull qwen2.5:7b
```

Verify Ollama is serving on `http://localhost:11434` (configured in `configs/generation.yaml`).

---

## 5. Offline Smoke-Test Command (No Downloads or Ollama Required)

To verify the repository end-to-end using the built-in 20-email synthetic `SMOKE_TEST_ONLY` fixture:

```bash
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

---

## 6. Full Phase II Pipeline Commands

```bash
python scripts/00_download_and_register_data.py
python scripts/01_generate_llm_emails.py
python scripts/02_clean_normalize.py
python scripts/03_build_length_controlled_splits.py
python scripts/04_extract_features.py
python scripts/05_train_baselines.py
python scripts/06_train_distilbert.py
python scripts/07_train_hybrid_fusion.py
python scripts/08_cross_generator_eval.py
python scripts/09_threshold_recalibration.py
python scripts/10_paraphrase_attack.py
python scripts/11_shortcut_checks.py
python scripts/12_make_tables_figures.py
python scripts/13_build_docx_report.py
```

Launch the interactive demo after training (`scripts/05–07`):
```bash
streamlit run app/streamlit_app.py
```

---

## 7. Expected Outputs

- `data/processed/cleaned_all.csv` & `data/processed/length_controlled.csv`
- `data/splits/in_generator_splits.csv` & `data/splits/logo_<generator>.csv`
- `models/*.joblib` & `models/distilbert/`
- `reports/logs/*.json` & `reports/logs/*.log`
- `reports/tables/*.csv` (8 structured evaluation and comparison tables)
- `reports/Phase_I_Report.md` & `reports/Phase_I_Report.docx`

---

## 8. Troubleshooting

- **`No raw datasets found under data/raw/`:** Download the public corpora per `data/raw/README.md`, or pass `--smoke-test` to `scripts/00_download_and_register_data.py`.
- **Local LLM refusal or connection error:** Confirm `ollama serve` is running. Safety refusals are intentionally logged in `reports/logs/generation_qc.json` without attempting circumvention.
- **`python-docx` unavailable:** `scripts/13_build_docx_report.py` prints the `pandoc` command and uses a standard-library OOXML fallback to produce `reports/Phase_I_Report.docx`.
- **Streamlit says missing artifact:** Run `scripts/05_train_baselines.py` (and optionally `06`–`07`) before launching `streamlit run app/streamlit_app.py`.

---

## 9. Ethics Note

This codebase is intended exclusively for **defensive cybersecurity research** under faculty supervision. All synthetic prompts enforce placeholder identities, defanged URLs (`hxxp://...[dot]`), zero real brands or personal data, and offline evaluation without transmitting emails.
