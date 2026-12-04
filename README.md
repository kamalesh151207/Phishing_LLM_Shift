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

## 2. Cross-Platform Environment Setup (Windows & macOS)

- **Recommended Python Version:** `3.12` (supported across `3.11 – 3.14`; pinned to `3.12` in `.python-version` for cloud deployment)
- **Tracked Pilot Models:** `models/logreg.pkl` and `models/svm.pkl` are included in the repository so a clean `git pull` / `git clone` provides ready-to-run artifacts immediately.
- **Aggregate Corpus Summary:** `reports/pilot_dataset_summary.json` is included so dataset composition charts remain accurate without redistributing third-party email corpora (`data/processed/master.csv`).

### Option A — macOS Terminal

```bash
git clone https://github.com/kamalesh151207/Phishing_LLM_Shift.git
cd Phishing_LLM_Shift/phishing-llm-shift || cd Phishing_LLM_Shift

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Web app / inference runtime (lightweight prebuilt wheels)
pip install -r requirements.txt

# Optional: full offline training, LLM generation, notebooks, and DOCX/PDF reporting
pip install -r requirements-train.txt
```

### Option B — Windows PowerShell

```powershell
git clone https://github.com/kamalesh151207/Phishing_LLM_Shift.git
cd Phishing_LLM_Shift

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Web app / inference runtime (lightweight prebuilt wheels)
pip install -r requirements.txt

# Optional: full offline training & dataset rebuilding
pip install -r requirements-train.txt
```

### Generating / Restoring Model Artifacts (If Missing)

If `models/logreg.pkl` or `models/svm.pkl` are absent or need to be rebuilt locally (requires `data/processed/master.csv` under the project root; existing valid models are preserved unless `--force` is passed):

```bash
# macOS Terminal (run from project root, or from any working directory)
python scripts/02b_build_master.py   # Only if data/processed/master.csv is not built yet and data/raw/ corpora are present
python scripts/05b_train_real.py     # Generates models/logreg.pkl & models/svm.pkl only if missing/corrupted
python scripts/05b_train_real.py --force   # Explicit retrain & overwrite
```

```powershell
# Windows PowerShell
python scripts\02b_build_master.py
python scripts\05b_train_real.py
python scripts\05b_train_real.py --force
```

---

## 2.1 Application Startup & Network Access Scenarios

> **Important:** `http://localhost:8501` always points to the **local computer where the browser is running**. A browser on a Windows PC cannot reach a server running on a Mac via `localhost`; it must use the Mac's LAN IP address.

### Scenario A — Running Directly on Windows (`localhost`)

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app\streamlit_app.py --server.address localhost --server.port 8501
```

Then open in Chrome/Edge on the same Windows PC:
`http://localhost:8501`

*(Note: Because model paths resolve via `pathlib.Path` relative to the project root, launching from outside the repository root, e.g. `streamlit run C:\path\to\app\streamlit_app.py`, also locates `models/logreg.pkl` and `models/svm.pkl` reliably.)*

### Scenario B — Running on macOS and Accessing from Windows over LAN

`.streamlit/config.toml` configures Streamlit to bind to `address = "0.0.0.0"` on `port = 8501` so it accepts connections across the local network.

1. **On the Mac**, find your Wi-Fi / Ethernet LAN IP and launch Streamlit:
   ```bash
   ipconfig getifaddr en0
   # Example output: 192.168.1.42
   source .venv/bin/activate
   streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
   ```
2. **macOS Firewall Permissions:** On macOS, open **System Settings -> Network -> Firewall -> Options...** and ensure incoming connections are **Allowed** for `Python` / `.venv/bin/python` (or click **Allow** when prompted at startup). Ensure both Mac and Windows devices are on the same local network and AP/client isolation is disabled.
3. **On the Windows computer**, open your browser to the Mac's LAN IP:
   ```text
   http://192.168.1.42:8501
   ```

### Streamlit Community Cloud Deployment

- **Repository:** `https://github.com/kamalesh151207/Phishing_LLM_Shift` (`main` branch)
- **Main file path:** `app/streamlit_app.py` (or `app/dashboard.py`)
- **Python version:** `3.12` (pinned via `.python-version`)
- **Runtime dependencies:** `requirements.txt` (lightweight prebuilt binary wheels including `scikit-learn==1.9.0` pinned to match serialized pilot artifacts; excludes `torch`, `transformers`, `xgboost`, `matplotlib`, `seaborn`, and `jupyter`)
- **Included deployment models & metrics:** `models/logreg.pkl`, `models/svm.pkl`, `reports/metrics.json`, `reports/pilot_dataset_summary.json`, and `reports/figures/*.png` (raw/processed email text remains excluded via `.gitignore`)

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
