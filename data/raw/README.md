# Raw Public Email Datasets

Do **not** commit or redistribute raw third-party datasets into version control.
Place downloaded archives or extracted files in subdirectories under `data/raw/` and run `scripts/00_download_and_register_data.py`.

## Recommended Public Sources

### Phishing Corpora
1. **Nazario Phishing Corpus**
   - Source: https://monkey.org/~jose/phishing/
   - Expected local path: `data/raw/nazario/` (`.mbox` files)
2. **CEAS-08 / Nigerian Fraud / TREC-07 (Phishing Email Datasets)**
   - Source: Public benchmark mirrors (e.g., Kaggle "Phishing Email Dataset" curated from CEAS-08, Nazario, Nigerian Fraud, and SpamAssassin, or original TREC 2007 Spam Track corpus at https://plg.uwaterloo.ca/~gvcormac/treccorpus07/).
   - Expected local path: `data/raw/ceas08/`, `data/raw/nigerian_fraud/`, `data/raw/trec07/`

### Legitimate (Ham) Corpora
1. **Enron Email Dataset**
   - Source: https://www.cs.cmu.edu/~enron/
   - Expected local path: `data/raw/enron/`
2. **SpamAssassin Public Corpus (easy_ham, hard_ham)**
   - Source: https://spamassassin.apache.org/old/publiccorpus/
   - Expected local path: `data/raw/spamassassin/`

## Offline / Blocked-Network Fallback (`SMOKE_TEST_ONLY`)
If network access is unavailable or dataset downloads are blocked, run:
```bash
python scripts/00_download_and_register_data.py --smoke-test
```
This creates a tiny synthetic 20-email fixture (`10 phishing`, `10 legitimate`) clearly tagged `SMOKE_TEST_ONLY` in the `notes` column for end-to-end pipeline verification only. **Never** report smoke-test metrics as experimental results.
