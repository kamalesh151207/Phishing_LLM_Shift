# Review 1 Viva Voce Questions and Answers

### Q1. Is this project already completed, or what exactly is done in Phase I?
**Answer:** Phase I covers the literature survey, problem formulation, complete repository engineering, unified data schema, cleaning/length-control logic, model pipelines, and pilot smoke-test verification. It is a systematic extension of Gutierrez et al. (2026), which lacked a legitimate email class and paraphrase attack testing. An MSc dissertation 4-class design is also being reviewed and will be cited if relevant; full-scale experiments and metrics belong to Phase II.

### Q2. Why use free local LLMs (Llama, Mistral, Qwen) instead of paid commercial APIs?
**Answer:** Paid commercial APIs frequently refuse synthetic phishing generation prompts even for defensive research, impose recurring costs, and silently update model weights over time. Running Llama, Mistral, and Qwen locally via Ollama or an OpenAI-compatible local endpoint ensures zero API cost, complete seed/version reproducibility, and full control over sampling parameters (`temperature = 0.7`, `top_p = 0.95`).

### Q3. What is length control and why is it critical here?
**Answer:** Length control restricts emails to a standardized window (`80–250` whitespace tokens) and matches token-length distributions across `human/llm` × `phishing/legitimate` groups via quantile binning. Without length control, a classifier can achieve misleadingly high accuracy simply by separating short human notices from longer LLM drafts rather than learning phishing intent.

### Q4. Why include a paraphrase attack experiment?
**Answer:** Attackers can pass phishing drafts through a secondary LLM to alter phrasing, tone, and sentence structure while keeping the malicious call to action intact. Gutierrez et al. (2026) explicitly identify paraphrase/rewrite attacks as future work, so testing paraphrase evasion directly addresses an open vulnerability.

### Q5. What are the experimental results so far?
**Answer:** Full-corpus results are **not** yet generated; all result tables in Phase I are marked `TBD_AFTER_RUN`. Phase I represents the design, architecture, reproducible codebase, and offline smoke-test scaffold. Full empirical evaluation will be executed in Phase II.

### Q6. What if a model achieves 99% accuracy on a dataset split?
**Answer:** High accuracy alone is never treated as proof of robustness. In this project, any high accuracy score triggers shortcut audits (E5: length-only baseline, legitimate-only author classification, and metadata-leak inspection) and must be accompanied by False Positive Rate (`FPR@95% recall` and `FPR@0.5`) across unseen generators and paraphrased inputs.

### Q7. How are ethics and safety maintained when generating synthetic phishing emails?
**Answer:** This project is strictly defensive academic research conducted under guide supervision. Prompts specify defensive research, forbid real company names, real domains, phone numbers, or personal data, mandate synthetic placeholders (`[USER_NAME]`, `[ORG_PORTAL]`) and defanged URLs (`hxxp://...[dot]`), and never send emails over any network. Refusals are recorded rather than bypassed.

### Q8. Why is False Positive Rate (FPR) the primary metric instead of F1 or accuracy?
**Answer:** In real-world mail gateways, legitimate emails vastly outnumber phishing emails. Even a 2–5% false positive rate blocks valid banking alerts, payroll notices, or delivery confirmations and undermines user trust. Measuring FPR at fixed high recall (95%) directly reflects operational deployment safety.

### Q9. What is threshold recalibration and how does it help?
**Answer:** Gutierrez et al. (2026) showed that cross-model F1 drops sharply at the fixed `0.5` threshold even when AUC remains above `0.96`, meaning probability calibration shifts across generators while ranking remains strong. Threshold recalibration selects a new decision cutoff on a small disjoint slice (10–30%) of target-generator data to restore recall and control FPR without retraining the whole model.

### Q10. What is leave-one-generator-out (LOGO) evaluation?
**Answer:** In LOGO evaluation, the detector is trained on human emails plus two LLM generators (for example, `human + llama + mistral`) and tested on the completely unseen third LLM generator (`qwen`). This directly measures out-of-distribution generalization to new LLM families.

### Q11. How is evasion rate defined under paraphrase attacks?
**Answer:** Evasion rate is defined as:
$$\text{Evasion Rate} = \frac{\text{Detected}_{\text{original}} - \text{Detected}_{\text{paraphrased}}}{\text{Detected}_{\text{original}}}$$
It measures the fraction of originally caught phishing emails that slip past the detector after meaning-preserving LLM rewriting.

### Q12. Is this project claiming to be "novel" or "the first"?
**Answer:** No. The project explicitly avoids claims of being "first", "novel", or "state-of-the-art". It is positioned transparently as a systematic, deployment-focused extension of Gutierrez et al. (2026) adding legitimate traffic, length control, paraphrase robustness, FPR-centric evaluation, and a working Streamlit demo.

### Q13. Why exclude email headers, dates, and source names from features?
**Answer:** Public benchmarks combine datasets from different eras and mailing lists (such as Enron emails from 2001 or SpamAssassin headers). If headers, dates, or source tokens remain, a classifier learns dataset origin instead of phishing semantics—failing immediately in real deployments.

### Q14. How does Hybrid Late Fusion combine classical features and DistilBERT?
**Answer:** A tabular Logistic Regression classifier trained on TF-IDF (word 1–2 and char 3–5), 13 stylometric features, and 6 URL structural features produces a calibrated probability $P_{\text{tabular}}$, while fine-tuned DistilBERT produces $P_{\text{DistilBERT}}$. A meta Logistic Regression layer combines both probabilities on validation data to leverage complementary lexical and contextual signals.
