"""Script 05b: Train pilot TF-IDF + Logistic Regression & Linear SVM models and generate evidence PNGs."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[1]


def compute_fpr_at_target_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = 0.95) -> tuple[float, float, float]:
    """Return (fpr, recall_achieved, threshold) at the lowest FPR achieving >= target_recall."""
    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(tpr_arr >= target_recall)[0]
    if len(valid) == 0:
        idx = int(np.argmax(tpr_arr))
    else:
        idx = int(valid[np.argmin(fpr_arr[valid])])
    thr = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 0.5
    yp = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return fpr, rec, thr


def main() -> None:
    os.chdir(REPO_ROOT)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)
    os.makedirs("reports/logs", exist_ok=True)

    master_path = Path("data/processed/master.csv")
    if not master_path.exists():
        raise FileNotFoundError("data/processed/master.csv not found. Run scripts/02b_build_master.py first.")

    df = pd.read_csv(master_path)
    if df["label"].nunique() < 2:
        raise ValueError("master.csv must contain both 'phishing' and 'legitimate' classes.")

    X = df["text"].fillna("").astype(str).tolist()
    y = (df["label"].astype(str) == "phishing").astype(int).to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    results: dict[str, dict[str, float | int]] = {}
    models_spec = [
        ("logreg", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42)),
        ("svm", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3)),
    ]

    for name, clf in models_spec:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
            ("clf", clf),
        ])
        pipe.fit(X_tr, y_tr)
        y_prob = pipe.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        fpr_95, rec_95, thr_95 = compute_fpr_at_target_recall(y_te, y_prob, target_recall=0.95)
        tn, fp, fn, tp = confusion_matrix(y_te, y_pred, labels=[0, 1]).ravel()
        fpr_default = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        results[name] = {
            "f1": float(f1_score(y_te, y_pred, zero_division=0)),
            "auc": float(roc_auc_score(y_te, y_prob)),
            "fpr_at_default": fpr_default,
            "fpr_at_95_recall": fpr_95,
            "recall_at_95_fpr": rec_95,
            "threshold_used": thr_95,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
        }

        # 1. Confusion matrix image
        cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14,
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Legitimate", "Phishing"])
        ax.set_yticklabels(["Legitimate", "Phishing"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name} (threshold = 0.50)")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(f"reports/figures/confusion_{name}.png", dpi=120)
        plt.close()

        # 2. ROC curve image
        fpr_c, tpr_c, _ = roc_curve(y_te, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr_c, tpr_c, label=f"{name} (AUC = {results[name]['auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {name}")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(f"reports/figures/roc_{name}.png", dpi=120)
        plt.close()

        # 3. Precision-Recall curve image
        p_c, r_c, _ = precision_recall_curve(y_te, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(r_c, p_c, label=f"{name}")
        ax.axvline(0.95, color="red", linestyle=":", label="Recall = 0.95")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall Curve — {name}")
        ax.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(f"reports/figures/pr_{name}.png", dpi=120)
        plt.close()

        with open(f"models/{name}.pkl", "wb") as fh:
            pickle.dump(pipe, fh)

    with open("reports/metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
