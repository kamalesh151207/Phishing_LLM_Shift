"""Script 05b: Train pilot TF-IDF + Logistic Regression & Linear SVM models and generate evidence PNGs."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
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
MODELS_DIR = REPO_ROOT / "models"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
LOGS_DIR = REPO_ROOT / "reports" / "logs"
MASTER_PATH = REPO_ROOT / "data" / "processed" / "master.csv"
METRICS_PATH = REPO_ROOT / "reports" / "metrics.json"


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


def _artifacts_ready(model_names: tuple[str, ...]) -> bool:
    """Return True if all expected model artifacts exist, are non-empty, and unpickle cleanly."""
    for name in model_names:
        artifact_path = MODELS_DIR / f"{name}.pkl"
        if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
            return False
        try:
            with artifact_path.open("rb") as fh:
                est = pickle.load(fh)
            if not hasattr(est, "predict_proba"):
                return False
        except Exception:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pilot TF-IDF Logistic Regression & Linear SVM models.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain and overwrite existing models/logreg.pkl and models/svm.pkl artifacts.",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.force and _artifacts_ready(("logreg", "svm")):
        print(
            "Existing trained model artifacts already exist and loaded cleanly in "
            f"{MODELS_DIR}. Skipping retraining to avoid overwriting valid models "
            "(pass --force to retrain)."
        )
        return

    if not MASTER_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {MASTER_PATH}. "
            "Place raw corpora under data/raw/ and run `python scripts/02b_build_master.py` first, "
            "or pull pre-trained artifacts via `git pull origin main`."
        )

    df = pd.read_csv(MASTER_PATH)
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
        plt.savefig(FIGURES_DIR / f"confusion_{name}.png", dpi=120)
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
        plt.savefig(FIGURES_DIR / f"roc_{name}.png", dpi=120)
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
        plt.savefig(FIGURES_DIR / f"pr_{name}.png", dpi=120)
        plt.close()

        model_path = MODELS_DIR / f"{name}.pkl"
        with model_path.open("wb") as fh:
            pickle.dump(pipe, fh, protocol=5)

    METRICS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
