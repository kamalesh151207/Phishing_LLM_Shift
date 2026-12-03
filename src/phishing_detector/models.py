"""Model builders for baselines, style-only, DistilBERT, and hybrid late fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def build_tfidf_logreg(cfg: dict[str, Any], seed: int = 42) -> LogisticRegression:
    """Baseline A: TF-IDF + Logistic Regression."""
    c_cfg = cfg.get("baseline_lr", {})
    return LogisticRegression(
        C=float(c_cfg.get("C", 1.0)),
        max_iter=int(c_cfg.get("max_iter", 1000)),
        class_weight=c_cfg.get("class_weight", "balanced"),
        solver=c_cfg.get("solver", "lbfgs"),
        random_state=seed,
    )


def build_tfidf_linearsvm(cfg: dict[str, Any], seed: int = 42) -> CalibratedClassifierCV:
    """Baseline B: TF-IDF + Linear SVM wrapped with probability calibration."""
    c_cfg = cfg.get("baseline_svm", {})
    base_svc = LinearSVC(
        C=float(c_cfg.get("C", 1.0)),
        max_iter=int(c_cfg.get("max_iter", 2000)),
        class_weight=c_cfg.get("class_weight", "balanced"),
        random_state=seed,
    )
    cv_folds = int(c_cfg.get("calibration_cv", 3))
    return CalibratedClassifierCV(estimator=base_svc, cv=cv_folds, method="sigmoid")


def build_style_classifier(cfg: dict[str, Any], seed: int = 42) -> tuple[Any, str]:
    """Style-only classifier: XGBoost if available and enabled, else scaled Logistic Regression."""
    s_cfg = cfg.get("style_only", {})
    if bool(s_cfg.get("prefer_xgboost", True)):
        try:
            from xgboost import XGBClassifier  # type: ignore

            xp = s_cfg.get("xgb_params", {})
            clf = XGBClassifier(
                n_estimators=int(xp.get("n_estimators", 200)),
                max_depth=int(xp.get("max_depth", 4)),
                learning_rate=float(xp.get("learning_rate", 0.08)),
                subsample=float(xp.get("subsample", 0.85)),
                colsample_bytree=float(xp.get("colsample_bytree", 0.85)),
                eval_metric=xp.get("eval_metric", "logloss"),
                random_state=seed,
            )
            return clf, "xgboost"
        except ImportError:
            pass

    lr_cfg = s_cfg.get("fallback_lr", {})
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(lr_cfg.get("C", 1.0)),
            max_iter=int(lr_cfg.get("max_iter", 1000)),
            class_weight=lr_cfg.get("class_weight", "balanced"),
            random_state=seed,
        ),
    )
    return clf, "logistic_regression_fallback"


def build_length_only_classifier(cfg: dict[str, Any], seed: int = 42) -> LogisticRegression:
    """Length-only shortcut-check classifier."""
    l_cfg = cfg.get("length_only", {})
    return LogisticRegression(
        C=float(l_cfg.get("C", 1.0)),
        max_iter=int(l_cfg.get("max_iter", 500)),
        class_weight="balanced",
        random_state=seed,
    )


@dataclass
class HybridLateFusionModel:
    """Late fusion of tabular (TF-IDF+Style+URL) probability and DistilBERT probability."""

    alpha_tabular: float = 0.5
    meta_learner: LogisticRegression | None = None

    def fit_meta(self, p_tabular: np.ndarray, p_bert: np.ndarray, y_val: np.ndarray, seed: int = 42) -> "HybridLateFusionModel":
        x_meta = np.column_stack([p_tabular, p_bert])
        self.meta_learner = LogisticRegression(random_state=seed, max_iter=500)
        self.meta_learner.fit(x_meta, y_val)
        return self

    def predict_proba_positive(self, p_tabular: np.ndarray, p_bert: np.ndarray | None = None) -> np.ndarray:
        if p_bert is None:
            return np.asarray(p_tabular, dtype=float)
        if self.meta_learner is not None:
            x_meta = np.column_stack([p_tabular, p_bert])
            return self.meta_learner.predict_proba(x_meta)[:, 1]
        return self.alpha_tabular * np.asarray(p_tabular, dtype=float) + (1.0 - self.alpha_tabular) * np.asarray(
            p_bert, dtype=float
        )


def save_artifact(obj: Any, path: str | Path) -> Path:
    """Persist a model or feature extractor via joblib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, out)
    return out


def load_artifact(path: str | Path) -> Any:
    """Load a persisted joblib artifact."""
    return joblib.load(path)
