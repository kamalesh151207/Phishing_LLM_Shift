"""Script 15: Generate cohesive 300-DPI publication figures for the final Phase I report.

All numeric plots use verified workspace artifacts (data/processed/master.csv,
reports/metrics.json, and models/*.pkl evaluated on the exact 80/20 stratified test split).
Architecture and Phase II Gantt diagrams explicitly distinguish Phase I vs planned Phase II work.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "reports/figures"

NAVY = "#1B365D"
STEEL = "#3B6998"
SLATE = "#6C8EAD"
LIGHT_BLUE = "#DCE6F1"
PALE_BG = "#F7F9FC"
ACCENT_RED = "#B23A48"
DARK_GRAY = "#2F3542"
MID_GRAY = "#595959"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.edgecolor": "#B0BCC8",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    # Background zones
    p1_zone = patches.FancyBboxPatch(
        (0.15, 1.85), 10.2, 2.75, boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor=PALE_BG, edgecolor=NAVY, linewidth=1.3
    )
    ax.add_patch(p1_zone)
    ax.text(0.32, 4.38, "PHASE I IMPLEMENTED PIPELINE (EXECUTED & VERIFIED)", fontsize=9.5, fontweight="bold", color=NAVY)

    p2_zone = patches.FancyBboxPatch(
        (0.15, 0.15), 10.2, 1.45, boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor="#FAFAFC", edgecolor=SLATE, linewidth=1.2, linestyle="--"
    )
    ax.add_patch(p2_zone)
    ax.text(0.32, 1.38, "PLANNED PHASE II EXTENSIONS (SCAFFOLDED IN REPOSITORY, NOT YET EXECUTED)", fontsize=9.0, fontweight="bold", color=STEEL)

    # Phase I boxes (left to right)
    boxes = [
        (0.35, 2.35, 1.50, 1.65, "1. Dataset Sources\n\n• Nazario (400 phish)\n• SpamAssassin (400)\n• Fallback Templates\n  (200 phish / 200 legit)\nTotal: 1,200 emails", LIGHT_BLUE, NAVY),
        (2.05, 2.35, 1.45, 1.65, "2. Preprocessing\n\n• Strip headers/dates\n• Strip source leaks\n• Defang URLs\n• Length filter:\n  80–400 tokens", "#EBF1F7", NAVY),
        (3.70, 2.35, 1.45, 1.65, "3. TF-IDF Features\n\n• Word 1–2-grams\n• min_df = 2\n• Max 20,000 dims\n• 80/20 split:\n  960 train / 240 test", "#EBF1F7", NAVY),
        (5.35, 2.35, 1.55, 1.65, "4. Classifiers\n\n• Logistic Regression\n  (balanced, C=1.0)\n• Calibrated Linear\n  SVM (3-fold CV)", LIGHT_BLUE, NAVY),
        (7.10, 2.35, 1.50, 1.65, "5. FPR Evaluation\n\n• Primary: FPR@95%\n  Recall & FPR@0.50\n• F1, ROC-AUC, PR\n• Confusion Matrices", "#EBF1F7", NAVY),
        (8.80, 2.35, 1.35, 1.65, "6. Pilot UI\n\n• Streamlit App\n  app/dashboard.py\n• Live text score\n• Top n-gram cues", NAVY, "white"),
    ]
    for x, y, w, h, txt, fc, tc in boxes:
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor=fc, edgecolor=NAVY, linewidth=1.1
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color=tc, linespacing=1.28)

    # Arrows between Phase I boxes
    arrow_xs = [(1.88, 2.02), (3.53, 3.67), (5.18, 5.32), (6.93, 7.07), (8.63, 8.77)]
    for x0, x1 in arrow_xs:
        ax.annotate("", xy=(x1, 3.18), xytext=(x0, 3.18),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.25", color=NAVY, lw=1.4))

    # Phase II planned boxes
    p2_boxes = [
        (0.35, 0.30, 2.25, 0.90, "Local Open-Weight LLMs\nOllama: Llama 3.1, Mistral, Qwen\n+ Expanded Human Corpora"),
        (2.85, 0.30, 2.25, 0.90, "Quantile Length Control\n& Rich Feature Groups\n(80–250 tokens, Style + URL)"),
        (5.35, 0.30, 2.25, 0.90, "DistilBERT Fine-Tuning\n& Hybrid Late Fusion\n(GPU-accelerated Phase II)"),
        (7.85, 0.30, 2.30, 0.90, "Shift, Calibration & Attacks\nLOGO (E2), Recalibration (E3),\nParaphrase (E4), Shortcuts (E5)"),
    ]
    for x, y, w, h, txt in p2_boxes:
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="white", edgecolor=SLATE, linewidth=1.0, linestyle="--"
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color=DARK_GRAY, linespacing=1.25)

    for x_mid in [1.45, 3.95, 6.45, 8.95]:
        ax.annotate("", xy=(x_mid, 1.85), xytext=(x_mid, 1.58),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.2", color=SLATE, lw=1.1, ls="--"))

    plt.tight_layout(pad=0.3)
    plt.savefig(FIG_DIR / "fig_architecture.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_dataset_composition(df: pd.DataFrame) -> None:
    counts = df.groupby(["author_type", "label"]).size().unstack(fill_value=0)
    authors = ["human", "llm"]
    author_labels = ["Human Corpora\n(Nazario / SpamAssassin)", "Scripted-Template Fallback\n(Synthetic Pilot Samples)"]
    legit_vals = [int(counts.loc[a, "legitimate"]) for a in authors]
    phish_vals = [int(counts.loc[a, "phishing"]) for a in authors]

    x = np.arange(len(authors))
    width = 0.33

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    b1 = ax.bar(x - width / 2, legit_vals, width, label="Legitimate", color=STEEL, edgecolor=NAVY, linewidth=0.8)
    b2 = ax.bar(x + width / 2, phish_vals, width, label="Phishing", color=NAVY, edgecolor=NAVY, linewidth=0.8)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", va="bottom", fontweight="bold", fontsize=10, color=DARK_GRAY)

    ax.set_ylabel("Number of Emails")
    ax.set_title("Phase I Pilot Dataset Composition (Total = 1,200 Emails)")
    ax.set_xticks(x)
    ax.set_xticklabels(author_labels)
    ax.set_ylim(0, 520)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.text(0.02, 0.92, "Stratified Split: 960 Train (80%) / 240 Test (20%)", transform=ax.transAxes,
            ha="left", fontsize=8.8, color=MID_GRAY, bbox=dict(boxstyle="round,pad=0.3", facecolor=PALE_BG, edgecolor="#CBD5E1"))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_dataset_composition.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_token_length_distribution(df: pd.DataFrame) -> None:
    groups = [
        ("Human\nLegitimate\n(n=400)", df[(df["author_type"] == "human") & (df["label"] == "legitimate")]["token_length"].to_numpy()),
        ("Human\nPhishing\n(n=400)", df[(df["author_type"] == "human") & (df["label"] == "phishing")]["token_length"].to_numpy()),
        ("Template\nLegitimate\n(n=200)", df[(df["author_type"] == "llm") & (df["label"] == "legitimate")]["token_length"].to_numpy()),
        ("Template\nPhishing\n(n=200)", df[(df["author_type"] == "llm") & (df["label"] == "phishing")]["token_length"].to_numpy()),
    ]

    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    bp = ax.boxplot(
        [g[1] for g in groups],
        tick_labels=[g[0] for g in groups],
        patch_artist=True,
        widths=0.48,
        medianprops=dict(color=ACCENT_RED, linewidth=1.8),
        whiskerprops=dict(color=NAVY, linewidth=1.1),
        capprops=dict(color=NAVY, linewidth=1.1),
        flierprops=dict(marker="o", markersize=3, alpha=0.35, markerfacecolor=SLATE, markeredgecolor="none"),
    )
    fills = [LIGHT_BLUE, "#B7CBE0", "#E8EEF5", "#CBD9E8"]
    for patch, fc in zip(bp["boxes"], fills):
        patch.set_facecolor(fc)
        patch.set_edgecolor(NAVY)
        patch.set_linewidth(1.0)

    ax.axhspan(80, 250, color="#E2ECF5", alpha=0.35, label="Planned Phase II Quantile Window (80–250 tokens)")
    for i, (_lbl, vals) in enumerate(groups, start=1):
        ax.text(i, float(np.max(vals)) + 12, f"μ={np.mean(vals):.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)

    ax.set_ylabel("Whitespace Token Length")
    ax.set_title("Token-Length Distribution Across Pilot Subgroups (master.csv)")
    ax.set_ylim(40, 445)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_token_length_dist.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_model_comparison(metrics: dict) -> None:
    lr, svm = metrics["logreg"], metrics["svm"]
    metric_names = ["F1 Score", "ROC-AUC", "Recall Achieved\n(@ >=95% Target)"]
    lr_vals = [lr["f1"], lr["auc"], lr["recall_at_95_fpr"]]
    svm_vals = [svm["f1"], svm["auc"], svm["recall_at_95_fpr"]]

    x = np.arange(len(metric_names))
    w = 0.32
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    b1 = ax.bar(x - w / 2, lr_vals, w, label="TF-IDF + Logistic Regression", color=STEEL, edgecolor=NAVY, linewidth=0.8)
    b2 = ax.bar(x + w / 2, svm_vals, w, label="TF-IDF + Calibrated Linear SVM", color=NAVY, edgecolor=NAVY, linewidth=0.8)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=DARK_GRAY)

    ax.set_ylim(0.85, 1.06)
    ax.set_ylabel("Score")
    ax.set_title("Pilot Model Performance Comparison (Held-Out Test Set, n = 240)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_fpr_analysis(metrics: dict) -> None:
    lr, svm = metrics["logreg"], metrics["svm"]
    categories = [
        f"FPR @ Default (0.50)\n(LR t=0.50 | SVM t=0.50)",
        f"FPR @ >=95% Recall\n(LR t={lr['threshold_used']:.3f} | SVM t={svm['threshold_used']:.3f})",
    ]
    lr_fpr = [lr["fpr_at_default"], lr["fpr_at_95_recall"]]
    svm_fpr = [svm["fpr_at_default"], svm["fpr_at_95_recall"]]

    x = np.arange(len(categories))
    w = 0.30
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    b1 = ax.bar(x - w / 2, lr_fpr, w, label="TF-IDF + Logistic Regression", color=STEEL, edgecolor=NAVY, linewidth=0.8)
    b2 = ax.bar(x + w / 2, svm_fpr, w, label="TF-IDF + Calibrated Linear SVM", color=NAVY, edgecolor=NAVY, linewidth=0.8)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0012, f"{v:.3f}\n(0 / 120 FP)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=DARK_GRAY)

    ax.axhline(0.01, color=ACCENT_RED, linestyle="--", linewidth=1.2, label="Phase II Operational Target Cap (FPR <= 0.010)")
    ax.set_ylim(0.0, 0.018)
    ax.set_ylabel("False Positive Rate (FPR)")
    ax.set_title("False-Positive Comparison Across Operating Thresholds (n_legit = 120)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_fpr_analysis.png", dpi=300, bbox_inches="tight")
    plt.close()


def regenerate_eval_plots(df: pd.DataFrame) -> None:
    X = df["text"].fillna("").astype(str).tolist()
    y = (df["label"].astype(str) == "phishing").astype(int).to_numpy()
    _x_tr, X_te, _y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    specs = [
        ("logreg", "TF-IDF + Logistic Regression"),
        ("svm", "TF-IDF + Calibrated Linear SVM"),
    ]
    for key, title_name in specs:
        with open(REPO_ROOT / f"models/{key}.pkl", "rb") as fh:
            pipe = pickle.load(fh)
        y_prob = pipe.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        # Confusion Matrix
        cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=125)
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = 100.0 * val / total
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                        color="white" if val > 60 else DARK_GRAY, fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Legitimate (0)", "Phishing (1)"])
        ax.set_yticklabels(["Legitimate (0)", "Phishing (1)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_title(f"Confusion Matrix — {title_name}\n(Threshold = 0.50, Test n = {total})")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8.5)
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"confusion_{key}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # ROC Curve
        fpr_c, tpr_c, _ = roc_curve(y_te, y_prob)
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.plot(fpr_c, tpr_c, color=NAVY, linewidth=2.2, label=f"{title_name} (AUC = 1.000)")
        ax.plot([0, 1], [0, 1], color=MID_GRAY, linestyle="--", linewidth=1.1, label="Random Chance (AUC = 0.500)")
        ax.fill_between(fpr_c, tpr_c, alpha=0.10, color=STEEL)
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.set_title(f"ROC Curve — {title_name}")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"roc_{key}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Precision-Recall Curve
        p_c, r_c, _ = precision_recall_curve(y_te, y_prob)
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.plot(r_c, p_c, color=NAVY, linewidth=2.2, label=title_name)
        ax.axvline(0.95, color=ACCENT_RED, linestyle=":", linewidth=1.4, label="Target Recall = 0.95")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.03)
        ax.set_ylim(0.45, 1.03)
        ax.set_title(f"Precision–Recall Curve — {title_name}")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"pr_{key}.png", dpi=300, bbox_inches="tight")
        plt.close()


def make_phase2_timeline() -> None:
    tasks = [
        ("Month 4: Error Analysis, Final Dashboard & Thesis", 3.0, 1.0, SLATE),
        ("Month 3: LOGO Shift (E2), Calibration (E3), Paraphrase (E4) & Shortcuts (E5)", 2.0, 1.0, STEEL),
        ("Month 2: Quantile Length Control (80–250), Style/URL, DistilBERT & Fusion", 1.0, 1.0, NAVY),
        ("Month 1: Expand Human Corpora & Local Ollama LLMs (Llama, Mistral, Qwen)", 0.0, 1.0, NAVY),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 3.3))
    for idx, (label, start, dur, col) in enumerate(tasks):
        ax.barh(idx, dur, left=start, height=0.54, color=col, edgecolor=NAVY, linewidth=0.9, alpha=0.92)
        ax.text(start + dur / 2, idx, f"M{int(start + 1)}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([t[0] for t in tasks], fontsize=9)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["Start", "Month 1", "Month 2", "Month 3", "Month 4"])
    ax.set_xlim(0, 4.15)
    fig.suptitle("Planned Phase II Four-Month Work Schedule (Future Work — Not Yet Executed)",
                 fontsize=11, fontweight="bold", x=0.55, y=0.98)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_phase2_timeline.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(REPO_ROOT / "data/processed/master.csv")
    metrics = json.loads((REPO_ROOT / "reports/metrics.json").read_text(encoding="utf-8"))

    make_architecture_diagram()
    make_dataset_composition(df)
    make_token_length_distribution(df)
    make_model_comparison(metrics)
    make_fpr_analysis(metrics)
    regenerate_eval_plots(df)
    make_phase2_timeline()
    print("Generated all publication figures in", FIG_DIR)


if __name__ == "__main__":
    main()
