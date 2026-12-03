"""Script 06: Fine-tune DistilBERT on cleaned, length-controlled email text."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.evaluation import compute_classification_metrics
from phishing_detector.utils import get_logger, load_yaml, project_root, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT phishing detector.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--model-config", default="configs/models.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    model_cfg = load_yaml(args.model_config)
    seed = int(model_cfg.get("seed", 42))
    set_seed(seed)
    logger = get_logger("06_train_distilbert", "reports/logs/06_train_distilbert.log")

    try:
        import torch  # type: ignore
        from torch.utils.data import DataLoader, Dataset  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )
    except ImportError as exc:
        logger.warning(
            "PyTorch / HuggingFace transformers unavailable (%s). "
            "Install requirements.txt to run DistilBERT fine-tuning.",
            exc,
        )
        save_json({"status": "skipped_missing_dependencies", "error": str(exc)}, "reports/logs/06_distilbert_results.json")
        return

    root = project_root()
    splits_path = root / data_cfg["paths"]["splits_dir"] / "in_generator_splits.csv"
    if not splits_path.exists():
        logger.error("Missing %s. Run scripts/03_build_length_controlled_splits.py first.", splits_path)
        sys.exit(1)

    df = pd.read_csv(splits_path)
    d_cfg = model_cfg["distilbert"]
    model_name = d_cfg["pretrained_model"]
    max_len = int(d_cfg["max_length"])
    batch_size = int(d_cfg["batch_size"])
    epochs = int(d_cfg["epochs"])
    lr = float(d_cfg["learning_rate"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class EmailDataset(Dataset):
        def __init__(self, texts: list[str], labels: list[int]) -> None:
            self.enc = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "input_ids": self.enc["input_ids"][idx],
                "attention_mask": self.enc["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"] if (df["split"] == "val").any() else train_df
    test_df = df[df["split"] == "test"] if (df["split"] == "test").any() else val_df

    def to_labels(sub: pd.DataFrame) -> list[int]:
        return [1 if x == "phishing" else 0 for x in sub["label"].astype(str)]

    tr_loader = DataLoader(EmailDataset(train_df["text"].fillna("").tolist(), to_labels(train_df)), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(EmailDataset(val_df["text"].fillna("").tolist(), to_labels(val_df)), batch_size=batch_size)
    te_loader = DataLoader(EmailDataset(test_df["text"].fillna("").tolist(), to_labels(test_df)), batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(d_cfg["weight_decay"]))
    total_steps = max(len(tr_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * float(d_cfg["warmup_ratio"])), num_training_steps=total_steps
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            outputs.loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(outputs.loss.item())
        logger.info("Epoch %d/%d | train_loss=%.4f", epoch + 1, epochs, total_loss / max(len(tr_loader), 1))

    def predict_probs(loader: DataLoader) -> np.ndarray:
        model.eval()
        probs: list[float] = []
        with torch.no_grad():
            for batch in loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                probs.extend(p.tolist())
        return np.asarray(probs, dtype=float)

    artifacts_dir = root / model_cfg["artifacts_dir"] / "distilbert"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(artifacts_dir)
    tokenizer.save_pretrained(artifacts_dir)

    p_val = predict_probs(va_loader)
    p_test = predict_probs(te_loader)
    y_val = np.asarray(to_labels(val_df))
    y_test = np.asarray(to_labels(test_df))

    pd.DataFrame({"email_id": val_df["email_id"].values, "y_true": y_val, "p_bert": p_val}).to_csv(
        root / model_cfg["artifacts_dir"] / "distilbert_val_probs.csv", index=False
    )
    pd.DataFrame({"email_id": test_df["email_id"].values, "y_true": y_test, "p_bert": p_test}).to_csv(
        root / model_cfg["artifacts_dir"] / "distilbert_test_probs.csv", index=False
    )

    save_json(
        {
            "status": "completed",
            "model": model_name,
            "val": compute_classification_metrics(y_val, p_val),
            "test": compute_classification_metrics(y_test, p_test),
        },
        "reports/logs/06_distilbert_results.json",
    )


if __name__ == "__main__":
    main()
