from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.nn import functional as F

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.data import build_dataloaders, find_project_root
    from src.model import build_model, get_device
else:
    from .data import build_dataloaders, find_project_root
    from .model import build_model, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate casting product defect classifier.")
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_to_idx: dict[str, int],
    threshold: float,
) -> pd.DataFrame:
    model.eval()
    idx_to_class = {idx: label for label, idx in class_to_idx.items()}
    defect_idx = class_to_idx.get("def_front", 0)
    rows: list[dict[str, object]] = []
    sample_offset = 0
    samples = loader.dataset.samples

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probabilities = F.softmax(logits, dim=1).cpu()
        labels = labels.cpu()

        for i in range(labels.size(0)):
            path, _ = samples[sample_offset + i]
            prob_defect = float(probabilities[i, defect_idx])
            if "def_front" in class_to_idx and "ok_front" in class_to_idx:
                pred_idx = defect_idx if prob_defect >= threshold else class_to_idx["ok_front"]
            else:
                pred_idx = int(probabilities[i].argmax().item())

            true_idx = int(labels[i].item())
            rows.append(
                {
                    "path": path,
                    "true_label": idx_to_class[true_idx],
                    "pred_label": idx_to_class[pred_idx],
                    "true_idx": true_idx,
                    "pred_idx": pred_idx,
                    "prob_defect": prob_defect,
                    "confidence": float(probabilities[i, pred_idx]),
                    "is_correct": true_idx == pred_idx,
                    "error_type": get_error_type(idx_to_class[true_idx], idx_to_class[pred_idx]),
                }
            )
        sample_offset += labels.size(0)

    return pd.DataFrame(rows)


def get_error_type(true_label: str, pred_label: str) -> str:
    if true_label == pred_label:
        return "correct"
    if true_label == "def_front" and pred_label == "ok_front":
        return "false_negative"
    if true_label == "ok_front" and pred_label == "def_front":
        return "false_positive"
    return "wrong_class"


def compute_metrics(results: pd.DataFrame, class_to_idx: dict[str, int]) -> dict[str, object]:
    labels = [label for label, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    y_true = results["true_label"].tolist()
    y_pred = results["pred_label"].tolist()
    pos_label = "def_front" if "def_front" in labels else labels[0]

    metrics: dict[str, object] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_defect": precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "recall_defect": recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "f1_defect": f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True),
        "labels": labels,
    }

    y_true_binary = [1 if label == pos_label else 0 for label in y_true]
    if len(set(y_true_binary)) == 2:
        metrics["roc_auc_defect"] = roc_auc_score(y_true_binary, results["prob_defect"])
    else:
        metrics["roc_auc_defect"] = None
    return metrics


def save_confusion_matrix(results: pd.DataFrame, labels: list[str], output_path: Path) -> None:
    cm = confusion_matrix(results["true_label"], results["pred_label"], labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    project_root = find_project_root()
    checkpoint_path = project_root / args.checkpoint
    reports_dir = project_root / "reports"
    reports_dir.mkdir(exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run training first.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    class_to_idx = checkpoint["class_to_idx"]
    image_size = int(checkpoint.get("image_size", 224))
    model_name = checkpoint.get("model_name", "simple_cnn")

    _, _, test_loader, _ = build_dataloaders(
        project_root=project_root,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    device = get_device()
    model = build_model(model_name=model_name, num_classes=len(class_to_idx), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    results = collect_predictions(model, test_loader, device, class_to_idx, threshold=args.threshold)
    metrics = compute_metrics(results, class_to_idx)
    labels = metrics["labels"]

    results_path = reports_dir / "predictions.csv"
    metrics_path = reports_dir / "metrics.json"
    confusion_path = reports_dir / "confusion_matrix.png"

    results.to_csv(results_path, index=False, encoding="utf-8-sig")
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    save_confusion_matrix(results, labels, confusion_path)

    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2, ensure_ascii=False))
    print(f"Saved predictions to {results_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved confusion matrix to {confusion_path}")


if __name__ == "__main__":
    main()
