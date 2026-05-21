from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.data import build_dataloaders, find_project_root
    from src.evaluate import compute_metrics, get_error_type, save_confusion_matrix
    from src.model import build_model, get_device
else:
    from .data import build_dataloaders, find_project_root
    from .evaluate import compute_metrics, get_error_type, save_confusion_matrix
    from .model import build_model, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an ensemble of casting defect classifiers.")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["models/simple_cnn_best.pt", "models/resnet18_best.pt"],
        help="Checkpoint paths relative to the project root.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-prefix", default="ensemble")
    return parser.parse_args()


@torch.no_grad()
def collect_checkpoint_probabilities(
    checkpoint_path: Path,
    project_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, int], str]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    class_to_idx = checkpoint["class_to_idx"]
    image_size = int(checkpoint.get("image_size", 224))
    model_name = checkpoint.get("model_name", "simple_cnn")
    defect_idx = class_to_idx.get("def_front", 0)
    idx_to_class = {idx: label for label, idx in class_to_idx.items()}

    _, _, test_loader, _ = build_dataloaders(
        project_root=project_root,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    model = build_model(model_name=model_name, num_classes=len(class_to_idx), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    rows: list[dict[str, object]] = []
    sample_offset = 0
    samples = test_loader.dataset.samples

    for images, labels in test_loader:
        images = images.to(device)
        probabilities = F.softmax(model(images), dim=1).cpu()
        labels = labels.cpu()

        for i in range(labels.size(0)):
            path, _ = samples[sample_offset + i]
            true_idx = int(labels[i].item())
            rows.append(
                {
                    "path": path,
                    "true_label": idx_to_class[true_idx],
                    f"prob_defect_{model_name}": float(probabilities[i, defect_idx]),
                }
            )
        sample_offset += labels.size(0)

    return pd.DataFrame(rows), class_to_idx, model_name


def build_ensemble_predictions(probability_frames: list[pd.DataFrame], class_to_idx: dict[str, int], threshold: float) -> pd.DataFrame:
    merged = probability_frames[0]
    for frame in probability_frames[1:]:
        merged = merged.merge(frame, on=["path", "true_label"], how="inner")

    probability_columns = [column for column in merged.columns if column.startswith("prob_defect_")]
    merged["prob_defect"] = merged[probability_columns].mean(axis=1)

    idx_to_class = {idx: label for label, idx in class_to_idx.items()}
    defect_idx = class_to_idx.get("def_front", 0)
    ok_idx = class_to_idx.get("ok_front", 1 if defect_idx == 0 else 0)
    merged["pred_idx"] = merged["prob_defect"].apply(lambda value: defect_idx if value >= threshold else ok_idx)
    merged["pred_label"] = merged["pred_idx"].map(idx_to_class)
    merged["true_idx"] = merged["true_label"].map(class_to_idx)
    merged["confidence"] = merged["prob_defect"].where(merged["pred_label"] == "def_front", 1 - merged["prob_defect"])
    merged["is_correct"] = merged["true_label"] == merged["pred_label"]
    merged["error_type"] = merged.apply(lambda row: get_error_type(row["true_label"], row["pred_label"]), axis=1)
    merged["ensemble_members"] = ", ".join(probability_columns)
    return merged


def main() -> None:
    args = parse_args()
    project_root = find_project_root()
    reports_dir = project_root / "reports"
    reports_dir.mkdir(exist_ok=True)
    device = get_device()

    checkpoint_paths = [(project_root / path).resolve() for path in args.checkpoints]
    missing = [path for path in checkpoint_paths if not path.exists()]
    if missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing ensemble checkpoint(s):\n{missing_text}")

    frames: list[pd.DataFrame] = []
    reference_class_to_idx: dict[str, int] | None = None
    model_names: list[str] = []
    for checkpoint_path in checkpoint_paths:
        frame, class_to_idx, model_name = collect_checkpoint_probabilities(
            checkpoint_path=checkpoint_path,
            project_root=project_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        if reference_class_to_idx is None:
            reference_class_to_idx = class_to_idx
        elif reference_class_to_idx != class_to_idx:
            raise ValueError("All ensemble checkpoints must use the same class_to_idx mapping.")
        frames.append(frame)
        model_names.append(model_name)

    assert reference_class_to_idx is not None
    results = build_ensemble_predictions(frames, reference_class_to_idx, threshold=args.threshold)
    metrics = compute_metrics(results, reference_class_to_idx)
    metrics["ensemble_models"] = model_names
    metrics["checkpoint_paths"] = [str(path) for path in checkpoint_paths]
    metrics["threshold"] = args.threshold

    predictions_path = reports_dir / f"{args.output_prefix}_predictions.csv"
    metrics_path = reports_dir / f"{args.output_prefix}_metrics.json"
    confusion_path = reports_dir / f"{args.output_prefix}_confusion_matrix.png"

    results.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    save_confusion_matrix(results, metrics["labels"], confusion_path)

    printable = {key: value for key, value in metrics.items() if key != "classification_report"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    print(f"Saved ensemble predictions to {predictions_path}")
    print(f"Saved ensemble metrics to {metrics_path}")
    print(f"Saved ensemble confusion matrix to {confusion_path}")


if __name__ == "__main__":
    main()
