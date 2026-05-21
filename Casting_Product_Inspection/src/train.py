from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn, optim
from tqdm import tqdm

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.data import build_dataloaders, find_project_root
    from src.model import build_model, get_device
else:
    from .data import build_dataloaders, find_project_root
    from .model import build_model, get_device


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="valid", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train casting product defect classifier.")
    parser.add_argument("--model", choices=["simple_cnn", "resnet18"], default="simple_cnn")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--output-name",
        default=None,
        help="Optional checkpoint stem. Defaults to the model name, for example simple_cnn_best.pt.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    project_root = find_project_root()
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    train_loader, val_loader, _, class_to_idx = build_dataloaders(
        project_root=project_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    device = get_device()
    model = build_model(
        model_name=args.model,
        num_classes=len(class_to_idx),
        pretrained=not args.no_pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    run_name = f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"
    output_stem = args.output_name or args.model
    model_checkpoint_path = models_dir / f"{output_stem}_best.pt"
    latest_checkpoint_path = models_dir / "best_model.pt"
    best_acc = 0.0
    history: list[dict[str, float | int | str]] = []

    print(f"Project root: {project_root}")
    print(f"Device: {device}")
    print(f"Classes: {class_to_idx}")
    print(f"Run name: {run_name}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "model": args.model,
        }
        history.append(row)
        print(
            f"epoch={epoch} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": args.model,
                "class_to_idx": class_to_idx,
                "image_size": args.image_size,
                "val_acc": val_acc,
                "epoch": epoch,
                "run_name": run_name,
            }
            torch.save(checkpoint, model_checkpoint_path)
            torch.save(checkpoint, latest_checkpoint_path)

    history_path = reports_dir / f"{output_stem}_training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (reports_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved model checkpoint to {model_checkpoint_path}")
    print(f"Saved latest checkpoint to {latest_checkpoint_path}")
    print(f"Saved training history to {history_path}")


if __name__ == "__main__":
    main()
