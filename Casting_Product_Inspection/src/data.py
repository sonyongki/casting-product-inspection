from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_IMAGE_SIZE = 224
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DatasetPaths:
    project_root: Path
    train_dir: Path
    test_dir: Path


def find_project_root(start: Path | None = None) -> Path:
    """Find the project root from scripts, notebooks, or Streamlit execution."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "PROJECT_PLAN.md").exists() and (candidate / "data").exists():
            return candidate
        nested = candidate / "Casting_Product_Inspection"
        if (nested / "PROJECT_PLAN.md").exists() and (nested / "data").exists():
            return nested
    raise FileNotFoundError("Could not find Casting_Product_Inspection project root.")


def get_dataset_paths(project_root: Path | None = None) -> DatasetPaths:
    root = (project_root or find_project_root()).resolve()
    data_root = root / "data" / "raw" / "casting_product" / "casting_data" / "casting_data"
    paths = DatasetPaths(
        project_root=root,
        train_dir=data_root / "train",
        test_dir=data_root / "test",
    )
    if not paths.train_dir.exists() or not paths.test_dir.exists():
        raise FileNotFoundError(
            "Expected train/test folders under "
            f"{data_root}. Check that the Kaggle dataset was extracted correctly."
        )
    return paths


def get_transforms(
    split: Literal["train", "eval"],
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> transforms.Compose:
    if split == "train":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
        ]
    )


def build_imagefolder(path: Path, split: Literal["train", "eval"], image_size: int) -> datasets.ImageFolder:
    return datasets.ImageFolder(root=path, transform=get_transforms(split, image_size))


def build_dataloaders(
    project_root: Path | None = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 16,
    val_ratio: float = 0.15,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int]]:
    paths = get_dataset_paths(project_root)
    train_full = build_imagefolder(paths.train_dir, "train", image_size)
    test_dataset = build_imagefolder(paths.test_dir, "eval", image_size)

    val_size = max(1, int(len(train_full) * val_ratio))
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(train_full, [train_size, val_size], generator=generator)

    # Validation should not use random augmentation.
    val_dataset.dataset = build_imagefolder(paths.train_dir, "eval", image_size)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader, train_full.class_to_idx


def count_images_by_split(project_root: Path | None = None) -> list[dict[str, object]]:
    paths = get_dataset_paths(project_root)
    rows: list[dict[str, object]] = []
    for split, split_dir in [("train", paths.train_dir), ("test", paths.test_dir)]:
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            count = sum(1 for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            rows.append({"split": split, "class": class_dir.name, "count": count})
    return rows


def list_image_paths(project_root: Path | None = None, split: Literal["train", "test"] = "test") -> list[Path]:
    paths = get_dataset_paths(project_root)
    split_dir = paths.train_dir if split == "train" else paths.test_dir
    return sorted(p for p in split_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
