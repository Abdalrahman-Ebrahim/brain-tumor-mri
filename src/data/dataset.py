from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from src.data.preprocessing import get_eval_transform, get_train_transform

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def get_datasets(data_dir="data/raw", val_ratio=0.15, seed=42):
    """
    Build train, validation, and test datasets.

    - train: part of Training/ with augmentation
    - val:   remaining part of Training/ without augmentation
    - test:  Testing/ without augmentation (final evaluation only)
    """
    data_dir = Path(data_dir)
    train_root = data_dir / "Training"
    test_root = data_dir / "Testing"

    train_view = ImageFolder(train_root, transform=get_train_transform())
    val_view = ImageFolder(train_root, transform=get_eval_transform())
    test_ds = ImageFolder(test_root, transform=get_eval_transform())

    assert train_view.classes == CLASS_NAMES, f"Unexpected classes: {train_view.classes}"

    n_total = len(train_view)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=generator).tolist()
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    return Subset(train_view, train_idx), Subset(val_view, val_idx), test_ds