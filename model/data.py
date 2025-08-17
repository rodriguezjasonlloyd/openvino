import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(
    img_size: int, augment: bool
) -> Tuple[transforms.Compose, transforms.Compose]:
    if augment:
        train_tf = transforms.Compose(
            [
                transforms.Resize(int(img_size * 1.14)),
                transforms.RandomResizedCrop(
                    img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    val_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    return train_tf, val_tf


def get_dataloaders(cfg: Dict) -> Tuple[DataLoader, DataLoader, List[str]]:
    root = cfg["data"]["root"]
    train_dir = os.path.join(root, "train")
    val_dir = os.path.join(root, "test")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Missing train dir: {train_dir}")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Missing test dir: {val_dir}")

    img_size = int(cfg["data"]["img_size"])
    num_workers = int(cfg["data"].get("num_workers", 4))
    augment = bool(cfg["data"].get("augment", False))
    batch_size = int(cfg["train"]["batch_size"])

    train_tf, val_tf = build_transforms(img_size, augment)

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    class_names = train_ds.classes

    max_samples = cfg["data"].get("samples")

    if max_samples is not None:
        train_ds = Subset(train_ds, list(range(min(max_samples, len(train_ds)))))
        val_ds = Subset(val_ds, list(range(min(max_samples, len(val_ds)))))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return train_loader, val_loader, class_names
