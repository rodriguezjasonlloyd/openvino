import os
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from model.config import IMAGENET_MEAN, IMAGENET_STD, load_cfg


def build_transforms(
    img_size: int, augment: bool
) -> Tuple[transforms.Compose, transforms.Compose]:
    if augment:
        train_transforms = transforms.Compose(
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
        train_transforms = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    val_transforms = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    return train_transforms, val_transforms


def get_class_names() -> List[str]:
    cfg = load_cfg()

    if not os.path.isdir(cfg.data.root):
        raise FileNotFoundError(f"Missing dataset root: {cfg.data.root}")

    train_transforms, val_transforms = build_transforms(
        cfg.data.img_size, cfg.data.augment
    )

    return ImageFolder(cfg.data.root, train_transforms).classes


def get_dataloaders() -> Tuple[DataLoader, DataLoader]:
    cfg = load_cfg()

    if not os.path.isdir(cfg.data.root):
        raise FileNotFoundError(f"Missing dataset root: {cfg.data.root}")

    train_transforms, val_transforms = build_transforms(
        cfg.data.img_size, cfg.data.augment
    )

    full_dataset = ImageFolder(cfg.data.root, train_transforms)
    num_val = int(len(full_dataset) * cfg.data.val_split)

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [len(full_dataset) - num_val, num_val]
    )

    val_dataset.dataset.transform = val_transforms

    max_samples = cfg.data.samples

    if max_samples is not None:
        train_dataset = Subset(
            train_dataset, list(range(min(max_samples, len(train_dataset))))
        )
        val_dataset = Subset(
            val_dataset, list(range(min(max_samples, len(val_dataset))))
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return train_loader, val_loader
