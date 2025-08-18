import math
import os
import random
from typing import Any, Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import openvino as ov
import timm
import torch
from openvino import serialize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.amp import GradScaler, autocast
from torch.nn import CrossEntropyLoss, Module
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model.config import OUTPUT_DIR, load_cfg
from model.data import get_class_names, get_dataloaders

matplotlib.use("Agg")


def cosine_with_warmup(optimizer: Optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))

        t = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))

        return 0.5 * (1.0 + math.cos(math.pi * t))

    return LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    model: Module, out_dir: str, name: str, meta: Dict[str, Any]
) -> None:
    torch.save(
        {"state_dict": model.state_dict(), "meta": meta},
        os.path.join(OUTPUT_DIR, f"{name}.pt"),
    )


def confusion_matrix_figure(
    y_true: List[int], y_pred: List[int], class_names: List[str]
):
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    return fig


def train() -> None:
    cfg = load_cfg()

    torch.manual_seed(cfg.train.seed)
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_dataloaders()
    class_names = get_class_names()

    model = timm.create_model(
        cfg.model.name, cfg.model.pretrained, num_classes=len(class_names)
    )
    model.to(device)

    optimizer = AdamW(
        model.parameters(), cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = cosine_with_warmup(optimizer, cfg.train.warmup_epochs, cfg.train.epochs)
    criterion = CrossEntropyLoss()
    scaler = GradScaler(enabled=torch.cuda.is_available())
    writer = SummaryWriter(os.path.join(OUTPUT_DIR, "tensorboard"))

    best_acc = 0.0

    for epoch in range(cfg.train.epochs):
        model.train()
        train_loss_sum, train_correct, total = 0.0, 0, 0

        for imgs, labels in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{cfg.train.epochs} [train]"
        ):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            with autocast(
                "cuda" if device.type == "cuda" else "cpu",
                enabled=torch.cuda.is_available(),
            ):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            preds = logits.argmax(dim=1)
            train_loss_sum += loss.item() * imgs.size(0)
            train_correct += (preds == labels).sum().item()
            total += imgs.size(0)

        train_loss = train_loss_sum / max(1, total)
        train_acc = train_correct / max(1, total)

        model.eval()

        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        all_labels: List[int] = []
        all_preds: List[int] = []

        with torch.no_grad():
            for imgs, labels in tqdm(
                val_loader, desc=f"Epoch {epoch + 1}/{cfg.train.epochs} [val]"
            ):
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)
                preds = logits.argmax(dim=1)

                val_loss_sum += loss.item() * imgs.size(0)
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)

                all_labels.extend(labels.cpu().tolist())
                all_preds.extend(preds.cpu().tolist())

        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
        rec = recall_score(all_labels, all_preds, average="macro", zero_division=0)
        f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        writer.add_scalars(
            "Loss", {"Training": train_loss, "Validation": val_loss}, epoch
        )
        writer.add_scalars(
            "Accuracy", {"Training": train_acc, "Validation": val_acc}, epoch
        )

        writer.add_scalar("Metrics/Accuracy", acc, epoch)
        writer.add_scalar("Metrics/Precision", prec, epoch)
        writer.add_scalar("Metrics/Recall", rec, epoch)
        writer.add_scalar("Metrics/F1", f1, epoch)

        writer.add_scalar("Learning Rate", lr_now, epoch)

        if val_acc > best_acc:
            best_acc = val_acc

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "meta": {
                        "epoch": epoch + 1,
                        "val_acc": val_acc,
                        "val_loss": val_loss,
                    },
                },
                os.path.join(OUTPUT_DIR, "best_model.pt"),
            )

        cm_fig = confusion_matrix_figure(all_labels, all_preds, class_names)
        writer.add_figure("Confusion Matrix", cm_fig, epoch)
        plt.close(cm_fig)

    writer.close()

    best_model_ckpt = torch.load(os.path.join(OUTPUT_DIR, "best_model.pt"), "cpu")
    state = best_model_ckpt.get("state_dict", best_model_ckpt)

    ov_model_torch = timm.create_model(cfg.model.name, num_classes=len(class_names))
    ov_model_torch.load_state_dict(state)
    ov_model_torch.eval()

    example = torch.randn(1, 3, cfg.data.img_size, cfg.data.img_size)
    ov_model = ov.convert_model(ov_model_torch, example_input=(example,))

    best_model_ov = os.path.join(OUTPUT_DIR, "best_model_ov.xml")
    serialize(ov_model, best_model_ov)

    print(f"Wrote OpenVINO IR -> {best_model_ov}")
