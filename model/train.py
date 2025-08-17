import math
import os
from typing import Any, Dict, List

import matplotlib
import matplotlib.pyplot as plt
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model.data import get_dataloaders

matplotlib.use("Agg")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(
    model_name: str, num_classes: int = 2, pretrained: bool = True
) -> nn.Module:
    return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)


def cosine_with_warmup(
    optimizer: optim.Optimizer, warmup_epochs: int, total_epochs: int
):
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        t = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * t))

    return LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    model: nn.Module, out_dir: str, name: str, meta: Dict[str, Any]
) -> None:
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"{name}.pt")
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def _inv_normalize_batch(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    y = x * std + mean
    return torch.clamp(y, 0.0, 1.0)


def _confusion_matrix_figure(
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


def train_main(cfg: Dict) -> None:
    out_dir = cfg["train"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    seed = int(cfg["train"].get("seed", 42))
    warmup_epochs = int(cfg["train"].get("warmup_epochs", 3))
    patience = int(cfg["train"].get("patience", 5))
    weight_decay = float(cfg["train"].get("weight_decay", 1e-4))
    num_classes = int(cfg["train"].get("num_classes", 2))
    model_name = cfg["train"].get("model_name", "convnext_tiny")

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, class_names = get_dataloaders(cfg)

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=True)
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = cosine_with_warmup(
        optimizer, warmup_epochs=warmup_epochs, total_epochs=epochs
    )
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=torch.cuda.is_available())
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tensorboard"))

    best_loss = float("inf")
    patience_left = patience

    for epoch in range(epochs):
        model.train()
        train_loss_sum, train_correct, total = 0.0, 0, 0

        for imgs, labels in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{epochs} [train]"
        ):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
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
                val_loader, desc=f"Epoch {epoch + 1}/{epochs} [val]"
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

        fig = _confusion_matrix_figure(all_labels, all_preds, class_names)
        writer.add_figure("Confusion Matrix", fig, epoch)
        plt.close(fig)

        meta = {
            "epoch": epoch,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "classes": class_names,
        }

        save_checkpoint(model, out_dir, "last", meta)

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(model, out_dir, "best", meta)
            patience_left = patience
        else:
            patience_left -= 1

        if patience_left <= 0:
            break

    writer.close()
