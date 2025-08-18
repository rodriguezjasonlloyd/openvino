import os
from dataclasses import dataclass
from typing import Optional

import yaml

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


@dataclass
class DataConfig:
    root: str
    img_size: int
    num_workers: int = 4
    augment: bool = False
    samples: Optional[int] = None
    val_split: float = 0.2


@dataclass
class TrainConfig:
    batch_size: int
    seed: int = 42
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    patience: int = 5


@dataclass
class ModelConfig:
    name: str
    pretrained: bool = True


@dataclass
class Config:
    data: DataConfig
    train: TrainConfig
    model: ModelConfig


def load_cfg(path: str = "config.yaml") -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    if "data" not in raw:
        raise KeyError("Missing required section: data")
    if "train" not in raw:
        raise KeyError("Missing required section: train")
    if "model" not in raw:
        raise KeyError("Missing required section: model")

    data = DataConfig(**raw["data"])
    train = TrainConfig(**raw["train"])
    model = ModelConfig(**raw["model"])

    return Config(data, train, model)
