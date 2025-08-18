import os
import time

import numpy as np
import openvino as ov
import timm
import torch

from model.config import OUTPUT_DIR, load_cfg
from model.data import get_class_names


def benchmark_pytorch(
    model: torch.nn.Module, example: torch.Tensor, device: torch.device, runs: int = 50
):
    model.eval()
    example = example.to(device)

    with torch.no_grad():
        for _ in range(5):
            _ = model(example)

    start = time.time()

    with torch.no_grad():
        for _ in range(runs):
            _ = model(example)
    end = time.time()

    return (end - start) / runs


def benchmark_openvino(compiled_model, example: np.ndarray, runs: int = 50):
    for _ in range(5):
        _ = compiled_model({0: example})

    start = time.time()

    for _ in range(runs):
        _ = compiled_model({0: example})
    end = time.time()

    return (end - start) / runs


def main():
    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = os.path.join(OUTPUT_DIR, "best_model.pt")
    state = torch.load(ckpt_path, device)
    model = timm.create_model(cfg.model.name, num_classes=len(get_class_names()))
    model.load_state_dict(state["state_dict"])
    model.to(device)

    core = ov.Core()
    ov_path = os.path.join(OUTPUT_DIR, "best_model_ov.xml")
    compiled_model = core.compile_model(ov_path, "CPU")

    example = torch.randn(1, 3, cfg.data.img_size, cfg.data.img_size)

    pt_time = benchmark_pytorch(model, example, device)
    ov_time = benchmark_openvino(compiled_model, example.numpy())

    print(f"PyTorch Model Inference Time: {pt_time * 1000:.2f} ms")
    print(f"OpenVINO Converted Model Inference Time: {ov_time * 1000:.2f} ms")


if __name__ == "__main__":
    main()
