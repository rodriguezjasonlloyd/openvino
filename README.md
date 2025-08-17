# OpenVino Image Classifier with XAI

A PyTorch-based image classifier for detecting PCOS vs normal images, with integrated Explainable AI (GradCAM) visualizations.

---

## Environment Setup

Create the environment using Conda or Mamba:

```bash
# Using conda
conda env create -f environment.yaml
conda activate openvino

# OR using mamba
mamba env create -f environment.yaml
mamba activate openvino
```

---

## Dataset Structure

```
data/
├── train/
│   ├── normal/
│   └── pcos/
└── test/
    ├── normal/
    └── pcos/
```

Images should be organized by class folders.

---

## Training

```bash
python -m scripts.train
```

**Configuration:**
Edit your `config.yaml` to adjust training parameters like epochs, batch size, learning rate, and model name.

- Outputs: `outputs/checkpoints/best.pt`, tensorboard logs, confusion matrices.
- Early stopping based on validation loss is implemented.

---

## Viewing TensorBoard

```bash
tensorboard --logdir outputs/tensorboard
```

Open [http://localhost:6006](http://localhost:6006) in your browser to inspect training/validation metrics, losses, and confusion matrices.

---

## Explain Predictions (XAI)

```bash
python -m scripts.explain <image_path> [--ckpt PATH] [--model MODEL_NAME] [--out OUT_DIR]
```

**Example:**

```bash
python -m scripts.explain data/test/pcos/713.jpg --ckpt outputs/checkpoints/best.pt --model convnext_tiny
```

- Generates GradCAM overlay images in the output directory.
- Prints predicted class, confidence, and raw logits.
- Default output directory: `outputs/explain`.
- ckpt and model args are optional
