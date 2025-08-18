# OpenVINO Image Classifier with XAI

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

**To update the environment** (e.g., after modifying `environment.yaml`):

```bash
# Using conda
conda env update -f environment.yaml --prune

# OR using mamba
mamba env update -f environment.yaml --prune
```

> The `--prune` flag removes dependencies no longer required from the environment.

---

## Training

```bash
python -m scripts.train
```

**Configuration:**
Edit `config.yaml` to adjust training parameters such as epochs, batch size, learning rate, and model name.

- Outputs: `outputs/best_model.pt`, checkpoints, TensorBoard logs, confusion matrices.
- Early stopping based on validation loss is implemented.

---

## Viewing TensorBoard

```bash
tensorboard --logdir outputs/tensorboard
```

Open [http://localhost:6006](http://localhost:6006) in your browser to inspect training/validation metrics, losses, and confusion matrices.

---

## Exploratory Data Analysis (EDA)

```bash
python -m scripts.eda
```

- Prints dataset statistics (classes, batches).
- Saves a visualization of a sample batch to `outputs/sample_batch.png`.

---

## Explain Predictions (XAI)

```bash
python -m scripts.explain <image_path>
```

- Generates GradCAM overlay images highlighting class-relevant regions.
- Saves results to `outputs/`.
- Prints predicted class and confidence.

---

## Benchmark PyTorch vs OpenVINO

```bash
python -m scripts.compare
```

- Benchmarks inference speed of the PyTorch model vs the converted OpenVINO model.
- Reports average inference time in milliseconds.
