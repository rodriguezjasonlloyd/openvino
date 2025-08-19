from collections import Counter

import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from model.config import OUTPUT_DIR
from model.data import get_class_names, get_dataloaders


def unwrap_dataset(ds):
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    return ds


def main() -> None:
    train_loader, val_loader = get_dataloaders()
    class_names = get_class_names()

    print("\n--- Dataset Info ---")
    print(f"Classes: {len(class_names)}")
    print(f"Class names: {class_names}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    base_train = unwrap_dataset(train_loader.dataset)
    base_val = unwrap_dataset(val_loader.dataset)

    train_labels = [base_train.samples[i][1] for i in train_loader.dataset.indices]
    val_labels = [base_val.samples[i][1] for i in val_loader.dataset.indices]

    train_counts = Counter(train_labels)
    val_counts = Counter(val_labels)

    print("\nTraining images per class:")

    total_train = 0

    for i, cls in enumerate(class_names):
        cnt = train_counts.get(i, 0)
        total_train += cnt
        print(f"  {cls}: {cnt}")

    print(f"Total training images: {total_train}")

    print("\nValidation images per class:")

    total_val = 0

    for i, cls in enumerate(class_names):
        cnt = val_counts.get(i, 0)
        total_val += cnt
        print(f"  {cls}: {cnt}")

    print(f"Total validation images: {total_val}")

    print(f"\nOverall total images: {total_train + total_val}")

    images, labels = next(iter(train_loader))
    print("\n--- Batch Info ---")
    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")

    grid = make_grid(images[:16], nrow=4, normalize=True, scale_each=True)
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.title("Sample Batch")
    plt.axis("off")

    out_path = f"{OUTPUT_DIR}/sample_batch.png"

    plt.savefig(out_path)
    print(f"Saved sample batch to {out_path}")

    try:
        plt.show()
    except Exception as e:
        print(f"Skipping interactive display (reason: {e})")


if __name__ == "__main__":
    main()
