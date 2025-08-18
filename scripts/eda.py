import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from model.config import OUTPUT_DIR
from model.data import get_class_names, get_dataloaders


def main() -> None:
    train_loader, val_loader = get_dataloaders()
    class_names = get_class_names()

    print("\n--- Dataset Info ---")
    print(f"Classes: {len(class_names)}")
    print(f"Class names: {class_names}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    images, labels = next(iter(train_loader))
    print("\n--- Batch Info ---")
    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")
    print("Labels in batch:", [class_names[i] for i in labels[:2].tolist()])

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
