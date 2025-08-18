import os

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchcam.methods import GradCAM
from torchvision import transforms

from model.config import OUTPUT_DIR, load_cfg
from model.data import get_class_names


def explain(img_path):
    cfg = load_cfg()

    class_names = get_class_names()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(os.path.join(OUTPUT_DIR, "best_model.pt"), device)

    model = timm.create_model(
        cfg.model.name, cfg.model.pretrained, num_classes=len(class_names)
    )
    model.load_state_dict(data.get("state_dict", data))
    model.to(device)
    model.eval()

    img = Image.open(img_path).convert("RGB")

    image_transforms = transforms.Compose(
        [
            transforms.Resize(int(cfg.data.img_size * 1.14)),
            transforms.CenterCrop(cfg.data.img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    tensor = image_transforms(img).unsqueeze(0).to(device)
    tensor.requires_grad_()

    layer = next(
        m for m in reversed(list(model.modules())) if isinstance(m, torch.nn.Conv2d)
    )

    cam_extractor = GradCAM(model, layer)

    output = model(tensor)
    probs = F.softmax(output, dim=1)
    pred_class = probs.argmax(dim=1).item()

    activation_maps = cam_extractor(pred_class, output)
    activation_map = activation_maps[0].squeeze().cpu().numpy()

    activation_map = np.maximum(activation_map, 0)
    activation_map = activation_map / activation_map.max()
    activation_map = np.uint8(255 * activation_map)

    img_size = cfg.data.img_size
    heatmap = cv2.resize(activation_map, (img_size, img_size))

    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    original_resized = img.resize((img_size, img_size))
    original_array = np.array(original_resized)

    superimposed = heatmap_colored * 0.4 + original_array * 0.6
    superimposed = superimposed.astype(np.uint8)

    result = Image.fromarray(superimposed)

    print(len(class_names), pred_class)
    out_path = os.path.join(
        OUTPUT_DIR,
        f"{os.path.splitext(os.path.basename(img_path))[0]}_{class_names[pred_class]}_{probs[0, pred_class]:.2f}.png",
    )
    result.save(out_path)

    cam_extractor.remove_hooks()

    print(f"Predicted: {class_names[pred_class]} ({probs[0, pred_class]:.2%})")
    print(f"Saved to: {out_path}")
