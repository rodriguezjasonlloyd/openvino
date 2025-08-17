import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image
from torchcam.methods import GradCAM
from torchcam.utils import overlay_mask
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

from model.train import build_model


def load_model(ckpt, model_name, device):
    data = torch.load(ckpt, map_location=device)
    classes = data.get("meta", {}).get("classes", None)
    num_classes = (
        len(classes) if classes else data.get("meta", {}).get("num_classes", 2)
    )
    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(data.get("state_dict", data))
    return model.to(device).eval(), classes or [str(i) for i in range(num_classes)]


def preprocess(path, size=224):
    img = Image.open(path).convert("RGB")
    tf = transforms.Compose(
        [
            transforms.Resize(int(size * 1.14)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tensor = tf(img).unsqueeze(0)

    return img, tensor


def explain(img_path, ckpt, model_name, out_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(ckpt, model_name, device)
    pil, x = preprocess(img_path)
    x = x.to(device)

    # last conv layer of ConvNeXt (works for timm convnext_tiny)
    layer = model.stages[-1].blocks[-1].conv_dw
    cam = GradCAM(model, target_layer=layer)

    out = model(x)
    probs = F.softmax(out, 1)
    idx = int(probs.argmax())
    cams = cam(idx, out)[0].squeeze().cpu()
    cams = (cams - cams.min()) / (cams.max() - cams.min() + 1e-8)
    mask = to_pil_image(cams)

    overlay = overlay_mask(pil, mask, alpha=0.5)
    os.makedirs(out_dir, exist_ok=True)
    fname = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(out_dir, f"{fname}_{classes[idx]}_{probs[0, idx]:.2f}.png")
    overlay.save(out_path)
    print(f"→ {out_path} | {classes[idx]} ({probs[0, idx]:.2%})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--ckpt", default="outputs/checkpoints/best.pt")
    p.add_argument("--model", default="convnext_tiny")
    p.add_argument("--out", default="outputs/explain")
    a = p.parse_args()
    explain(a.image, a.ckpt, a.model, a.out)


if __name__ == "__main__":
    main()
