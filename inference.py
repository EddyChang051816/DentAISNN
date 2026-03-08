"""
Inference script — classify a single dental radiograph or a directory of images.

Usage:
    python inference.py --image path/to/image.jpg --checkpoint outputs/best_dental_snn.pth
    python inference.py --image_dir path/to/folder/ --checkpoint outputs/best_dental_snn.pth
"""

import argparse
import os
from pathlib import Path

import torch
from torchvision import transforms
from PIL import Image

from models import DentalSNN


TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_model(checkpoint: str, num_classes: int, device: torch.device):
    model = DentalSNN(num_classes=num_classes).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict(model, image_path: str, class_names: list, device: torch.device):
    img = Image.open(image_path).convert("RGB")
    x = TRANSFORM(img).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze()
    idx = probs.argmax().item()
    return class_names[idx], probs[idx].item(), probs.cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default=None, help="Single image path")
    p.add_argument("--image_dir", type=str, default=None, help="Directory of images")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--class_names", nargs="+",
                   default=["Class0", "Class1", "Class2", "Class3"],
                   help="Ordered class names matching training folder order")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, len(args.class_names), device)

    paths = []
    if args.image:
        paths.append(args.image)
    elif args.image_dir:
        paths = sorted(
            str(p) for p in Path(args.image_dir).iterdir()
            if p.suffix.lower() in IMAGE_EXTS
        )
    else:
        raise ValueError("Provide --image or --image_dir")

    print(f"Running inference on {len(paths)} image(s) ...\n")
    for p in paths:
        label, conf, probs = predict(model, p, args.class_names, device)
        print(f"  {os.path.basename(p):30s}  →  {label}  ({conf:.2%})")
        for name, prob in zip(args.class_names, probs):
            print(f"      {name}: {prob:.4f}")
        print()


if __name__ == "__main__":
    main()
