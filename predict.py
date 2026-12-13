"""Command-line prediction for a trained skin-lesion model."""
import argparse
import torch
from PIL import Image

from dataset import make_transforms
from model import CLASS_NAMES, build_model


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classes = checkpoint.get("class_names", CLASS_NAMES)
    model = build_model(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes


def predict_image(image, model, classes, device):
    tensor = make_transforms(False)(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    return sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="artifacts/best_model.pt")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(args.checkpoint, device)
    with Image.open(args.image) as image:
        for label, score in predict_image(image, model, classes, device)[:3]:
            print(f"{label}: {score:.4f}")
    print("Educational output only — not a medical diagnosis.")


if __name__ == "__main__":
    main()
