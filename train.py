"""Train and evaluate an EfficientNet-B0 HAM10000 classifier."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dataset import (CLASS_NAMES, SkinLesionDataset, make_transforms,
                     prepare_metadata, seed_everything, stratified_splits)
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="data/HAM10000_metadata.csv")
    parser.add_argument("--image-dir", default="data/HAM10000_images")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=4)
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    losses, targets, predictions = [], [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
            targets.extend(labels.detach().cpu().tolist())
    return float(np.mean(losses)), f1_score(targets, predictions, average="macro", zero_division=0)


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive integers.")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = prepare_metadata(args.metadata, args.image_dir)
    train_frame, val_frame, test_frame = stratified_splits(frame, args.seed)

    train_ds = SkinLesionDataset(train_frame, make_transforms(True))
    val_ds = SkinLesionDataset(val_frame, make_transforms(False))
    test_ds = SkinLesionDataset(test_frame, make_transforms(False))
    counts = train_frame["label"].value_counts().to_dict()
    sample_weights = [1.0 / counts[label] for label in train_frame["label"]]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    model = build_model(pretrained=True).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)
    best_f1, stale_epochs = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_f1 = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_f1 = run_epoch(model, val_loader, criterion, None, device, False)
        scheduler.step(val_f1)
        print(f"Epoch {epoch}/{args.epochs} | train loss={train_loss:.4f} macro-F1={train_f1:.4f} "
              f"| val loss={val_loss:.4f} macro-F1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, stale_epochs = val_f1, 0
            torch.save({"state_dict": model.state_dict(), "class_names": CLASS_NAMES,
                        "image_size": 224, "seed": args.seed}, artifacts / "best_model.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Early stopping: validation macro-F1 did not improve.")
                break

    checkpoint = torch.load(artifacts / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    all_targets, all_predictions = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Test"):
            logits = model(images.to(device))
            all_predictions.extend(logits.argmax(1).cpu().tolist())
            all_targets.extend(labels.tolist())

    accuracy = accuracy_score(all_targets, all_predictions)
    macro_f1 = f1_score(all_targets, all_predictions, average="macro", zero_division=0)
    report = classification_report(all_targets, all_predictions, labels=list(range(len(CLASS_NAMES))),
                                   target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(all_targets, all_predictions, labels=list(range(len(CLASS_NAMES))))
    (artifacts / "classification_report.txt").write_text(
        classification_report(all_targets, all_predictions, labels=list(range(len(CLASS_NAMES))),
                              target_names=CLASS_NAMES, zero_division=0), encoding="utf-8")
    with (artifacts / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump({"test_accuracy": accuracy, "test_macro_f1": macro_f1,
                   "classification_report": report, "class_names": CLASS_NAMES,
                   "test_samples": len(test_frame)}, file, indent=2)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix)
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted label", ylabel="True label", title="HAM10000 test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(artifacts / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(f"Test accuracy: {accuracy:.4f} | Test macro-F1: {macro_f1:.4f}")
    print(f"Saved artifacts to {artifacts.resolve()}")


if __name__ == "__main__":
    main()
