"""Dataset loading, validation and deterministic stratified splitting."""
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_SIZE = 224


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_transforms(train: bool):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])


def prepare_metadata(metadata_path, image_dir):
    """Return valid rows with image_path and integer label columns."""
    metadata_path, image_dir = Path(metadata_path), Path(image_dir)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    frame = pd.read_csv(metadata_path)
    required = {"image_id", "dx"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")

    frame = frame[frame["dx"].isin(CLASS_NAMES)].copy()
    frame["image_path"] = frame["image_id"].astype(str).map(
        lambda image_id: str(image_dir / f"{image_id}.jpg")
    )
    frame = frame[frame["image_path"].map(lambda p: Path(p).is_file())].copy()
    if frame.empty:
        raise ValueError("No matching JPG images found. Check --image-dir and image_id filenames.")
    frame["label"] = frame["dx"].map({name: i for i, name in enumerate(CLASS_NAMES)}).astype(int)
    return frame.reset_index(drop=True)


def stratified_splits(frame, seed=42):
    """Create train/validation/test partitions with class stratification."""
    counts = frame["label"].value_counts()
    if len(counts) < 2 or counts.min() < 3:
        raise ValueError("Each represented class needs at least 3 images for stratified splitting.")
    train_val, test = train_test_split(
        frame, test_size=0.15, random_state=seed, stratify=frame["label"]
    )
    train, val = train_test_split(
        train_val, test_size=0.1765, random_state=seed, stratify=train_val["label"]
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class SkinLesionDataset(Dataset):
    def __init__(self, frame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(row["label"])
