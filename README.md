# Skin Lesion Classification (Research/Educational Project)

A reproducible deep-learning project that classifies dermoscopic images into the seven diagnostic categories in the HAM10000 dataset. It includes a training pipeline, evaluation metrics, a command-line predictor, and a Streamlit demo.

> **Medical safety:** This is an educational machine-learning demonstration, not a medical device. It cannot diagnose skin cancer, rule out cancer, or recommend treatment. Predictions can be wrong, especially on images unlike the training data. Anyone concerned about a skin lesion should consult a qualified dermatologist.

## What this project demonstrates
- Image classification with transfer learning (EfficientNet-B0 / ImageNet weights).
- Metadata-to-image validation and stratified train/validation/test splitting.
- Class-imbalance handling using weighted sampling.
- Reproducible training, early stopping, and best-checkpoint saving.
- Evaluation with accuracy, macro-F1, per-class precision/recall, confusion matrix, and classification report.
- Streamlit image-upload demo and CLI inference.

## Dataset

Use the HAM10000 ("Human Against Machine with 10000 training images") dataset. Obtain it from its original publication/project distribution or a reputable dataset host; comply with its license and terms. This repository does not redistribute the images.

Expected layout:
    data/
      HAM10000_metadata.csv
      HAM10000_images/
        ISIC_0024306.jpg

If the archive splits images across multiple folders, copy the JPG files into HAM10000_images or pass the actual directory using --image-dir.

The seven target labels are akiec, bcc, bkl, df, mel, nv, and vasc. HAM10000 is a curated dermoscopy dataset and is not representative of every skin tone, camera, body site, or real-world clinical setting.

## Setup

Python 3.10 or 3.11 is recommended.

    git clone https://github.com/deshmukhvrushali-oss/Skin-_Cancer_Classification.git
    cd Skin-_Cancer_Classification
    python -m venv .venv
    # Windows: .venv\Scripts\activate
    # macOS/Linux: source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Train

    python train.py --metadata data/HAM10000_metadata.csv --image-dir data/HAM10000_images --epochs 15 --batch-size 32

The first run downloads ImageNet EfficientNet-B0 weights through TorchVision. Training writes:
- artifacts/best_model.pt — best validation macro-F1 checkpoint.
- artifacts/metrics.json — test metrics and class names.
- artifacts/confusion_matrix.png — test confusion matrix.
- artifacts/classification_report.txt — per-class test metrics.

For limited hardware, try --batch-size 8 --epochs 5. A CUDA-enabled PyTorch installation can accelerate training.

## Evaluate / predict

Training automatically evaluates the held-out test split. For one image:

    python predict.py --image path/to/dermoscopic-image.jpg --checkpoint artifacts/best_model.pt

## Run the demo

    streamlit run app.py

The app requires a trained checkpoint at artifacts/best_model.pt. It displays model scores as probabilities, not clinical certainty.

## Project structure

    app.py                 # Streamlit upload demo
    dataset.py              # Dataset validation, transforms, data splits
    model.py                # EfficientNet-B0 model factory
    train.py                # Training + test evaluation
    predict.py              # CLI inference
    tests/test_dataset.py   # Dataset helper tests
    data/                   # Local dataset (not committed)
    artifacts/              # Generated model and metrics (not committed)
    requirements.txt

## Methodology and limitations
- Splits are stratified by diagnosis label. Related images from the same lesion can still create leakage; rigorous research should use lesion-grouped splitting and report that protocol.
- HAM10000 has substantial class imbalance; weighted sampling helps training but does not remove dataset bias.
- Validation/test metrics are dataset-specific and do not establish clinical performance.
- No external clinical validation, calibration, fairness audit, or prospective study is provided.
- The demo accepts dermoscopic images; ordinary phone photos may be out-of-distribution.

## Reproducibility
Set a seed with --seed. Record the dataset version, package versions, command, and hardware details with any reported experiment. Do not present a metric unless it was produced by running the pipeline on a held-out test set.

## License and attribution
Code is provided under the repository's Apache-2.0 license. HAM10000 is a separately licensed dataset; follow its original terms and cite its publication when using it. EfficientNet is provided by TorchVision.

## Author
**Vrushali Deshmukh** — BE Artificial Intelligence & Machine Learning
