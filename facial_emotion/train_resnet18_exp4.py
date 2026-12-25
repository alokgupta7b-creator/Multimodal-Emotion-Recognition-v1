
"""
EXPERIMENT 4 - RESNET18 FACIAL EMOTION TRAINING

- ResNet18 trained from scratch
- Seven MELD emotion classes
- Video-level train/validation split
- Class-balanced WeightedRandomSampler
- Video-level majority-vote evaluation
- Saves best accuracy, best macro-F1, and latest checkpoints

This script does not use the test split.
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score


CLASS_NAMES = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FacialDataset(Dataset):

    def __init__(self, crops, labels, indices, training=False):
        self.crops = crops
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

        if training:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(8),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.10
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        crop_index = int(self.indices[position])

        image = self.crops[crop_index]
        label = int(self.labels[crop_index])

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        image = Image.fromarray(image).convert("RGB")
        image = self.transform(image)

        return image, label, crop_index


def build_model(num_classes):
    model = models.resnet18(weights=None)

    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes)
    )

    return model


def evaluate_video_level(
    model,
    loader,
    video_ids,
    device,
    num_classes
):
    model.eval()

    all_predictions = []
    all_labels = []
    all_video_ids = []

    with torch.no_grad():

        for images, labels, crop_indices in loader:

            images = images.to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)

            predictions = outputs.argmax(dim=1).cpu().numpy()

            labels = labels.numpy()
            crop_indices = crop_indices.numpy()

            all_predictions.extend(predictions.tolist())
            all_labels.extend(labels.tolist())
            all_video_ids.extend(
                video_ids[crop_indices].tolist()
            )

    video_predictions = {}
    video_labels = {}

    for video_id, prediction, label in zip(
        all_video_ids,
        all_predictions,
        all_labels
    ):
        video_id = str(video_id)

        video_predictions.setdefault(video_id, []).append(
            int(prediction)
        )

        video_labels.setdefault(video_id, []).append(
            int(label)
        )

    final_predictions = []
    final_labels = []

    for video_id in video_predictions:

        predictions = np.asarray(
            video_predictions[video_id],
            dtype=np.int64
        )

        labels = np.asarray(
            video_labels[video_id],
            dtype=np.int64
        )

        predicted_class = np.bincount(
            predictions,
            minlength=num_classes
        ).argmax()

        # All crops from a video should have the same emotion label.
        true_class = np.bincount(
            labels,
            minlength=num_classes
        ).argmax()

        final_predictions.append(predicted_class)
        final_labels.append(true_class)

    video_accuracy = accuracy_score(
        final_labels,
        final_predictions
    )

    video_macro_f1 = f1_score(
        final_labels,
        final_predictions,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0
    )

    return video_accuracy, video_macro_f1


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to facial_train_combined.npz"
    )

    parser.add_argument(
        "--split",
        type=str,
        required=True,
        help="Path to video_level_split.npz"
    )

    parser.add_argument(
        "--out",
        type=str,
        default="models/facial_emotion/exp4"
    )

    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("EXPERIMENT 4 - RESNET18 FACIAL EMOTION TRAINING")
    print("=" * 60)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    data_path = Path(args.data)
    split_path = Path(args.split)
    output_dir = Path(args.out)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    latest_path = output_dir / "latest_checkpoint.pth"

    if latest_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {latest_path}\n"
            "Choose a new output folder to avoid overwriting."
        )

    print("\nLoading combined dataset...")

    with np.load(data_path, allow_pickle=False) as data:
        crops = data["crops"]
        labels = data["labels"].astype(np.int64)
        video_ids = data["video_ids"].astype(str)

        if "class_names" in data:
            saved_class_names = data["class_names"].astype(str).tolist()
            print("Dataset classes:", saved_class_names)

    print("Crops:", len(crops))
    print("Labels:", len(labels))
    print("Videos:", len(np.unique(video_ids)))

    if len(crops) != len(labels) or len(labels) != len(video_ids):
        raise ValueError(
            "Crops, labels, and video_ids have different lengths."
        )

    num_classes = len(CLASS_NAMES)

    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError("Labels contain invalid class indices.")

    print("\nLoading video-level split...")

    with np.load(split_path, allow_pickle=False) as split:
        train_indices = split["train_indices"].astype(np.int64)
        val_indices = split["val_indices"].astype(np.int64)

    if (
        len(train_indices) == 0
        or len(val_indices) == 0
    ):
        raise ValueError("Train or validation split is empty.")

    if (
        train_indices.min() < 0
        or val_indices.min() < 0
        or train_indices.max() >= len(crops)
        or val_indices.max() >= len(crops)
    ):
        raise ValueError("Split contains invalid crop indices.")

    train_video_set = set(video_ids[train_indices])
    val_video_set = set(video_ids[val_indices])

    overlap = train_video_set.intersection(val_video_set)

    if overlap:
        raise ValueError(
            f"Video leakage detected: {len(overlap)} overlapping videos."
        )

    print("Training crops:", len(train_indices))
    print("Validation crops:", len(val_indices))
    print("Training videos:", len(train_video_set))
    print("Validation videos:", len(val_video_set))
    print("Video leakage check: PASSED")

    train_labels = labels[train_indices]

    class_counts = np.bincount(
        train_labels,
        minlength=num_classes
    )

    print("\nTraining class counts:")

    for class_name, count in zip(CLASS_NAMES, class_counts):
        print(f"{class_name:12s}: {count}")

    if np.any(class_counts == 0):
        raise ValueError(
            "At least one class is missing from the training split."
        )

    class_weights = class_counts.astype(np.float64) ** (-0.35)

    sample_weights = class_weights[train_labels]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(train_indices),
        replacement=True
    )

    train_dataset = FacialDataset(
        crops,
        labels,
        train_indices,
        training=True
    )

    val_dataset = FacialDataset(
        crops,
        labels,
        val_indices,
        training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    print("\nBuilding ResNet18 from scratch...")

    model = build_model(num_classes).to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.03
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.02
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    best_accuracy = -1.0
    best_macro_f1 = -1.0
    early_stop_counter = 0

    best_accuracy_path = output_dir / "best_video_accuracy.pth"
    best_f1_path = output_dir / "best_video_macro_f1.pth"

    print("\nStarting training...")
    print("Maximum epochs:", args.epochs)

    for epoch in range(1, args.epochs + 1):

        start_time = time.time()

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, batch_labels, _ in train_loader:

            images = images.to(device, non_blocking=True)
            batch_labels = batch_labels.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, batch_labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == batch_labels
            ).sum().item()

            total += batch_labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)

        video_accuracy, video_macro_f1 = evaluate_video_level(
            model,
            val_loader,
            video_ids,
            device,
            num_classes
        )

        scheduler.step(video_macro_f1)

        elapsed = time.time() - start_time

        print("\n" + "-" * 60)
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"Train loss:       {train_loss:.4f}")
        print(f"Train crop acc:   {train_accuracy:.4f}")
        print(f"Validation video accuracy: {video_accuracy:.4f}")
        print(f"Validation video macro-F1: {video_macro_f1:.4f}")
        print(f"Learning rate:    {optimizer.param_groups[0]['lr']:.8f}")
        print(f"Time:             {elapsed:.1f} seconds")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "video_accuracy": video_accuracy,
            "video_macro_f1": video_macro_f1,
            "class_names": CLASS_NAMES,
            "best_accuracy": max(best_accuracy, video_accuracy),
            "best_macro_f1": max(best_macro_f1, video_macro_f1),
            "seed": args.seed,
        }

        if video_accuracy > best_accuracy:
            best_accuracy = video_accuracy

            torch.save(
                checkpoint,
                best_accuracy_path
            )

            print("Saved best video-accuracy checkpoint.")

        if video_macro_f1 > best_macro_f1:
            best_macro_f1 = video_macro_f1
            early_stop_counter = 0

            torch.save(
                checkpoint,
                best_f1_path
            )

            print("Saved best video macro-F1 checkpoint.")

        else:
            early_stop_counter += 1

        checkpoint["best_accuracy"] = best_accuracy
        checkpoint["best_macro_f1"] = best_macro_f1

        torch.save(
            checkpoint,
            latest_path
        )

        print(
            f"Best accuracy: {best_accuracy:.4f} | "
            f"Best macro-F1: {best_macro_f1:.4f}"
        )

        if early_stop_counter >= args.patience:
            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 60)
    print("EXPERIMENT 4 TRAINING FINISHED")
    print("=" * 60)
    print(f"Best video accuracy: {best_accuracy:.4f}")
    print(f"Best video macro-F1: {best_macro_f1:.4f}")
    print("Checkpoints saved in:", output_dir)


if __name__ == "__main__":
    main()
