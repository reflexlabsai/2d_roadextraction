import argparse
import random
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader

from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# ARGUMENTS
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--accumulation", type=int, default=4)
parser.add_argument("--lr", type=float, default=6e-5)
parser.add_argument("--workers", type=int, default=2)
parser.add_argument("--resume", action="store_true")

args = parser.parse_args()


# =====================================================
# CONFIGURATION
# =====================================================

DATASET = Path("dataset/ottawa")

MODEL_NAME = (
    "nvidia/segformer-b2-finetuned-ade-512-512"
)

SAVE_DIR = Path("models/ottawa-segformer-b2")

OUTPUT_DIR = Path("outputs/ottawa")

CHECKPOINT = SAVE_DIR / "training_checkpoint.pt"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if USE_AMP:
    torch.cuda.manual_seed_all(42)

print("=" * 60)
print("OTTAWA ROAD SEGMENTATION TRAINING")
print("=" * 60)

print("Device:", DEVICE)

if USE_AMP:

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0)
            .total_memory / 1024**3,
            2
        ),
        "GB"
    )

print("Epochs:", args.epochs)
print("Batch size:", args.batch_size)
print("Accumulation:", args.accumulation)
print("Learning rate:", args.lr)

print(
    "Effective batch size:",
    args.batch_size * args.accumulation
)


# =====================================================
# IMAGE PROCESSOR
# =====================================================

processor = SegformerImageProcessor.from_pretrained(
    MODEL_NAME,

    do_reduce_labels=False,

    size={
        "height": 512,
        "width": 512
    }
)


# =====================================================
# DATASET
# =====================================================

class OttawaDataset(Dataset):

    def __init__(self, split):

        self.split = split

        self.base = DATASET / split

        self.images = sorted(
            (self.base / "images").glob("*.png")
        )

        if not self.images:

            raise RuntimeError(
                f"No images found in {self.base}"
            )

        for image_path in self.images:

            mask_path = (
                self.base / "masks" / image_path.name
            )

            if not mask_path.exists():

                raise FileNotFoundError(mask_path)

        print(
            f"{split}: {len(self.images)} images"
        )

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        path = self.images[index]

        image = Image.open(path).convert("RGB")

        mask = Image.open(
            self.base / "masks" / path.name
        ).convert("L")

        mask_array = np.array(mask)

        if not set(
            np.unique(mask_array)
        ).issubset({0, 1}):

            raise ValueError(
                f"Invalid road mask: {path.name}"
            )

        edge_path = (
            self.base / "edges" / path.name
        )

        if edge_path.exists():

            edge = Image.open(
                edge_path
            ).convert("L")

            edge = Image.fromarray(
                (
                    np.array(edge) > 0
                ).astype(np.uint8)
            )

        else:

            boundary = cv2.morphologyEx(

                mask_array,

                cv2.MORPH_GRADIENT,

                np.ones((3, 3), np.uint8)

            )

            edge = Image.fromarray(boundary)

        # ---------------------------------------------
        # DATA AUGMENTATION
        # ---------------------------------------------

        if self.split == "train":

            if random.random() < 0.5:

                image = image.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )

                mask = mask.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )

                edge = edge.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )

            if random.random() < 0.5:

                image = image.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )

                mask = mask.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )

                edge = edge.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )

            angle = random.choice(
                [0, 90, 180, 270]
            )

            image = image.rotate(angle)

            mask = mask.rotate(angle)

            edge = edge.rotate(angle)

        # ---------------------------------------------
        # PREPROCESSING
        # ---------------------------------------------

        encoded = processor(

            images=image,

            segmentation_maps=mask,

            return_tensors="pt"

        )

        edges = np.array(
            edge,
            dtype=np.uint8
        )

        # Expand edge pixels to emphasize boundaries.

        edges = cv2.dilate(

            edges,

            np.ones((5, 5), np.uint8)

        )

        return {

            "pixel_values":
                encoded["pixel_values"][0],

            "labels":
                encoded["labels"][0].long(),

            "edges":
                torch.from_numpy(edges).float()

        }


# =====================================================
# DATA LOADERS
# =====================================================

train_dataset = OttawaDataset("train")

val_dataset = OttawaDataset("val")

test_dataset = OttawaDataset("test")


train_loader = DataLoader(

    train_dataset,

    batch_size=args.batch_size,

    shuffle=True,

    num_workers=args.workers,

    pin_memory=USE_AMP

)


val_loader = DataLoader(

    val_dataset,

    batch_size=args.batch_size,

    shuffle=False,

    num_workers=args.workers,

    pin_memory=USE_AMP

)


test_loader = DataLoader(

    test_dataset,

    batch_size=args.batch_size,

    shuffle=False,

    num_workers=args.workers,

    pin_memory=USE_AMP

)


# =====================================================
# LOAD PRETRAINED MODEL
# =====================================================

print("\nLoading pretrained SegFormer-B2...")


model = SegformerForSemanticSegmentation.from_pretrained(

    MODEL_NAME,

    num_labels=2,

    id2label={
        0: "background",
        1: "road"
    },

    label2id={
        "background": 0,
        "road": 1
    },

    ignore_mismatched_sizes=True

).to(DEVICE)


# =====================================================
# OPTIMIZER AND SCHEDULER
# =====================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=args.lr,

    weight_decay=0.01

)


scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

    optimizer,

    T_max=args.epochs

)


scaler = torch.amp.GradScaler(

    "cuda",

    enabled=USE_AMP

)


# =====================================================
# BOUNDARY-AWARE LOSS
# =====================================================

def combined_loss(logits, labels, edges):

    logits = logits.float()

    # Pixel-level cross entropy.

    ce = F.cross_entropy(

        logits,

        labels,

        reduction="none"

    )

    # Boundary pixels receive three times the weight.

    weights = 1.0 + 2.0 * edges

    ce_loss = (

        ce * weights

    ).sum() / weights.sum()

    # Road Dice loss.

    probabilities = torch.softmax(

        logits,

        dim=1

    )[:, 1]

    targets = (
        labels == 1
    ).float()

    intersection = (

        probabilities * targets

    ).sum()

    dice = (

        2 * intersection + 1e-6

    ) / (

        probabilities.sum()

        + targets.sum()

        + 1e-6

    )

    dice_loss = 1 - dice

    return (

        0.5 * ce_loss

        + 0.5 * dice_loss

    )


# =====================================================
# EVALUATION METRICS
# =====================================================

def evaluate(loader):

    model.eval()

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    with torch.inference_mode():

        for batch in tqdm(

            loader,

            desc="Evaluating",

            leave=False

        ):

            images = batch[
                "pixel_values"
            ].to(DEVICE)

            labels = batch[
                "labels"
            ].to(DEVICE)

            logits = model(

                pixel_values=images

            ).logits

            logits = F.interpolate(

                logits,

                size=labels.shape[-2:],

                mode="bilinear",

                align_corners=False

            )

            pred = logits.argmax(dim=1)

            tp += (

                (pred == 1) & (labels == 1)

            ).sum().item()

            fp += (

                (pred == 1) & (labels == 0)

            ).sum().item()

            fn += (

                (pred == 0) & (labels == 1)

            ).sum().item()

            tn += (

                (pred == 0) & (labels == 0)

            ).sum().item()

    if tp + fn == 0:

        raise RuntimeError(
            "Evaluation dataset contains no road pixels"
        )

    return {

        "iou":
            tp / max(tp + fp + fn, 1),

        "dice":
            2 * tp / max(
                2 * tp + fp + fn, 1
            ),

        "precision":
            tp / max(tp + fp, 1),

        "recall":
            tp / max(tp + fn, 1),

        "accuracy":
            (tp + tn) / max(
                tp + tn + fp + fn, 1
            )

    }


# =====================================================
# CHECKPOINT RESUMING
# =====================================================

start_epoch = 0

best_iou = -1.0

history = []


if args.resume:

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            CHECKPOINT
        )

    print("\nResuming previous training...")

    checkpoint = torch.load(

        CHECKPOINT,

        map_location="cpu",

        weights_only=True

    )

    model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler"]
    )

    scaler.load_state_dict(
        checkpoint["scaler"]
    )

    start_epoch = checkpoint["epoch"]

    best_iou = checkpoint["best_iou"]

    history = checkpoint["history"]

    print("Resuming from epoch:", start_epoch + 1)


# =====================================================
# TRAINING LOOP
# =====================================================

print("\nStarting training...")


for epoch in range(start_epoch, args.epochs):

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    total_loss = 0.0

    progress = tqdm(

        train_loader,

        desc=f"Epoch {epoch+1}/{args.epochs}"

    )

    for step, batch in enumerate(progress):

        images = batch[
            "pixel_values"
        ].to(DEVICE)

        labels = batch[
            "labels"
        ].to(DEVICE)

        edges = batch[
            "edges"
        ].to(DEVICE)

        group_start = (

            step // args.accumulation

        ) * args.accumulation

        group_size = min(

            args.accumulation,

            len(train_loader) - group_start

        )

        # ---------------------------------------------
        # MIXED PRECISION
        # ---------------------------------------------

        with torch.autocast(

            device_type=DEVICE.type,

            dtype=torch.float16,

            enabled=USE_AMP

        ):

            logits = model(

                pixel_values=images

            ).logits

            logits = F.interpolate(

                logits,

                size=labels.shape[-2:],

                mode="bilinear",

                align_corners=False

            )

            loss = combined_loss(

                logits,

                labels,

                edges

            )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss detected"
            )

        scaler.scale(

            loss / group_size

        ).backward()

        # ---------------------------------------------
        # GRADIENT ACCUMULATION
        # ---------------------------------------------

        if (

            (step + 1) % args.accumulation == 0

            or

            step + 1 == len(train_loader)

        ):

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=1.0

            )

            scaler.step(optimizer)

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

        total_loss += loss.item()

        progress.set_postfix(

            loss=f"{loss.item():.4f}"

        )

    scheduler.step()

    average_loss = (

        total_loss / len(train_loader)

    )

    # ---------------------------------------------
    # VALIDATION
    # ---------------------------------------------

    metrics = evaluate(val_loader)

    history.append({

        "epoch": epoch + 1,

        "loss": average_loss,

        **metrics

    })

    print("\n" + "=" * 50)

    print("Epoch:", epoch + 1)

    print(f"Loss: {average_loss:.4f}")

    print(
        f"Road IoU: "
        f"{metrics['iou'] * 100:.2f}%"
    )

    print(
        f"Dice: "
        f"{metrics['dice'] * 100:.2f}%"
    )

    print(
        f"Precision: "
        f"{metrics['precision'] * 100:.2f}%"
    )

    print(
        f"Recall: "
        f"{metrics['recall'] * 100:.2f}%"
    )

    print(
        f"Pixel accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    # ---------------------------------------------
    # SAVE BEST MODEL
    # ---------------------------------------------

    if metrics["iou"] > best_iou:

        best_iou = metrics["iou"]

        model.save_pretrained(SAVE_DIR)

        processor.save_pretrained(SAVE_DIR)

        print("Best model saved")

    # ---------------------------------------------
    # SAVE RESUMABLE CHECKPOINT
    # ---------------------------------------------

    torch.save({

        "epoch": epoch + 1,

        "model": model.state_dict(),

        "optimizer": optimizer.state_dict(),

        "scheduler": scheduler.state_dict(),

        "scaler": scaler.state_dict(),

        "best_iou": best_iou,

        "history": history

    }, CHECKPOINT)

    with open(

        OUTPUT_DIR / "training_history.json",

        "w"

    ) as f:

        json.dump(history, f, indent=4)

    print("=" * 50)


# =====================================================
# TRAINING GRAPHS
# =====================================================

if history:

    epochs = [
        h["epoch"] for h in history
    ]

    losses = [
        h["loss"] for h in history
    ]

    ious = [
        h["iou"] for h in history
    ]

    dices = [
        h["dice"] for h in history
    ]

    fig, ax = plt.subplots(

        1, 3,

        figsize=(18, 5)

    )

    ax[0].plot(epochs, losses)

    ax[0].set_title("Training Loss")

    ax[1].plot(epochs, ious)

    ax[1].set_title("Validation Road IoU")

    ax[2].plot(epochs, dices)

    ax[2].set_title("Validation Dice")

    for a in ax:

        a.set_xlabel("Epoch")

        a.grid(True)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "training_graph.png",

        dpi=150

    )

    plt.close(fig)


# =====================================================
# FINAL TEST EVALUATION
# =====================================================

print("\nLoading best trained model...")

model = SegformerForSemanticSegmentation.from_pretrained(

    SAVE_DIR

).to(DEVICE)

test_metrics = evaluate(test_loader)

print("\n" + "=" * 60)

print("FINAL TEST RESULTS")

print("=" * 60)

for name, value in test_metrics.items():

    print(
        f"{name.upper()}: {value * 100:.2f}%"
    )

with open(

    OUTPUT_DIR / "test_metrics.json",

    "w"

) as f:

    json.dump(test_metrics, f, indent=4)

print("\nTraining completed successfully")

print("Best model:", SAVE_DIR)

print("Best validation IoU:", best_iou)

print("Results:", OUTPUT_DIR)
