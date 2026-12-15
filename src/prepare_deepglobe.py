import argparse
import random
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()

SOURCE = Path("data/public/deepglobe")
OUTPUT = Path("dataset/deepglobe")
PREVIEW = Path("outputs/v2")

TILE = 512
SEED = 42

PREVIEW.mkdir(parents=True, exist_ok=True)

random.seed(SEED)

print("=" * 60)
print("DEEPGLOBE DATASET PREPARATION")
print("=" * 60)

# Discover labelled image-mask pairs.

pairs = []

for image_path in sorted(SOURCE.rglob("*_sat.jpg")):

    mask_path = image_path.with_name(
        image_path.name.replace("_sat.jpg", "_mask.png")
    )

    if mask_path.exists():
        pairs.append((image_path, mask_path))

if len(pairs) < 10:
    raise RuntimeError(
        "Not enough image-mask pairs found. "
        "Check the dataset download."
    )

print("Available labelled pairs:", len(pairs))

random.shuffle(pairs)

# Optional smaller dataset for testing.

if args.limit > 0:
    pairs = pairs[:args.limit]

if len(pairs) < 10:
    raise RuntimeError("Use at least 10 labelled images")

# Split original images before tiling.

n = len(pairs)

train_end = int(n * 0.8)
val_end = int(n * 0.9)

splits = {
    "train": pairs[:train_end],
    "val": pairs[train_end:val_end],
    "test": pairs[val_end:]
}

for split, samples in splits.items():

    print(split, "source images:", len(samples))

    for folder in ["images", "masks", "edges"]:

        path = OUTPUT / split / folder
        path.mkdir(parents=True, exist_ok=True)

        if any(path.glob("*.png")):
            raise RuntimeError(
                f"Existing tiles found in {path}. "
                "Move the old dataset before continuing."
            )

counts = Counter()
road_counts = Counter()
preview_count = 0

def positions(length):

    if length < TILE:
        return []

    result = list(range(0, length - TILE + 1, TILE))

    if result[-1] != length - TILE:
        result.append(length - TILE)

    return result

for split, samples in splits.items():

    print("\nProcessing:", split)

    for index, (image_path, mask_path) in enumerate(
        tqdm(samples)
    ):

        with Image.open(image_path) as im:
            image = np.array(im.convert("RGB"))

        with Image.open(mask_path) as im:
            raw_mask = np.array(im.convert("L"))

        if image.shape[:2] != raw_mask.shape:
            raise ValueError(
                f"Image-mask mismatch: {image_path}"
            )

        # DeepGlobe: white road, black background.
        mask = (raw_mask >= 128).astype(np.uint8)

        # Generate road boundaries.
        edges = cv2.morphologyEx(
            mask,
            cv2.MORPH_GRADIENT,
            np.ones((3, 3), np.uint8)
        )

        h, w = mask.shape

        for y in positions(h):

            for x in positions(w):

                image_tile = image[
                    y:y + TILE, x:x + TILE
                ]

                mask_tile = mask[
                    y:y + TILE, x:x + TILE
                ]

                edge_tile = edges[
                    y:y + TILE, x:x + TILE
                ]

                name = (
                    f"{index:06d}_"
                    f"{image_path.stem}_"
                    f"x{x}_y{y}.png"
                )

                Image.fromarray(image_tile).save(
                    OUTPUT / split / "images" / name
                )

                Image.fromarray(mask_tile).save(
                    OUTPUT / split / "masks" / name
                )

                Image.fromarray(edge_tile).save(
                    OUTPUT / split / "edges" / name
                )

                counts[split] += 1

                if mask_tile.any():
                    road_counts[split] += 1

                # Generate visual previews.

                if (
                    split == "train"
                    and preview_count < 5
                    and 0.05 < mask_tile.mean() < 0.7
                ):

                    preview_count += 1

                    overlay = image_tile.copy()

                    selected = mask_tile == 1

                    overlay[selected] = (
                        0.5 * overlay[selected]
                        + 0.5 * np.array([255, 255, 0])
                    ).astype(np.uint8)

                    overlay[edge_tile == 1] = [255, 0, 0]

                    preview = np.concatenate(
                        [
                            image_tile,
                            np.repeat(
                                (mask_tile * 255)[:, :, None],
                                3,
                                axis=2
                            ),
                            overlay
                        ],
                        axis=1
                    )

                    Image.fromarray(preview).save(
                        PREVIEW /
                        f"deepglobe_preview_{preview_count}.png"
                    )

print("\n" + "=" * 60)
print("DATASET VALIDATION")
print("=" * 60)

for split in splits:

    filenames = []

    for folder in ["images", "masks", "edges"]:

        filenames.append({
            p.name for p in
            (OUTPUT / split / folder).glob("*.png")
        })

    if not filenames[0]:
        raise RuntimeError(f"Empty split: {split}")

    if not filenames[0] == filenames[1] == filenames[2]:
        raise RuntimeError(f"Unmatched files: {split}")

    if road_counts[split] == 0:
        raise RuntimeError(f"No road pixels: {split}")

    print(
        f"{split}: {counts[split]} tiles, "
        f"{road_counts[split]} road-containing tiles"
    )

print("\nTotal tiles:", sum(counts.values()))
print("Dataset saved:", OUTPUT)
print("DATASET PREPARATION COMPLETED")
