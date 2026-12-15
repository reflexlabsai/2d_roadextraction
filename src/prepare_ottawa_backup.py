from pathlib import Path
from collections import Counter
import random

import numpy as np
from PIL import Image
from tqdm import tqdm

SOURCE = Path("/home/lab/Downloads/Ottawa-Dataset")
OUTPUT = Path("dataset/ottawa")

TILE_SIZE = 512
STRIDE = 384

random.seed(42)

regions = []

# Find all available road segmentation masks.

for mask_path in SOURCE.rglob("segmentation.png"):

    folder = mask_path.parent

    images = [
        p for p in folder.iterdir()
        if p.suffix.lower() in [".tif", ".tiff"]
        and "extra" not in p.name.lower()
    ]

    if len(images) != 1:
        print("Skipping ambiguous image folder:", folder)
        continue

    edge_path = folder / "edge.png"

    regions.append({
        "image": images[0],
        "mask": mask_path,
        "edge": edge_path,
        "region": folder.name
    })

if len(regions) < 3:

    raise RuntimeError(
        "Not enough regions found. Check dataset structure."
    )

regions.sort(key=lambda item: str(item["mask"]))
random.shuffle(regions)

print("Total geographical regions:", len(regions))

n = len(regions)

train_end = max(1, int(n * 0.7))
val_end = min(n - 1, train_end + max(1, int(n * 0.15)))

splits = {
    "train": regions[:train_end],
    "val": regions[train_end:val_end],
    "test": regions[val_end:]
}

counts = Counter()


def positions(length, size, stride):

    if length < size:
        return []

    result = list(
        range(0, length - size + 1, stride)
    )

    if result[-1] != length - size:
        result.append(length - size)

    return result


for split, samples in splits.items():

    print("\nProcessing:", split)
    print("Regions:", len(samples))

    for sub in ["images", "masks", "edges"]:

        (OUTPUT / split / sub).mkdir(
            parents=True,
            exist_ok=True
        )

    for index, sample in enumerate(tqdm(samples)):

        image = np.array(
            Image.open(sample["image"]).convert("RGB")
        )

        mask = np.array(
            Image.open(sample["mask"]).convert("L")
        )

        if image.shape[:2] != mask.shape:

            raise ValueError(
                f"Image-mask mismatch: {sample['image']}"
            )

        # Convert binary mask into class IDs.
        # 0 = background, 1 = road.

        values = np.unique(mask)

        print("Mask values:", values[:20])

        if not set(values).issubset({0, 1, 255}):

            raise ValueError(
                "Unexpected mask values. Inspect mask manually."
            )

        mask = (mask > 0).astype(np.uint8)

        edge = None

        if sample["edge"].exists():

            edge = np.array(
                Image.open(sample["edge"]).convert("L")
            )

            if edge.shape != mask.shape:
                raise ValueError("Edge mask shape mismatch")

            edge = (edge > 0).astype(np.uint8)

        h, w = mask.shape

        stride = STRIDE if split == "train" else TILE_SIZE

        for y in positions(h, TILE_SIZE, stride):

            for x in positions(w, TILE_SIZE, stride):

                img_tile = image[
                    y:y+TILE_SIZE,
                    x:x+TILE_SIZE
                ]

                mask_tile = mask[
                    y:y+TILE_SIZE,
                    x:x+TILE_SIZE
                ]

                name = (
                    f"{index:03d}_"
                    f"{sample['region']}_{x}_{y}.png"
                )

                Image.fromarray(img_tile).save(
                    OUTPUT / split / "images" / name
                )

                Image.fromarray(mask_tile).save(
                    OUTPUT / split / "masks" / name
                )

                if edge is not None:

                    edge_tile = edge[
                        y:y+TILE_SIZE,
                        x:x+TILE_SIZE
                    ]

                    Image.fromarray(edge_tile).save(
                        OUTPUT / split / "edges" / name
                    )

                counts[split] += 1

print("\nDataset preparation completed")

for split, count in counts.items():

    print(f"{split}: {count} tiles")
