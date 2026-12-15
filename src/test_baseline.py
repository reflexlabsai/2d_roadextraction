from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import rasterio

from rasterio.windows import Window
from PIL import Image

from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor
)

MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"

IMAGE_PATH = "data/raw/imagery/input.tif"

OUTPUT = Path("outputs/baseline")
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

processor = SegformerImageProcessor.from_pretrained(
    MODEL
)

model = SegformerForSemanticSegmentation.from_pretrained(
    MODEL
).to(DEVICE)

model.eval()

road_id = model.config.label2id["road"]

print("Road class ID:", road_id)

# Read a small crop from the large TIFF image.

with rasterio.open(IMAGE_PATH) as src:

    size = min(1024, src.width, src.height)

    x = (src.width - size) // 2
    y = (src.height - size) // 2

    window = Window(x, y, size, size)

    rgb = src.read(
        [1, 2, 3],
        window=window
    ).transpose(1, 2, 0)

    profile = src.profile.copy()
    transform = src.window_transform(window)

if rgb.dtype != np.uint8:
    raise ValueError("Expected 8-bit RGB imagery")

Image.fromarray(rgb).save(
    OUTPUT / "original.png"
)

mask = np.zeros(rgb.shape[:2], dtype=np.uint8)

tile_size = 512

# Process tiles individually to preserve image detail.

for y in range(0, size, tile_size):

    for x in range(0, size, tile_size):

        tile = rgb[
            y:y + tile_size,
            x:x + tile_size
        ]

        image = Image.fromarray(tile)

        inputs = processor(
            images=image,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():

            logits = model(**inputs).logits

            logits = F.interpolate(
                logits,
                size=tile.shape[:2],
                mode="bilinear",
                align_corners=False
            )

            prediction = logits.argmax(dim=1)

        prediction = (
            prediction.squeeze(0).cpu().numpy()
        )

        mask[
            y:y + tile.shape[0],
            x:x + tile.shape[1]
        ] = (prediction == road_id).astype(np.uint8)

        print("Processed tile:", x, y)

# Save binary mask.

Image.fromarray(mask * 255).save(
    OUTPUT / "road_mask.png"
)

# Create visual overlay.

overlay = rgb.copy()

selected = mask == 1

overlay[selected] = (
    0.5 * rgb[selected]
    + 0.5 * np.array([255, 255, 0])
).astype(np.uint8)

Image.fromarray(overlay).save(
    OUTPUT / "overlay.png"
)

# Save georeferenced road mask.

profile.update(
    driver="GTiff",
    width=size,
    height=size,
    count=1,
    dtype="uint8",
    transform=transform,
    nodata=None,
    compress="lzw"
)

with rasterio.open(
    OUTPUT / "road_mask.tif",
    "w",
    **profile
) as dst:

    dst.write(mask, 1)

print("\nPrediction completed")

print("Total pixels:", mask.size)

print("Detected road pixels:", mask.sum())

print(
    "Road coverage:",
    round(mask.mean() * 100, 2),
    "%"
)

print("Results saved in:", OUTPUT)
