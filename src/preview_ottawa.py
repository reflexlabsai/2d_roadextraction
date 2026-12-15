from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

base = Path("dataset/ottawa/train")

for image_path in sorted(
    (base / "images").glob("*.png")
):

    mask = np.array(
        Image.open(base / "masks" / image_path.name)
    )

    if mask.mean() > 0.10:
        break

else:
    raise RuntimeError("No suitable road tile found")

image = np.array(
    Image.open(image_path)
)

edge_path = base / "edges" / image_path.name

edge = (
    np.array(Image.open(edge_path))
    if edge_path.exists()
    else np.zeros_like(mask)
)

fig, ax = plt.subplots(1, 3, figsize=(15, 5))

ax[0].imshow(image)
ax[0].set_title("Aerial imagery")

ax[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
ax[1].set_title("Road surface")

ax[2].imshow(edge, cmap="gray", vmin=0, vmax=1)
ax[2].set_title("Double-edged boundaries")

for a in ax:
    a.axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/ottawa/dataset_preview.png",
    dpi=150
)

print("Preview generated")
