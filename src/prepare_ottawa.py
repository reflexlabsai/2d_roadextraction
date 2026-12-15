import re
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# CONFIGURATION
# =====================================================

SOURCE = Path("/home/lab/Downloads/Ottawa-Dataset")

OUTPUT = Path("dataset/ottawa")

PREVIEW_DIR = Path("outputs/ottawa")

TILE_SIZE = 512

TRAIN_STRIDE = 384

VAL_STRIDE = 512

TEST_STRIDE = 512

BACKGROUND_COLOR = (255, 255, 255)

BACKGROUND_TOLERANCE = 5

PREVIEW_COUNT = 5

# Official test regions are kept separate.
TRAIN_REGIONS = list(range(2, 14))

VAL_REGIONS = [14, 15]

TEST_REGIONS = [1, 16, 17, 18, 19, 20]


# =====================================================
# CHECK SOURCE DATASET
# =====================================================

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {SOURCE}"
    )

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("OTTAWA DATASET PREPARATION")
print("=" * 60)

print("Dataset source:", SOURCE)
print("Output directory:", OUTPUT)
print("Tile size:", TILE_SIZE)
print("Training stride:", TRAIN_STRIDE)


# =====================================================
# RGB ANNOTATION TO BINARY MASK
# =====================================================

def convert_mask(mask_path):

    with Image.open(mask_path) as img:

        rgb = np.asarray(
            img.convert("RGB"),
            dtype=np.uint8
        )

    background = np.array(
        BACKGROUND_COLOR,
        dtype=np.int16
    )

    difference = np.abs(
        rgb.astype(np.int16) - background
    )

    background_pixels = np.all(
        difference <= BACKGROUND_TOLERANCE,
        axis=2
    )

    # Background = 0
    # Road / edge / centerline = 1

    binary = (
        ~background_pixels
    ).astype(np.uint8)

    return binary


# =====================================================
# FIND TILE POSITIONS
# =====================================================

def get_positions(length, tile_size, stride):

    if length < tile_size:
        return []

    positions = list(
        range(
            0,
            length - tile_size + 1,
            stride
        )
    )

    last_position = length - tile_size

    if positions[-1] != last_position:

        positions.append(last_position)

    return positions


# =====================================================
# DISCOVER DATASET REGIONS
# =====================================================

regions = []

for mask_path in sorted(
    SOURCE.rglob("segmentation.png")
):

    folder = mask_path.parent

    image_candidates = [

        file for file in folder.iterdir()

        if file.suffix.lower() in [
            ".tif",
            ".tiff"
        ]

        and "extra" not in file.name.lower()

    ]

    if len(image_candidates) != 1:

        print(
            "Skipping ambiguous region:",
            folder
        )

        continue

    image_path = image_candidates[0]

    # Identify region number.

    match = re.search(
        r"Ottawa[-_ ]?(\d+)",
        image_path.stem,
        re.IGNORECASE
    )

    if match:

        region_id = int(match.group(1))

    elif folder.name.isdigit():

        region_id = int(folder.name)

    else:

        raise ValueError(
            f"Cannot determine region ID: {folder}"
        )

    edge_path = folder / "edge.png"

    centerline_path = folder / "centerline.png"

    regions.append({

        "id": region_id,

        "image": image_path,

        "mask": mask_path,

        "edge": edge_path,

        "centerline": centerline_path

    })


regions.sort(key=lambda item: item["id"])

if len(regions) == 0:

    raise RuntimeError(
        "No Ottawa dataset regions found"
    )

region_ids = [r["id"] for r in regions]

if len(region_ids) != len(set(region_ids)):

    raise RuntimeError(
        "Duplicate geographical region IDs found"
    )

if set(region_ids) != set(range(1, 21)):

    raise RuntimeError(
        f"Expected regions 1-20, found: {region_ids}"
    )

print("\nTotal geographical regions:", len(regions))

for region in regions:

    print(
        f"Region {region['id']:02d}:",
        region["image"].name
    )


# =====================================================
# GEOGRAPHICAL DATASET SPLIT
# =====================================================

splits = {

    "train": [

        r for r in regions

        if r["id"] in TRAIN_REGIONS

    ],

    "val": [

        r for r in regions

        if r["id"] in VAL_REGIONS

    ],

    "test": [

        r for r in regions

        if r["id"] in TEST_REGIONS

    ]

}


print("\nDATASET SPLIT")

for split, samples in splits.items():

    if not samples:

        raise RuntimeError(
            f"Empty dataset split: {split}"
        )

    print(
        split,
        ":",
        [sample["id"] for sample in samples]
    )


# =====================================================
# CREATE OUTPUT DIRECTORIES
# =====================================================

for split in splits:

    for folder in [

        "images",

        "masks",

        "edges",

        "centerlines"

    ]:

        destination = OUTPUT / split / folder

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

        # Prevent accidentally mixing old and new splits.

        if any(destination.glob("*.png")):

            raise RuntimeError(
                f"Output already contains PNG files: "
                f"{destination}. "
                "Move the old dataset before continuing."
            )


# =====================================================
# PREVIEW FUNCTION
# =====================================================

def save_preview(
    image,
    mask,
    edge,
    centerline,
    filename
):

    overlay = image.copy()

    road_pixels = mask == 1

    overlay[road_pixels] = (

        0.5 * overlay[road_pixels]

        + 0.5 * np.array([255, 255, 0])

    ).astype(np.uint8)

    # Draw road edges in red.

    overlay[edge == 1] = [255, 0, 0]

    # Draw centrelines in green.

    overlay[centerline == 1] = [0, 255, 0]

    fig, axes = plt.subplots(
        1, 5,
        figsize=(22, 5)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original aerial image")

    axes[1].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Road surface mask")

    axes[2].imshow(
        edge,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[2].set_title("Road boundaries")

    axes[3].imshow(
        centerline,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[3].set_title("Road centerline")

    axes[4].imshow(overlay)
    axes[4].set_title("Combined overlay")

    for ax in axes:

        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================================
# GENERATE TRAINING TILES
# =====================================================

tile_counts = Counter()

road_tile_counts = Counter()

background_tile_counts = Counter()

road_pixel_counts = Counter()

total_pixel_counts = Counter()

preview_counter = 0


for split, samples in splits.items():

    print("\n" + "=" * 60)

    print("Processing:", split)

    print("Regions:", len(samples))

    print("=" * 60)

    if split == "train":

        stride = TRAIN_STRIDE

    elif split == "val":

        stride = VAL_STRIDE

    else:

        stride = TEST_STRIDE

    for sample in tqdm(samples):

        region_id = sample["id"]

        print("\nRegion:", region_id)

        # ---------------------------------------------
        # LOAD AERIAL IMAGE
        # ---------------------------------------------

        with Image.open(sample["image"]) as img:

            image = np.array(
                img.convert("RGB")
            )

        # ---------------------------------------------
        # LOAD ROAD SURFACE MASK
        # ---------------------------------------------

        mask = convert_mask(
            sample["mask"]
        )

        # ---------------------------------------------
        # LOAD ROAD EDGE MASK
        # ---------------------------------------------

        if not sample["edge"].exists():

            raise FileNotFoundError(
                sample["edge"]
            )

        edge = convert_mask(
            sample["edge"]
        )

        # ---------------------------------------------
        # LOAD CENTERLINE MASK
        # ---------------------------------------------

        if not sample["centerline"].exists():

            raise FileNotFoundError(
                sample["centerline"]
            )

        centerline = convert_mask(
            sample["centerline"]
        )

        # ---------------------------------------------
        # VALIDATE DIMENSIONS
        # ---------------------------------------------

        if image.shape[:2] != mask.shape:

            raise ValueError(
                f"Image/mask dimension mismatch "
                f"in region {region_id}"
            )

        if edge.shape != mask.shape:

            raise ValueError(
                f"Edge dimension mismatch "
                f"in region {region_id}"
            )

        if centerline.shape != mask.shape:

            raise ValueError(
                f"Centerline dimension mismatch "
                f"in region {region_id}"
            )

        height, width = mask.shape

        road_coverage = mask.mean()

        edge_coverage = edge.mean()

        centerline_coverage = centerline.mean()

        print("Image size:", width, "x", height)

        print(
            "Road mask values:",
            np.unique(mask)
        )

        print(
            "Edge mask values:",
            np.unique(edge)
        )

        print(
            "Centerline values:",
            np.unique(centerline)
        )

        print(
            f"Road coverage: "
            f"{road_coverage * 100:.2f}%"
        )

        print(
            f"Boundary coverage: "
            f"{edge_coverage * 100:.2f}%"
        )

        print(
            f"Centerline coverage: "
            f"{centerline_coverage * 100:.2f}%"
        )

        # Detect suspicious annotation conversion.

        if road_coverage == 0 or road_coverage > 0.95:

            raise RuntimeError(
                f"Suspicious road mask in region "
                f"{region_id}. "
                "Check annotation colour mapping."
            )

        if edge_coverage == 0 or edge_coverage > 0.5:

            raise RuntimeError(
                f"Suspicious edge mask in region "
                f"{region_id}. "
                "Check edge annotation colours."
            )

        if (
            centerline_coverage == 0
            or centerline_coverage > 0.5
        ):

            raise RuntimeError(
                f"Suspicious centerline mask in region "
                f"{region_id}."
            )

        # ---------------------------------------------
        # GENERATE TILE COORDINATES
        # ---------------------------------------------

        rows = get_positions(
            height,
            TILE_SIZE,
            stride
        )

        cols = get_positions(
            width,
            TILE_SIZE,
            stride
        )

        if not rows or not cols:

            raise ValueError(
                f"Region {region_id} is smaller "
                "than the configured tile size"
            )

        region_tile_count = 0

        for y in rows:

            for x in cols:

                img_tile = image[

                    y:y + TILE_SIZE,

                    x:x + TILE_SIZE

                ]

                mask_tile = mask[

                    y:y + TILE_SIZE,

                    x:x + TILE_SIZE

                ]

                edge_tile = edge[

                    y:y + TILE_SIZE,

                    x:x + TILE_SIZE

                ]

                centerline_tile = centerline[

                    y:y + TILE_SIZE,

                    x:x + TILE_SIZE

                ]

                filename = (

                    f"ottawa_{region_id:02d}"

                    f"_x{x}_y{y}.png"

                )

                # -------------------------------------
                # SAVE RGB IMAGE
                # -------------------------------------

                Image.fromarray(
                    img_tile
                ).save(

                    OUTPUT / split /
                    "images" / filename

                )

                # -------------------------------------
                # SAVE ROAD CLASS IDS
                # -------------------------------------

                Image.fromarray(
                    mask_tile
                ).save(

                    OUTPUT / split /
                    "masks" / filename

                )

                # -------------------------------------
                # SAVE BOUNDARY MASK
                # -------------------------------------

                Image.fromarray(
                    edge_tile
                ).save(

                    OUTPUT / split /
                    "edges" / filename

                )

                # -------------------------------------
                # SAVE CENTERLINE MASK
                # -------------------------------------

                Image.fromarray(
                    centerline_tile
                ).save(

                    OUTPUT / split /
                    "centerlines" / filename

                )

                # -------------------------------------
                # DATASET STATISTICS
                # -------------------------------------

                tile_counts[split] += 1

                region_tile_count += 1

                road_pixel_counts[split] += int(
                    mask_tile.sum()
                )

                total_pixel_counts[split] += (
                    mask_tile.size
                )

                if mask_tile.sum() > 0:

                    road_tile_counts[split] += 1

                else:

                    background_tile_counts[split] += 1

                # -------------------------------------
                # AUTOMATIC PREVIEW
                # -------------------------------------

                if (

                    split == "train"

                    and preview_counter < PREVIEW_COUNT

                    and 0.05 < mask_tile.mean() < 0.80

                    and edge_tile.sum() > 0

                ):

                    preview_counter += 1

                    preview_path = (

                        PREVIEW_DIR /

                        f"dataset_preview_"
                        f"{preview_counter}.png"

                    )

                    save_preview(

                        img_tile,

                        mask_tile,

                        edge_tile,

                        centerline_tile,

                        preview_path

                    )

                    print(
                        "Preview saved:",
                        preview_path
                    )

        print(
            f"Region {region_id}: "
            f"{region_tile_count} tiles"
        )


# =====================================================
# FINAL DATASET VALIDATION
# =====================================================

print("\n" + "=" * 60)

print("DATASET VALIDATION")

print("=" * 60)


for split in splits:

    image_files = {

        p.name for p in

        (OUTPUT / split / "images").glob("*.png")

    }

    mask_files = {

        p.name for p in

        (OUTPUT / split / "masks").glob("*.png")

    }

    edge_files = {

        p.name for p in

        (OUTPUT / split / "edges").glob("*.png")

    }

    centerline_files = {

        p.name for p in

        (OUTPUT / split /
         "centerlines").glob("*.png")

    }

    if not image_files:

        raise RuntimeError(
            f"No tiles generated for {split}"
        )

    if not (

        image_files

        == mask_files

        == edge_files

        == centerline_files

    ):

        raise RuntimeError(
            f"Dataset file mismatch: {split}"
        )

    if road_tile_counts[split] == 0:

        raise RuntimeError(
            f"No road tiles found in {split}"
        )

    print(
        f"{split}: All image-mask pairs verified"
    )


# =====================================================
# FINAL STATISTICS
# =====================================================

print("\n" + "=" * 60)

print("DATASET PREPARATION COMPLETED")

print("=" * 60)

for split in splits:

    coverage = (

        road_pixel_counts[split]

        / max(total_pixel_counts[split], 1)

    ) * 100

    print("\nSplit:", split)

    print("Total tiles:", tile_counts[split])

    print(
        "Road-containing tiles:",
        road_tile_counts[split]
    )

    print(
        "Background-only tiles:",
        background_tile_counts[split]
    )

    print(
        f"Road pixel coverage: {coverage:.2f}%"
    )

print(
    "\nTotal generated tiles:",
    sum(tile_counts.values())
)

print("Dataset saved to:", OUTPUT)

print("Previews saved to:", PREVIEW_DIR)

print(
    "Inspect previews before starting model training."
)
