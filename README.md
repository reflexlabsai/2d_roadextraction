# 2D road extraction - SegFormer-B2

Road segmentation for drone / aerial orthophotos with SegFormer-B2 (Hugging Face `transformers`),
fine-tuned on DeepGlobe road extraction, with an earlier Ottawa fine-tune.

## Models (`models/`, stored with Git LFS)

| Folder | What it is |
|---|---|
| `segformer-b2-v2/` | **Main model.** Fine-tuned on DeepGlobe for 30 epochs; this is the best checkpoint (epoch 28, validation road IoU 65.8 %). `training_checkpoint.pt` holds the optimizer state to resume training. |
| `ottawa-segformer-b2/` | Earlier fine-tune on the Ottawa roads dataset (with its training checkpoint). |
| `pretrained/` | Base SegFormer-B2 weights the fine-tunes start from. |

Load a model with:

```python
from transformers import SegformerForSemanticSegmentation
model = SegformerForSemanticSegmentation.from_pretrained("models/segformer-b2-v2")
```

The model works best on imagery resampled to about 0.4-0.5 m per pixel (its training scale).

## Code (`src/`)

| Script | Purpose |
|---|---|
| `prepare_deepglobe.py`, `prepare_ottawa.py` | Build training tiles from the datasets |
| `train_deepglobe.py`, `train_ottawa.py` | Training (`--epochs --batch-size --accumulation --lr --workers --resume`) |
| `predict_full.py` | Tiled prediction over a GeoTIFF to road mask and polygons (`--input --model --output --threshold`) |
| `fix_road_edges.py`, `create_qgis_project.py` | Post-processing and QGIS project output |
| `test_baseline.py`, `preview_ottawa.py` | Checks and previews |

`deepglobe_training.log` and `ottawa_training.log` are the full training logs; `outputs/` holds metrics,
training graphs and example results.

## Setup

```bash
git lfs install
git clone https://github.com/reflexlabsai/2d_roadextraction.git
cd 2d_roadextraction
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Datasets are not in the repository (about 17 GB). Download DeepGlobe Road Extraction and the Ottawa roads
dataset, place them under `dataset/deepglobe` and `dataset/ottawa`, then run the `prepare_*` scripts.
