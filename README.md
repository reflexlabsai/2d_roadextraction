# 2D road extraction - SegFormer-B2

Road segmentation for drone / aerial orthophotos with SegFormer-B2 (Hugging Face `transformers`),
fine-tuned on DeepGlobe road extraction, with an earlier Ottawa fine-tune.

## Models (`models/`, stored with Git LFS)

| Folder | What it is |
|---|---|
| `segformer-b2-v2/` | **Main model.** Fine-tuned on DeepGlobe for 30 epochs; this is the best checkpoint (epoch 28, validation road IoU 65.8 %). `training_checkpoint.pt` holds the optimizer state to resume training. |
| `ottawa-segformer-b2/` | Earlier fine-tune on the Ottawa roads dataset (with its training checkpoint). |
| `pretrained/` | Base SegFormer-B2 weights the fine-tunes start from. |
| `segformer-b2-satellite/` | `segformer-b2-v2` fine-tuned for 30 cm satellite imagery of the Hyderabad / Telangana region (best epoch 7). Validation road IoU: OSM-labelled satellite 49.5 → 65.8 %, client-labelled satellite 59.6 → 65.7 %. Finds more roads than v2 but also more false lines (dry stream beds, rock ridges, field edges, image borders): on the OrthoG_07 reference, completeness 66.3 % vs 64.0 %, correctness 66.8 % vs 89.9 %. Review its lines before delivery. Training checkpoint not in the repo (size). |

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
| `prepare_andhra.py` | Tiles from the client road vectors (Road_Polygon, Sample_Road) over drone orthos and 30 cm satellite: per-class road widths, ignore band, coverage mask, optional satellite-look copies of drone tiles (`--drone-mode simsat`), and "protection" (roads the starting model is sure of but the client did not label become ignore) |
| `prepare_osm_satellite.py` | Labels 30 cm satellite scenes with OpenStreetMap roads (Geofabrik extract, © OpenStreetMap contributors, ODbL): class widths, per-scene OSM shift check, scene-level val split |
| `merge_datasets.py` | Merges tile datasets into one folder with hard links |
| `train_andhra.py` | Fine-tuning on those tiles: 0/1/255-ignore masks, DeepGlobe replay, satellite-tile oversampling, separate val scores per tile type (`drone`, `simsat`, `sat`, `osm`), `--select` for which ones pick the best epoch; never overwrites `--init` |
| `../scripts/rasterize_roads.py` | Burns road polygons into a mask matching a GeoTIFF |

`deepglobe_training.log`, `ottawa_training.log` and `satellite_training.log` are the full training logs; `outputs/` holds metrics,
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

## Satellite fine-tune (how `segformer-b2-satellite` was made)

```bash
# client-labelled tiles (drone orthos made satellite-looking + 30 cm OrthoB_03)
python src/prepare_andhra.py --out data/andhra_sat --drone-mode simsat --protect-on all
# 30 cm satellite scenes labelled with OpenStreetMap (ECW -> GeoTIFF first, see data/sat_osm)
python src/prepare_osm_satellite.py
python src/merge_datasets.py --out data/sat_final data/andhra_sat data/sat_osm/tiles
python src/train_andhra.py --data data/sat_final --save-dir models/segformer-b2-satellite \
    --output-dir outputs/satellite_finetune --epochs 15 --lr 1e-5 --sat-repeat 4 --select sat+osm --patience 5
```

The data folders are not in the repository (imagery and client data).
