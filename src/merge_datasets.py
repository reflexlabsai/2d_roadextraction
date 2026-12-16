"""Merge tile datasets (train/val/test with images+masks) into one folder using hard links (no extra disk).
Usage: python src/merge_datasets.py --out data/sat_final data/andhra_sat data/sat_osm/tiles
"""
import argparse, os, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("sources", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--overwrite", action="store_true")
a = ap.parse_args()
out = Path(a.out)
if out.exists():
    if not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite")
    shutil.rmtree(out)
counts = {}
for src in map(Path, a.sources):
    for split in ("train", "val", "test"):
        imgs = sorted((src / split / "images").glob("*.png"))
        for sub in ("images", "masks"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        for f in imgs:
            m = src / split / "masks" / f.name
            if not m.exists():
                raise SystemExit(f"missing mask {m}")
            for s, d in ((f, out / split / "images" / f.name), (m, out / split / "masks" / f.name)):
                if d.exists():
                    raise SystemExit(f"duplicate tile name {d.name}")
                os.link(s, d)
        counts[(src.name if src.name != "tiles" else src.parent.name, split)] = len(imgs)
for (s, split), n in counts.items():
    print(f"{s:12s} {split:5s} {n}")
print("merged into", out)
