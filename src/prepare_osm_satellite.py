"""Label 30 cm satellite tiles of the region with OpenStreetMap roads (ODbL) for SegFormer fine-tuning.

Masks: 0 background, 1 road, 255 ignore. Tiles are named osm_<scene>_g<gsd>_<x>_<y>.png.

Label rules (OSM is incomplete and drawn by hand, so be conservative):
  * road = OSM highway centerline buffered by a class half width (or the width / lanes tags)
  * ignore band of --edge-margin m on each side (width and position are approximate)
  * footways / paths / construction -> ignore, not road or background
  * pixels farther than --coverage m from any OSM road -> ignore (unmapped roads are common)
  * train tiles only: background pixels the starting model calls road with p > --protect-thr -> ignore,
    so roads missing from OSM are never taught as background
  * per-scene OSM shift: OSM is matched to the starting model's road map within +-6 m and shifted
Split by whole scene (--val-scenes) so val is a different image from train.
"""
import argparse, hashlib, json, math, re
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import torch
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.affinity import translate
from shapely.geometry import box
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

import sys
sys.path.insert(0, str(Path(__file__).parent))
from prepare_andhra import read_tile   # same safe windowed reader

HALF = {"motorway": 9, "trunk": 7, "primary": 5, "secondary": 4, "tertiary": 3.5, "motorway_link": 3.5,
        "trunk_link": 3.5, "primary_link": 3, "secondary_link": 3, "tertiary_link": 3, "unclassified": 2.5,
        "residential": 2.5, "road": 2.5, "living_street": 2, "service": 2, "track": 1.5}
IGNORE_ONLY = {"footway", "path", "cycleway", "bridleway", "steps", "pedestrian", "construction", "proposed",
               "corridor", "platform", "raceway", "busway"}


def num(v):
    m = re.match(r"\s*([0-9.]+)", str(v)) if v not in (None, "") else None
    return float(m.group(1)) if m else None


def load_osm(path):
    g = gpd.read_file(path)
    if "highway" not in g:
        raise SystemExit("no highway column in " + path)
    tags = g.get("other_tags", pd.Series([""] * len(g))).fillna("")
    width = pd.to_numeric(tags.str.extract(r'"width"=>"([^"]+)"')[0].map(num), errors="coerce")
    lanes = pd.to_numeric(tags.str.extract(r'"lanes"=>"([^"]+)"')[0].map(num), errors="coerce")
    half = pd.to_numeric(g["highway"].map(HALF), errors="coerce").to_numpy(float)
    half = np.where(width.notna() & (width > 1) & (width < 40), width / 2, half)
    half = np.where(lanes.notna() & (lanes >= 2), np.maximum(np.nan_to_num(half, nan=0), lanes * 1.75), half)
    g["half"] = np.asarray(half, dtype=float)
    road = g[g["half"].notna()].copy()
    ign = g[g["highway"].isin(IGNORE_ONLY)].copy()
    print(f"OSM: {len(road)} road ways ({road.length.sum()/1000:.0f} km), {len(ign)} path/other ways -> ignore")
    return road, ign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", default=sorted(str(p) for p in Path("data/sat_osm/raw").glob("Ortho*.tif")))
    ap.add_argument("--osm", default="data/sat_osm/osm/osm_lines.gpkg")
    ap.add_argument("--out", default="data/sat_osm/tiles")
    ap.add_argument("--exclude", default="/home/lab/Downloads/Sample_Road/Line.shp",
                    help="skip tiles near these features (already in the client-labelled dataset)")
    ap.add_argument("--val-scenes", nargs="*", default=["OrthoA_07", "OrthoG_04"])
    ap.add_argument("--gsd", type=float, nargs="+", default=[0.5, 0.4, 0.3])
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--per-scene", type=int, default=120, help="max tiles per scene per resolution")
    ap.add_argument("--edge-margin", type=float, default=1.0)
    ap.add_argument("--coverage", type=float, default=75.0)
    ap.add_argument("--min-road", type=float, default=0.01, help="min road fraction (lower tiles are dropped)")
    ap.add_argument("--min-trainable", type=float, default=0.25)
    ap.add_argument("--model", default="models/segformer-b2-v2")
    ap.add_argument("--protect-thr", type=float, default=0.35)
    ap.add_argument("--max-shift", type=float, default=6.0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    for s in ("train", "val"):
        for sub in ("images", "masks"):
            d = out / s / sub
            if d.exists() and any(d.iterdir()) and not a.overwrite:
                raise SystemExit(f"{d} not empty; pass --overwrite")
            d.mkdir(parents=True, exist_ok=True)
            if a.overwrite:
                for f in d.glob("*.png"): f.unlink()
    (out / "processed").mkdir(parents=True, exist_ok=True)

    road, ign = load_osm(a.osm)
    excl = None
    if a.exclude and Path(a.exclude).exists():
        ex = gpd.read_file(a.exclude).to_crs(road.crs)
        excl = ex.buffer(150).union_all()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = SegformerImageProcessor.from_pretrained(a.model)
    model = SegformerForSemanticSegmentation.from_pretrained(a.model).to(dev).eval()

    def prob(rgb_chw):
        x = proc(images=np.moveaxis(rgb_chw, 0, -1), return_tensors="pt")["pixel_values"].to(dev)
        with torch.inference_mode(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
            lg = model(pixel_values=x).logits
        return torch.nn.functional.interpolate(lg.float(), size=rgb_chw.shape[1:], mode="bilinear").softmax(1)[0, 1].cpu().numpy()

    T, rng, stats, shifts = a.tile, np.random.default_rng(42), [], {}
    for img_path in a.images:
        scene = Path(img_path).stem
        split = "val" if scene in a.val_scenes else "train"
        with rasterio.open(img_path) as src:
            ib = src.bounds
            R = road[road.intersects(box(*ib))]; I = ign[ign.intersects(box(*ib))]
            if len(R) == 0:
                print(f"{scene}: no OSM roads, skipped"); continue
            near = R.buffer(a.coverage).union_all()
            # ---- candidate tiles per resolution
            cands = {}
            for gsd in a.gsd:
                span, step = T * gsd, (a.stride if split == "train" else T) * gsd
                c = []
                for top in np.arange(ib.top, ib.bottom + span, -step):
                    for left in np.arange(ib.left, ib.right - span + step, step):
                        b = (left, top - span, left + span, top)
                        bb = box(*b)
                        if not near.intersects(bb) or (excl is not None and excl.intersects(bb)):
                            continue
                        c.append(b)
                rng.shuffle(c)
                cands[gsd] = c
            # ---- OSM shift for this scene: match centerlines to the model's road map at 0.5 m
            g0 = max(a.gsd); best = (0.0, 0.0); score0 = None
            maxpx = int(a.max_shift / g0); acc = np.zeros((2 * maxpx + 1, 2 * maxpx + 1))
            for b in cands[g0][:40]:
                rgb, valid = read_tile(src, b, T)
                if valid.mean() < 0.6: continue
                p = prob(rgb)
                pad = maxpx * g0
                eb = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad); n = T + 2 * maxpx
                idx = R.sindex.query(box(*eb), predicate="intersects")
                if len(idx) == 0: continue
                L = rasterize(((gm, 1) for gm in R.geometry.iloc[idx]), out_shape=(n, n), transform=from_origin(eb[0], eb[3], g0, g0))
                for dy in range(-maxpx, maxpx + 1):
                    for dx in range(-maxpx, maxpx + 1):
                        acc[dy + maxpx, dx + maxpx] += (p * L[maxpx + dy:maxpx + dy + T, maxpx + dx:maxpx + dx + T]).sum()
            if acc.max() > 0:
                iy, ix = np.unravel_index(acc.argmax(), acc.shape)
                gain = acc.max() / max(acc[maxpx, maxpx], 1e-6)
                if gain > 1.1:
                    # OSM pixel at (r+dy, c+dx) matched model pixel (r, c): move OSM by -dx east, +dy north
                    best = (-(ix - maxpx) * g0, (iy - maxpx) * g0)
                shifts[scene] = dict(dx=best[0], dy=best[1], gain=round(float(gain), 3))
            if best != (0.0, 0.0):
                R = R.set_geometry(R.geometry.translate(*best)); I = I.set_geometry(I.geometry.translate(*best))
            core = R.geometry.buffer(R["half"] - a.edge_margin, cap_style="flat")
            outer = R.geometry.buffer(R["half"] + a.edge_margin, cap_style="flat")
            core = gpd.GeoDataFrame(geometry=core[~core.is_empty], crs=R.crs)
            outer = gpd.GeoDataFrame(geometry=outer, crs=R.crs)
            ignb = gpd.GeoDataFrame(geometry=I.geometry.buffer(2.0), crs=R.crs)
            Rlines = gpd.GeoDataFrame(geometry=R.geometry, crs=R.crs)

            def burn(gdf, b, gsd, all_touched=False):
                idx = gdf.sindex.query(box(*b), predicate="intersects")
                if len(idx) == 0: return np.zeros((T, T), np.uint8)
                return rasterize(((gm, 1) for gm in gdf.geometry.iloc[idx]), out_shape=(T, T),
                                 transform=from_origin(b[0], b[3], gsd, gsd), all_touched=all_touched)

            from scipy import ndimage
            n_scene = 0
            for gsd in a.gsd:
                kept = 0
                for b in cands[gsd]:
                    if kept >= a.per_scene: break
                    rgb, valid = read_tile(src, b, T)
                    valid &= ~(rgb.max(0) <= 3) & ~(rgb.min(0) >= 252)
                    if valid.mean() < 0.6: continue
                    core_m = burn(core, b, gsd) | burn(Rlines, b, gsd, True)
                    mask = np.where(core_m > 0, 1, 0).astype(np.uint8)
                    if (mask == 1).mean() < a.min_road: continue
                    mask[(burn(outer, b, gsd) > 0) & (mask == 0)] = 255
                    mask[(burn(ignb, b, gsd) > 0) & (mask == 0)] = 255
                    dist = ndimage.distance_transform_edt(burn(Rlines, b, gsd, True) == 0) * gsd
                    mask[(dist > a.coverage) & (mask == 0)] = 255
                    mask[~valid] = 255
                    prot = 0.0
                    if split == "train":
                        hit = (prob(rgb) > a.protect_thr) & (mask == 0)
                        mask[hit] = 255; prot = float(hit.mean())
                    if (mask != 255).mean() < a.min_trainable: continue
                    fn = f"osm_{scene}_g{int(round(gsd*100)):03d}_{int(b[0])}_{int(b[3])}.png"
                    Image.fromarray(np.moveaxis(rgb, 0, -1)).save(out / split / "images" / fn)
                    Image.fromarray(mask).save(out / split / "masks" / fn)
                    stats.append(dict(file=fn, scene=scene, gsd=gsd, split=split, road=float((mask == 1).mean()),
                                      ignore=float((mask == 255).mean()), protected=prot))
                    kept += 1; n_scene += 1
            print(f"{scene} [{split}]: {n_scene} tiles, OSM {R.length.sum()/1000:.0f} km, shift {shifts.get(scene)}")
    df = pd.DataFrame(stats)
    if df.empty: raise SystemExit("no tiles written")
    df.to_csv(out / "processed/tiles.csv", index=False)
    json.dump(dict(args=vars(a), shifts=shifts), open(out / "processed/prepare_args.json", "w"), indent=2, default=str)
    print(df.groupby("split").agg(tiles=("file", "count"), scenes=("scene", "nunique"), road=("road", "mean"),
                                  ignore=("ignore", "mean"), protected=("protected", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
