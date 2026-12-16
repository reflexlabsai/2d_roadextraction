"""Build SegFormer training tiles from the Andhra/Telangana client road vectors.

Labels (written as PNG masks): 0 = background, 1 = road, 255 = ignore.
  * Road_Polygon.shp (01_Input)           -> road, exact
  * Sample_Road/Polygon.shp road classes   -> road, exact (RP_*, bridges, culverts)
  * Sample_Road/Line.shp centerlines CL_*  -> road, buffered by a per-class half width
    measured from the client's own RP_* edge lines (ignore band around the buffer edge,
    because the true edge is not known)
  * image nodata (alpha / mask band, pure black or white borders) -> ignore

Satellite tiles (--sat-images, e.g. 30 cm OrthoB_03 converted from ECW) are prefixed "sat_".
The client labelled only part of each scene, so pixels farther than --sat-coverage (satellite) or
--coverage (drone) metres from any client feature are set to ignore instead of background.

Tiles are cut at several ground resolutions (default 0.5, 0.4, 0.3 m) because the
DeepGlobe model works at about 0.5 m, and split train/val/test by 500 m map blocks so
neighbouring tiles never land in different splits.
"""
import argparse, hashlib, json, math
from pathlib import Path

import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import box
from PIL import Image
from scipy import ndimage

DL = Path("/home/lab/Downloads")
DEFAULT_IMAGES = [
    "/home/lab/Kandukur_Road_Project/convert/Kandukur_10cm.tif",   # 10 cm copy of Kandukur_Orthomosaic.tif (3 cm, 33 GB)
    str(DL / "Lacha Nayak Thanda_Ortho.tif"),
    str(DL / "Annojiguda_Ortho.tif"),
    str(DL / "DM_Sarlapalli_Ortho.tif"),
]

# Half widths (m) of centerline classes: median CL -> nearest RP edge distance in the
# client's Sample_Road data. Cart/cycle tracks have no RP edges, so they are assumed.
HALF_WIDTH = {
    "CL_National Highway": 4.2, "CL_Service Road": 3.0, "CL_Other Private Road": 2.85,
    "CL_Other District Road": 2.7, "CL_Major District Road": 2.1, "CL_Minor City Road": 2.0,
    "CL_Major City Road": 1.9, "CL_Village road": 1.5, "CL_Other Public Road": 1.45,
    "CL_Cart track": 1.25, "CL_Cycle Track": 1.0,
}
POLY_KEEP_PREFIX = ("RP_", "CL_", "BRIDGE_", "Bridge")
POLY_KEEP_EXACT = {"culvert", "Culvert"}     # culverts are drawn on the road surface
# dropped: Median, Urban / URBON AREA / urban area (settlement outlines, not roads)


def load_labels(road_polygon, sample_dir, cart_tracks, edge_margin):
    rp = gpd.read_file(road_polygon)
    rp = rp.set_geometry(rp.geometry.force_2d())[["geometry"]].assign(src="Road_Polygon", cls=rp["LAYER"])

    sp = gpd.read_file(Path(sample_dir) / "Polygon.shp")
    keep = sp["LAYER"].str.startswith(POLY_KEEP_PREFIX) | sp["LAYER"].isin(POLY_KEEP_EXACT)
    sp = sp[keep][["geometry"]].assign(src="Sample_Polygon", cls=sp.loc[keep, "LAYER"])

    ln = gpd.read_file(Path(sample_dir) / "Line.shp")
    widths = dict(HALF_WIDTH)
    if not cart_tracks:
        widths.pop("CL_Cart track"); widths.pop("CL_Cycle Track")
    ln = ln[ln["LAYER"].isin(widths)].copy()
    hw = ln["LAYER"].map(widths)
    core = ln.geometry.buffer(hw - edge_margin, cap_style="flat")
    outer = ln.geometry.buffer(hw + edge_margin, cap_style="flat")

    crs = rp.crs
    polys = pd.concat([rp.to_crs(crs), sp.to_crs(crs)], ignore_index=True)
    polys = polys[polys.geometry.notna() & ~polys.geometry.is_empty]
    polys["geometry"] = polys.geometry.make_valid()
    lines_core = gpd.GeoDataFrame({"cls": ln["LAYER"].values}, geometry=core.values, crs=ln.crs).to_crs(crs)
    lines_outer = gpd.GeoDataFrame({"cls": ln["LAYER"].values}, geometry=outer.values, crs=ln.crs).to_crs(crs)
    return polys, lines_core, lines_outer


def load_all_features(road_polygon, sample_dir):
    """Every client feature (any class) - used to know where the client actually labelled."""
    parts = [gpd.read_file(road_polygon)]
    for n in ("Polygon.shp", "Line.shp"):
        parts.append(gpd.read_file(Path(sample_dir) / n))
    crs = parts[0].crs
    return gpd.GeoDataFrame(geometry=pd.concat([g.to_crs(crs).geometry.force_2d() for g in parts], ignore_index=True), crs=crs)


def coverage_mask(feats, bounds, gsd, T, dist):
    pad = dist
    eb = (bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad)
    n = T + 2 * int(math.ceil(pad / gsd))
    idx = feats.sindex.query(box(*eb), predicate="intersects")
    if len(idx) == 0:
        return np.zeros((T, T), bool)
    tf = from_origin(eb[0], eb[3], gsd, gsd)
    r = rasterize(((g, 1) for g in feats.geometry.iloc[idx]), out_shape=(n, n), transform=tf, fill=0,
                  dtype="uint8", all_touched=True)
    d = ndimage.distance_transform_edt(r == 0) * gsd
    o = int(math.ceil(pad / gsd))
    return d[o:o + T, o:o + T] <= dist


def satellite_look(a, seed):
    """Deterministically make a sharp drone tile (HxWx3 uint8) look like 30-50 cm satellite imagery."""
    import cv2
    rnd = np.random.default_rng(seed); u = rnd.uniform
    h, w = a.shape[:2]
    f = u(1.5, 3.0)                                                   # lower true resolution / optics
    small = cv2.resize(a, (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
    a = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC if u() < .5 else cv2.INTER_LINEAR).astype(np.float32)
    if u() < 0.7:
        k = u(0.05, 0.25); a = a * (1 - k) + u(150, 210) * k              # haze
    a = a * np.array([u(.9, 1.1) for _ in range(3)], np.float32)       # white balance
    if u() < 0.7:
        g = a.mean(2, keepdims=True); a = g + (a - g) * u(.45, .85)      # satellite scenes are greyer
    if u() < 0.7:
        a = a + rnd.normal(0, u(2, 6), a.shape).astype(np.float32)
    a = np.clip(a, 0, 255).astype(np.uint8)
    if u() < 0.4:
        bl = cv2.GaussianBlur(a, (0, 0), 1.5); a = cv2.addWeighted(a, 1.4, bl, -0.4, 0)   # pan-sharpen halo
    ok, enc = cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(u(30, 75))])  # ECW/JPEG
    return np.ascontiguousarray(cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1])


def read_tile(src, bounds, T):
    """RGB + validity for a tile; parts outside the image are invalid. (rasterio boundless reads
    with out_shape returned zeros on some GeoTIFFs, so read the overlap and paste it.)"""
    rgb = np.zeros((3, T, T), np.uint8); valid = np.zeros((T, T), bool)
    ib = src.bounds
    ob = (max(bounds[0], ib.left), max(bounds[1], ib.bottom), min(bounds[2], ib.right), min(bounds[3], ib.top))
    if ob[0] >= ob[2] or ob[1] >= ob[3]:
        return rgb, valid
    px = (bounds[2] - bounds[0]) / T
    c0 = int(round((ob[0] - bounds[0]) / px)); c1 = int(round((ob[2] - bounds[0]) / px))
    r0 = int(round((bounds[3] - ob[3]) / px)); r1 = int(round((bounds[3] - ob[1]) / px))
    if c1 <= c0 or r1 <= r0:
        return rgb, valid
    win = from_bounds(*ob, transform=src.transform)
    rgb[:, r0:r1, c0:c1] = src.read([1, 2, 3], window=win, out_shape=(3, r1 - r0, c1 - c0), resampling=Resampling.average)
    valid[r0:r1, c0:c1] = src.read_masks(1, window=win, out_shape=(r1 - r0, c1 - c0), resampling=Resampling.nearest) > 0
    return rgb, valid


def block_split(x, y, block, val_frac, test_frac):
    key = f"{math.floor(x / block)}_{math.floor(y / block)}"
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"


def burn(gdf, bounds, transform, shape, value=1):
    idx = gdf.sindex.query(box(*bounds), predicate="intersects")
    if len(idx) == 0:
        return np.zeros(shape, np.uint8)
    return rasterize(((g, value) for g in gdf.geometry.iloc[idx]), out_shape=shape,
                     transform=transform, fill=0, dtype="uint8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", default=DEFAULT_IMAGES)
    ap.add_argument("--road-polygon", default=str(DL / "01_Input/Road_Polygon/Road_Polygon.shp"))
    ap.add_argument("--sample-dir", default=str(DL / "Sample_Road"))
    ap.add_argument("--sat-images", nargs="*", default=["data/andhra/raw/satellite/OrthoB_03.tif"])
    ap.add_argument("--coverage", type=float, default=150.0, help="drone: ignore pixels farther than this (m) from any client feature")
    ap.add_argument("--sat-coverage", type=float, default=40.0, help="satellite: same, tighter (scene edge is only partly labelled)")
    ap.add_argument("--sat-val", type=float, default=0.25)
    ap.add_argument("--sat-test", type=float, default=0.0, help="0: use OrthoG_07 + its reference as the satellite test")
    ap.add_argument("--sat-block", type=float, default=400.0)
    ap.add_argument("--min-coverage", type=float, default=0.1, help="min fraction of trainable (non-ignore) pixels")
    ap.add_argument("--protect-model", default="models/segformer-b2-v2",
                    help="model whose confident road pixels are never trained as background ('' = off)")
    ap.add_argument("--protect-thr", type=float, default=0.5)
    ap.add_argument("--protect-on", choices=["sat", "all", "none"], default="all",
                    help="tiles where unlabelled-but-confident roads become ignore (train split only)")
    ap.add_argument("--drone-mode", choices=["raw", "simsat", "both"], default="raw",
                    help="raw drone tiles, satellite-looking copies (simsat_*), or both")
    ap.add_argument("--out", default="data/andhra")
    ap.add_argument("--gsd", type=float, nargs="+", default=[0.5, 0.4, 0.3])
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384, help="train stride in pixels (val/test use --tile)")
    ap.add_argument("--block", type=float, default=500.0, help="split block size in metres")
    ap.add_argument("--val", type=float, default=0.12)
    ap.add_argument("--test", type=float, default=0.12)
    ap.add_argument("--min-valid", type=float, default=0.6, help="min fraction of valid image pixels")
    ap.add_argument("--neg-keep", type=float, default=0.15, help="fraction of road-free tiles to keep")
    ap.add_argument("--edge-margin", type=float, default=0.5, help="ignore band (m) on each side of centerline buffers")
    ap.add_argument("--no-cart-tracks", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    for s in ("train", "val", "test"):
        d = out / s / "images"
        if d.exists() and any(d.iterdir()) and not a.overwrite:
            raise SystemExit(f"{d} is not empty; pass --overwrite to rebuild")
        for sub in ("images", "masks"):
            (out / s / sub).mkdir(parents=True, exist_ok=True)
            if a.overwrite:
                for f in (out / s / sub).glob("*.png"):
                    f.unlink()
    (out / "processed").mkdir(parents=True, exist_ok=True)

    polys, lcore, louter = load_labels(a.road_polygon, a.sample_dir, not a.no_cart_tracks, a.edge_margin)
    polys.to_file(out / "processed/labels.gpkg", layer="polygons", driver="GPKG")
    lcore.to_file(out / "processed/labels.gpkg", layer="centerline_buffers", driver="GPKG")
    print(f"labels: {len(polys)} polygons, {len(lcore)} buffered centerlines")

    feats = load_all_features(a.road_polygon, a.sample_dir)
    protect = None
    if a.protect_model and a.protect_on != "none":
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _proc = SegformerImageProcessor.from_pretrained(a.protect_model)
        _m = SegformerForSemanticSegmentation.from_pretrained(a.protect_model).to(dev).eval()

        def protect(rgb_hwc):
            x = _proc(images=rgb_hwc, return_tensors="pt")["pixel_values"].to(dev)
            with torch.inference_mode():
                lg = _m(pixel_values=x).logits
            p = torch.nn.functional.interpolate(lg.float(), size=rgb_hwc.shape[:2], mode="bilinear").softmax(1)[0, 1]
            return p.cpu().numpy()
        print("protecting roads the starting model already finds:", a.protect_model, "on", a.protect_on)
    rng = np.random.default_rng(42)
    stats, T = [], a.tile
    sources = [(p, "drone") for p in a.images] + [(p, "sat") for p in (a.sat_images or [])]
    for img_path, kind in sources:
        sat = kind == "sat"
        name = ("sat_" if sat else "") + Path(img_path).stem.replace(" ", "_")
        cov_d = a.sat_coverage if sat else a.coverage
        blk, vf, tfr = (a.sat_block, a.sat_val, a.sat_test) if sat else (a.block, a.val, a.test)
        sat_val_cols = None
        if not Path(img_path).exists():
            print("missing, skipped:", img_path); continue
        with rasterio.open(img_path) as src:
            ib = src.bounds
            F_ = feats.to_crs(src.crs)
            near = F_.buffer(cov_d).union_all() if hasattr(F_, "union_all") else F_.buffer(cov_d).unary_union
            if sat:   # val = x-columns holding ~sat_val of the labelled road length inside the scene
                clip = lcore.to_crs(src.crs).clip(box(*ib))
                col_len = {}
                for g in clip.geometry:
                    k = math.floor(g.centroid.x / blk); col_len[k] = col_len.get(k, 0) + g.area
                total, acc, sat_val_cols = sum(col_len.values()), 0.0, set()
                for k in sorted(col_len, key=lambda k: hashlib.md5(f"c{k}".encode()).hexdigest()):
                    if acc >= vf * total: break
                    sat_val_cols.add(k); acc += col_len[k]
                print(f"{name}: satellite val columns {sorted(sat_val_cols)} = {acc/max(total,1):.0%} of labelled road area")
                split_of = lambda x, y: "val" if math.floor(x / blk) in sat_val_cols else "train"
            else:
                split_of = lambda x, y: block_split(x, y, blk, vf, tfr)
            ib = src.bounds
            P = polys.to_crs(src.crs); C = lcore.to_crs(src.crs); O = louter.to_crs(src.crs)
            ann = box(*ib)
            if not (P.intersects(ann).any() or C.intersects(ann).any()):
                print("skip (no labels):", img_path); continue
            for gsd in a.gsd:
                if gsd < min(src.res) * 0.99:
                    print(f"skip {name} @ {gsd} m (finer than native {src.res[0]:.3f})"); continue
                span = T * gsd
                for split_pass, stride_px in (("train", a.stride), ("eval", T)):
                    step = stride_px * gsd
                    ys = np.arange(ib.top, ib.bottom + span, -step)
                    if sat:   # client labels sit along the scene's southern edge: align rows to the bottom
                        ys = np.arange(ib.bottom + span, ib.top + 1e-6, step)[::-1]
                    xs = np.arange(ib.left, ib.right - span + step, step)
                    for top in ys:
                        for left in xs:
                            bounds = (left, top - span, left + span, top)
                            cx, cy = left + span / 2, top - span / 2
                            if not near.intersects(box(*bounds)):
                                continue
                            split = split_of(cx, cy)
                            if (split == "train") != (split_pass == "train"):
                                continue
                            if split == "train":   # drop train tiles touching a val/test block (no leakage)
                                corners = {split_of(x, y)
                                           for x in (bounds[0] + 1e-3, bounds[2] - 1e-3) for y in (bounds[1] + 1e-3, bounds[3] - 1e-3)}
                                if corners != {"train"}:
                                    continue
                            rgb, m = read_tile(src, bounds, T)
                            valid = m & ~(rgb.max(0) <= 3) & ~(rgb.min(0) >= 252)
                            if valid.mean() < (0.4 if sat else a.min_valid):
                                continue
                            tf = from_origin(left, top, gsd, gsd)
                            road = burn(P, bounds, tf, (T, T)) | burn(C, bounds, tf, (T, T))
                            outer = burn(O, bounds, tf, (T, T))
                            mask = np.where(road > 0, 1, 0).astype(np.uint8)
                            mask[(outer > 0) & (road == 0)] = 255
                            mask[~valid] = 255
                            mask[~coverage_mask(F_, bounds, gsd, T, cov_d) & (mask != 1)] = 255
                            if (mask != 255).mean() < a.min_coverage:
                                continue
                            prot = 0.0
                            if protect is not None and split == "train" and (sat or a.protect_on == "all"):
                                hit = (protect(np.moveaxis(rgb, 0, -1)) > a.protect_thr) & (mask == 0)
                                mask[hit] = 255; prot = float(hit.mean())
                            road_frac = (mask == 1).mean()
                            if road_frac == 0 and rng.random() > a.neg_keep:
                                continue
                            fn = f"{name}_g{int(round(gsd*100)):03d}_{int(left)}_{int(top)}.png"
                            img = np.moveaxis(rgb, 0, -1)
                            variants = [(fn, img, kind)]
                            if not sat and a.drone_mode != "raw":
                                seed = int(hashlib.md5(fn.encode()).hexdigest()[:8], 16)
                                sim = satellite_look(img, seed)
                                sim[~valid] = 0
                                variants = ([] if a.drone_mode == "simsat" else variants) + [("simsat_" + fn, sim, "simsat")]
                            for vfn, vimg, vkind in variants:
                                Image.fromarray(vimg).save(out / split / "images" / vfn)
                                Image.fromarray(mask).save(out / split / "masks" / vfn)
                                stats.append(dict(file=vfn, image=name, kind=vkind, gsd=gsd, split=split, road=float(road_frac),
                                                  ignore=float((mask == 255).mean()), protected=prot))
    df = pd.DataFrame(stats)
    if df.empty:
        raise SystemExit("no tiles written")
    df.to_csv(out / "processed/tiles.csv", index=False)
    summary = df.groupby(["split", "image", "gsd"]).agg(tiles=("file", "count"), road=("road", "mean")).round(3)
    print(summary.to_string())
    print(df.groupby(["split", "kind"]).agg(tiles=("file", "count"), road=("road", "mean"),
                                            protected=("protected", "mean")).round(3).to_string())
    json.dump(vars(a), open(out / "processed/prepare_args.json", "w"), indent=2)


if __name__ == "__main__":
    main()
