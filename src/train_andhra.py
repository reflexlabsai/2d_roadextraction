"""Fine-tune the DeepGlobe SegFormer-B2 (models/segformer-b2-v2) on the Andhra client tiles
built by src/prepare_andhra.py. Masks: 0 background, 1 road, 255 ignore.

Real satellite tiles (sat_*) are oversampled, drone tiles get a satellite-style degradation with
probability --sat-sim, and drone / satellite val IoU are reported separately each epoch.
The starting model is only read; results go to --save-dir (default models/segformer-b2-andhra).
"""
import argparse, json, random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IGNORE = 255

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/andhra")
p.add_argument("--init", default="models/segformer-b2-v2", help="model to start from (read only)")
p.add_argument("--save-dir", default="models/segformer-b2-andhra")
p.add_argument("--output-dir", default="outputs/andhra_finetune")
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--batch-size", type=int, default=2)
p.add_argument("--accumulation", type=int, default=4)
p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--replay-dir", default="dataset/deepglobe/train",
               help="DeepGlobe tiles mixed in each epoch so the model keeps its satellite skill ('' to disable)")
p.add_argument("--replay-count", type=int, default=300, help="DeepGlobe tiles drawn per epoch")
p.add_argument("--sat-repeat", type=int, default=4, help="times each real satellite tile (sat_*) is used per epoch")
p.add_argument("--sat-sim", type=float, default=0.6, help="probability of satellite-style degradation on drone tiles")
p.add_argument("--select", default="mean",
               help="val sets whose mean IoU picks the best model: 'mean' (all), or names joined by '+', e.g. sat+osm")
p.add_argument("--patience", type=int, default=8, help="stop after this many epochs without val IoU gain")
p.add_argument("--resume", action="store_true")
p.add_argument("--smoke", action="store_true", help="few batches only, to check the setup")
args = p.parse_args()

DATA, SAVE_DIR, OUT = Path(args.data), Path(args.save_dir), Path(args.output_dir)
CHECKPOINT = SAVE_DIR / "training_checkpoint.pt"
if SAVE_DIR.resolve() == Path(args.init).resolve():
    raise SystemExit("--save-dir must differ from --init (the starting model would be overwritten)")
SAVE_DIR.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
random.seed(42); np.random.seed(42); torch.manual_seed(42)

print("=" * 60); print("ANDHRA CLIENT FINE-TUNING"); print("=" * 60)
print("Device:", DEVICE, torch.cuda.get_device_name(0) if USE_AMP else "")
print("Init model:", args.init, "->", SAVE_DIR)
for k in ("epochs", "batch_size", "accumulation", "lr", "replay_count"):
    print(f"{k}: {getattr(args, k)}")

processor = SegformerImageProcessor.from_pretrained(args.init, do_reduce_labels=False,
                                                    size={"height": 512, "width": 512})


def satellite_look(img):
    """Make a sharp drone tile look like 30-50 cm satellite imagery (softer, hazier, noisier, compressed)."""
    a = np.array(img)
    h, w = a.shape[:2]
    f = random.uniform(1.5, 3.0)                                  # optical softness / lower true resolution
    small = cv2.resize(a, (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
    a = cv2.resize(small, (w, h), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    a = a.astype(np.float32)
    if random.random() < 0.6:                                     # atmospheric haze
        k = random.uniform(0.05, 0.25); a = a * (1 - k) + random.uniform(150, 210) * k
    if random.random() < 0.7:                                     # sensor colour / white balance
        a = a * np.array([random.uniform(.9, 1.1) for _ in range(3)], np.float32)
    if random.random() < 0.5:                                     # desaturate
        g = a.mean(2, keepdims=True); s = random.uniform(.5, .9); a = g + (a - g) * s
    if random.random() < 0.6:
        a = a + np.random.normal(0, random.uniform(2, 6), a.shape).astype(np.float32)
    a = np.clip(a, 0, 255).astype(np.uint8)
    if random.random() < 0.3:                                     # pan-sharpening style halo
        bl = cv2.GaussianBlur(a, (0, 0), 1.5); a = cv2.addWeighted(a, 1.4, bl, -0.4, 0)
    if random.random() < 0.7:                                     # ECW/JPEG compression
        ok, enc = cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, random.randint(30, 75)])
        a = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
    return Image.fromarray(np.ascontiguousarray(a))


class RoadTiles(Dataset):
    def __init__(self, base, train, files=None, sat_sim=0.0):
        self.base, self.train, self.sat_sim = Path(base), train, sat_sim
        self.images = files if files is not None else sorted((self.base / "images").glob("*.png"))
        if not self.images:
            raise RuntimeError(f"No images in {self.base}/images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path = self.images[i]
        image = Image.open(path).convert("RGB")
        mask = np.array(Image.open(self.base / "masks" / path.name).convert("L"))
        mask = np.where(mask == IGNORE, IGNORE, (mask > 0).astype(np.uint8)).astype(np.uint8)
        if self.train:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT); mask = mask[:, ::-1]
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM); mask = mask[::-1, :]
            k = random.randint(0, 3)
            image = image.rotate(90 * k); mask = np.rot90(mask, k)      # both counter-clockwise
            for enh, lo, hi in ((ImageEnhance.Brightness, .75, 1.25), (ImageEnhance.Contrast, .75, 1.25),
                                (ImageEnhance.Color, .7, 1.3)):
                if random.random() < 0.7:
                    image = enh(image).enhance(random.uniform(lo, hi))
            if self.sat_sim and not path.name.startswith(("sat_", "simsat_", "osm_")) and random.random() < self.sat_sim:
                image = satellite_look(image)
            elif random.random() < 0.2:
                image = Image.fromarray(cv2.GaussianBlur(np.array(image), (0, 0), random.uniform(.5, 1.2)))
            mask = np.ascontiguousarray(mask)
        road = (mask == 1).astype(np.uint8)
        edge = cv2.dilate(cv2.morphologyEx(road, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)),
                          np.ones((5, 5), np.uint8))
        enc = processor(images=image, return_tensors="pt")
        return {"pixel_values": enc["pixel_values"][0],
                "labels": torch.from_numpy(mask.astype(np.int64)),
                "edges": torch.from_numpy(edge).float()}


_train_files = sorted((DATA / "train" / "images").glob("*.png"))
_sat_train = [f for f in _train_files if f.name.startswith("sat_")]
train_ds = RoadTiles(DATA / "train", True, _train_files + _sat_train * max(args.sat_repeat - 1, 0), sat_sim=args.sat_sim)
_val_files = sorted((DATA / "val" / "images").glob("*.png"))
val_sets = {"drone": [f for f in _val_files if not f.name.startswith(("sat_", "simsat_", "osm_"))],
            "simsat": [f for f in _val_files if f.name.startswith("simsat_")],
            "sat": [f for f in _val_files if f.name.startswith("sat_")],
            "osm": [f for f in _val_files if f.name.startswith("osm_")]}
val_sets = {k: RoadTiles(DATA / "val", False, v) for k, v in val_sets.items() if v}
val_ds = ConcatDataset(list(val_sets.values()))
test_ds = RoadTiles(DATA / "test", False) if any((DATA / "test" / "images").glob("*.png")) else None
print(f"real satellite train tiles: {len(_sat_train)} (x{args.sat_repeat}) | val sets: " +
      ", ".join(f"{k} {len(v)}" for k, v in val_sets.items()))
replay_all = []
if args.replay_dir and args.replay_count > 0 and Path(args.replay_dir, "images").exists():
    replay_all = sorted(Path(args.replay_dir, "images").glob("*.png"))
print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds) if test_ds else 0} | DeepGlobe replay pool {len(replay_all)}")


def make_train_loader():
    ds = train_ds
    if replay_all:
        ds = ConcatDataset([train_ds, RoadTiles(args.replay_dir, True, random.sample(replay_all, min(args.replay_count, len(replay_all))))])
    return DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                      pin_memory=USE_AMP, drop_last=True, persistent_workers=False)


val_loaders = {k: DataLoader(v, batch_size=args.batch_size, num_workers=args.workers, pin_memory=USE_AMP)
               for k, v in val_sets.items()}


def evaluate_val(max_batches=None):
    res = {k: evaluate(l, max_batches) for k, l in val_loaders.items()}
    keys = list(res) if args.select == "mean" else [k for k in args.select.split("+") if k in res]
    if not keys:
        raise SystemExit(f"--select {args.select}: none of these val sets exist ({list(res)})")
    return sum(res[k]["iou"] for k in keys) / len(keys), res
test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=USE_AMP) if test_ds else None

model = SegformerForSemanticSegmentation.from_pretrained(
    args.init, num_labels=2, id2label={0: "background", 1: "road"}, label2id={"background": 0, "road": 1}).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)


def combined_loss(logits, labels, edges):
    logits = logits.float()
    valid = (labels != IGNORE).float()
    ce = F.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="none")
    w = (1.0 + 2.0 * edges) * valid
    ce_loss = (ce * w).sum() / w.sum().clamp(min=1)
    prob = torch.softmax(logits, 1)[:, 1] * valid
    tgt = (labels == 1).float()
    dice = (2 * (prob * tgt).sum() + 1e-6) / (prob.sum() + tgt.sum() + 1e-6)
    return 0.5 * ce_loss + 0.5 * (1 - dice)


def evaluate(loader, max_batches=None):
    model.eval(); tp = fp = fn = tn = 0
    with torch.inference_mode():
        for b, batch in enumerate(tqdm(loader, desc="Evaluating", leave=False)):
            if max_batches and b >= max_batches:
                break
            x = batch["pixel_values"].to(DEVICE); y = batch["labels"].to(DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(pixel_values=x).logits
            pred = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
            v = y != IGNORE
            tp += ((pred == 1) & (y == 1) & v).sum().item(); fp += ((pred == 1) & (y == 0) & v).sum().item()
            fn += ((pred == 0) & (y == 1) & v).sum().item(); tn += ((pred == 0) & (y == 0) & v).sum().item()
    return {"iou": tp / max(tp + fp + fn, 1), "dice": 2 * tp / max(2 * tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1)}


def show_val(tag, score, res):
    for k, m in res.items():
        show(f"{tag} [{k}]", m)
    print(f"{tag} selection score ({args.select} IoU): {score*100:.2f}%")


def show(tag, m):
    print(f"{tag}: IoU {m['iou']*100:.2f}% | Dice {m['dice']*100:.2f}% | P {m['precision']*100:.2f}% | R {m['recall']*100:.2f}%")


start_epoch, best_iou, history, stale = 0, -1.0, [], 0
if args.resume:
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
    start_epoch, best_iou, history, stale = ck["epoch"], ck["best_iou"], ck["history"], ck.get("stale", 0)
    print("Resuming from epoch", start_epoch + 1)
else:
    score, res = evaluate_val(2 if args.smoke else None)
    show_val("Baseline (starting model) val", score, res)
    history.append({"epoch": 0, "loss": None, "score": score, **{k: v for k, v in res.items()}})
    best_iou = score      # only save a model that beats the starting one
    model.save_pretrained(SAVE_DIR); processor.save_pretrained(SAVE_DIR)

for epoch in range(start_epoch, args.epochs):
    model.train(); optimizer.zero_grad(set_to_none=True)
    loader = make_train_loader(); total, n = 0.0, 0
    bar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")
    for step, batch in enumerate(bar):
        if args.smoke and step >= 8:
            break
        x = batch["pixel_values"].to(DEVICE); y = batch["labels"].to(DEVICE); e = batch["edges"].to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(pixel_values=x).logits
            logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = combined_loss(logits, y, e)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        scaler.scale(loss / args.accumulation).backward()
        if (step + 1) % args.accumulation == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        total += loss.item(); n += 1
        bar.set_postfix(loss=f"{loss.item():.4f}")
    scheduler.step()
    score, res = evaluate_val(2 if args.smoke else None)
    history.append({"epoch": epoch + 1, "loss": total / max(n, 1), "score": score, **res})
    print("\n" + "=" * 50); print(f"Epoch {epoch+1} loss {total/max(n,1):.4f}"); show_val("Val", score, res)
    if score > best_iou:
        best_iou, stale = score, 0
        model.save_pretrained(SAVE_DIR); processor.save_pretrained(SAVE_DIR); print("Best model saved")
    else:
        stale += 1
    torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "best_iou": best_iou,
                "history": history, "stale": stale}, CHECKPOINT)
    json.dump(history, open(OUT / "training_history.json", "w"), indent=2)
    print("=" * 50)
    if stale >= args.patience:
        print(f"No val improvement for {args.patience} epochs, stopping"); break

h = [r for r in history if r["epoch"] > 0]
if h:
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot([r["epoch"] for r in h], [r["loss"] for r in h]); ax[0].set_title("Training loss")
    for a, k in ((ax[1], "iou"), (ax[2], "recall")):
        for s in val_sets:
            a.plot([r["epoch"] for r in history], [r[s][k] for r in history], marker="o", label=s)
        a.set_title(f"Val road {k}"); a.legend()
    for a in ax: a.set_xlabel("Epoch"); a.grid(True)
    plt.tight_layout(); plt.savefig(OUT / "training_graph.png", dpi=150); plt.close(fig)

if test_loader:
    model = SegformerForSemanticSegmentation.from_pretrained(SAVE_DIR).to(DEVICE)
    test = evaluate(test_loader, 2 if args.smoke else None)
    print("\n" + "=" * 60); show("FINAL TEST (best model)", test); print("=" * 60)
    json.dump(test, open(OUT / "test_metrics.json", "w"), indent=2)
print("Best model:", SAVE_DIR, "| best val score:", round(best_iou, 4), "| results:", OUT)
