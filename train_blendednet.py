"""
Train GeoTransolver on BlendedNet surface CFD, following the same recipe as
train_official.py: Adam + OneCycleLR stepped per optimizer step (skipped when
the fp16 GradScaler overflows), automatic resume from last.pt (atomic save),
held-out test metrics every 10 epochs, small argparse CLI.

Each BlendedNet case is one BWB geometry at one flight condition. The cache
(built by blendednet_dataset.py) stores a fixed-N surface point cloud per case:

    pos        (N, 3)  surface xyz, recentered and scaled in the Dataset
    geometry   (N, 3)  surface normals (GeoTransolver geometry stream)
    condition  (C,)    flight condition + geometry params
    target     (N, F)  converged surface fields (Cp, Cfx, Cfy, Cfz)
    constants  (K,)    per-case aero coefficients CD / CL / CMy

Kaggle usage (data attached as an input dataset, outputs in /kaggle/working):

    !python train_blendednet.py --amp
    !python train_blendednet.py --amp --data /kaggle/input/<dataset>   # explicit
    !python train_blendednet.py --evaluate                              # test metrics only

Re-running the same command resumes from <out>/last.pt.
"""

import argparse
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from blendednet_dataset import BlendedNetDataset
from config import BLENDEDNET_CACHE_ARCHIVE, BLENDEDNET_CACHE_DIR, BLENDEDNET_CKPT_DIR
from geotransolver import GeoTransolver

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")

EPOCHS = 200
LR = 1e-3
BATCH_SIZE = 8
SEED = 0
CONST_LOSS_WEIGHT = 1.0   # only used when the cache has constant targets
NUM_WORKERS = 2
EVAL_EVERY = 10
FIELD_NAMES = ("cp", "cf_x", "cf_y", "cf_z")
CONST_NAMES = ("CD", "CL", "CMy")

# model: same size as the Transolver in train_official.py
MODEL_KWARGS = dict(dim=256, depth=8, heads=8, dim_head=32, num_slices=32,
                    mlp_ratio=2, dropout=0.0,
                    local_radii=(0.05, 0.25), local_neighbors=(8, 32), local_hidden=32)


# --------------------------------------------------------------------------
# Locating / unpacking the cache
# --------------------------------------------------------------------------
def find_cache(data: Path | None, work_dir: Path) -> Path:
    """Return a directory containing manifest.json + the case .npz files.

    `data` may be that directory, a parent of it (searched recursively, e.g.
    /kaggle/input/<dataset>), or a .tar.gz of it (extracted into work_dir,
    since /kaggle/input is read-only). With no `data`, look under
    /kaggle/input, then fall back to the paths in config.py.
    """
    candidates = [data] if data else [KAGGLE_INPUT, BLENDEDNET_CACHE_DIR, BLENDEDNET_CACHE_ARCHIVE]
    for root in candidates:
        if root is None or not root.exists():
            continue
        if root.is_file() and root.name.endswith((".tar.gz", ".tgz")):
            return _extract(root, work_dir)
        hits = sorted(root.rglob("manifest.json"))
        if hits:
            return hits[0].parent
        archives = sorted(root.rglob("*.tar.gz")) if root.is_dir() else []
        if archives:
            return _extract(archives[0], work_dir)
    raise SystemExit(f"no BlendedNet cache (manifest.json or .tar.gz) found; tried {candidates}. "
                     f"Pass --data pointing at it.")


def _extract(archive: Path, work_dir: Path) -> Path:
    dest = work_dir / "blendednet_cache_extracted"
    hits = sorted(dest.rglob("manifest.json")) if dest.exists() else []
    if not hits:
        print(f"extracting {archive} -> {dest}", flush=True)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest)
        hits = sorted(dest.rglob("manifest.json"))
    if not hits:
        raise SystemExit(f"{archive} extracted to {dest} but contains no manifest.json")
    return hits[0].parent


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def make_datasets(cache_dir: Path, out_dir: Path):
    """Archive train/test split + train-split stats, both written into the cache
    by blendednet_dataset.py (same as the ShapeNet-Car param0 test fold)."""
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    if not manifest.get("train_ids") or not manifest.get("test_ids"):
        raise SystemExit(f"{cache_dir}/manifest.json has no train_ids/test_ids -- this is an old cache; "
                         f"rebuild it with blendednet_dataset.py")
    train = BlendedNetDataset(cache_dir, case_ids=manifest["train_ids"])      # stats: cache stats.npz
    test = BlendedNetDataset(cache_dir, case_ids=manifest["test_ids"], stats=train.stats)
    np.savez(out_dir / "norm_stats.npz", **train.stats)
    print(f"data: train={len(train)} test={len(test)} num_points={manifest.get('num_points')}\n"
          f"  condition={manifest['global_feat_keys']}\n  constants={manifest['const_keys']}", flush=True)
    return train, test, train.stats


def make_loader(ds, batch_size, shuffle, device):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
                      persistent_workers=NUM_WORKERS > 0)


def build_model(sample):
    pos, geometry, condition, target, constants = sample
    return GeoTransolver(
        space_dim=pos.shape[-1], geom_dim=geometry.shape[-1],
        cond_dim=condition.shape[-1] or None,
        out_channels=target.shape[-1],
        num_constants=constants.shape[-1] or None,
        **MODEL_KWARGS,
    )


# --------------------------------------------------------------------------
# Loss / forward
# --------------------------------------------------------------------------
def forward_loss(model, batch, device):
    pos, geometry, condition, target, constants = (t.to(device, non_blocking=True) for t in batch)
    field_pred, const_pred = model(pos, geometry, condition if condition.shape[-1] > 0 else None)
    loss = F.mse_loss(field_pred, target)
    if const_pred is not None:
        loss = loss + CONST_LOSS_WEIGHT * F.mse_loss(const_pred, constants)
    return loss


# --------------------------------------------------------------------------
# Evaluation: per-case relative L2 in physical units (like the official
# script's surface / volume metrics), plus the aero constants if predicted.
# --------------------------------------------------------------------------
def rel_l2(pred, true, dim):
    return np.linalg.norm(pred - true, axis=dim) / (np.linalg.norm(true, axis=dim) + 1e-12)


@torch.no_grad()
def evaluate(model, loader, stats, device, amp):
    model.eval()
    field_l2, const_pred_all, const_true_all = [], [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        pos, geometry, condition, target, constants = (t.to(device, non_blocking=True) for t in batch)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            field_pred, const_pred = model(pos, geometry, condition if condition.shape[-1] > 0 else None)
        pred = field_pred.float().cpu().numpy() * stats["target_std"] + stats["target_mean"]
        true = target.cpu().numpy() * stats["target_std"] + stats["target_mean"]
        field_l2.append(rel_l2(pred, true, dim=1))                       # (B, F), per case per field
        if const_pred is not None:
            const_pred_all.append(const_pred.float().cpu().numpy() * stats["const_std"] + stats["const_mean"])
            const_true_all.append(constants.cpu().numpy() * stats["const_std"] + stats["const_mean"])

    field_l2 = np.concatenate(field_l2).mean(0)
    metrics = {name: float(v) for name, v in zip(FIELD_NAMES, field_l2)}
    metrics["surface"] = float(field_l2.mean())
    if const_pred_all:
        cp_, ct_ = np.concatenate(const_pred_all), np.concatenate(const_true_all)
        for i, name in enumerate(CONST_NAMES[: ct_.shape[1]]):
            metrics[f"{name}_rel"] = float(np.mean(np.abs(cp_[:, i] - ct_[:, i]) / (np.abs(ct_[:, i]) + 1e-12)))
            metrics[f"{name}_rho"] = float(spearmanr(ct_[:, i], cp_[:, i])[0])
    return metrics


def report(metrics):
    print("  ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="cache dir, its parent, or blendednet_cache.tar.gz "
                                                   "(default: search /kaggle/input, then config.py paths)")
    parser.add_argument("--out", type=Path, default=None,
                        help="checkpoint dir (default: /kaggle/working/checkpoints_blendednet on Kaggle)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    on_kaggle = KAGGLE_WORKING.exists()
    work_dir = KAGGLE_WORKING if on_kaggle else Path(".")
    out_dir = args.out or (KAGGLE_WORKING / "checkpoints_blendednet" if on_kaggle else BLENDEDNET_CKPT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = find_cache(args.data, work_dir)
    print(f"cache: {cache_dir}  out: {out_dir}", flush=True)
    train_ds, test_ds, stats = make_datasets(cache_dir, out_dir)
    train_loader = make_loader(train_ds, args.batch_size, True, device)
    test_loader = make_loader(test_ds, args.batch_size, False, device)

    model = build_model(train_ds[0]).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}")
    last = out_dir / "last.pt"
    amp = args.amp and device.type == "cuda"

    if args.evaluate:
        model.load_state_dict(torch.load(last, map_location=device)["model"])
        report(evaluate(model, test_loader, stats, device, amp))
        return

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=(len(train_loader) + 1) * args.epochs, final_div_factor=1000.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def step(batch):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = forward_loss(model, batch, device)
        scaler.scale(loss).backward()
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:   # skip the schedule on fp16-overflow steps
            scheduler.step()
        return loss.detach()

    if args.benchmark:
        model.train()
        batches = []
        for batch in train_loader:
            batches.append(batch)
            if len(batches) == 25:
                break
        for batch in batches[:5]:
            step(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        for batch in batches[5:]:
            loss = step(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = (time.time() - start) / len(batches[5:])
        n = len(train_loader)
        print(f"last loss {loss.item():.4f}  loss scale {scaler.get_scale():.0f}")
        print(f"{seconds:.3f} s/step  {seconds * n / 60:.1f} min/epoch  "
              f"{seconds * n * args.epochs / 3600:.1f} h for {args.epochs} epochs")
        if device.type == "cuda":
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return

    first = 0
    if last.exists():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first = state["epoch"] + 1
        print(f"resuming at epoch {first}")
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"starting from the weights in {args.init}")

    for epoch in range(first, args.epochs):
        model.train()
        torch.manual_seed(SEED * 100003 + epoch)   # reproducible shuffle order per epoch when resuming
        total = 0.0
        with tqdm(train_loader, desc=f"epoch {epoch}", leave=True) as pbar:
            for count, batch in enumerate(pbar, 1):
                total += step(batch).item()
                pbar.set_postfix(loss=f"{total / count:.5f}", refresh=False)
        temporary = last.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch), temporary)
        temporary.replace(last)
        if (epoch + 1) % EVAL_EVERY == 0 or epoch == args.epochs - 1:
            report(evaluate(model, test_loader, stats, device, amp))


if __name__ == "__main__":
    main()
