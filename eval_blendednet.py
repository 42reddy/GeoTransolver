"""
Evaluate a trained BlendedNet GeoTransolver and produce portfolio assets:

  1. Test-set metrics (printed + metrics.json): per-case relative L2 for
     Cp / Cf_x / Cf_y / Cf_z / |Cf|, and for the aero coefficients CD / CL / CMy
     the MAPE, R^2 and Spearman rank correlation (does the model rank designs
     correctly?), plus inference time.
  2. Static figures (PNG): error distributions, coefficient parity plots,
     error vs. flight condition, point-wise density plots.
  3. ONE standalone, offline 3D viewer (blendednet_viewer.html): ground truth
     | prediction | |error| side by side, on the real full-resolution meshes.

The model was trained on 4096-point random subsamples. To show the full mesh
we run it over *every* vertex of the original mesh in random 4096-point chunks
(the same input distribution as training), so no vertex is interpolated or
faked -- each shown prediction is a genuine forward-pass output. The mesh is
then decimated for the web, and the showcase cases are picked at fixed error
quantiles (not cherry-picked).

Kaggle usage (after training; the raw zip must still exist, e.g. in /tmp):

    !python eval_blendednet.py --data <cache dir> --zip /tmp/blendednet_raw/BlendedNet_Dataset_Released.zip
"""

import argparse
import json
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from blendednet_dataset import FIELDS, BlendedNetDataset
from blendednet_viewer import BlobWriter, build_html, make_luts, quantize
from config import BLENDEDNET_CKPT_DIR, BLENDEDNET_RAW_DIR
from train_blendednet import KAGGLE_WORKING, build_model, find_cache

SEED = 0
FIELD_LABELS = ("Cp", "Cf_x", "Cf_y", "Cf_z")
# (key, button label, colormap) -- the viewer's field picker
VIEW_FIELDS = (("cp", "Cp", "coolwarm"), ("cfmag", "|Cf|", "viridis"),
               ("cf_x", "Cf x", "coolwarm"), ("cf_y", "Cf y", "coolwarm"), ("cf_z", "Cf z", "coolwarm"))
COND_LABELS = {"alt_kft": "Altitude (kft)", "Re": "Reynolds no.", "M_inf": "Mach", "alpha_deg": "α (deg)",
               "beta_deg": "β (deg)"}
ERR_CMAP = "inferno"
PLOT_COLORS = {"accent": "#4C78FF", "warm": "#FF7A59", "grey": "#8A94A8", "ink": "#1b2233"}


# --------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------
def rel_l2(pred, true, axis):
    return np.linalg.norm(pred - true, axis=axis) / (np.linalg.norm(true, axis=axis) + 1e-12)


def cf_mag(a):
    return np.linalg.norm(a[..., 1:4], axis=-1)


@torch.no_grad()
def forward(model, pos, geom, cond, device, amp):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        field, const = model(pos.to(device), geom.to(device), cond.to(device) if cond.shape[-1] else None)
    return field.float().cpu().numpy(), None if const is None else const.float().cpu().numpy()


def evaluate_cached(model, ds, device, amp, pts_per_case=256):
    """Metrics over the held-out test cases at the cached 4096 points."""
    model.eval()
    st, rng = ds.stats, np.random.default_rng(SEED)
    out = {k: [] for k in ("rel", "rel_mag", "c_pred", "c_true", "cond", "pt_pred", "pt_true")}
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)
    for pos, geom, cond, target, consts in tqdm(loader, desc="eval test set"):
        field, cpred = forward(model, pos, geom, cond, device, amp)
        pred = field * st["target_std"] + st["target_mean"]
        true = target.numpy() * st["target_std"] + st["target_mean"]
        out["rel"].append(rel_l2(pred, true, axis=1))                       # (B, 4)
        out["rel_mag"].append(rel_l2(cf_mag(pred), cf_mag(true), axis=1))   # (B,)
        out["cond"].append(cond.numpy() * st["cond_std"] + st["cond_mean"])
        if cpred is not None:
            out["c_pred"].append(cpred * st["const_std"] + st["const_mean"])
            out["c_true"].append(consts.numpy() * st["const_std"] + st["const_mean"])
        pick = rng.integers(0, pred.shape[1], size=pts_per_case)
        out["pt_pred"].append(pred[:, pick].reshape(-1, pred.shape[-1]))
        out["pt_true"].append(true[:, pick].reshape(-1, pred.shape[-1]))
    return {k: np.concatenate(v) for k, v in out.items() if v}


def time_inference(model, ds, device, amp, n=20):
    model.eval()
    items = [ds[i] for i in range(min(n + 3, len(ds)))]
    times = []
    for i, (pos, geom, cond, *_ ) in enumerate(items):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        forward(model, pos[None], geom[None], cond[None], device, amp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= min(3, len(items) - 1):              # first calls = warmup
            times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000)


def summarize(res, manifest, n_params, infer_ms, epoch):
    S = {"n_test": int(len(res["rel"])), "params_m": n_params / 1e6, "infer_ms": infer_ms, "epoch": epoch,
         "rel_mean": {**{n: float(res["rel"][:, i].mean()) for i, n in enumerate(FIELD_LABELS)},
                      "|Cf|": float(res["rel_mag"].mean())},
         "rel_median": {**{n: float(np.median(res["rel"][:, i])) for i, n in enumerate(FIELD_LABELS)},
                        "|Cf|": float(np.median(res["rel_mag"]))},
         "consts": {}}
    S["surface_mean"] = float(res["rel"].mean())
    if "c_pred" in res:
        for i, name in enumerate(manifest["const_keys"]):
            p, t = res["c_pred"][:, i], res["c_true"][:, i]
            S["consts"][name] = {
                "mape": float(np.mean(np.abs(p - t) / (np.abs(t) + 1e-12))),
                "mae": float(np.mean(np.abs(p - t))),
                "r2": float(1 - ((p - t) ** 2).sum() / (((t - t.mean()) ** 2).sum() + 1e-12)),
                "rho": float(spearmanr(t, p)[0]),
            }
    return S


def print_summary(S):
    print(f"\ntest cases: {S['n_test']}   epoch {S['epoch']}   {S['params_m']:.2f}M params   "
          f"{S['infer_ms']:.1f} ms / forward pass")
    print("relative L2 (mean / median):")
    for k in S["rel_mean"]:
        print(f"  {k:6s} {S['rel_mean'][k]:.4f} / {S['rel_median'][k]:.4f}")
    for k, v in S["consts"].items():
        print(f"  {k:4s} MAPE {v['mape']:.4f}   R² {v['r2']:.4f}   Spearman {v['rho']:.4f}")


# --------------------------------------------------------------------------
# Static figures
# --------------------------------------------------------------------------
def make_plots(res, S, manifest, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444",
        "axes.titleweight": "semibold", "axes.titlesize": 11.5, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.6, "legend.frameon": False,
    })
    C = PLOT_COLORS

    # 1 -- per-case error distributions per field
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.25, 1]})
    data = [res["rel"][:, i] * 100 for i in range(4)] + [res["rel_mag"] * 100]
    names = list(FIELD_LABELS) + ["|Cf|"]
    parts = axes[0].violinplot(data, showmedians=True, showextrema=False, widths=0.8)
    for b in parts["bodies"]:
        b.set_facecolor(C["accent"]); b.set_alpha(0.55); b.set_edgecolor("none")
    parts["cmedians"].set_color(C["ink"])
    axes[0].set_xticks(range(1, 6), names)
    axes[0].set_ylabel("relative L2 error per case (%)")
    axes[0].set_title("Surface-field error across test cases")
    for i, d in enumerate(data):
        axes[0].text(i + 1, np.percentile(d, 99.5), f"{np.mean(d):.1f}%", ha="center", va="bottom",
                     fontsize=9, color=C["grey"])
    overall = res["rel"].mean(1) * 100
    axes[1].hist(overall, bins=40, color=C["accent"], alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[1].axvline(np.median(overall), color=C["warm"], lw=1.8, label=f"median {np.median(overall):.1f}%")
    axes[1].set_xlabel("mean relative L2 over the 4 fields (%)"); axes[1].set_ylabel("# test cases")
    axes[1].set_title("Per-case overall error"); axes[1].legend()
    axes[1].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.savefig(out_dir / "fig1_error_distribution.png"); plt.close(fig)

    # 2 -- coefficient parity plots
    if "c_pred" in res:
        keys = manifest["const_keys"]
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.1))
        axes = np.atleast_1d(axes)
        for ax, (i, k) in zip(axes, enumerate(keys)):
            t, p = res["c_true"][:, i], res["c_pred"][:, i]
            lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
            pad = 0.04 * (hi - lo)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=C["grey"], lw=1.2, ls="--", zorder=1)
            ax.scatter(t, p, s=9, alpha=0.45, color=C["accent"], edgecolor="none", zorder=2)
            m = S["consts"][k]
            ax.text(0.04, 0.96, f"R² = {m['r2']:.3f}\nSpearman ρ = {m['rho']:.3f}\nMAPE = {m['mape'] * 100:.1f}%",
                    transform=ax.transAxes, va="top", fontsize=9.5,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ddd"))
            ax.set_xlabel(f"{k} ground truth"); ax.set_ylabel(f"{k} predicted"); ax.set_title(k)
            ax.set_aspect("equal", adjustable="datalim")
        fig.suptitle("Aerodynamic coefficients: predicted vs. ground truth (held-out test set)", y=1.02,
                     fontweight="semibold")
        fig.savefig(out_dir / "fig2_coefficient_parity.png"); plt.close(fig)

    # 3 -- error vs. flight condition
    keys = manifest["global_feat_keys"]
    show = [k for k in ("alpha_deg", "M_inf", "alt_kft", "Re") if k in keys]
    overall = res["rel"].mean(1) * 100
    fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.6), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), show):
        x = res["cond"][:, keys.index(k)]
        ax.scatter(x, overall, s=8, alpha=0.3, color=C["accent"], edgecolor="none")
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 9)))
        if len(edges) > 2:
            which = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            xs = [x[which == b].mean() for b in range(len(edges) - 1) if (which == b).any()]
            ys = [np.median(overall[which == b]) for b in range(len(edges) - 1) if (which == b).any()]
            ax.plot(xs, ys, color=C["warm"], lw=2.2, marker="o", ms=4)
        ax.set_xlabel(COND_LABELS.get(k, k))
    np.atleast_1d(axes)[0].set_ylabel("mean relative L2 (%)")
    fig.suptitle("Where does the model struggle? Error vs. flight condition (orange = binned median)",
                 y=1.03, fontweight="semibold")
    fig.savefig(out_dir / "fig3_error_vs_condition.png"); plt.close(fig)

    # 4 -- point-wise density (pred vs. truth)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for i, ax in enumerate(axes):
        t, p = res["pt_true"][:, i], res["pt_pred"][:, i]
        lo, hi = np.percentile(t, [0.5, 99.5])
        ax.hexbin(t, p, gridsize=70, extent=(lo, hi, lo, hi), bins="log", cmap="viridis", mincnt=1)
        ax.plot([lo, hi], [lo, hi], color=C["warm"], lw=1.2, ls="--")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"{FIELD_LABELS[i]} truth"); ax.set_ylabel(f"{FIELD_LABELS[i]} predicted")
        ax.set_title(f"{FIELD_LABELS[i]}  (rel. L2 {S['rel_mean'][FIELD_LABELS[i]] * 100:.1f}%)")
    fig.suptitle("Point-wise agreement on surface points (log density)", y=1.03, fontweight="semibold")
    fig.savefig(out_dir / "fig4_pointwise_density.png"); plt.close(fig)


# --------------------------------------------------------------------------
# Full-resolution mesh showcase
# --------------------------------------------------------------------------
def read_mesh(zf, names, case_id):
    import pyvista as pv
    member = next((n for n in (f"test/vtk/{case_id}.vtk", f"train/vtk/{case_id}.vtk") if n in names), None)
    if member is None:
        raise FileNotFoundError(f"{case_id}.vtk not in zip")
    with tempfile.TemporaryDirectory(prefix="bn_eval_") as tmp:
        path = Path(tmp) / "m.vtk"
        path.write_bytes(zf.read(member))
        mesh = pv.read(str(path))
    surf = mesh if isinstance(mesh, pv.PolyData) else mesh.extract_surface()
    pos = np.asarray(surf.points, dtype=np.float32)
    target = np.stack([np.asarray(surf.point_data[f], dtype=np.float32) for f in FIELDS], axis=-1)
    normals = np.asarray(surf.compute_normals(point_normals=True, cell_normals=False,
                                              auto_orient_normals=True).point_data["Normals"], dtype=np.float32)
    assert len(normals) == len(pos), "normal computation changed the vertex count"
    return surf, pos, normals, target


def predict_full_mesh(model, ds, pos, normals, cond_raw, device, amp, n_pts, rng, chunk_batch=8):
    """Every vertex predicted exactly once, in random n_pts-point chunks."""
    n, st = len(pos), ds.stats
    perm = rng.permutation(n)
    chunks, valid = [], []
    for s in range(0, n, n_pts):
        idx = perm[s:s + n_pts]
        valid.append(len(idx))
        if len(idx) < n_pts:                                    # pad the tail with extra random vertices
            idx = np.concatenate([idx, rng.choice(n, n_pts - len(idx), replace=False)])
        chunks.append(idx)
    pred = np.zeros((n, len(FIELDS)), dtype=np.float32)
    for b in range(0, len(chunks), chunk_batch):
        group = chunks[b:b + chunk_batch]
        inputs = [ds.prepare_inputs(pos[i], normals[i], cond_raw) for i in group]
        P, G, Cd = (torch.from_numpy(np.stack(a)) for a in zip(*inputs))
        field, _ = forward(model, P, G, Cd, device, amp)
        field = field * st["target_std"] + st["target_mean"]
        for j, idx in enumerate(group):
            k = valid[b + j]
            pred[idx[:k]] = field[j, :k]
    return pred


def showcase_case(model, ds, case_id, case_row, res, manifest, zf, names, args, device, blob):
    surf, pos, normals, target = read_mesh(zf, names, case_id)
    raw = np.load(ds.cache_dir / f"{case_id}.npz")
    pred = predict_full_mesh(model, ds, pos, normals, raw["condition"], device, args.amp,
                             manifest["num_points"], np.random.default_rng(SEED))
    rel_full = {**{n: float(rel_l2(pred[:, i], target[:, i], axis=0)) for i, n in enumerate(FIELD_LABELS)},
                "|Cf|": float(rel_l2(cf_mag(pred), cf_mag(target), axis=0))}

    tri = surf.triangulate()
    red = float(np.clip(1 - args.faces / max(tri.n_cells, 1), 0.0, 0.97))
    dec = tri.decimate(red) if red > 0 else tri
    _, nn = cKDTree(pos).query(np.asarray(dec.points))          # decimated vertex -> nearest original vertex
    faces = dec.faces.reshape(-1, 4)[:, 1:].astype(np.uint32)
    v = np.asarray(dec.points, dtype=np.float32)
    gt_v, pr_v = target[nn], pred[nn]
    print(f"  {case_id}: {len(pos)} verts -> {len(v)} verts / {len(faces)} faces for the web  "
          f"(full-mesh rel L2: {rel_full})")

    index16 = len(v) < 65536
    fields = {}
    series = {"cp": (gt_v[:, 0], pr_v[:, 0]), "cfmag": (cf_mag(gt_v), cf_mag(pr_v)),
              "cf_x": (gt_v[:, 1], pr_v[:, 1]), "cf_y": (gt_v[:, 2], pr_v[:, 2]), "cf_z": (gt_v[:, 3], pr_v[:, 3])}
    for key, (g, p) in series.items():
        lo, hi = (float(x) for x in np.percentile(g, [1, 99]))
        err = np.abs(p - g)
        ehi = float(np.percentile(err, 99)) + 1e-12
        fields[key] = {"gt": blob.add(quantize(g, lo, hi)), "pred": blob.add(quantize(p, lo, hi)),
                       "err": blob.add(quantize(err, 0.0, ehi)), "lo": lo, "hi": hi, "ehi": ehi}

    cond = {k: float(raw["condition"][i]) for i, k in enumerate(manifest["global_feat_keys"])}
    flight = {k: cond[k] for k in ("alt_kft", "M_inf", "Re", "alpha_deg", "beta_deg") if k in cond}
    consts = {}
    if "c_pred" in res:
        for i, k in enumerate(manifest["const_keys"]):
            consts[k] = {"gt": float(res["c_true"][case_row, i]), "pred": float(res["c_pred"][case_row, i])}
    return {
        "id": case_id, "nV": int(len(v)), "nF": int(len(faces)), "index16": index16,
        "pos": blob.add(v), "faces": blob.add(faces.astype(np.uint16 if index16 else np.uint32)),
        "fields": fields, "cond": flight, "consts": consts, "rel": rel_full,
        "label": "", "badge": "",
    }


def build_showcase(model, ds, res, manifest, S, args, device, zip_path, out_dir):
    overall = res["rel"].mean(1)
    order = np.argsort(overall)
    quantiles = np.linspace(0.05, 0.95, args.num_showcase)
    rows = [int(order[int(round(q * (len(order) - 1)))]) for q in quantiles]
    blob, cases = BlobWriter(), []
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for n, row in enumerate(rows):
            case = showcase_case(model, ds, ds.case_ids[row], row, res, manifest, zf, names, args, device, blob)
            case["label"] = f"Case {n + 1}"
            case["badge"] = f"{overall[row] * 100:.1f}% err"
            cases.append(case)

    meta = {
        "title": "BlendedNet surface CFD · GeoTransolver",
        "subtitle": ("A neural surrogate predicts the converged surface pressure (Cp) and skin friction (Cf) "
                     "on blended-wing-body aircraft for any flight condition in a single forward pass. "
                     "Drag to orbit, scroll to zoom; all three panels share one camera."),
        "footer": (f"All cases are held-out test geometries the model never saw during training, chosen at evenly "
                   f"spaced error quantiles (best→worst), not hand-picked. Predictions are real model outputs on "
                   f"every mesh vertex (run in random {manifest['num_points']}-point chunks, as in training) and the "
                   f"mesh is decimated to ~{args.faces // 1000}k faces for the web. Colour scales are shared between "
                   f"truth and prediction (1st–99th percentile of the truth)."),
        "fields": [{"key": k, "label": lab, "cmap": cm, "unit": ""} for k, lab, cm in VIEW_FIELDS],
        "luts": make_luts({cm for _, _, cm in VIEW_FIELDS} | {ERR_CMAP}),
        "errCmap": ERR_CMAP, "condLabels": COND_LABELS,
        "summary": S, "cases": cases,
    }
    build_html(meta, blob.tobytes(), out_dir / "blendednet_viewer.html", out_dir / "_three_cache")


# --------------------------------------------------------------------------
def legacy_test_ids(manifest, seed=0, test_fraction=0.1):
    """Caches built before train/test ids were stored: the original train_blendednet.py
    held out the first 10% of a seed-0 shuffle of case_ids. Reproduce that exactly."""
    ids = list(manifest["case_ids"])
    np.random.default_rng(seed).shuffle(ids)
    return ids[:max(1, int(len(ids) * test_fraction))]


def default_zip():
    for d in (Path("/tmp/blendednet_raw"), BLENDEDNET_RAW_DIR, Path("/kaggle/temp/blendednet_raw")):
        z = d / "BlendedNet_Dataset_Released.zip"
        if z.exists():
            return z
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="cache dir / parent / .tar.gz (default: search like train_blendednet.py)")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--zip", type=Path, default=None, help="BlendedNet_Dataset_Released.zip (for the 3D viewer)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--num-showcase", type=int, default=8)
    ap.add_argument("--faces", type=int, default=50000, help="target faces per showcase mesh")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (training used it); default fp32")
    ap.add_argument("--no-3d", action="store_true")
    args = ap.parse_args()

    on_kaggle = KAGGLE_WORKING.exists()
    ckpt_dir = args.ckpt_dir or (KAGGLE_WORKING / "checkpoints_blendednet" if on_kaggle else BLENDEDNET_CKPT_DIR)
    out_dir = args.out or (KAGGLE_WORKING / "blendednet_eval" if on_kaggle else Path("blendednet_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp = args.amp and device.type == "cuda"

    cache_dir = find_cache(args.data, KAGGLE_WORKING if on_kaggle else Path("."))
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    # Stats: the checkpoint's own norm_stats.npz is what the model was trained with (cache stats.npz as fallback).
    stats_path = ckpt_dir / "norm_stats.npz"
    if not stats_path.exists():
        stats_path = cache_dir / "stats.npz"
    if not stats_path.exists():
        raise SystemExit(f"no norm_stats.npz in {ckpt_dir} (written by train_blendednet.py) and no stats.npz in the cache")
    stats = dict(np.load(stats_path))
    test_ids = manifest.get("test_ids") or legacy_test_ids(manifest)
    print(f"stats: {stats_path}   test split: {'cache manifest' if manifest.get('test_ids') else 'legacy seeded 90/10 split'}"
          f" ({len(test_ids)} cases)")
    test_ds = BlendedNetDataset(cache_dir, case_ids=test_ids, stats=stats)

    model = build_model(test_ds[0]).to(device)
    state = torch.load(ckpt_dir / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    res = evaluate_cached(model, test_ds, device, amp)
    S = summarize(res, manifest, n_params, time_inference(model, test_ds, device, amp), state.get("epoch", "?"))
    print_summary(S)
    (out_dir / "metrics.json").write_text(json.dumps(S, indent=2))
    np.savez_compressed(out_dir / "per_case.npz", case_ids=np.array(test_ds.case_ids), **{
        k: v for k, v in res.items() if not k.startswith("pt_")})
    make_plots(res, S, manifest, out_dir)
    print(f"figures + metrics -> {out_dir}")

    if args.no_3d:
        return
    zip_path = args.zip or default_zip()
    if zip_path is None or not Path(zip_path).exists():
        print("\n[3D viewer skipped] BlendedNet_Dataset_Released.zip not found -- pass --zip <path>")
        return
    print(f"\nbuilding 3D viewer from {zip_path}")
    build_showcase(model, test_ds, res, manifest, S, args, device, zip_path, out_dir)


if __name__ == "__main__":
    main()
