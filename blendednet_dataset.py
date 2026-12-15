"""
Turn the BlendedNet CFD archive into fixed-size point clouds and expose them
as a torch Dataset whose tensors plug into GeoTransolver.forward(pos,
geometry, condition).

"""

import configparser
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import BLENDEDNET_CACHE_DIR, BLENDEDNET_RAW_DIR

FIELDS = ("cp", "cf_x", "cf_y", "cf_z")
FLIGHT_COND_KEYS = ("alt_kft", "Re", "M_inf", "alpha_deg", "beta_deg")
GEOM_PARAM_KEYS = ("B1", "B2", "B3", "C1", "C2", "C3", "C4", "S1", "S2", "S3")
CONST_KEYS = ("CD", "CL", "CMy")
GLOBAL_FEAT_KEYS = FLIGHT_COND_KEYS + GEOM_PARAM_KEYS

MAX_CONSECUTIVE_FAILURES = 20


class TooManyConsecutiveFailures(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Split-level metadata: one case_data.dat + geom_params.ini per split,
# shared across every case in that split (NOT one file per case).
# --------------------------------------------------------------------------
def _parse_case_table(text: str) -> dict[str, dict]:
    """"# case_name geom_name alt_kft Re M_inf alpha_deg beta_deg CD CL CMy",
    whitespace-separated, one row per case -> {case_name: {col: value}}."""
    lines = [l for l in text.splitlines() if l.strip()]
    header = lines[0].lstrip("#").split()
    rows = {}
    for line in lines[1:]:
        row = dict(zip(header, line.split()))
        case_name = row.pop("case_name")
        rows[case_name] = {k: (v if k == "geom_name" else float(v)) for k, v in row.items()}
    return rows


def _parse_geom_ini(text: str) -> dict[str, dict]:
    """One [geom_XXX] section per geometry -> {geom_name: {param: value}}."""
    cp = configparser.ConfigParser()
    cp.read_string(text)
    return {section: {k.upper(): float(v) for k, v in cp[section].items()} for section in cp.sections()}


def load_condition_lookup(read_text) -> dict[str, tuple[dict, dict]]:
    """read_text(name) -> str for '{split}/case_data.dat' style members.
    Returns {case_name: (condition_dict, constants_dict)}."""
    rows = _parse_case_table(read_text("case_data.dat"))
    geoms = _parse_geom_ini(read_text("geom_params.ini"))
    lookup = {}
    for case_name, row in rows.items():
        geom = geoms.get(row.get("geom_name"), {})
        condition = {k: row[k] for k in FLIGHT_COND_KEYS if k in row}
        condition.update({k: geom[k] for k in GEOM_PARAM_KEYS if k in geom})
        constants = {k: row[k] for k in CONST_KEYS if k in row}
        lookup[case_name] = (condition, constants)
    return lookup


# --------------------------------------------------------------------------
# Normalization stats: streamed sums, so they can be accumulated while the
# cache is being built (no second pass over the files) or over a case list.
# Per-point stats for geometry/target, per-case stats for condition/constants.
# --------------------------------------------------------------------------
STD_FLOOR = 1e-6   # columns with ~zero variance (e.g. a constant beta_deg) get std=1, not 1e-8


class StatsAccumulator:
    def __init__(self):
        self.n_cases = self.n_points = 0
        self.s = {}

    def _add(self, name, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1]) if x.ndim > 1 else \
            np.asarray(x, dtype=np.float64).reshape(1, -1)
        acc = self.s.setdefault(name, [np.zeros(x.shape[-1]), np.zeros(x.shape[-1])])
        acc[0] += x.sum(0)
        acc[1] += (x ** 2).sum(0)

    def add(self, condition, geometry, target, constants):
        self._add("cond", condition)
        self._add("geom", geometry)
        self._add("target", target)
        self._add("const", constants)
        self.n_cases += 1
        self.n_points += len(target)

    def result(self) -> dict:
        out = {}
        for name, (total, total_sq) in self.s.items():
            n = self.n_points if name in ("geom", "target") else self.n_cases
            mean = total / n
            std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 0.0))
            std = np.where(std < STD_FLOOR, 1.0, std)
            out[f"{name}_mean"], out[f"{name}_std"] = mean.astype(np.float32), std.astype(np.float32)
        return out


# --------------------------------------------------------------------------
# Mesh -> point cloud
# --------------------------------------------------------------------------
def load_case_mesh(mesh_path: Path):
    """pos (N,3), normals (N,3), target (N,4) = [cp, cf_x, cf_y, cf_z]."""
    import pyvista as pv

    mesh = pv.read(str(mesh_path))
    pos = np.asarray(mesh.points, dtype=np.float32)
    missing = [f for f in FIELDS if f not in mesh.point_data]
    if missing:
        raise ValueError(f"{mesh_path}: missing fields {missing}, has {list(mesh.point_data.keys())}")
    target = np.stack([np.asarray(mesh.point_data[f], dtype=np.float32) for f in FIELDS], axis=-1)

    mesh = mesh.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)
    normals = np.asarray(mesh.point_data["Normals"], dtype=np.float32)
    return pos, normals, target


def subsample(pos, geometry, target, num_points: int, rng: np.random.Generator):
    idx = rng.choice(len(pos), size=num_points, replace=len(pos) < num_points)
    return pos[idx], geometry[idx], target[idx]


# --------------------------------------------------------------------------
# Cache builder -- streams cases straight out of the zip archive (23 GB) one
# at a time: extract this case's mesh -> process -> delete, so disk only
# ever holds the archive + one case's raw mesh + the cache being built.
# A corrupt individual case (this archive has a few) is logged and skipped;
# MAX_CONSECUTIVE_FAILURES in a row aborts instead, since that's more likely
# a bug than scattered corruption.
# --------------------------------------------------------------------------
def build_cache(raw_dir: Path, cache_dir: Path, num_points: int, seed: int,
                 delete_archive_when_done: bool = True):
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "BlendedNet_Dataset_Released.zip"
    if not archive.exists():
        raise FileNotFoundError(f"{archive} not found -- run download_blendednet.py first.")

    rng = np.random.default_rng(seed)
    manifest = {"case_ids": [], "train_ids": [], "test_ids": [], "num_points": num_points,
                "global_feat_keys": list(GLOBAL_FEAT_KEYS), "const_keys": list(CONST_KEYS)}
    train_stats = StatsAccumulator()   # normalization stats from the archive's train split only
    consecutive_failed = total_failed = 0

    with zipfile.ZipFile(archive) as zf:
        for split in ("train", "test"):
            lookup = load_condition_lookup(lambda name: zf.read(f"{split}/{name}").decode())
            mesh_names = sorted(n for n in zf.namelist() if n.startswith(f"{split}/vtk/") and n.endswith(".vtk"))
            print(f"[{split}] {len(mesh_names)} meshes, {len(lookup)} cases with condition/constants")

            for i, name in enumerate(mesh_names):
                case_id = Path(name).stem
                if case_id not in lookup:
                    print(f"  [skip] {case_id}: no row in {split}/case_data.dat")
                    continue
                try:
                    with tempfile.TemporaryDirectory(prefix="blendednet_case_") as tmp:
                        mesh_path = Path(tmp) / f"{case_id}.vtk"
                        mesh_path.write_bytes(zf.read(name))
                        pos, normals, target = load_case_mesh(mesh_path)
                    pos, normals, target = subsample(pos, normals, target, num_points, rng)
                    condition_meta, const_meta = lookup[case_id]
                    condition = np.array([condition_meta[k] for k in GLOBAL_FEAT_KEYS], dtype=np.float32)
                    constants = np.array([const_meta[k] for k in CONST_KEYS], dtype=np.float32)
                    assert condition.size and constants.size, "empty condition/constants"
                    np.savez_compressed(cache_dir / f"{case_id}.npz", pos=pos, geometry=normals,
                                        condition=condition, target=target, constants=constants)
                    if split == "train":
                        train_stats.add(condition, normals, target, constants)
                except Exception as e:
                    consecutive_failed += 1
                    total_failed += 1
                    print(f"  [skip] {case_id}: {e}")
                    if consecutive_failed >= MAX_CONSECUTIVE_FAILURES:
                        raise TooManyConsecutiveFailures(
                            f"{consecutive_failed} cases in a row failed (most recently {case_id!r}: {e}). "
                            f"That's more than scattered corruption -- stopping. Already-cached cases are kept; "
                            f"raise MAX_CONSECUTIVE_FAILURES and rerun if this really is just bad luck."
                        )
                    continue
                consecutive_failed = 0
                manifest["case_ids"].append(case_id)
                manifest[f"{split}_ids"].append(case_id)
                if i % 200 == 0:
                    print(f"  [{i}/{len(mesh_names)}] {case_id}")

    np.savez(cache_dir / "stats.npz", **train_stats.result())
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Cached {len(manifest['train_ids'])} train / {len(manifest['test_ids'])} test cases "
          f"({total_failed} skipped) -> {cache_dir}")

    if delete_archive_when_done:
        archive.unlink()
        print(f"Deleted raw archive {archive} (all cases cached)")


def inspect(raw_dir: Path, n: int = 3):
    """Sanity-check: print a few rows of the shared metadata + one mesh's fields."""
    import pyvista as pv

    archive = raw_dir / "BlendedNet_Dataset_Released.zip"
    with zipfile.ZipFile(archive) as zf, tempfile.TemporaryDirectory(prefix="blendednet_inspect_") as tmp:
        for split in ("train", "test"):
            lookup = load_condition_lookup(lambda name: zf.read(f"{split}/{name}").decode())
            mesh_names = sorted(n for n in zf.namelist() if n.startswith(f"{split}/vtk/") and n.endswith(".vtk"))
            print(f"\n[{split}] {len(mesh_names)} meshes, {len(lookup)} metadata rows")
            for name in mesh_names[:n]:
                case_id = Path(name).stem
                mesh_path = Path(tmp) / f"{case_id}.vtk"
                mesh_path.write_bytes(zf.read(name))
                mesh = pv.read(str(mesh_path))
                condition, constants = lookup.get(case_id, ({}, {}))
                print(f"  {case_id}: {mesh.n_points} pts, fields={list(mesh.point_data.keys())}")
                print(f"    condition={condition}")
                print(f"    constants={constants}")
                mesh_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class BlendedNetDataset(Dataset):
    """Loads cached .npz point clouds, normalizing with stats computed once
    over the training split (pass `stats` for val/test; the cache's own
    stats.npz, written at build time from the archive's train split, is the
    default). Same convention as ShapeNetCarDataset."""

    def __init__(self, cache_dir: str | Path, case_ids: list[str] | None = None,
                 stats: dict | None = None):
        self.cache_dir = Path(cache_dir)
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text())
        if not self.manifest.get("global_feat_keys") or not self.manifest.get("const_keys"):
            raise ValueError(f"{self.cache_dir}: cache has no condition/constants (global_feat_keys="
                             f"{self.manifest.get('global_feat_keys')}) -- rebuild it with blendednet_dataset.py")
        self.case_ids = case_ids if case_ids is not None else self.manifest["case_ids"]
        if stats is None:
            stats_file = self.cache_dir / "stats.npz"
            stats = dict(np.load(stats_file)) if stats_file.exists() else self._compute_stats()
        self.stats = stats

    def _compute_stats(self):
        acc = StatsAccumulator()
        for cid in self.case_ids:
            d = np.load(self.cache_dir / f"{cid}.npz")
            acc.add(d["condition"], d["geometry"], d["target"], d["constants"])
        return acc.result()

    def __len__(self):
        return len(self.case_ids)

    def prepare_inputs(self, pos, geometry, condition):
        """Raw (N,3) pos, (N,3) normals, (C,) condition -> the normalized model
        inputs. Shared by __getitem__ and eval/inference so they cannot drift."""
        pos = np.asarray(pos, dtype=np.float32)
        pos = pos - pos.mean(0, keepdims=True)          # center per-case
        scale = np.linalg.norm(pos, axis=-1).max() + 1e-8
        pos = pos / scale                                # unit-sphere-normalize shape
        if "geom_mean" in self.stats:        # older stats files left the normals raw
            geometry = (geometry - self.stats["geom_mean"]) / self.stats["geom_std"]
        condition = (condition - self.stats["cond_mean"]) / self.stats["cond_std"]
        return (pos.astype(np.float32), geometry.astype(np.float32), condition.astype(np.float32))

    def __getitem__(self, idx):
        d = np.load(self.cache_dir / f"{self.case_ids[idx]}.npz")
        pos, geometry, condition = self.prepare_inputs(d["pos"], d["geometry"], d["condition"])
        target = (d["target"] - self.stats["target_mean"]) / self.stats["target_std"]
        constants = (d["constants"] - self.stats["const_mean"]) / self.stats["const_std"]
        return tuple(torch.from_numpy(np.asarray(a, dtype=np.float32))
                     for a in (pos, geometry, condition, target, constants))


# ==========================================================================
# Params -- edit these directly, no CLI flags. raw_dir/cache_dir come from
# config.py (edit that file to switch between local and Kaggle).
# ==========================================================================
NUM_POINTS = 4096
SEED = 0
INSPECT = False            # True -> sanity-check discovery heuristics, no processing
DEMO = False                # True -> skip building the cache, one forward pass through GeoTransolver instead
DELETE_ARCHIVE_WHEN_DONE = False  # True -> delete the raw archive once every case is cached


def main():
    if INSPECT:
        inspect(BLENDEDNET_RAW_DIR)
        return

    if DEMO:
        from geotransolver import GeoTransolver
        ds = BlendedNetDataset(BLENDEDNET_CACHE_DIR)
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)
        pos, geometry, condition, target, constants = next(iter(loader))
        model = GeoTransolver(
            space_dim=pos.shape[-1], geom_dim=geometry.shape[-1], cond_dim=condition.shape[-1],
            out_channels=target.shape[-1], num_constants=constants.shape[-1],
        )
        field_pred, const_pred = model(pos, geometry, condition)
        loss = (torch.nn.functional.mse_loss(field_pred, target)
                + torch.nn.functional.mse_loss(const_pred, constants))
        print(f"pos {pos.shape}, geometry {geometry.shape}, condition {condition.shape}, "
              f"target {target.shape}, constants {constants.shape}")
        print(f"field_pred {field_pred.shape}, const_pred {const_pred.shape}, mse loss {loss.item():.4f}")
        return

    build_cache(BLENDEDNET_RAW_DIR, BLENDEDNET_CACHE_DIR, NUM_POINTS, SEED, DELETE_ARCHIVE_WHEN_DONE)


if __name__ == "__main__":
    main()
