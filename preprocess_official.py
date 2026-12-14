import argparse
from pathlib import Path

import numpy as np
import vtk
from scipy.spatial import ConvexHull, cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

RAW = Path("data/raw/extracted/training_data")
OUT = Path("data/official")
TEST_FOLD = "param0"


def read(path):
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def surface_of(grid):
    f = vtk.vtkDataSetSurfaceFilter()
    f.SetInputData(grid)
    f.Update()
    return f.GetOutput()


def cell_normals(poly):
    f = vtk.vtkPolyDataNormals()
    f.SetInputData(poly)
    f.SetAutoOrientNormals(1)
    f.SetConsistency(1)
    f.SetComputeCellNormals(1)
    f.SetComputePointNormals(0)
    f.Update()
    return f.GetOutput().GetCellData().GetNormals()


def point_normals(path):
    grid = read(path)
    grid.GetCellData().SetNormals(cell_normals(surface_of(grid)))
    c2p = vtk.vtkCellDataToPointData()
    c2p.SetInputData(grid)
    c2p.Update()
    n = vtk_to_numpy(c2p.GetOutput().GetPointData().GetNormals()).astype(np.float64)
    n /= np.max(np.abs(n), axis=1, keepdims=True) + 1e-8
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-8
    return np.nan_to_num(n)


def drag_geometry(path):
    grid = read(path)
    ids = numpy_to_vtk(np.arange(grid.GetNumberOfPoints()), deep=True)
    ids.SetName("original_id")
    grid.GetPointData().AddArray(ids)
    poly = surface_of(grid)
    original = vtk_to_numpy(poly.GetPointData().GetArray("original_id")).astype(np.int64)
    poly_cells = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 5)[:, 1:]
    points = vtk_to_numpy(grid.GetPoints().GetData())
    return dict(
        grid_cells=vtk_to_numpy(grid.GetCells().GetData()).reshape(-1, 5)[:, 1:],
        cells=original[poly_cells],
        normal_z=vtk_to_numpy(cell_normals(poly))[:, -1],
        frontal_area=ConvexHull(points[:, :2]).volume,
    )


def load_case(folder):
    press_grid = read(folder / "quadpress_smpl.vtk")
    velo_grid = read(folder / "hexvelo_smpl.vtk")
    velo = vtk_to_numpy(velo_grid.GetPointData().GetVectors())
    press = vtk_to_numpy(press_grid.GetPointData().GetScalars())
    points_velo = vtk_to_numpy(velo_grid.GetPoints().GetData())
    points_surf = vtk_to_numpy(press_grid.GetPoints().GetData())

    surface = {tuple(p) for p in points_surf}
    exterior = np.array([tuple(p) not in surface for p in points_velo])
    velo_at = {tuple(p): velo[i] for i, p in enumerate(points_velo)}
    velo_surf = np.array([velo_at.get(tuple(p), np.zeros(3)) for p in points_surf])

    pos_ext = points_velo[exterior]
    dist, index = cKDTree(points_surf).query(pos_ext)
    direction = (pos_ext - points_surf[index]) / (dist[:, None] + 1e-8)

    x_ext = np.c_[pos_ext, dist, direction]
    x_surf = np.c_[points_surf, np.zeros(len(points_surf)), point_normals(folder / "quadpress_smpl.vtk")]
    y_ext = np.c_[velo[exterior], np.zeros(len(pos_ext))]
    y_surf = np.c_[velo_surf, press]

    return (
        np.concatenate([x_ext, x_surf]).astype(np.float32),
        np.concatenate([y_ext, y_surf]).astype(np.float32),
        np.concatenate([np.zeros(len(x_ext), bool), np.ones(len(x_surf), bool)]),
    )


class Stats:
    def __init__(self):
        self.n, self.total, self.square = 0, 0.0, 0.0

    def add(self, a):
        a = a.astype(np.float64)
        self.n += len(a)
        self.total = self.total + a.sum(0)
        self.square = self.square + (a * a).sum(0)

    def result(self):
        mean = self.total / self.n
        return mean.astype(np.float32), np.sqrt(self.square / self.n - mean ** 2).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    RAW_DIR, OUT_DIR = args.raw, args.out
    (OUT_DIR / "train").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "test").mkdir(parents=True, exist_ok=True)
    folders = sorted(
        p.parent for p in RAW_DIR.glob("param*/*/quadpress_smpl.vtk") if (p.parent / "hexvelo_smpl.vtk").exists()
    )
    if not folders:
        raise SystemExit(f"no param*/<case>/*.vtk files under {RAW_DIR}")
    x_stats, y_stats = Stats(), Stats()
    for i, folder in enumerate(folders):
        fold = folder.parent.name
        x, y, surf = load_case(folder)
        extra = {}
        if fold == TEST_FOLD:
            split = "test"
            extra = drag_geometry(folder / "quadpress_smpl.vtk")
        else:
            split = "train"
            x_stats.add(x)
            y_stats.add(y)
        np.savez(OUT_DIR / split / f"{fold}_{folder.name}.npz", x=x, y=y, surf=surf, **extra)
        if i % 50 == 0:
            print(f"{i}/{len(folders)}", flush=True)
    x_mean, x_std = x_stats.result()
    y_mean, y_std = y_stats.result()
    np.savez(OUT_DIR / "stats.npz", x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std)
    print("train", len(list((OUT_DIR / "train").glob("*.npz"))), "test", len(list((OUT_DIR / "test").glob("*.npz"))))


if __name__ == "__main__":
    main()
