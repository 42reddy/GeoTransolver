import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm.auto import tqdm

from transolver import Transolver

EPOCHS = 200
LR = 1e-3
PRESSURE_WEIGHT = 0.5
SEED = 0


def build_model():
    return Transolver(space_dim=7, in_channels=0, out_channels=4, dim=256, depth=8, heads=8,
                      dim_head=32, num_slices=32, mlp_ratio=2, dropout=0.0)


def load_split(folder, stats, limit=None):
    paths = sorted(folder.glob("*.npz"))[:limit]
    cases = []
    for i, path in enumerate(paths):
        if i % 25 == 0:
            print(f"loading {folder.name} {i}/{len(paths)}", flush=True)
        d = dict(np.load(path))
        d["x"] = torch.from_numpy((d["x"] - stats["x_mean"]) / (stats["x_std"] + 1e-8))
        d["y"] = torch.from_numpy((d["y"] - stats["y_mean"]) / (stats["y_std"] + 1e-8))
        d["surf"] = torch.from_numpy(d["surf"])
        cases.append(d)
    if not cases:
        raise SystemExit(f"no cases in {folder}, run preprocess_official.py first")
    return cases


def loss_on(model, case, device):
    x = case["x"].to(device, non_blocking=True)[None]
    y = case["y"].to(device, non_blocking=True)
    surf = case["surf"].to(device, non_blocking=True)
    out = model(x)[0]
    press = ((out[surf, -1] - y[surf, -1]) ** 2).mean()
    velo = ((out[:, :-1] - y[:, :-1]) ** 2).mean()
    return velo + PRESSURE_WEIGHT * press


def drag(case, points, press, velo):
    p = points[case["cells"]]
    u = velo[case["cells"]]
    area = 0.5 * (np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
                  + np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), axis=1))
    grad = 0.0
    for a, b, c, d in ((1, 0, 2, 3), (2, 0, 3, 1), (3, 0, 1, 2)):
        step = p[:, a] - p[:, b] + p[:, c] - p[:, d]
        grad = grad + (u[:, a] - u[:, b] + u[:, c] - u[:, d]) / (np.linalg.norm(step, axis=1)[:, None] + 1e-8)
    cell_press = press[case["grid_cells"]].mean(1)
    n = case["normal_z"]
    force = -np.dot(cell_press * area, n) - np.dot(grad[:, -1] * area, n) * 1.8e-5
    return 2 / ((72 / 3.6) ** 2 * case["frontal_area"] * 0.3) * force


@torch.no_grad()
def evaluate(model, cases, stats, device):
    model.eval()
    y_mean, y_std = stats["y_mean"], stats["y_std"]
    press_l2, velo_l2, cd_true, cd_pred = [], [], [], []
    for case in cases:
        out = model(case["x"].to(device)[None])[0].cpu().numpy() * y_std + y_mean
        true = case["y"].numpy() * y_std + y_mean
        surf = case["surf"].numpy()
        points = (case["x"].numpy() * (stats["x_std"] + 1e-8) + stats["x_mean"])[surf, :3]
        press_l2.append(np.linalg.norm(out[surf, 3] - true[surf, 3]) / np.linalg.norm(true[surf, 3]))
        velo_l2.append(np.linalg.norm(out[~surf, :3] - true[~surf, :3]) / np.linalg.norm(true[~surf, :3]))
        cd_true.append(drag(case, points, true[surf, 3], true[surf, :3]))
        cd_pred.append(drag(case, points, out[surf, 3], out[surf, :3]))
    cd_true, cd_pred = np.array(cd_true), np.array(cd_pred)
    return dict(
        volume=float(np.mean(velo_l2)),
        surface=float(np.mean(press_l2)),
        cd=float(np.mean(np.abs(cd_pred - cd_true) / cd_true)),
        rho=float(spearmanr(cd_true, cd_pred)[0]),
    )


def report(metrics):
    print(f"volume {metrics['volume']:.4f} (paper 0.0207)  surface {metrics['surface']:.4f} (paper 0.0745)  "
          f"C_D {metrics['cd']:.4f} (paper 0.0103)  rho_D {metrics['rho']:.4f} (paper 0.9935)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/official"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/official"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = dict(np.load(args.data / "stats.npz"))
    model = build_model().to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}")
    last = args.out / "last.pt"

    if args.evaluate:
        model.load_state_dict(torch.load(last, map_location=device)["model"])
        report(evaluate(model, load_split(args.data / "test", stats), stats, device))
        return

    train_count = len(list((args.data / "train").glob("*.npz")))
    train = load_split(args.data / "train", stats, limit=55 if args.benchmark else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=(train_count + 1) * args.epochs, final_div_factor=1000.0)
    amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def step(case):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = loss_on(model, case, device)
        scaler.scale(loss).backward()
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            scheduler.step()
        return loss.detach()

    if args.benchmark:
        model.train()
        print("timing 55 steps", flush=True)
        for case in train[:5]:
            step(case)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        for i, case in enumerate(train[5:55]):
            loss = step(case)
            if i % 10 == 0:
                print(f"step {i + 5}/55", flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = (time.time() - start) / 50
        print(f"last loss {loss.item():.4f}  loss scale {scaler.get_scale():.0f}")
        print(f"{seconds:.3f} s/step  {seconds * train_count / 60:.1f} min/epoch  "
              f"{seconds * train_count * args.epochs / 3600:.1f} h for {args.epochs} epochs")
        if device.type == "cuda":
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return

    test = load_split(args.data / "test", stats)
    args.out.mkdir(parents=True, exist_ok=True)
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
        order = np.random.default_rng([SEED, epoch]).permutation(len(train))
        total = 0.0
        with tqdm(order, desc=f"epoch {epoch}", leave=True) as pbar:
            for count, i in enumerate(pbar, 1):
                total += step(train[i]).item()
                pbar.set_postfix(loss=f"{total / count:.5f}", refresh=False)
        temporary = last.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch), temporary)
        temporary.replace(last)
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            report(evaluate(model, test, stats, device))


if __name__ == "__main__":
    main()
