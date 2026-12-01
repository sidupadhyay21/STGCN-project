"""How well trained models cope with missing joints.

Reloads best.pt from each run folder written by train.py and reports, on the validation
set (or the test set with --test):
  - parameters and the time to classify one clip on the CPU
  - accuracy by the share of joints already invisible in each clip
  - accuracy when k extra joints are hidden for the whole clip at test time, averaged over
    --repeats random draws; every model sees the same hidden joints
Folders that differ only in the seed are averaged (mean ± std over seeds).

Example: python3 robustness.py runs/st_gcn_seed* runs/all_vis/st_gcn_seed* --plot runs/robustness.png
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from models import build_model
from penn_action import PennAction
from train import pick_device

BUCKETS = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.4), (0.4, 1.01)]  # share of a clip's joints marked invisible
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def hide_joints(x, vis, k, seed):
    """Hide k random joints in every clip, in all frames: coordinates 0 and marked invisible.
    With the same seed, a larger k hides the joints of a smaller k plus more."""
    order = torch.rand(x.shape[0], x.shape[2], generator=torch.Generator().manual_seed(seed)).argsort(dim=1)
    hidden = torch.zeros(x.shape[0], x.shape[2], dtype=torch.bool).scatter_(1, order[:, :k], True)
    hidden = hidden[:, None]  # (N, 1, V): the same joints in every frame
    return x * ~hidden[..., None], vis & ~hidden


@torch.no_grad()
def predict(model, x, vis, device, batch_size=256):
    return torch.cat([model(x[i:i + batch_size].to(device), vis[i:i + batch_size].to(device)).argmax(1).cpu()
                      for i in range(0, len(x), batch_size)])


@torch.no_grad()
def cpu_ms_per_clip(model, x, vis, repeats=50):
    model, x, vis = model.cpu(), x[:1], vis[:1]
    for _ in range(5):  # warm-up
        model(x, vis)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x, vis)
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def evaluate_run(run, split, ks, repeats, device):
    config = json.loads((run / "config.json").read_text())
    model = build_model(config["model"], **config["model_args"])
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model.eval().to(device)
    data = PennAction(split, invisible=config["invisible"])
    x, vis, y = data.x, data.vis, data.label

    result = {"params": sum(p.numel() for p in model.parameters())}
    for k in ks:
        accs = [(predict(model, *hide_joints(x, vis, k, seed), device) == y).float().mean().item()
                for seed in range(repeats if k else 1)]
        result[f"hide {k}"] = np.mean(accs)
    pred = predict(model, x, vis, device)
    invisible = 1 - vis.float().mean(dim=(1, 2))
    for lo, hi in BUCKETS:
        in_bucket = (invisible >= lo) & (invisible < hi)
        result[f"bucket {lo}"] = (pred[in_bucket] == y[in_bucket]).float().mean().item()
    result["ms"] = cpu_ms_per_clip(model, x, vis)
    return result, invisible


def plot_hidden(setups, ks, split, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (name, runs), color in zip(setups.items(), COLORS):
        accs = 100 * np.array([[r[f"hide {k}"] for k in ks] for r in runs])
        ax.errorbar(ks, accs.mean(0), yerr=accs.std(0), color=color, lw=2, marker="o", ms=5,
                    capsize=3, elinewidth=1, label=name)
        if len(setups) <= 4:
            ax.annotate(name, (ks[-1], accs.mean(0)[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#52514e")
    ax.set_xticks(ks)
    ax.set_xlabel("joints hidden per clip (of 13)")
    ax.set_ylabel(f"{split} accuracy (%)")
    ax.set_title("Accuracy as joints are hidden at test time", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e4df", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="run folders written by train.py")
    p.add_argument("--test", action="store_true", help="use the test set (only for the final runs)")
    p.add_argument("--hide", type=int, nargs="+", default=list(range(7)), help="numbers of joints to hide")
    p.add_argument("--repeats", type=int, default=5, help="random draws of hidden joints per k")
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    p.add_argument("--plot", help="save accuracy vs. hidden joints as an image")
    args = p.parse_args()
    split = "test" if args.test else "val"
    device = torch.device(args.device or pick_device())
    names = [re.sub(r"_seed\d+$", "", str(run).rstrip("/")).removeprefix("runs/") for run in args.runs]
    if args.plot and len(set(names)) > len(COLORS):
        p.error(f"--plot can show at most {len(COLORS)} setups; split them over several plots")

    setups = {}  # name -> results of its seeds, in command-line order
    for run, name in zip(args.runs, names):
        result, invisible = evaluate_run(run, split, args.hide, args.repeats, device)
        setups.setdefault(name, []).append(result)
        print(f"{run}: " + "  ".join(f"hide {k}: {result[f'hide {k}']:.3f}" for k in args.hide))

    def cell(runs, key, scale=100):
        values = scale * np.array([r[key] for r in runs])
        return f"{values.mean():.1f}±{values.std():.1f}"

    width = max(len(name) for name in setups) + 2
    print(f"\n{split} accuracy (%) with k joints hidden per clip, mean±std over seeds")
    print(f"{'setup':{width}s}{'seeds':>6s}{'params':>11s}{'CPU ms':>8s}" + "".join(f"{f'k={k}':>11s}" for k in args.hide))
    for name, runs in setups.items():
        print(f"{name:{width}s}{len(runs):6d}{runs[0]['params']:11,d}{cell(runs, 'ms', 1):>8s}"
              + "".join(f"{cell(runs, f'hide {k}'):>11s}" for k in args.hide))

    counts = [int(((invisible >= lo) & (invisible < hi)).sum()) for lo, hi in BUCKETS]
    labels = [f"{lo:.0%}-{min(hi, 1):.0%} ({n})" for (lo, hi), n in zip(BUCKETS, counts)]
    print(f"\n{split} accuracy (%) by share of the clip's joints already invisible (clips per group)")
    print(f"{'setup':{width}s}" + "".join(f"{label:>16s}" for label in labels))
    for name, runs in setups.items():
        print(f"{name:{width}s}" + "".join(f"{cell(runs, f'bucket {lo}'):>16s}" for lo, _ in BUCKETS))

    if args.plot:
        plot_hidden(setups, args.hide, split, args.plot)
        print(f"\nplot saved to {args.plot}")


if __name__ == "__main__":
    main()
