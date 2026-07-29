from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def bootstrap_ci(values: np.ndarray, seed: int = 2027, n: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, (n, len(values)), replace=True), axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="outputs/geocell_dsb2018/test/per_image_metrics.csv")
    args = parser.parse_args()
    root = Path(__file__).parent
    path = (root / args.metrics).resolve(); df = pd.read_csv(path)
    out = path.parent / "paper"; out.mkdir(exist_ok=True)
    summary = []
    for metric in ["abs_error", "ape_percent", "loc5_f1", "loc10_f1", "aji", "pq", "mean_matched_iou"]:
        values = df[metric].dropna().to_numpy(float)
        lo, hi = bootstrap_ci(values)
        summary.append({"metric": metric, "mean": values.mean(), "std": values.std(ddof=1),
                        "median": np.median(values), "ci95_low": lo, "ci95_high": hi})
    pd.DataFrame(summary).to_csv(out / "summary_metrics.csv", index=False)
    gt, pred = df.gt_count.to_numpy(), df.pred_count.to_numpy()
    pd.DataFrame([{"mae": np.mean(np.abs(pred-gt)), "rmse": np.sqrt(np.mean((pred-gt)**2)),
                   "aae_percent": df.ape_percent.mean(), "r2": 1-np.sum((pred-gt)**2)/np.sum((gt-gt.mean())**2)}]
                 ).to_csv(out / "counting_table.csv", index=False)
    mean = (gt + pred) / 2; diff = pred - gt; bias = diff.mean(); sd = diff.std(ddof=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.2)); ax.scatter(mean, diff, s=20, alpha=.75)
    ax.axhline(bias, color="black"); ax.axhline(bias+1.96*sd, color="red", ls="--")
    ax.axhline(bias-1.96*sd, color="red", ls="--"); ax.set(xlabel="Mean count", ylabel="Predicted - GT")
    fig.tight_layout(); fig.savefig(out / "bland_altman.png", dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 4.6)); ax.scatter(gt, pred, s=20, alpha=.75)
    lim = [min(gt.min(), pred.min()), max(gt.max(), pred.max())]; ax.plot(lim, lim, "k--")
    ax.set(xlabel="Ground-truth count", ylabel="GeoCell count"); fig.tight_layout()
    fig.savefig(out / "count_scatter.png", dpi=300); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()

