from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from geocell.data import image_path, load_instances, read_gray
from geocell.inference import decode, predict_full_image
from geocell.metrics import instance_centroids, localization_metrics, segmentation_metrics
from geocell.model import OffsetFieldModel
from geocell.utils import device_from_arg, load_config, seed_everything


def save_figure(path: Path, image: np.ndarray, gt: np.ndarray, decoded: dict) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(image, cmap="gray"); axes[0].set_title("Input")
    axes[1].imshow(gt, cmap="nipy_spectral"); axes[1].set_title("GT instances")
    axes[2].imshow(decoded["magnitude"], cmap="magma"); axes[2].set_title("Offset magnitude")
    axes[3].imshow(decoded["vote_smooth"], cmap="hot"); axes[3].set_title(f"Votes: N={decoded['count']}")
    axes[4].imshow(image, cmap="gray"); axes[4].imshow(decoded["instances"], cmap="nipy_spectral", alpha=.45)
    if len(decoded["centroids"]):
        axes[4].scatter(decoded["centroids"][:, 0], decoded["centroids"][:, 1], s=8, c="red")
    axes[4].set_title("GeoCell instances")
    for ax in axes: ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--inference-config", default=None,
                        help="Optional deterministic voting/peak settings selected on validation")
    parser.add_argument("--decoder-config", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).parent
    cfg = load_config(root / args.config); seed_everything(cfg["seed"])
    device = device_from_arg(args.device)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(cfg["output_dir"]) / "checkpoints" / "best.pt"
    inference_config_path = args.inference_config or args.decoder_config
    if inference_config_path:
        with open(inference_config_path, "r", encoding="utf-8") as f:
            cfg["inference"].update(json.load(f))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = OffsetFieldModel(cfg["input_channels"], cfg["feature_size"], cfg["max_offset"]).to(device)
    model.load_state_dict(checkpoint["model"])
    with open(cfg["split_file"], "r", encoding="utf-8") as f: ids = json.load(f)[args.split]
    if args.limit: ids = ids[:args.limit]
    out = Path(cfg["output_dir"]) / args.split
    figures = out / "figures"; arrays = out / "predictions"
    figures.mkdir(parents=True, exist_ok=True); arrays.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample_id in tqdm(ids):
        sample_dir = Path(cfg["data_root"]) / sample_id
        image = read_gray(image_path(sample_dir)); gt = load_instances(sample_dir)
        offset = predict_full_image(model, image, device, cfg["tile_size"], cfg["tile_stride"], cfg["amp"])
        decoded = decode(offset, cfg["inference"])
        gt_points = instance_centroids(gt)
        loc5 = localization_metrics(gt_points, decoded["centroids"], 5.0)
        loc10 = localization_metrics(gt_points, decoded["centroids"], 10.0)
        seg = segmentation_metrics(gt, decoded["instances"])
        gt_count, pred_count = len(gt_points), decoded["count"]
        rows.append({"sample_id": sample_id, "gt_count": gt_count, "pred_count": pred_count,
                     "abs_error": abs(pred_count-gt_count), "ape_percent": 100*abs(pred_count-gt_count)/max(gt_count, 1),
                     **{f"loc5_{k}": v for k, v in loc5.items()}, **{f"loc10_{k}": v for k, v in loc10.items()}, **seg})
        np.savez_compressed(arrays / f"{sample_id}.npz", offset=offset,
                            centroids=decoded["centroids"], instances=decoded["instances"])
        save_figure(figures / f"{sample_id}.png", image, gt, decoded)
    pd.DataFrame(rows).to_csv(out / "per_image_metrics.csv", index=False)
    print(f"Saved {len(rows)} evaluated images to {out}")


if __name__ == "__main__":
    main()
