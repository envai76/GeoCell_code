from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from geocell.data import image_path, load_instances, read_gray
from geocell.inference import decode, predict_full_image
from geocell.metrics import instance_centroids, localization_metrics
from geocell.model import OffsetFieldModel
from geocell.utils import device_from_arg, load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Count-aware validation tuning for offset-only v2.")
    parser.add_argument("--config", default="config_offset_v2.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    root = Path(__file__).parent
    cfg = load_config(root / args.config)
    seed_everything(cfg["seed"])
    device = device_from_arg(args.device)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else (
        Path(cfg["output_dir"]) / "checkpoints" / "best_localization.pt"
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = OffsetFieldModel(cfg["input_channels"], cfg["feature_size"], cfg["max_offset"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    with open(cfg["split_file"], "r", encoding="utf-8") as f:
        val_ids = json.load(f)["val"]
    out = Path(cfg["output_dir"]) / "val"
    checkpoint_epoch = int(checkpoint.get("epoch", -1))
    prediction_dir = out / f"predictions_epoch_{checkpoint_epoch:04d}"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    # Full-image network inference is cached once; all parameter searches reuse it.
    for sample_id in tqdm(val_ids, desc="Cache full validation offsets"):
        target = prediction_dir / f"{sample_id}.npz"
        if target.exists():
            continue
        sample_dir = Path(cfg["data_root"]) / sample_id
        offset = predict_full_image(
            model, read_gray(image_path(sample_dir)), device,
            cfg["tile_size"], cfg["tile_stride"], cfg["amp"],
        )
        np.savez_compressed(target, offset=offset.astype(np.float32))

    print("Loading the 101 cached offset fields into RAM once...", flush=True)
    cached_offsets = {
        sample_id: np.load(prediction_dir / f"{sample_id}.npz")["offset"]
        for sample_id in val_ids
    }
    del model, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("Offset cache is ready. Starting 525 parameter combinations.", flush=True)

    ground_truth = {
        sample_id: instance_centroids(load_instances(Path(cfg["data_root"]) / sample_id))
        for sample_id in val_ids
    }
    mean_gt_count = max(float(np.mean([len(points) for points in ground_truth.values()])), 1.0)

    grid = itertools.product(
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        [2, 3, 4, 5, 6],
        [0.75, 1.0, 1.5, 2.0, 2.5],
        [0.1, 0.25, 0.5],
    )
    rows = []
    for threshold, min_distance, sigma, min_magnitude in tqdm(
        grid, total=525, desc="Tune voting/peaks", dynamic_ncols=True,
        mininterval=1.0, file=sys.stdout,
    ):
        inference_cfg = dict(
            cfg["inference"], threshold_std_factor=threshold,
            minimum_peak_distance=min_distance, gaussian_sigma=sigma,
            minimum_foreground_magnitude=min_magnitude,
        )
        f1s, precisions, recalls, signed_errors, absolute_errors, apes = [], [], [], [], [], []
        for sample_id in val_ids:
            offset = cached_offsets[sample_id]
            prediction = decode(offset, inference_cfg)["centroids"]
            gt = ground_truth[sample_id]
            metrics = localization_metrics(gt, prediction, 5.0)
            error = len(prediction) - len(gt)
            f1s.append(metrics["f1"])
            precisions.append(metrics["precision"])
            recalls.append(metrics["recall"])
            signed_errors.append(error)
            absolute_errors.append(abs(error))
            apes.append(100.0 * abs(error) / max(len(gt), 1))
        bias = float(np.mean(signed_errors))
        mean_f1 = float(np.mean(f1s))
        selection_score = mean_f1 - 0.10 * abs(bias) / mean_gt_count
        rows.append({
            "threshold_std_factor": threshold,
            "minimum_peak_distance": min_distance,
            "gaussian_sigma": sigma,
            "minimum_foreground_magnitude": min_magnitude,
            "mean_f1_5px": mean_f1,
            "mean_precision_5px": float(np.mean(precisions)),
            "mean_recall_5px": float(np.mean(recalls)),
            "mean_signed_count_error": bias,
            "count_mae": float(np.mean(absolute_errors)),
            "mean_ape_percent": float(np.mean(apes)),
            "selection_score": selection_score,
        })

    frame = pd.DataFrame(rows).sort_values(
        ["selection_score", "mean_f1_5px", "count_mae"], ascending=[False, False, True]
    )
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "count_aware_tuning.csv", index=False)
    best = frame.iloc[0]
    selected = {
        "threshold_std_factor": float(best.threshold_std_factor),
        "minimum_peak_distance": int(best.minimum_peak_distance),
        "gaussian_sigma": float(best.gaussian_sigma),
        "minimum_foreground_magnitude": float(best.minimum_foreground_magnitude),
        "coherence_threshold": float(cfg["inference"].get("coherence_threshold", 0.0)),
        "validation_selection_rule": "mean_f1_5px - 0.10 * abs(mean_count_bias) / mean_gt_count",
        "validation_metrics": {
            key: float(best[key]) for key in [
                "mean_f1_5px", "mean_precision_5px", "mean_recall_5px",
                "mean_signed_count_error", "count_mae", "mean_ape_percent",
                "selection_score",
            ]
        },
    }
    with (out / "best_count_aware_inference_config.json").open("w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)
    print(frame.head(20).to_string(index=False))
    print("Selected:", json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
