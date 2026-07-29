from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from geocell.data import image_path, load_instances, read_gray
from geocell.data_v2 import DSB2018OffsetV2Dataset
from geocell.inference import decode, predict_full_image
from geocell.loss_v2 import OffsetOnlyV2Loss
from geocell.metrics import instance_centroids, localization_metrics
from geocell.model import OffsetFieldModel
from geocell.utils import device_from_arg, load_config, seed_everything


STAT_KEYS = ("total", "offset", "direction", "centroid", "magnitude", "outside")


def epoch_loop(model, loader, criterion, device, optimizer=None, scaler=None, amp=True) -> dict:
    training = optimizer is not None
    model.train(training)
    totals = {key: 0.0 for key in STAT_KEYS}
    progress = tqdm(
        loader, leave=True, desc="train" if training else "val-loss",
        dynamic_ncols=True, mininterval=1.0, file=sys.stdout,
    )
    for batch_index, batch in enumerate(progress, start=1):
        image = batch["image"].to(device, non_blocking=True)
        target = batch["offset"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        instance_weight = batch["instance_weight"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type, enabled=amp and device.type == "cuda"
        ):
            prediction = model(image)
            loss, stats = criterion(prediction, target, mask, valid, instance_weight)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        for key in totals:
            totals[key] += float(stats[key])
        progress.set_postfix(loss=f"{float(stats['total']):.4f}")
        if batch_index == 1 or batch_index % 10 == 0 or batch_index == len(loader):
            print(
                f"{'train' if training else 'val'} batch "
                f"{batch_index}/{len(loader)} loss={float(stats['total']):.5f}",
                flush=True,
            )
    return {key: value / max(len(loader), 1) for key, value in totals.items()}


@torch.no_grad()
def full_image_validation(model, cfg, device) -> dict:
    with open(cfg["split_file"], "r", encoding="utf-8") as f:
        val_ids = json.load(f)["val"]
    f1s, precisions, recalls, errors, gt_counts = [], [], [], [], []
    for sample_id in tqdm(val_ids, leave=False, desc="full-val-localization"):
        sample_dir = Path(cfg["data_root"]) / sample_id
        image = read_gray(image_path(sample_dir))
        gt_points = instance_centroids(load_instances(sample_dir))
        offset = predict_full_image(
            model, image, device, cfg["tile_size"], cfg["tile_stride"], cfg["amp"]
        )
        pred = decode(offset, cfg["inference"])["centroids"]
        metrics = localization_metrics(gt_points, pred, 5.0)
        f1s.append(metrics["f1"])
        precisions.append(metrics["precision"])
        recalls.append(metrics["recall"])
        errors.append(len(pred) - len(gt_points))
        gt_counts.append(len(gt_points))
    mean_gt = max(float(np.mean(gt_counts)), 1.0)
    bias = float(np.mean(errors))
    # F1 remains primary; the small penalty discourages systematically under-counted checkpoints.
    selection_score = float(np.mean(f1s) - 0.05 * abs(bias) / mean_gt)
    return {
        "val_f1_5px": float(np.mean(f1s)),
        "val_precision_5px": float(np.mean(precisions)),
        "val_recall_5px": float(np.mean(recalls)),
        "val_count_bias": bias,
        "val_localization_selection_score": selection_score,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_offset_v2.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--initial-checkpoint", default=None,
                        help="Load model weights only; optimizer/scheduler/epoch start fresh.")
    parser.add_argument("--full-validation-every", type=int, default=5)
    args = parser.parse_args()

    root = Path(__file__).parent
    cfg = load_config(root / args.config)
    if args.resume and args.initial_checkpoint:
        raise ValueError("Use either --resume or --initial-checkpoint, not both.")
    seed_everything(cfg["seed"])
    device = device_from_arg(args.device)
    output = Path(cfg["output_dir"])
    checkpoints = output / "checkpoints"
    if not args.resume and ((output / "training_metrics.csv").exists() or (checkpoints / "last.pt").exists()):
        raise FileExistsError(
            f"Fresh-run output already exists in {output}. Refusing to mix two runs. "
            "Use --resume with checkpoints/last.pt, or choose a new output_dir."
        )
    checkpoints.mkdir(parents=True, exist_ok=True)

    train_ds = DSB2018OffsetV2Dataset(
        cfg["data_root"], cfg["split_file"], "train", cfg["tile_size"], True,
        cfg["train_crops_per_image"], cfg["nucleus_centered_probability"],
    )
    val_ds = DSB2018OffsetV2Dataset(
        cfg["data_root"], cfg["split_file"], "val", cfg["tile_size"], False, 1, 0.0,
    )
    loader_args = dict(
        batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda", persistent_workers=cfg["num_workers"] > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)

    model = OffsetFieldModel(cfg["input_channels"], cfg["feature_size"], cfg["max_offset"]).to(device)
    if args.initial_checkpoint:
        initial_path = Path(args.initial_checkpoint).resolve()
        if not initial_path.exists():
            raise FileNotFoundError(f"Initial checkpoint not found: {initial_path}")
        initial_state = torch.load(initial_path, map_location=device)
        model.load_state_dict(initial_state["model"])
        print(f"Initialized v2 model weights from: {initial_path}", flush=True)
        print(
            "Optimizer, scheduler, epoch count, and v2 output folder start fresh.",
            flush=True,
        )
    criterion = OffsetOnlyV2Loss(cfg["loss_weights"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["minimum_learning_rate"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and device.type == "cuda")

    start, best_loss, best_localization, stale = 1, float("inf"), -float("inf"), 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start = checkpoint["epoch"] + 1
        best_loss = checkpoint.get("best_val_loss", float("inf"))
        best_localization = checkpoint.get("best_localization_score", -float("inf"))
        print(f"Resumed complete v2 training state from: {args.resume}", flush=True)

    metrics_path = output / "training_metrics.csv"
    columns = [
        "epoch", "train_loss", "val_loss", "learning_rate", "val_f1_5px",
        "val_precision_5px", "val_recall_5px", "val_count_bias",
        "val_localization_selection_score",
    ]
    if not metrics_path.exists():
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=columns).writeheader()

    for epoch in range(start, cfg["epochs"] + 1):
        print(
            f"\n===== Epoch {epoch}/{cfg['epochs']} | "
            f"lr={optimizer.param_groups[0]['lr']:.8f} =====",
            flush=True,
        )
        train_stats = epoch_loop(model, train_loader, criterion, device, optimizer, scaler, cfg["amp"])
        val_stats = epoch_loop(model, val_loader, criterion, device, amp=cfg["amp"])
        localization = {key: np.nan for key in columns[4:]}
        run_full = epoch == 1 or epoch % args.full_validation_every == 0 or epoch == cfg["epochs"]
        if run_full:
            localization = full_image_validation(model, cfg, device)

        row = {
            "epoch": epoch, "train_loss": train_stats["total"],
            "val_loss": val_stats["total"], "learning_rate": optimizer.param_groups[0]["lr"],
            **localization,
        }
        with metrics_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=columns).writerow(row)

        if val_stats["total"] < best_loss:
            best_loss, stale = val_stats["total"], 0
        else:
            stale += 1
        if run_full and localization["val_localization_selection_score"] > best_localization:
            best_localization = localization["val_localization_selection_score"]
            is_best_localization = True
        else:
            is_best_localization = False

        state = {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "best_val_loss": best_loss,
            "best_localization_score": best_localization, "config": cfg,
            "full_validation": localization if run_full else None,
        }
        torch.save(state, checkpoints / "last.pt")
        if val_stats["total"] <= best_loss:
            torch.save(state, checkpoints / "best_loss.pt")
        if is_best_localization:
            torch.save(state, checkpoints / "best_localization.pt")

        scheduler.step()
        print(
            f"epoch={epoch:03d} train={train_stats['total']:.5f} "
            f"val={val_stats['total']:.5f} f1={localization['val_f1_5px']} "
            f"bias={localization['val_count_bias']}",
            flush=True,
        )
        if stale >= cfg["early_stopping_patience"]:
            print("Early stopping: validation loss did not improve.")
            break


if __name__ == "__main__":
    main()
