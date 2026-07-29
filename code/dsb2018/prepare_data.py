whfrom __future__ import annotations

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def characterize(sample_dir: Path) -> dict:
    image_file = next((sample_dir / "images").glob("*"))
    image = np.asarray(Image.open(image_file))
    channels = 1 if image.ndim == 2 else image.shape[2]
    gray = image if image.ndim == 2 else np.asarray(Image.open(image_file).convert("L"))
    mask_count = len(list((sample_dir / "masks").glob("*.png")))
    return {"sample_id": sample_dir.name, "height": image.shape[0], "width": image.shape[1],
            "channels": channels, "mean_intensity": float(gray.mean()), "n_instances": mask_count}


def split_ids(records: list[dict], seed: int) -> dict:
    # Lightweight stratification by image channels, object count and brightness.
    frame = pd.DataFrame(records)
    frame["count_bin"] = pd.qcut(frame.n_instances.rank(method="first"), 4, labels=False)
    frame["bright_bin"] = pd.qcut(frame.mean_intensity.rank(method="first"), 3, labels=False)
    rng = random.Random(seed)
    result = {"train": [], "val": [], "test": []}
    for _, group in frame.groupby(["channels", "count_bin", "bright_bin"]):
        ids = group.sample(frac=1, random_state=seed).sample_id.tolist()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(0.15*n)) if n >= 3 else 0
        n_val = max(1, round(0.15*n)) if n >= 3 else 0
        result["test"].extend(ids[:n_test])
        result["val"].extend(ids[n_test:n_test+n_val])
        result["train"].extend(ids[n_test+n_val:])
    for values in result.values():
        values.sort()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default="data/raw/stage1_train.zip")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    archive = (root / args.zip).resolve()
    output = (root / args.output).resolve()
    extracted = output / "stage1_train"
    if args.force and extracted.exists():
        shutil.rmtree(extracted)
    # The official archive currently stores ImageId folders at its root. Older
    # mirrors sometimes wrap them in a stage1_train directory; support both.
    direct_samples = [p for p in output.iterdir()] if output.exists() else []
    if not extracted.exists() and not any((p / "images").is_dir() for p in direct_samples if p.is_dir()):
        output.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(output)
    if not extracted.exists():
        extracted = output
    sample_dirs = sorted(p for p in extracted.iterdir() if p.is_dir())
    records = [characterize(p) for p in sample_dirs]
    splits = split_ids(records, args.seed)
    with (root / "data" / "splits.json").open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    pd.DataFrame(records).assign(
        split=lambda df: df.sample_id.map({x: s for s, ids in splits.items() for x in ids})
    ).to_csv(root / "data" / "dataset_manifest.csv", index=False)
    print({key: len(value) for key, value in splits.items()})


if __name__ == "__main__":
    main()
