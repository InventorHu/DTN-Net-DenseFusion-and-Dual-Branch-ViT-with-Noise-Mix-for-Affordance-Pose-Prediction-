#!/usr/bin/env python3
"""Verify PTN-Net release assets without training or running robot experiments."""

import argparse
import hashlib
import pickle
import random
from pathlib import Path
from typing import Optional

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_hash(path: Path, expected: Optional[str]) -> None:
    actual = sha256(path)
    print(f"SHA256  {path}: {actual}")
    if expected and actual.lower() != expected.lower():
        raise ValueError(f"SHA256 mismatch for {path}")


def object_id(item: dict) -> str:
    return str(item.get("shape_id", item.get("id", id(item))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--clip-weights", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--clip-sha256")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    for path in (args.checkpoint, args.clip_weights, args.dataset):
        if not path.is_file():
            raise FileNotFoundError(path)

    check_hash(args.checkpoint, args.checkpoint_sha256)
    check_hash(args.clip_weights, args.clip_sha256)

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise TypeError("Expected a non-empty state_dict checkpoint")
    if not all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        raise TypeError("Checkpoint is not a plain tensor state_dict")
    parameter_count = sum(value.numel() for value in checkpoint.values())
    print(f"CHECKPOINT  tensors={len(checkpoint):,}, values={parameter_count:,}")

    with args.dataset.open("rb") as stream:
        objects = list(pickle.load(stream))
    random.Random(args.split_seed).shuffle(objects)
    n_objects = len(objects)
    train = objects[: int(0.7 * n_objects)]
    val = objects[int(0.7 * n_objects) : int(0.8 * n_objects)]
    test = objects[int(0.8 * n_objects) :]
    train_ids = {object_id(item) for item in train}
    val_ids = {object_id(item) for item in val}
    test_ids = {object_id(item) for item in test}
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Dataset split is not object-disjoint")
    print(f"SPLIT  seed={args.split_seed}, train={len(train)}, val={len(val)}, test={len(test)}")
    print("Release assets verified.")


if __name__ == "__main__":
    main()
