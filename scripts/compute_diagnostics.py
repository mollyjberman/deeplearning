#!/usr/bin/env python3
"""Compute label-free representation diagnostics from an embedding NPZ."""

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from physics_jepa.diagnostics import (
    load_embedding_array,
    summarize_embeddings,
    to_records,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--num-slices", type=int, default=256)
    parser.add_argument("--projection-seed", type=int, default=1_000_003)
    return parser.parse_args()


def main():
    args = parse_args()
    key = {"train": "X_train", "val": "X_val", "test": "X_test"}[args.split]
    embeddings = load_embedding_array(args.artifact, key)
    summary = summarize_embeddings(
        embeddings,
        num_slices=args.num_slices,
        epps_pulley_seed=args.projection_seed,
    )
    payload = {
        "schema_version": 1,
        "artifact": str(args.artifact),
        "embedding_key": key,
        "projection_seed": args.projection_seed,
        "summary": summary,
        "records": to_records(
            summary,
            method=args.method,
            seed=args.seed,
            split=args.split,
            checkpoint=args.checkpoint,
            step=args.step,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote label-free diagnostics to {args.output}")


if __name__ == "__main__":
    main()
