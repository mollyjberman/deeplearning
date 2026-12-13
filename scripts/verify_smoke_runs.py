#!/usr/bin/env python3
"""Verify Step 8 smoke checkpoints without using labels or test scores."""

import argparse
import csv
import json
from pathlib import Path
import sys

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from physics_jepa.checkpointing import latest_valid_checkpoint  # noqa: E402


EXPECTED_LOSSES = {
    "prediction-only": "none",
    "vicreg": "vicreg",
    "legacy-sigreg": "legacy_sigreg",
    "corrected-sigreg": "sigreg",
    "hierarchical": "hierarchical_sigreg",
}


def all_tensors_finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(all_tensors_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(all_tensors_finite(item) for item in value)
    return True


def verify_row(row, runtime_dir):
    method = row["method"]
    job_id = row["job_id"].split(";")[0]
    run_dir = runtime_dir / "checkpoints" / f"{row['job_name']}-{job_id}"
    checkpoint_path = latest_valid_checkpoint(run_dir)
    errors = []
    checkpoint = None
    if checkpoint_path is None:
        errors.append("no valid atomic checkpoint")
    else:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if checkpoint["global_step"] < 8:
            errors.append(f"global_step={checkpoint['global_step']} is below 8")
        configured_loss = checkpoint["config"]["model"]["loss"]
        if configured_loss != EXPECTED_LOSSES[method]:
            errors.append(
                f"loss mismatch: expected {EXPECTED_LOSSES[method]}, "
                f"found {configured_loss}"
            )
        if checkpoint["config"]["train"].get("include_labels", False):
            errors.append("physical labels were enabled")
        if not all_tensors_finite(checkpoint["components"]):
            errors.append("model state contains non-finite tensors")
        if not all_tensors_finite(checkpoint["loss_module"]):
            errors.append("loss-module state contains non-finite tensors")
        if checkpoint["metadata"].get("git_commit") != row["git_commit"]:
            errors.append("checkpoint Git commit differs from submission manifest")

    return {
        "method": method,
        "job_id": job_id,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "global_step": checkpoint["global_step"] if checkpoint else None,
        "passed": not errors,
        "errors": errors,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--runtime-dir", type=Path, default=Path("/scratch/mjb9467/fall26")
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    missing = set(EXPECTED_LOSSES).difference(row["method"] for row in rows)
    if missing:
        raise SystemExit(f"smoke manifest is missing methods: {sorted(missing)}")
    results = [verify_row(row, args.runtime_dir) for row in rows]
    payload = {"schema_version": 1, "results": results}
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    if not all(result["passed"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
