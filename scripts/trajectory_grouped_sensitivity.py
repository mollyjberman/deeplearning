#!/usr/bin/env python3
"""Post-hoc trajectory-grouped sensitivity analysis on validation predictions.

This analysis does not refit representations or inspect the test split. It first
reproduces the train-fitted, validation-selected linear and kNN probes used by
``score_validation_only.py``. Probe predictions are then frozen, squared errors
are averaged within each physical trajectory, and trajectories receive equal
weight. Paired cluster bootstraps use identical trajectory draws for every
method so that method differences are not confounded by resampling noise.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

try:
    from scripts.score_validation_only import NEIGHBOURS, PENALTIES, load, mse
except ModuleNotFoundError:  # Support ``python scripts/trajectory_...py``.
    from score_validation_only import NEIGHBOURS, PENALTIES, load, mse

TARGETS = ("alpha", "zeta")
PROBES = ("linear", "knn")


@dataclass(frozen=True)
class ArtifactSpec:
    """One frozen representation artifact and its comparison identity."""

    method: str
    seed: int
    path: Path


@dataclass(frozen=True)
class FrozenProbeErrors:
    """Validation errors after the existing probe-selection workflow is frozen."""

    method: str
    seed: int
    path: str
    penalty: float
    neighbors: int
    ids: np.ndarray
    errors: dict[str, np.ndarray]


def parse_artifact_spec(value: str) -> ArtifactSpec:
    """Parse ``METHOD:SEED=PATH`` without making assumptions about the path."""

    try:
        identity, path = value.split("=", 1)
        method, seed = identity.rsplit(":", 1)
        parsed = ArtifactSpec(method=method.strip(), seed=int(seed), path=Path(path))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(
            "artifact must have the form METHOD:SEED=PATH"
        ) from error
    if not parsed.method or not str(parsed.path):
        raise argparse.ArgumentTypeError(
            "artifact must have a nonempty method and path"
        )
    return parsed


def split_sample_id(sample_id: str) -> tuple[str, int, int]:
    """Return file, object and window indices from a scorer-compatible ID."""

    try:
        file_name, object_id, t0 = str(sample_id).rsplit(":", 2)
        return file_name, int(object_id), int(t0)
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"invalid sample ID {sample_id!r}; expected file:object_id:t0"
        ) from error


def cluster_key(sample_id: str, level: str = "trajectory") -> str:
    """Map a window ID to the requested dependence cluster."""

    file_name, object_id, _ = split_sample_id(sample_id)
    if level == "trajectory":
        return f"{file_name}:{object_id}"
    if level == "file":
        return file_name
    raise ValueError(f"unknown grouping level {level!r}")


def fit_frozen_probe_errors(
    spec: ArtifactSpec, data_dir: str | Path
) -> FrozenProbeErrors:
    """Reproduce probe selection once, then return fixed validation errors."""

    features, labels, _ = load(spec.path, data_dir)
    with np.load(spec.path, allow_pickle=False) as artifact:
        ids = np.asarray(artifact["ids_val"], dtype=str)

    feature_scaler = StandardScaler().fit(features["train"])
    label_scaler = StandardScaler().fit(labels["train"])
    scaled_features = {
        split: feature_scaler.transform(values) for split, values in features.items()
    }
    scaled_labels = {
        split: label_scaler.transform(values) for split, values in labels.items()
    }

    linear_models = {
        penalty: Ridge(alpha=penalty).fit(
            scaled_features["train"], scaled_labels["train"]
        )
        for penalty in PENALTIES
    }
    penalty = min(
        PENALTIES,
        key=lambda value: mse(
            linear_models[value], scaled_features["val"], scaled_labels["val"]
        ).mean(),
    )

    knn_models = {
        neighbors: KNeighborsRegressor(n_neighbors=neighbors).fit(
            scaled_features["train"], scaled_labels["train"]
        )
        for neighbors in NEIGHBOURS
    }
    neighbors = min(
        NEIGHBOURS,
        key=lambda value: mse(
            knn_models[value], scaled_features["val"], scaled_labels["val"]
        ).mean(),
    )

    errors = {}
    for probe, model in (
        ("linear", linear_models[penalty]),
        ("knn", knn_models[neighbors]),
    ):
        prediction = model.predict(scaled_features["val"])
        errors[probe] = (prediction - scaled_labels["val"]) ** 2

    return FrozenProbeErrors(
        method=spec.method,
        seed=spec.seed,
        path=str(spec.path),
        penalty=float(penalty),
        neighbors=int(neighbors),
        ids=ids,
        errors=errors,
    )


def aggregate_cluster_errors(
    ids: Iterable[str], errors: np.ndarray, level: str = "trajectory"
) -> tuple[np.ndarray, np.ndarray]:
    """Average window errors within clusters, returning sorted keys and N x 2 MSE."""

    ids = np.asarray(list(ids), dtype=str)
    errors = np.asarray(errors, dtype=np.float64)
    if errors.shape != (len(ids), 2):
        raise ValueError("errors must have shape (number of IDs, 2)")
    groups: dict[str, list[int]] = {}
    for index, sample_id in enumerate(ids):
        groups.setdefault(cluster_key(sample_id, level), []).append(index)
    keys = np.asarray(sorted(groups), dtype=str)
    grouped = np.asarray([errors[groups[key]].mean(axis=0) for key in keys])
    return keys, grouped


def align_grouped_errors(
    runs: Iterable[FrozenProbeErrors], level: str
) -> dict[tuple[str, int, str], np.ndarray]:
    """Aggregate every run and verify exact paired cluster coverage by seed."""

    aligned: dict[tuple[str, int, str], np.ndarray] = {}
    expected_by_seed: dict[int, np.ndarray] = {}
    for run in runs:
        for probe in PROBES:
            keys, grouped = aggregate_cluster_errors(run.ids, run.errors[probe], level)
            expected = expected_by_seed.setdefault(run.seed, keys)
            if not np.array_equal(keys, expected):
                raise ValueError(
                    f"cluster coverage differs for {run.method} seed {run.seed}"
                )
            aligned[(run.method, run.seed, probe)] = grouped
    return aligned


def point_metrics(grouped: np.ndarray) -> dict[str, float]:
    """Return equal-cluster alpha, zeta and arithmetic-mean MSE."""

    values = np.asarray(grouped, dtype=np.float64).mean(axis=0)
    return {
        "alpha": float(values[0]),
        "zeta": float(values[1]),
        "mean": float(values.mean()),
    }


def percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    """Return an equal-tailed percentile interval."""

    tail = (100.0 - confidence) / 2.0
    low, high = np.percentile(values, (tail, 100.0 - tail), axis=0)
    return float(low), float(high)


def paired_cluster_bootstrap(
    reference: np.ndarray,
    baseline: np.ndarray,
    *,
    draws: int,
    rng: np.random.Generator,
    confidence: float,
) -> dict[str, dict[str, float]]:
    """Bootstrap baseline-minus-reference errors; positive favors reference."""

    reference = np.asarray(reference, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    if (
        reference.shape != baseline.shape
        or reference.ndim != 2
        or reference.shape[1] != 2
    ):
        raise ValueError("paired grouped errors must have matching N x 2 shapes")
    if draws < 1:
        raise ValueError("bootstrap draws must be positive")
    differences = baseline - reference
    sampled = rng.integers(0, len(differences), size=(draws, len(differences)))
    boot = differences[sampled].mean(axis=1)
    boot = np.column_stack((boot, boot.mean(axis=1)))
    estimate = np.r_[differences.mean(axis=0), differences.mean()]
    result = {}
    for index, target in enumerate((*TARGETS, "mean")):
        low, high = percentile_interval(boot[:, index], confidence)
        result[target] = {
            "estimate": float(estimate[index]),
            "ci_low": low,
            "ci_high": high,
        }
    return result


def mean_sd(values: Iterable[float]) -> dict[str, float]:
    """Summarize matched training seeds with the sample standard deviation."""

    values = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
    }


def build_report(
    runs: list[FrozenProbeErrors],
    *,
    reference_method: str,
    baseline_methods: list[str],
    level: str,
    draws: int,
    random_seed: int,
    confidence: float,
) -> dict:
    """Build per-seed, three-seed, and paired-bootstrap sensitivity results."""

    methods = sorted({run.method for run in runs})
    seeds = sorted({run.seed for run in runs})
    required = {reference_method, *baseline_methods}
    if not required.issubset(methods):
        raise ValueError(f"missing methods: {sorted(required - set(methods))}")
    for method in required:
        method_seeds = {run.seed for run in runs if run.method == method}
        if method_seeds != set(seeds):
            raise ValueError(f"method {method!r} does not cover exactly seeds {seeds}")

    aligned = align_grouped_errors(runs, level)
    run_lookup = {(run.method, run.seed): run for run in runs}
    per_seed = {}
    for method in sorted(required):
        per_seed[method] = {}
        for seed in seeds:
            run = run_lookup[(method, seed)]
            per_seed[method][str(seed)] = {
                "artifact": run.path,
                "selected_penalty": run.penalty,
                "selected_neighbors": run.neighbors,
                "probes": {
                    probe: point_metrics(aligned[(method, seed, probe)])
                    for probe in PROBES
                },
            }

    across_seed = {}
    for method in sorted(required):
        across_seed[method] = {}
        for probe in PROBES:
            across_seed[method][probe] = {}
            for target in (*TARGETS, "mean"):
                across_seed[method][probe][target] = mean_sd(
                    per_seed[method][str(seed)]["probes"][probe][target]
                    for seed in seeds
                )

    rng = np.random.default_rng(random_seed)
    comparisons = {}
    for baseline in baseline_methods:
        comparisons[baseline] = {"per_seed": {}, "seed_averaged": {}}
        for seed in seeds:
            comparisons[baseline]["per_seed"][str(seed)] = {}
            for probe in PROBES:
                comparisons[baseline]["per_seed"][str(seed)][probe] = (
                    paired_cluster_bootstrap(
                        aligned[(reference_method, seed, probe)],
                        aligned[(baseline, seed, probe)],
                        draws=draws,
                        rng=rng,
                        confidence=confidence,
                    )
                )
        for probe in PROBES:
            reference_average = np.stack(
                [aligned[(reference_method, seed, probe)] for seed in seeds]
            ).mean(axis=0)
            baseline_average = np.stack(
                [aligned[(baseline, seed, probe)] for seed in seeds]
            ).mean(axis=0)
            comparisons[baseline]["seed_averaged"][probe] = paired_cluster_bootstrap(
                reference_average,
                baseline_average,
                draws=draws,
                rng=rng,
                confidence=confidence,
            )

    first_run = runs[0]
    cluster_count = len(
        aggregate_cluster_errors(first_run.ids, first_run.errors["linear"], level)[0]
    )
    return {
        "analysis": "post_hoc_trajectory_grouped_validation_sensitivity",
        "selection_impact": "none; frozen selection is unchanged",
        "split": "validation",
        "group_level": level,
        "group_definition": (
            "file_id:object_id" if level == "trajectory" else "file_id"
        ),
        "cluster_count": cluster_count,
        "bootstrap_draws": draws,
        "bootstrap_random_seed": random_seed,
        "confidence_percent": confidence,
        "difference_direction": "baseline_minus_reference; positive favors reference",
        "reference_method": reference_method,
        "baseline_methods": baseline_methods,
        "seeds": seeds,
        "per_seed": per_seed,
        "across_seed_mean_sample_sd": across_seed,
        "paired_bootstrap": comparisons,
        "limitations": [
            "Probe hyperparameters were selected on the complete validation set before this post-hoc analysis.",
            "The bootstrap addresses dependence among overlapping windows within a trajectory but does not remove repeated-validation selection bias.",
            "The seed-averaged intervals condition on only the three observed training seeds and are not population-level seed uncertainty intervals.",
            "Trajectories stored in the same file may remain statistically dependent.",
            "Equal-cluster weighting is a sensitivity analysis, not a replacement for the official window-weighted scorer.",
        ],
    }


def format_value(value: float) -> str:
    return f"{value:.4f}"


def render_markdown(report: dict) -> str:
    """Render a concise, auditable report suitable for inclusion by reference."""

    confidence = report["confidence_percent"]
    lines = [
        "# Post-hoc trajectory-grouped validation sensitivity",
        "",
        "This analysis was run after model selection and cannot alter the frozen",
        "submission. It preserves each train-fitted probe and its full-validation",
        "hyperparameter choice, then gives every trajectory equal weight.",
        "",
        f"- Group: `{report['group_definition']}` ({report['cluster_count']} clusters).",
        f"- Bootstrap: {report['bootstrap_draws']:,} paired draws, {confidence:g}% percentile intervals.",
        "- Difference: baseline MSE minus Site-VICReg MSE; positive favors Site-VICReg.",
        "- Split: validation only; protected test was not accessed.",
        "",
        "## Equal-trajectory-weighted validation MSE",
        "",
        "| Method | Probe | Alpha mean +/- seed SD | Zeta mean +/- seed SD | Mean MSE +/- seed SD |",
        "|---|---|---:|---:|---:|",
    ]
    summaries = report["across_seed_mean_sample_sd"]
    for method, probes in summaries.items():
        for probe, targets in probes.items():
            cells = []
            for target in (*TARGETS, "mean"):
                item = targets[target]
                cells.append(
                    f"{format_value(item['mean'])} +/- {format_value(item['sample_sd'])}"
                )
            lines.append(f"| {method} | {probe} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Paired seed-averaged trajectory bootstrap",
            "",
            "| Baseline | Probe | Target | Difference | Interval |",
            "|---|---|---|---:|---:|",
        ]
    )
    for baseline, comparison in report["paired_bootstrap"].items():
        for probe, targets in comparison["seed_averaged"].items():
            for target, item in targets.items():
                interval = (
                    f"[{format_value(item['ci_low'])}, {format_value(item['ci_high'])}]"
                )
                lines.append(
                    f"| {baseline} | {probe} | {target} | "
                    f"{format_value(item['estimate'])} | {interval} |"
                )

    lines.extend(["", "## Interpretation limits", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        action="append",
        type=parse_artifact_spec,
        required=True,
        help="repeat METHOD:SEED=PATH for every matched artifact",
    )
    parser.add_argument("--data", required=True, help="active_matter dataset directory")
    parser.add_argument("--reference", default="site-vicreg")
    parser.add_argument(
        "--baseline", action="append", required=True, help="repeat for each baseline"
    )
    parser.add_argument(
        "--group-level", choices=("trajectory", "file"), default="trajectory"
    )
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261213)
    parser.add_argument("--confidence", type=float, default=95.0)
    parser.add_argument("--json-output", required=True)
    parser.add_argument("--markdown-output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.confidence < 100.0:
        raise ValueError("confidence must be between zero and 100")
    if args.bootstrap_draws < 1:
        raise ValueError("bootstrap draws must be positive")
    identities = [(item.method, item.seed) for item in args.artifact]
    if len(identities) != len(set(identities)):
        raise ValueError("each method and seed may be supplied only once")

    runs = [fit_frozen_probe_errors(spec, args.data) for spec in args.artifact]
    report = build_report(
        runs,
        reference_method=args.reference,
        baseline_methods=args.baseline,
        level=args.group_level,
        draws=args.bootstrap_draws,
        random_seed=args.bootstrap_seed,
        confidence=args.confidence,
    )

    json_output = Path(args.json_output)
    markdown_output = Path(args.markdown_output)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown_output.write_text(render_markdown(report))
    print(f"wrote {json_output}")
    print(f"wrote {markdown_output}")


if __name__ == "__main__":
    main()
