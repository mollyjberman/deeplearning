#!/usr/bin/env python3
"""Create validation-performance and collapse-geometry figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def method_from_artifact(path):
    stem = Path(path).stem
    for prefix in ("short-", "research-"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
    return stem.removesuffix("-s42")


def read_scores(paths):
    records = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            fields = line.split()
            if len(fields) != 10 or not fields[0].endswith(".npz"):
                continue
            method = method_from_artifact(fields[0])
            records[method] = {
                "method": method,
                "artifact": fields[0],
                "frames": int(fields[1]),
                "linear_alpha": float(fields[2]),
                "linear_zeta": float(fields[3]),
                "linear_mean": float(fields[4]),
                "linear_lambda": float(fields[5]),
                "knn_alpha": float(fields[6]),
                "knn_zeta": float(fields[7]),
                "knn_mean": float(fields[8]),
                "knn_k": int(fields[9]),
            }
    if not records:
        raise ValueError("no scorer result rows were found")
    return records


def method_from_diagnostic(path):
    stem = Path(path).stem.removesuffix("-val")
    return stem.removeprefix("research-")


def read_diagnostics(directory):
    records = {}
    for path in sorted(Path(directory).glob("*-val.json")):
        payload = json.loads(path.read_text())
        method = str(payload.get("records", [{}])[0].get("method", ""))
        if not method:
            method = method_from_diagnostic(path)
        records[method] = payload["summary"]
    return records


def save_figure(figure, output_dir, stem):
    figure.tight_layout()
    for suffix in ("png", "svg"):
        figure.savefig(output_dir / f"{stem}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(figure)


def probe_figure(scores, output_dir):
    rows = sorted(scores.values(), key=lambda row: row["linear_mean"])
    names = [row["method"] for row in rows]
    x = np.arange(len(rows))
    width = 0.38
    figure, axis = plt.subplots(figsize=(max(8, len(rows) * 1.05), 4.8))
    axis.bar(x - width / 2, [r["linear_mean"] for r in rows], width, label="Linear")
    axis.bar(x + width / 2, [r["knn_mean"] for r in rows], width, label="kNN")
    axis.set_ylabel("Validation mean MSE (lower is better)")
    axis.set_xticks(x, names, rotation=35, ha="right")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    save_figure(figure, output_dir, "validation_probe_mse")


def geometry_scatter(scores, diagnostics, output_dir):
    common = sorted(set(scores) & set(diagnostics))
    if not common:
        raise ValueError("no methods match between scores and diagnostics")
    figure, axis = plt.subplots(figsize=(6.8, 5.2))
    for method in common:
        axis.scatter(
            scores[method]["linear_mean"],
            diagnostics[method]["participation_ratio"],
            s=55,
        )
        axis.annotate(
            method,
            (
                scores[method]["linear_mean"],
                diagnostics[method]["participation_ratio"],
            ),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xlabel("Validation linear mean MSE (lower is better)")
    axis.set_ylabel("Centered participation ratio (higher is better)")
    axis.spines[["top", "right"]].set_visible(False)
    save_figure(figure, output_dir, "participation_vs_linear_mse")


def variance_scatter(diagnostics, output_dir):
    methods = sorted(diagnostics)
    figure, axis = plt.subplots(figsize=(6.8, 5.2))
    for method in methods:
        axis.scatter(
            diagnostics[method]["coordinate_std_mean"],
            diagnostics[method]["participation_ratio"],
            s=55,
        )
        axis.annotate(
            method,
            (
                diagnostics[method]["coordinate_std_mean"],
                diagnostics[method]["participation_ratio"],
            ),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xlabel("Mean coordinate standard deviation")
    axis.set_ylabel("Centered participation ratio")
    axis.spines[["top", "right"]].set_visible(False)
    save_figure(figure, output_dir, "variance_vs_participation")


def spectrum_figure(scores, diagnostics, output_dir):
    selected = [
        name for name in ("vicreg", "hierarchical")
        if name in diagnostics and "covariance_singular_values" in diagnostics[name]
    ]
    research = [
        name
        for name in diagnostics
        if name not in {"prediction-only", "vicreg", "legacy-sigreg",
                        "corrected-sigreg", "hierarchical"}
        and name in scores
        and "covariance_singular_values" in diagnostics[name]
    ]
    if research:
        selected.append(min(research, key=lambda name: scores[name]["linear_mean"]))
    if not selected:
        return
    figure, axis = plt.subplots(figsize=(7.0, 4.8))
    for method in selected:
        spectrum = np.asarray(
            diagnostics[method]["covariance_singular_values"], dtype=float
        )
        denominator = spectrum.sum()
        if denominator > 0:
            spectrum = spectrum / denominator
        axis.plot(
            np.arange(1, len(spectrum) + 1),
            spectrum,
            label=method,
            linewidth=1.8,
        )
    axis.set_yscale("log")
    axis.set_xlabel("Covariance component")
    axis.set_ylabel("Normalized singular value")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    save_figure(figure, output_dir, "covariance_spectra")


def write_table(scores, diagnostics, output):
    fields = [
        "method", "linear_alpha", "linear_zeta", "linear_mean",
        "knn_alpha", "knn_zeta", "knn_mean", "effective_rank_rankme",
        "participation_ratio", "coordinate_std_mean",
        "covariance_offdiag_ratio",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for method in sorted(scores, key=lambda name: scores[name]["linear_mean"]):
            row = {key: scores[method].get(key, "") for key in fields}
            row["method"] = method
            if method in diagnostics:
                for key in fields:
                    if key in diagnostics[method]:
                        row[key] = diagnostics[method][key]
            writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", nargs="+", type=Path, required=True)
    parser.add_argument("--diagnostics-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    scores = read_scores(args.scores)
    diagnostics = read_diagnostics(args.diagnostics_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(scores, diagnostics, args.output_dir / "validation_summary.csv")
    probe_figure(scores, args.output_dir)
    geometry_scatter(scores, diagnostics, args.output_dir)
    variance_scatter(diagnostics, args.output_dir)
    spectrum_figure(scores, diagnostics, args.output_dir)
    print(f"Wrote validation figures and table to {args.output_dir}")


if __name__ == "__main__":
    main()

