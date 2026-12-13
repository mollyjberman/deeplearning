#!/usr/bin/env python3
"""Build legible, data-backed assets for the four-minute project video."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("deliverables/figures/presentation")
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
TEAL = "#72B7B2"
RED = "#E45756"
INK = "#17212B"
MUTED = "#5F6B76"
PALE = "#F4F7FA"


def save(fig: plt.Figure, stem: str) -> None:
    """Save a slide-ready raster and an editable vector copy."""
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def canvas() -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    return fig, ax


def box(ax: plt.Axes, xy, width, height, text, color, *, size=20, subtitle=None):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.08,rounding_size=0.16",
        linewidth=2.2,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height * 0.58, text, ha="center", va="center",
            fontsize=size, weight="bold", color=INK)
    if subtitle:
        ax.text(xy[0] + width / 2, xy[1] + height * 0.27, subtitle, ha="center",
                va="center", fontsize=size * 0.63, color=MUTED)
    return patch


def arrow(ax: plt.Axes, start, end, color=INK, width=2.5):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18,
                                linewidth=width, color=color))


def evaluation_contract() -> None:
    fig, ax = canvas()
    ax.text(0.7, 8.25, "Labels never enter representation training", fontsize=25,
            weight="bold", color=INK)
    ax.text(0.7, 7.72, "The encoder is frozen before α and ζ are evaluated",
            fontsize=18, color=MUTED)

    box(ax, (0.7, 4.15), 2.7, 1.8, "4 context frames", BLUE, size=14,
        subtitle="active-matter video")
    box(ax, (4.25, 4.15), 2.3, 1.8, "Encoder", BLUE, size=14,
        subtitle="trained from scratch")
    box(ax, (7.4, 4.15), 2.6, 1.8, "128-D embedding", GREEN, size=14,
        subtitle="global mean pooling")
    ax.plot([10.75, 10.75], [2.25, 7.0], color=RED, linewidth=4)
    ax.text(10.75, 7.28, "FREEZE", ha="center", fontsize=18, weight="bold", color=RED)
    box(ax, (11.55, 4.15), 3.7, 1.8, "Linear + kNN probes", ORANGE, size=14,
        subtitle="predict α and ζ")
    arrow(ax, (3.4, 5.05), (4.25, 5.05), BLUE)
    arrow(ax, (6.55, 5.05), (7.4, 5.05), GREEN)
    arrow(ax, (10.0, 5.05), (11.55, 5.05), ORANGE)

    ax.text(0.7, 1.25, "TRAIN", fontsize=15, weight="bold", color=BLUE)
    ax.text(2.0, 1.25, "training split only", fontsize=15, color=INK)
    ax.text(6.2, 1.25, "SELECT", fontsize=15, weight="bold", color=GREEN)
    ax.text(7.7, 1.25, "validation only", fontsize=15, color=INK)
    ax.text(11.1, 1.25, "FINAL", fontsize=15, weight="bold", color=ORANGE)
    ax.text(12.4, 1.25, "test once", fontsize=15, color=INK)
    save(fig, "evaluation_contract")


def collapse_baselines() -> None:
    fig, ax = canvas()
    ax.text(0.7, 8.25, "Why prediction alone is not enough", fontsize=26,
            weight="bold", color=INK)
    columns = [
        (0.7, "Prediction only", "Constant solution\ncan satisfy the task", RED, "collapse risk"),
        (5.7, "VICReg", "Feature variance\n+ covariance", ORANGE, "feature-wise"),
        (10.7, "Hierarchical", "Distribution matching\nat several scales", BLUE, "multiscale SIGReg"),
    ]
    for x, title, body, color, tag in columns:
        box(ax, (x, 3.1), 4.4, 3.5, title, color, size=16)
        ax.text(x + 2.2, 4.45, body, ha="center", va="center", fontsize=15, color=INK)
        ax.text(x + 2.2, 2.42, tag.upper(), ha="center", va="center", fontsize=14,
                weight="bold", color=color)
    ax.text(8.0, 0.75,
            "Prediction quality  ≠  probe quality  ≠  non-collapse",
            ha="center", fontsize=14, color=MUTED)
    save(fig, "collapse_baselines")


def multiscale_objective() -> None:
    fig, ax = canvas()
    ax.text(0.7, 8.25, "Site-VICReg preserves variation at multiple scales", fontsize=30,
            weight="bold", color=INK)
    box(ax, (0.7, 4.0), 2.6, 1.7, "Context", BLUE, subtitle="encoder")
    box(ax, (4.1, 4.0), 2.6, 1.7, "Prediction", ORANGE, subtitle="predictor")
    box(ax, (7.5, 4.0), 2.6, 1.7, "Target", GREEN, subtitle="shared encoder")
    arrow(ax, (3.3, 4.85), (4.1, 4.85), ORANGE)
    arrow(ax, (6.7, 4.85), (7.5, 4.85), GREEN)
    arrow(ax, (6.7, 5.2), (7.5, 5.2), INK, 1.6)

    layers = [
        (1.0, 2.05, 3.9, "GLOBAL", "pooled vectors", BLUE),
        (6.0, 2.05, 3.9, "LOCAL + DYNAMIC", "sites and transitions", TEAL),
        (11.0, 2.05, 3.9, "SITE-VICREG", "site variance + covariance", GREEN),
    ]
    for x, y, w, title, subtitle, color in layers:
        patch = FancyBboxPatch((x, y), w, 1.2, boxstyle="round,pad=0.08,rounding_size=0.15",
                               facecolor=color, edgecolor=color, alpha=0.16, linewidth=2)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + 0.76, title, ha="center", va="center", fontsize=16,
                weight="bold", color=color)
        ax.text(x + w / 2, y + 0.34, subtitle, ha="center", va="center", fontsize=14,
                color=INK)

    ax.text(8.0, 0.7,
            r"$L=2L_{pred}+L_{global}+L_{local}+L_{dynamic}+L_{site}$",
            ha="center", fontsize=23, color=INK)
    save(fig, "multiscale_objective")


def confirmed_result() -> None:
    methods = ["Hierarchical", "VICReg", "Site-VICReg"]
    colors = [BLUE, ORANGE, GREEN]
    linear = np.array([0.2354, 0.3706, 0.2328])
    linear_sd = np.array([0.0196, 0.0072, 0.0195])
    knn = np.array([0.5011, 0.3864, 0.2507])
    knn_sd = np.array([0.0200, 0.0192, 0.0234])

    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=[0.73, 0.27], hspace=0.34, wspace=0.28)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    for ax, values, errors, title in [
        (axes[0], linear, linear_sd, "Linear probe MSE"),
        (axes[1], knn, knn_sd, "kNN MSE"),
    ]:
        x = np.arange(3)
        ax.bar(x, values, color=colors, width=0.68)
        ax.errorbar(x, values, yerr=errors, fmt="none", color=INK, capsize=5, linewidth=2)
        ax.set_xticks(x, methods, fontsize=12)
        ax.set_ylabel("validation MSE (lower is better)", fontsize=12)
        ax.set_title(title, fontsize=22, weight="bold", color=INK, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=11)
        for i, value in enumerate(values):
            ax.text(i, value + errors[i] + 0.012, f"{value:.3f}", ha="center",
                    fontsize=12, weight="bold", color=colors[i])

    note = fig.add_subplot(grid[1, :])
    note.axis("off")
    callouts = [
        (0.02, 0.25, "Healthier geometry", "RankMe 15.4 → 47.3\ncondition 854 → 174", GREEN, 12),
        (0.295, 0.40, "Clean prediction skill", "Hier. 0.99  |  VICReg 0.88\nSite-VICReg 0.51", RED, 12),
        (0.72, 0.26, "Frozen-encoder calibration", "Site 0.51 → 0.79\npredictor only", ORANGE, 13),
    ]
    for x, width, heading, value, color, value_size in callouts:
        patch = FancyBboxPatch((x, 0.08), width, 0.78,
                               boxstyle="round,pad=0.02,rounding_size=0.03",
                               transform=note.transAxes, facecolor=PALE, edgecolor=color,
                               linewidth=2)
        note.add_patch(patch)
        note.text(x + width / 2, 0.62, heading, transform=note.transAxes, ha="center",
                  fontsize=12, color=MUTED)
        note.text(x + width / 2, 0.32, value, transform=note.transAxes, ha="center",
                  va="center",
                  fontsize=value_size, weight="bold", color=color)
    fig.suptitle("Site-VICReg improves probes and geometry—but weakens prediction alignment",
                 fontsize=20, weight="bold", color=INK, y=0.985)
    fig.text(0.5, 0.012, "Validation • 5,000 updates • seeds 42–44 • error bars: sample SD",
             ha="center", fontsize=11, color=MUTED)
    save(fig, "confirmed_result")


if __name__ == "__main__":
    evaluation_contract()
    collapse_baselines()
    multiscale_objective()
    confirmed_result()
    print(f"Wrote presentation assets to {OUT}")
