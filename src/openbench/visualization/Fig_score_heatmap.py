"""Render combined score tables as annotated heatmaps."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def make_score_heatmap(path, option):
    path = Path(path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty score heatmap table: {path}")
    scores = list(dict.fromkeys(row["score_name"] for row in rows))
    sims = list(dict.fromkeys(row["simulation"] for row in rows))
    values = np.full((len(scores), len(sims)), np.nan)
    for row in rows:
        values[scores.index(row["score_name"]), sims.index(row["simulation"])] = float(row["value"])
    fig, ax = plt.subplots(figsize=(max(7, len(sims) * 1.4), max(3, len(scores) * 0.8)), layout="constrained")
    im = ax.imshow(values, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(sims)), sims, rotation=30, ha="right")
    ax.set_yticks(range(len(scores)), scores)
    for row in rows:
        y, x = scores.index(row["score_name"]), sims.index(row["simulation"])
        value = float(row["value"])
        label = f"{value:.3f}" if np.isfinite(value) else "N/A"
        ax.text(
            x,
            y,
            f"{label}\nn={row['used_count']}",
            ha="center",
            va="center",
            color="white" if value > 0.6 else "black",
            fontsize=9,
        )
    ax.set_title(f"{rows[0]['item']} / {rows[0]['reference']} ({rows[0]['kind']}, {rows[0]['mode']})")
    fig.colorbar(im, ax=ax, label="Score")
    fig.savefig(path.with_suffix("." + option.get("saving_format", "png")), dpi=option.get("dpi", 150))
    plt.close(fig)
