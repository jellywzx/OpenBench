"""Render combined score tables as annotated heatmaps."""

import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from openbench.visualization._figure_io import save_figure
from openbench.visualization._rc_isolation import with_isolated_rc
from openbench.visualization.Fig_toolbox import get_colormap


@with_isolated_rc
def make_score_heatmap(path, option):
    from openbench.config.adapter import build_fig_nml

    defaults = build_fig_nml()["Comparison"]["Score_HeatMap"]
    option = {**defaults, **option}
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

    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.linewidth": option["axes_linewidth"],
            "font.size": option["fontsize"],
            "xtick.labelsize": option["xtick"],
            "ytick.labelsize": option["ytick"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.unicode_minus": False,
            "text.usetex": False,
        }
    )
    fig, ax = plt.subplots(figsize=(max(7, len(sims) * 1.4), max(3, len(scores) * 0.8)), layout="constrained")
    vmin, vmax = (option["vmin"], option["vmax"]) if option["vmin_max_on"] else (0, 1)
    im = ax.imshow(values, vmin=vmin, vmax=vmax, cmap=get_colormap(option["cmap"]), aspect="auto")
    ax.set_xticks(range(len(sims)), sims, rotation=option["x_rotation"], ha=option["x_ha"])
    ax.set_yticks(range(len(scores)), scores, rotation=option["y_rotation"], ha=option["y_ha"])
    ax.set_xlabel(option["xlabel"], fontsize=option["xtick"] + 1, weight="bold")
    ax.set_ylabel(option["ylabel"], fontsize=option["ytick"] + 1, weight="bold")
    for row in rows:
        y, x = scores.index(row["score_name"]), sims.index(row["simulation"])
        value = float(row["value"])
        label = format(value, option["ticks_format"]) if np.isfinite(value) else "N/A"
        ax.text(
            x,
            y,
            f"{label}\nn={row['used_count']}",
            ha="center",
            va="center",
            color="white" if value > 0.8 or value < 0.2 else "black",
            fontsize=option["fontsize"],
        )
    title = option["title"] or f"{rows[0]['item']} / {rows[0]['reference']} ({rows[0]['kind']}, {rows[0]['mode']})"
    ax.set_title(title.replace("_", " "), fontsize=option["title_size"], weight="bold")
    colorbar_options = {
        "orientation": option["colorbar_position"],
        "extend": option["extend"],
        "label": option["colorbar_label"],
    }
    if option["colorbar_position_set"]:
        fig.set_layout_engine(None)
        cax = fig.add_axes(
            [option["colorbar_left"], option["colorbar_bottom"], option["colorbar_width"], option["colorbar_height"]]
        )
        fig.colorbar(im, cax=cax, **colorbar_options)
    else:
        fig.colorbar(im, ax=ax, **colorbar_options)
    save_figure(fig, path.with_suffix("." + option["saving_format"]), dpi=option["dpi"], bbox_inches="tight")
    plt.close(fig)
