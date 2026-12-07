"""Plot observed D065 learning curves, completion and computational cost."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cnsplots as cns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from plot_pilot import COLORS, MODELS, panel

LEVELS = (6, 10, 20)
TICKS = ("6", "10", "20")
X = np.arange(len(LEVELS))


def load(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def indices(keyed, model, field):
    return np.array([float(keyed[model, n][field] or "nan") for n in LEVELS])


def plot_cost(ax, runs, complete, key, divisor, ylabel):
    for model, color in zip(MODELS, COLORS):
        medians = np.full(len(LEVELS), np.nan)
        for i, n in enumerate(LEVELS):
            if (model, n) not in complete:
                continue
            values = [float(row[key]) / divisor for row in runs[model, n] if row.get(key)]
            values = [v for v in values if np.isfinite(v) and v > 0]
            if values:
                ax.scatter([i] * len(values), values, s=5, alpha=.16, color=color, linewidth=0)
                medians[i] = np.median(values)
        ax.plot(X, medians, color=color, lw=.8, marker="o", ms=3)
    ax.set(xlabel="Fitting donors", ylabel=ylabel)
    if any(ln.get_ydata().size and np.isfinite(ln.get_ydata()).any() for ln in ax.lines):
        ax.set_yscale("log")
    else:
        ax.text(.5, .5, "Awaiting complete\nmodel × size groups", transform=ax.transAxes,
                ha="center", va="center", color="#536778", fontsize=6.6)
        ax.set_yticks([])


def draw(source, output):
    learning = {(r["model"], int(r["fit_donors"])): r for r in load(source / "learning_curves.csv")}
    scored_runs = load(source / "scored_runs.csv") if (source / "scored_runs.csv").exists() else []
    runs = defaultdict(list)
    for row in scored_runs:
        if row["mode"] != "formal":
            raise ValueError("Formal plot input contains a pilot run")
        runs[row["model"], int(row["training_donors"])].append(row)
    planned = np.stack([indices(learning, m, "planned") for m in MODELS])
    scored = np.stack([indices(learning, m, "scored") for m in MODELS])
    complete = {k for k, row in learning.items() if row["gain_mean_pct"]}
    output.mkdir(parents=True, exist_ok=True)
    with cns.settings.context(font_family="sans-serif", font_sans_serif=["Arial"],
                              pdf_fonttype=42, svg_fonttype="none"):
        fig = cns.figure(180, 150, unit="mm")
        fig.text(.085, .977, "D065 · sample efficiency and computational cost",
                 fontsize=11, weight="bold", va="top")
        subtitle = (f"{scored.sum():.0f} of {planned.sum():.0f} planned fits scored"
                    " · fixed test cohort of 12 donors · 8 CPU cores per fit")
        fig.text(.085, .93, subtitle, fontsize=7, color="#435A6A")
        ax = fig.add_axes([.15, .62, .29, .24])
        panel(ax, "a", "Runs scored / planned")
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("coverage", ["#F0F3F5", "#51827F"])
        ax.imshow(scored / planned, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for i, j in np.ndindex(scored.shape):
            ax.text(j, i, f"{scored[i,j]:.0f}/{planned[i,j]:.0f}", fontsize=6.7,
                    color="white" if scored[i,j] / planned[i,j] > .65 else "#20313F", ha="center", va="center")
        ax.set(xticks=X, xticklabels=TICKS, yticks=range(len(MODELS)), yticklabels=MODELS,
               xlabel="Fitting donors")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax = fig.add_axes([.58, .62, .35, .24])
        panel(ax, "b", "Change in donor-average MSE")
        ax.axhline(0, lw=.7, ls="--", color="#87939D")
        for model, color in zip(MODELS, COLORS):
            gain = indices(learning, model, "gain_mean_pct")
            lower = indices(learning, model, "lower_one_sided_pct")
            ax.plot(X, gain, color=color, lw=.85, marker="o", ms=3)
            valid = np.isfinite(gain) & np.isfinite(lower)
            ax.vlines(X[valid], lower[valid], gain[valid], color=color, lw=.75)
            ax.scatter(X[valid], lower[valid], marker="_", color=color, s=14, lw=.75)
        if not complete:
            ax.text(.5, .61, "Awaiting complete\nmodel × size groups", transform=ax.transAxes,
                    ha="center", va="center", color="#536778", fontsize=7)
            ax.set_yticks([0])
        else:
            ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        ax.set(xticks=X, xticklabels=TICKS, xlim=(-.35, len(LEVELS)-.65), xlabel="Fitting donors",
               ylabel="Improvement vs baseline")

        descriptions = (
            ("c", "Training time", "training_seconds", 60, "Wall-clock minutes", .15),
            ("d", "Inference time", "inference_seconds", 1, "Wall-clock seconds", .43),
            ("e", "Peak host memory", "peak_rss_kib", 1024, "MiB RSS", .72),
        )
        for label, title, key, scale, ylabel, left in descriptions:
            ax = fig.add_axes([left, .19, .205, .24])
            panel(ax, label, title)
            plot_cost(ax, runs, complete, key, scale, ylabel)
            ax.set(xticks=X, xticklabels=TICKS, xlim=(-.35, len(LEVELS)-.65))

        handles = [Line2D([], [], color=c, marker="o", lw=.85, markersize=3, label=m)
                   for m, c in zip(MODELS, COLORS)]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.082, .068),
                   frameon=False, ncol=5, fontsize=6.9, columnspacing=1.25)
        fig.text(.085, .043, "Performance bars show one-sided adjusted lower bounds. Resource lines are medians.",
                 fontsize=6.7, color="#435A6A")
        for ax in fig.axes:
            ax.tick_params(labelsize=6.8)
        for extension in ("pdf", "svg", "png"):
            cns.savefig(output / f"d065_formal.{extension}", fig=fig, bbox_inches=None, dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.input, args.out)
