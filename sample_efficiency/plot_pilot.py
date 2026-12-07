"""Vector diagram and pilot diagnostic based exclusively on recorded D065 fits."""
import argparse
import csv
import json
from pathlib import Path

import cnsplots as cns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

MODELS = ("MIOFlow", "PROFET", "TIGON", "scChronos", "scNODE")
COLORS = ("#548D83", "#8072A0", "#B47741", "#617D9A", "#A1728A")


def panel(ax, letter, title):
    plt.sca(ax)
    cns.add_panel_label(letter, pad_left=9, pad_top=8)
    ax.set_title(title, loc="left", fontsize=8, weight="bold", pad=6)


def measurement_rows(path):
    with path.open(encoding="utf-8") as file:
        data = {row["model"]: row for row in csv.DictReader(file) if row["mode"] == "smoke"}
    return data


def draw(path, output):
    records = measurement_rows(path / "scored_runs.csv")
    receipts = {row["model"]: row for row in json.loads((path / "receipts.json").read_text())}
    output.mkdir(parents=True, exist_ok=True)
    with cns.settings.context(font_family="sans-serif", font_sans_serif=["Arial"],
                              pdf_fonttype=42, svg_fonttype="none", legend_fontsize=6.7):
        fig = cns.figure(180, 140, unit="mm")
        fig.text(.11, .974, "D065 · donor learning-curve design and pilot", fontsize=11, weight="bold", va="top")
        fig.text(.11, .921, "Day 0/1 fit · day 2 calibration · day 0 query → day 3 test",
                 fontsize=7, color="#455D70")
        ax = fig.add_axes([.18, .62, .75, .23])
        panel(ax, "a", "Fixed calibration and test cohorts across training sizes")
        levels = [6, 10, 20]
        count = len(levels)
        bar_colors = ("#79ABA7", "#A8BCD0", "#E6C4A7")
        for idx, (widths, color) in enumerate(zip([levels, [6]*count, [12]*count], bar_colors)):
            start = np.zeros(count) if idx == 0 else np.asarray(levels) + (idx-1)*6
            ax.barh(range(count), widths, left=start, height=.69, color=color, linewidth=0)
        ax.set(yticks=range(count), yticklabels=[str(n) for n in levels],
               xlim=(0, 41), xticks=[0, 10, 20, 30, 40], xlabel="Unique donors")
        ax.invert_yaxis()
        ax.tick_params(labelsize=7)
        handles = [Line2D([], [], marker="s", lw=0, color=c, label=l) for c, l in zip(
            bar_colors, ["Model fit", "Fixed calibration (n=6)", "Fixed test (n=12)"])]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -.29),
                  ncol=3, frameon=False, markerscale=.7, columnspacing=1)

        ax = fig.add_axes([.18, .125, .32, .28])
        panel(ax, "b", "Pilot error relative to strong baseline")
        y = np.arange(len(MODELS))
        ax.axvline(1, color="#82939D", ls="--", lw=.75)
        for i, model in enumerate(MODELS):
            if model not in records:
                ax.text(1.05, i, "Non-finite prediction" if receipts.get(model, {}).get("status") == "FAILED"
                        else "Pending", fontsize=6.6, va="center", color="#667984")
                continue
            row = records[model]
            ratio = float(row["donor_macro_model_mse"]) / float(row["donor_macro_baseline_mse"])
            ax.scatter(ratio, i, s=25, color=COLORS[i], zorder=3)
            ax.annotate(f"{ratio:.2f}", (ratio, i), xytext=(5, 0), textcoords="offset points",
                        color=COLORS[i], fontsize=6.6, va="center")
        ax.set(xscale="log", xlim=(.86, 6.1), ylim=(4.5, -.5), xlabel="Relative MSE (log scale)",
               yticks=y, yticklabels=MODELS, xticks=[1, 2, 4], xticklabels=["1", "2", "4"])
        ax.minorticks_off()
        ax.tick_params(labelsize=7)

        ax = fig.add_axes([.62, .125, .31, .28])
        panel(ax, "c", "Measured pilot time (s)")
        stages = ("training_seconds", "validation_seconds", "inference_seconds")
        for i, model in enumerate(MODELS):
            if model not in records:
                continue
            elapsed = 0
            for key, color in zip(stages, bar_colors):
                value = records[model].get(key)
                if value:
                    seconds = float(value)
                    ax.barh(i, seconds, left=elapsed, color=color, height=.60)
                    elapsed += seconds
        ax.set(yticks=y, yticklabels=[""]*5, ylim=(4.5, -.5), xlabel="Recorded seconds", xlim=(0, 150))
        ax.tick_params(labelsize=7)
        ax.legend(handles=[Line2D([], [], marker="s", lw=0, color=color, label=label)
                           for color, label in zip(bar_colors, ["Train", "Validate", "Infer"])],
                  loc="lower left", bbox_to_anchor=(-.03, 1.18), ncol=3, frameon=False,
                  markerscale=.7, columnspacing=.75, handletextpad=.4)
        fig.text(.11, .042, "Pilot only · 6 training donors · one paired subset · one compute seed · 115 s nominal cap",
                 fontsize=6.7, color="#455D70")
        for extension in ("pdf", "svg", "png"):
            cns.savefig(output / f"d065_pilot.{extension}", fig=fig, bbox_inches=None, dpi=600)
        cns.savefig(output / "d065_pilot_preview.png", fig=fig, bbox_inches=None, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    draw(options.input, options.out)
