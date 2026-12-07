"""Shared frozen inputs, cnsplots styling and vector export for manuscript figures."""

import ast
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cnsplots as cns


OUT = Path(__file__).resolve().parent
SOURCE = OUT / "source_data"
SOURCE.mkdir(exist_ok=True)
REPO = OUT.parent.parent
PROJECT = REPO
SEEDS = (11017, 22039, 33071)
BOARDS = ("best", "budget")
BOARD_LABELS = {"best": "12 h", "budget": "30 min"}
TASKS = {
    "A": ("Genetic", ["GEARS", "GPerturb", "PerturbNet", "Squidiff", "State", "scDFM"]),
    "B": ("Chemical / stimulus", ["CMonge", "CPA", "CRISP", "CellOT", "MAP", "PRnet", "chemCPA", "scPILOT", "scVIDR"]),
    "C": ("Dynamics", ["MIOFlow", "PROFET", "TIGON", "scChronos", "scNODE"]),
    "D": ("Regulatory", ["CellOracle", "D-SPIN", "RegVelo", "scDiffusion"]),
}
TASK_COLORS = {"A": "#5C9690", "B": "#788FB2", "C": "#A08BAE", "D": "#CB9D69"}
MODEL_COLORS = {
    "GEARS": "#206F68", "GPerturb": "#65A68C", "PerturbNet": "#8B8148",
    "Squidiff": "#5969A6", "State": "#B17B86", "scDFM": "#88AABB",
    "CMonge": "#548D83", "CPA": "#BB7F91", "CRISP": "#8C83AD", "CellOT": "#CF9A69",
    "MAP": "#7A7A7A", "PRnet": "#88A6BA", "chemCPA": "#A2AA75", "scPILOT": "#A68A6F",
    "scVIDR": "#758EAD", "MIOFlow": "#6E9C93", "PROFET": "#B5A0B9", "TIGON": "#C69E6D",
    "scChronos": "#7589A8", "scNODE": "#A17C8E",
    "CellOracle": "#986B35", "D-SPIN": "#D09A5B", "RegVelo": "#9F795F", "scDiffusion": "#BB795C",
}
MODELS = [model for _, group in TASKS.values() for model in group]
SOURCE_FILES = [REPO / "output/model_gains.csv", REPO / "output/reversals.csv",
                REPO / "output/summary.json", REPO / "closeout.json",
                REPO / "figures/source_data/provisional_20261126T113343Z.json",
                REPO / "figures/source_data/recorded_compute_metadata.json.gz"]


def load_gains():
    frame = pd.read_csv(REPO / "output/model_gains.csv")
    frame["gains"] = frame["seed_gain_optimized_pp"].map(lambda value: np.array(ast.literal_eval(value)))
    frame["original_gains"] = frame["seed_gain_original_pp"].map(lambda value: np.array(ast.literal_eval(value)))
    frame["ratios"] = frame["gains"].map(lambda values: 1 - values / 100)
    frame["ratio"] = frame["ratios"].map(np.mean)
    frame["all_improve"] = frame["gains"].map(lambda values: np.min(values) > 0)
    frame["original_all_improve"] = frame["original_gains"].map(lambda values: np.min(values) > 0)
    return frame


def load_resources():
    with gzip.open(SOURCE_FILES[-1], "rt", encoding="utf-8") as handle:
        return json.load(handle)["records"]


def style_context():
    return cns.settings.context(font_family="sans-serif", font_sans_serif=["Arial"],
                                svg_fonttype="none", pdf_fonttype=42, savefig_dpi=600,
                                legend_fontsize=7, title_fontsize=8)


def board_legend(fig, anchor=(0.51, 0.97)):
    from matplotlib.lines import Line2D
    return fig.legend(handles=[Line2D([], [], marker="o", lw=0, color="#526B7B", markersize=4, label="12 h"),
                               Line2D([], [], marker="^", lw=0, color="#526B7B", markerfacecolor="white",
                                      markersize=4.5, label="30 min")],
                      ncol=2, loc="upper center", bbox_to_anchor=anchor, fontsize=7,
                      markerscale=1, frameon=False, columnspacing=1.4)


def read_donors():
    with gzip.open(REPO / "data/donor_scores.json.gz", "rt", encoding="utf-8") as handle:
        return pd.DataFrame([r for r in json.load(handle) if r["baseline"] == "optimized"])


def vector_colorbar(fig, rect, cmap, norm, ticks, label):
    from matplotlib.colorbar import ColorbarBase
    cb = ColorbarBase(fig.add_axes(rect), cmap=cmap, norm=norm, orientation="horizontal", ticks=ticks)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.2)
    cb.solids.set_antialiased(False)
    cb.set_label(label, fontsize=6.5)
    cb.ax.xaxis.set_label_position("top")
    return cb


def task_legend(fig, anchor=(0.53, 0.995), loc="upper center"):
    from matplotlib.lines import Line2D
    return fig.legend(handles=[Line2D([], [], marker="s", lw=0, color=TASK_COLORS[key], label=name, markersize=4)
                       for key, (name, _) in TASKS.items()], ncol=4, fontsize=7, loc=loc,
                       bbox_to_anchor=anchor, columnspacing=1.1, handletextpad=0.5,
                       frameon=False, markerscale=1)


def panel_title(ax, text):
    return ax.set_title(text, loc="left", fontsize=8.5, fontweight="bold", pad=10)


def label_panel(ax, label):
    plt.sca(ax)
    cns.add_panel_label(label, pad_left=14, pad_top=18)
    ax.texts[-1].set_fontsize(10)
    ax.texts[-1].set_fontweight("bold")


def export(fig, stem):
    """Keep a 180 mm canvas and actual vector paths in both publication formats."""
    OUT.mkdir(exist_ok=True)
    fig.canvas.draw()
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        ax.tick_params(labelsize=7, width=0.6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
    metadata = OUT / "render_metadata" / f"{stem}.json"
    metadata.parent.mkdir(parents=True,exist_ok=True)
    panels = [text.get_text() for ax in fig.axes for text in ax.texts
              if text.get_text() in list("abcdefgh") and text.get_fontsize() == 10]
    metadata.write_text(json.dumps(dict(stem=stem,width_mm=fig.get_size_inches()[0]*25.4,
                          height_mm=fig.get_size_inches()[1]*25.4,panels=panels,dpi=600),indent=2),encoding="utf-8")
    for suffix in ("pdf", "svg", "png"):
        cns.savefig(OUT / f"{stem}.{suffix}", fig=fig, dpi=600, transparent=False, bbox_inches=None)
    preview = OUT / "previews"
    preview.mkdir(exist_ok=True)
    (preview / stem).parent.mkdir(parents=True, exist_ok=True)
    cns.savefig(preview / f"{stem}.png", fig=fig, dpi=180, transparent=False, bbox_inches=None)
    cns.savefig(preview / f"{stem}_90dpi.png", fig=fig, dpi=90, transparent=False, bbox_inches=None)
    print(f"Saved {stem} at {fig.get_size_inches()[0] * 25.4:.1f} mm width", flush=True)
    plt.close(fig)


def source_hashes():
    return {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCE_FILES}
