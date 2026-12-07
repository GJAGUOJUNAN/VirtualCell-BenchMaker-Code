"""Figure 1. Vector workflow and frozen evaluation coverage."""

import json

import cnsplots as cns
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common import BOARDS, BOARD_LABELS, REPO, SEEDS, SOURCE, TASKS
from common import export, load_gains, style_context


INK = "#23313A"
EDGE = "#647782"
HEADER = "#E1E6E9"
TEAL = "#A9DCDD"
GREEN = "#DCE9D8"
BLUE = "#D1E6F8"
LAVENDER = "#E1D9F2"
PINK = "#F3D6DF"
PEACH = "#F8DAC8"
WHITE = "#FFFFFF"
TASK_FILLS = dict(zip(TASKS, (TEAL, BLUE, LAVENDER, PEACH)))
COVERAGE_FILLS = (BLUE, GREEN, PINK)


def rounded(ax, x, y, width, height, fill, *, radius=1.5, edge=EDGE, lw=0.65, ls="-"):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fill, ec=edge, lw=lw, ls=ls,
    ))


def center(ax, x, y, value, *, size=7, weight="normal"):
    ax.text(x, y, value, ha="center", va="center", color=INK, fontsize=size,
            fontweight=weight, linespacing=1.12)


def chip(ax, x, y, width, height, title, fill, *, size=6.6, weight="normal"):
    rounded(ax, x, y, width, height, fill, radius=1.15, edge="#9BAAB3", lw=0.45)
    center(ax, x + width / 2, y + height / 2, title, size=size, weight=weight)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=6.7, color=EDGE, lw=0.8,
        shrinkA=0, shrinkB=0,
    ))


def section(ax, y, title, letter=None):
    rounded(ax, 5, y, 170, 7.1, HEADER, radius=1.7, edge="none")
    center(ax, 90, y + 3.58, title, size=9.2, weight="bold")
    if letter:
        ax.text(8, y + 3.58, letter, color=INK, va="center", fontsize=10, fontweight="bold")


def labeled_card(ax, x, y, width, height, title, letter=None):
    rounded(ax, x, y, width, height, WHITE, edge="#7D8D96", lw=0.65, ls=(0, (2.2, 1.6)))
    center(ax, x + width / 2, y + height - 4.6, title, size=8, weight="bold")
    if letter:
        ax.text(x + 2.1, y + height - 4.6, letter, va="center", fontsize=10, color=INK, fontweight="bold")


def workflow(ax):
    section(ax, 156, "VirtualCell-BenchMaker evaluation pipeline", "a")
    cards = [
        (5, 32, TEAL, "Benchmark scope"),
        (41, 30, GREEN, "Task-matched\ninputs"),
        (75, 30, BLUE, "Independent\nselection"),
        (109, 30, PEACH, "Computational\nrepeats"),
        (143, 32, PINK, "Evaluation"),
    ]
    for x, width, color, title in cards:
        rounded(ax, x, 118, width, 34.6, color, edge="#91A2AA")
        center(ax, x + width / 2, 147.3, title, size=7.8, weight="bold")
    for (x, width, *_), (next_x, *_) in zip(cards, cards[1:]):
        arrow(ax, (x + width + .38, 135), (next_x - .38, 135))
    center(ax, 21, 138.4, "24 models · 15 datasets", size=6.8, weight="bold")
    for y, (track, (name, _)) in zip((132.0, 128.1, 124.2, 120.3), TASKS.items()):
        chip(ax, 7.2, y, 27.6, 3.55, name, TASK_FILLS[track], size=6.2)
    chip(ax, 44, 131.1, 24, 7.1, "Reference and\nquery scope", WHITE)
    arrow(ax, (56, 131), (56, 128.7))
    chip(ax, 44, 121, 24, 7.1, "Held-out test\nconditions", WHITE)
    center(ax, 90, 136, "3 candidates per board", size=6.7)
    chip(ax, 78, 124, 10.7, 6.7, "12 h", PINK, weight="bold")
    chip(ax, 91.3, 124, 10.7, 6.7, "30 min", BLUE, weight="bold")
    center(ax, 124, 136.5, "3 seeds per selection", size=6.7)
    for i, seed in enumerate(SEEDS):
        chip(ax, 113.4, 130 - 4.15 * i, 21.2, 3.8, str(seed), WHITE, size=6.5)
    chip(ax, 146, 131.2, 26, 7.0, "Model vs simple\nbaselines", WHITE)
    chip(ax, 146, 121.2, 26, 7.0, "Model pairs on\nshared conditions", WHITE)


def comparison_rules(ax):
    section(ax, 107.8, "Comparison rules and score coverage")
    labeled_card(ax, 5, 66.4, 83, 37.8, "Same-task comparisons", "b")
    labeled_card(ax, 92, 66.4, 83, 37.8, "Two independent budget boards", "c")
    for x, fill, title, scope, metric in [
        (9, TEAL, "Model vs simple baselines", "Matched test conditions", "Relative MSE"),
        (47, LAVENDER, "Model vs model", "Pair-common test conditions", "Difference in MSE gain"),
    ]:
        chip(ax, x, 88.4, 36.8, 6.4, title, fill, size=7, weight="bold")
        arrow(ax, (x + 18.4, 88.1), (x + 18.4, 85.9))
        chip(ax, x, 79.6, 36.8, 6.0, scope, "#F3F6F8")
        arrow(ax, (x + 18.4, 79.3), (x + 18.4, 77.3))
        center(ax, x + 18.4, 74, metric, size=6.7)
    center(ax, 46.5, 69.5, "Relative MSE = model MSE / strong baseline MSE", size=6.25)
    for x, title, color in [(97, "12 h board", PINK), (136.3, "30 min board", BLUE)]:
        chip(ax, x, 88.4, 34.5, 6.4, title, color, size=7, weight="bold")
        arrow(ax, (x + 17.25, 88.1), (x + 17.25, 85.9))
        chip(ax, x, 79.6, 34.5, 6.0, "Select from 3 candidates", "#F3F6F8")
        arrow(ax, (x + 17.25, 79.3), (x + 17.25, 77.3))
        center(ax, x + 17.25, 74, "Score across 3 seeds", size=6.7)
    center(ax, 133.5, 69.5, "Each board selects its own configuration", size=6.25)


def collect_coverage(gains, closeout):
    missing_models = {}
    for item in closeout["missing"]:
        key = (item["board"], item["dataset"])
        missing_models[key] = missing_models.get(key, 0) + 1

    records = []
    for track, (_, models) in TASKS.items():
        datasets = sorted(gains.loc[gains.track == track, "dataset"].unique())
        for dataset in datasets:
            for board in BOARDS:
                scored = len(gains[(gains.dataset == dataset) & (gains.board == board)])
                conditional = missing_models.get((board, dataset), 0)
                records.append(dict(board=board, dataset=dataset, scored_models=scored,
                                    defined_models=len(models), native_na=len(models) - scored - conditional,
                                    conditional_na_models=conditional))
    table = pd.DataFrame(records).set_index(["board", "dataset"])
    table.to_csv(SOURCE / "figure_1_coverage.csv")
    return table


def coverage(ax, gains, closeout, table):
    labeled_card(ax, 5, 34.1, 83, 28.9, "Model–dataset definitions", "d")
    labeled_card(ax, 92, 34.1, 83, 28.9, "Scored-repeat disposition")
    defined = int(table.loc["best", "defined_models"].sum())
    native = int(table.loc["best", "native_na"].sum())
    cards = [
        (9, f"{defined} defined", f"{defined - native} applicable", f"{native} native NA", GREEN),
        (96, f"{closeout['planned_repeats']} planned",
         f"{closeout['scored_repeats']} scored",
         f"{closeout['fair_condition_na_repeats']} fair-condition NA", PINK),
    ]
    for x, planned, available, unavailable, na_fill in cards:
        chip(ax, x, 43.0, 23, 8.1, planned, LAVENDER, size=7.1, weight="bold")
        chip(ax, x + 33, 47.75, 40, 6.25, available, BLUE, size=7, weight="bold")
        chip(ax, x + 33, 39.5, 40, 6.25, unavailable, na_fill, size=7)
        arrow(ax, (x + 23.4, 47.15), (x + 32.4, 50.6))
        arrow(ax, (x + 23.4, 46.95), (x + 32.4, 42.6))
    center(ax, 133.5, 36.5, "D045 · 12 h · Squidiff and scDFM", size=6.25)

    x0, cell_width = 24.5, 10
    start = 0
    for track, (name, _) in TASKS.items():
        datasets = sorted(gains.loc[gains.track == track, "dataset"].unique())
        x = x0 + start * cell_width
        chip(ax, x, 26.7, len(datasets) * cell_width, 4.6, name, TASK_FILLS[track], weight="bold")
        for i, dataset in enumerate(datasets):
            cx = x + i * cell_width
            center(ax, cx + cell_width / 2, 24.1, dataset, size=6.5, weight="bold")
            for j, board in enumerate(BOARDS):
                item = table.loc[(board, dataset)]
                status = 1 if item.native_na else 2 if item.conditional_na_models else 0
                y = 16.2 - j * 5.8
                ax.add_patch(Rectangle((cx, y), cell_width, 5.45,
                                       fc=COVERAGE_FILLS[status], ec=WHITE, lw=0.65))
                center(ax, cx + cell_width / 2, y + 2.73,
                       f"{item.scored_models}/{item.defined_models}", size=6.8)
        start += len(datasets)
    for j, board in enumerate(BOARDS):
        ax.text(22.6, 18.93 - 5.8 * j, BOARD_LABELS[board], ha="right", va="center",
                color=INK, fontsize=7, fontweight="bold")
    ax.text(x0, 5.9, "Scored / defined models", va="center", color=INK, fontsize=6.8)
    for x, fill, text in zip((66, 99, 129), COVERAGE_FILLS,
                             ("Full coverage", "Native NA", "Fair-condition NA")):
        ax.add_patch(Rectangle((x, 4.7), 2.6, 2.6, fc=fill, ec="#9BAAB3", lw=0.35))
        ax.text(x + 4.2, 5.9, text, va="center", color=INK, fontsize=6.55)


def main():
    gains = load_gains()
    closeout = json.loads((REPO / "closeout.json").read_text(encoding="utf-8"))
    table = collect_coverage(gains, closeout)
    with style_context():
        fig = cns.figure(180, 166, unit="mm")
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 180), ylim=(0, 166))
        ax.set_axis_off()
        workflow(ax)
        comparison_rules(ax)
        coverage(ax, gains, closeout, table)
        export(fig, "figure_1_benchmark_design")


if __name__ == "__main__":
    main()
