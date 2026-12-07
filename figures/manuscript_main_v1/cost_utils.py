"""All recorded costs, four-task main figure and exhaustive two-board dataset atlas."""

import json
import math
import numpy as np
import pandas as pd
import cnsplots as cns
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from adjustText import adjust_text
from pypdf import PdfWriter
from common import OUT, SOURCE, SOURCE_FILES, SEEDS, MODEL_COLORS, TASKS, TASK_COLORS, BOARDS, BOARD_LABELS
from common import load_gains, load_resources, style_context, panel_title, label_panel, export


EXAMPLES = ["D029", "D048", "D065", "D055"]
PHASES = [("charged_training_s", "Training + charged prep (s)"), ("inference_s", "Recorded inference (s)")]
PANEL_CHECKS = []


def make_table():
    gains = load_gains()
    resource = {(r["board"], r["dataset"], r["model"], r["seed"]): r for r in load_resources()}
    pairs = json.loads(SOURCE_FILES[-2].read_text(encoding="utf-8"))["within_dataset_pairwise"]
    rows = []
    for group in gains.itertuples():
        fits = [resource[group.board, group.dataset, group.model, seed] for seed in SEEDS]
        assert all(len(r["cpu_resource_lease"]["cores"]) == 8 for r in fits)
        hardware = ["CPU" if r["fit"].get("card") is None else "CPU + NPU" for r in fits]
        assert len(set(hardware)) == 1
        training, inference, memory, npu = [], [], [], []
        for record in fits:
            fit = record["fit"]
            assert all(np.isfinite(fit[k]) and fit[k] > 0 for k in ["training_seconds", "inference_seconds", "peak_rss_kib"])
            charge = fit.get("cold_encoding_charge_seconds", fit.get("frozen_feature_preparation_charged_seconds", 0)) or 0
            includes_charge = bool(fit.get("frozen_preparation_charge")) and group.model == "MAP"
            training.append(fit["training_seconds"] + (0 if includes_charge else charge))
            inference.append(fit["inference_seconds"])
            memory.append(fit["peak_rss_kib"] / 1024 ** 2)
            if fit.get("peak_npu_allocated_bytes") is not None:
                npu.append(fit["peak_npu_allocated_bytes"] / 1024 ** 3)
        rows.append(dict(track=group.track, board=group.board, dataset=group.dataset, model=group.model,
                         units=group.units, hardware=hardware[0], ratio=group.ratio,
                         ratio_min=min(group.ratios), ratio_max=max(group.ratios),
                         charged_training_s=np.mean(training), training_min=min(training), training_max=max(training),
                         inference_s=np.mean(inference), inference_min=min(inference), inference_max=max(inference),
                         peak_host_gib=np.mean(memory), npu_memory_records=len(npu),
                         peak_npu_gib=np.mean(npu) if len(npu) == 3 else np.nan))
    table = pd.DataFrame(rows)
    coverage = []
    for (dataset, board), group in table.groupby(["dataset", "board"]):
        pair_rows = [p for p in pairs if p["dataset"] == dataset and p["board"] == board]
        unit_sets = {tuple(sorted(p["shared_unit_ids"])) for p in pair_rows if "excluded" not in p}
        comparable = (len(pair_rows) == len(group) * (len(group) - 1) // 2
                      and len(unit_sets) == 1 and not any("excluded" in p for p in pair_rows)
                      and all(group.units == len(next(iter(unit_sets)))))
        table.loc[group.index, "common_workload"] = comparable
        coverage.append(dict(dataset=dataset, board=board, track=group.iloc[0].track,
                             models=len(group), scored_repeats=len(group) * 3,
                             complete_time_host_memory_repeats=len(group) * 3,
                             npu_memory_records=int(group.npu_memory_records.sum()),
                             common_workload=comparable,
                             unit_counts=";".join(str(n) for n in sorted(group.units.unique())),
                             pareto_policy="Within dataset, board and hardware" if comparable else "Not drawn: workload coverage differs"))
    pd.DataFrame(coverage).to_csv(SOURCE / "figure_7_resource_coverage.csv", index=False)
    return table


def pareto_points(data, x):
    indices = []
    for index, row in data.iterrows():
        dominated = ((data[x] <= row[x]) & (data.ratio <= row.ratio)
                     & ((data[x] < row[x]) | (data.ratio < row.ratio))).any()
        if not dominated:
            indices.append(index)
    return data.loc[indices].sort_values(x)


def limits(data, low, high, include_one=False):
    a, b = data[low].min(), data[high].max()
    if include_one:
        a, b = min(1, a), max(1, b)
    return a / 1.6, b * 1.6


def draw_panel(ax, selected, bounds, phase, label):
    x, xlabel = PHASES[phase]
    dataset, board = selected.iloc[0][["dataset", "board"]]
    comparable = bool(selected.common_workload.all())
    ax.set(xscale="log", yscale="log", xlabel=xlabel,
           xlim=limits(bounds, "training_min" if phase == 0 else "inference_min",
                       "training_max" if phase == 0 else "inference_max"),
           ylim=limits(bounds, "ratio_min", "ratio_max", include_one=True))
    ax.axhline(1, color="#A4ADB4", lw=0.7, ls=":", zorder=0)
    front_models = set()
    if comparable:
        for hardware in selected.hardware.unique():
            front = pareto_points(selected[selected.hardware == hardware], x)
            front_models.update(front.model)
            ax.step(front[x], front.ratio, where="post", color="#667787", lw=0.9,
                    ls="-" if hardware == "CPU" else "--", alpha=0.85, zorder=1)
    texts, point_boxes = [], []
    for row in selected.itertuples():
        cost = getattr(row, x)
        lower = row.training_min if phase == 0 else row.inference_min
        upper = row.training_max if phase == 0 else row.inference_max
        ax.plot([lower, upper], [row.ratio] * 2, color="#BBC3CD", lw=0.5, zorder=1)
        ax.plot([cost] * 2, [row.ratio_min, row.ratio_max], color="#BBC3CD", lw=0.5, zorder=1)
        cns.scatterplot(pd.DataFrame([{x: cost, "ratio": row.ratio}]), x=x, y="ratio", ax=ax,
                        s=row.peak_host_gib * 14, marker="o" if row.hardware == "CPU" else "D",
                        color=MODEL_COLORS[row.model], linewidth=0.6, legend=False, zorder=3)
        ax.collections[-1].set_edgecolors("#344957" if row.model in front_models else "white")
        ax.collections[-1].set_linewidth(0.9 if row.model in front_models else 0.6)
        px, py = ax.transData.transform((cost, row.ratio))
        radius = np.sqrt(row.peak_host_gib * 14) * ax.figure.dpi / 72 * 0.75 + 2
        point_boxes.append(Bbox.from_extents(px - radius, py - radius, px + radius, py + radius).transformed(ax.transData.inverted()))
        name = row.model if comparable else f"{row.model} ({row.units})"
        # Starting positions separate the near-baseline dynamics cluster.
        text_y = {"MIOFlow": 0.65, "scChronos": 0.55, "scNODE": 1.6}.get(row.model, row.ratio) if dataset == "D065" else row.ratio
        texts.append(ax.text(cost, text_y, name, fontsize=6.7, fontweight="bold", color=MODEL_COLORS[row.model]))
    ymin, ymax = ax.get_ylim()
    candidates = [s * 10.0 ** p for p in range(-3, 8) for s in [1, 2, 5] if ymin <= s * 10.0 ** p <= ymax]
    step = max(1, math.ceil(len(candidates) / 5))
    ticks = sorted(set(candidates[::step] + ([1] if ymin <= 1 <= ymax else [])))
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    xlow, xhigh = ax.get_xlim()
    assert selected["training_min" if phase == 0 else "inference_min"].min() >= xlow
    assert selected["training_max" if phase == 0 else "inference_max"].max() <= xhigh
    assert selected.ratio_min.min() >= ymin and selected.ratio_max.max() <= ymax
    PANEL_CHECKS.append(dict(dataset=dataset, board=board, phase=x, models=len(selected),
                             x_min=xlow, x_max=xhigh, y_min=ymin, y_max=ymax,
                             all_seed_range_endpoints_within_axes=True, frontier_drawn=comparable))
    ax.minorticks_off()
    ax.set_ylabel("Relative MSE" if phase == 0 else "")
    adjust_text(texts, ax=ax, force_text=(0.4, 0.6), force_pull=(0, 0), expand=(1.08, 1.2), objects=point_boxes,
                target_x=selected[x].to_numpy(), target_y=selected.ratio.to_numpy(),
                x=selected[x].to_numpy(), y=selected.ratio.to_numpy(),
                arrowprops=dict(arrowstyle="-", color="#AAB1B8", lw=0.45),
                ensure_inside_axes=True, iter_lim=100)
    label_panel(ax, label)


def legends(fig, atlas=False, comparable=True):
    hardware = [Line2D([], [], marker="o", color="#667787", lw=0.9 if comparable else 0, label="CPU"),
                Line2D([], [], marker="D", color="#667787", lw=0.9 if comparable else 0, ls="--", label="CPU + NPU"),
                Line2D([], [], color="#A4ADB4", lw=0.8, ls=":", label="Strong baseline")]
    fig.legend(handles=hardware, ncol=3, loc="lower center", bbox_to_anchor=(0.30, 0.035),
               title="Shape = allocation; line = observed frontier" if comparable else "Shape = allocation; no common frontier", title_fontsize=6.5,
               fontsize=6.5, markerscale=1, frameon=False, handlelength=1.8, columnspacing=1)
    memory = [Line2D([], [], marker="o", lw=0, color="#9CA9B4", markersize=np.sqrt(gib * 14),
                     markeredgecolor="white", label=f"{gib}") for gib in [1, 8, 16]]
    fig.legend(handles=memory, title="Area = mean peak host RSS (GiB)", title_fontsize=6.5,
               fontsize=6.5, loc="lower center", bbox_to_anchor=(0.80, 0.035), ncol=3, columnspacing=1,
               markerscale=1, handlelength=2.6, handletextpad=0.7, frameon=False)
    note = ("Colour / label = model. Lines join observed nondominated points within each hardware allocation." if comparable
            else "Colour / label = model. Brackets = scored units. Points describe model-specific workloads.")
    fig.text(0.10, 0.015, note, fontsize=6.5, color="#56636F")

