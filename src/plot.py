#!/usr/bin/env python3
"""Plots the runtime and the counters of a query against the selectivity (median of the repetitions).

usage: plot.py <csv>                          all variants, writes the PNG next to the CSV
       plot.py <csv> <png> <variant>...       only these variants, e.g. plot.py q1.csv simd.png fused fused_simd
"""
import csv
import os
import sys
from collections import defaultdict
from statistics import median

import matplotlib.pyplot as plt

INK2, AXIS = "#666666", "#c2c2c2"
STYLE = {  # rcParams
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e7e7e7", "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "text.color": "#191919", "savefig.dpi": 200, "savefig.bbox": "tight",
}

VARIANTS = {  # colour, marker, line style
    "fused": ("#257de0", "o", "-"),
    "fused_simd": ("#14213d", "X", "-"),
    "vectorized": ("#f47230", "s", "-"),
    "vectorized_autovec": ("#6a1b9a", "D", "--"),  # dashed: it can lie exactly on top of vectorized
    "vectorized_simd_sel": ("#a0143c", "v", "-"),
    "vectorized_simd_sel_nogather": ("#e6b800", "P", "-"),
    "vectorized_simd_compact": ("#00b894", "^", "-"),
    "rof": ("#6a1b9a", "D", "--"),  # dashed: it can lie exactly on top of fused
    "optimal": ("#00b894", "^", "-"),
}
OLD_NAMES = {"vectorized_simd": "vectorized_simd_compact"}  # in older CSV files
PANELS = {"ms": "Runtime (ms)", "cycle": "Cycles per row", "instr": "Instructions per row",
          "br-miss": "Branch misses per row", "L1-miss": "L1 misses per row", "L2-miss": "L2 misses per row",
          "c-miss": "LLC misses per row", "MLP": "MLP (reads in flight)",
          "TLB-miss-started": "TLB misses, walk started (per row)",
          "TLB-miss-finished": "TLB misses, walk finished (per row)", "walk-cycles": "Page walk cycles per row"}  # not every query has all of them
X_LABELS = {"selectivity": "Rows passing the filter (%)", "join_selectivity": "Rows of S with a partner in R (%)"}
SIZES = {"s_bytes": "S", "r_bytes": "R", "t_bytes": "T", "d_bytes": "D", "ht_bytes": "hash table",
         "ht_r_bytes": "HT_R"}  # not every query has all of them


def size(n):  # in the largest unit that fits
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{round(n, 1):g} {unit}"
        n /= 1024


path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(path)[0] + ".png"
runs = defaultdict(list)  # (variant, counter, selectivity) -> one value per repetition
with open(path) as f:
    for row in csv.DictReader(f):
        if "ORO" in row:
            row["MLP"] = float(row["ORO"]) / float(row["ORO-cycles"])
        PANELS = {counter: title for counter, title in PANELS.items() if counter in row}
        variant = OLD_NAMES.get(row["variant"], row["variant"])
        x = next(column for column in X_LABELS if column in row)
        for counter in PANELS:
            runs[variant, counter, float(row[x])].append(float(row[counter]))
        setup = (f"Sizes: {', '.join(f'{name} {size(int(row[c]))}' for c, name in SIZES.items() if c in row)}.  "
                 f"Vector size: {row['vector_size']} rows, {size(8 * int(row['vector_size']))}")  # same in every row
selectivities = sorted({s for _, _, s in runs})
measured = {v for v, _, _ in runs}
selected = sys.argv[3:] or [v for v in VARIANTS if v in measured]

plt.rcParams.update(STYLE)
rows = len(PANELS) // 4 + 1  # leaves at least one place for the legend
fig, axes = plt.subplots(rows, 4, figsize=(13, 2.5 * rows), sharex=True, layout="constrained")
for ax, (counter, title) in zip(axes.flat, PANELS.items()):
    for variant, (colour, marker, line) in VARIANTS.items():
        if variant not in selected:
            continue
        ax.plot(selectivities, [median(runs[variant, counter, s]) for s in selectivities],
                color=colour, marker=marker, linestyle=line, markersize=5, linewidth=2, label=variant)
    ax.set_title(title)
    ax.set_ylim(0, 1.06 * max(max(line.get_ydata()) for line in ax.lines))
for ax in axes.flat[len(PANELS) - 4:len(PANELS)]:  # the lowest panel of each column
    ax.set_xlabel(X_LABELS[x])
    ax.tick_params(labelbottom=True)
for ax in axes.flat[len(PANELS):]:
    ax.axis("off")
axes[-1, -1].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False)
fig.suptitle(setup, x=0.01, ha="left", fontsize=10, color=INK2)
fig.savefig(out)
