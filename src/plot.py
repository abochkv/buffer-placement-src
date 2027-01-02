#!/usr/bin/env python3
"""Plots the runtime and the counters of a query against the selectivity (median of the repetitions).

usage: plot.py q3.csv                                                   all variants and all counters
       plot.py q3.csv --variants fused rof --counters ms br-miss MLP    only these, see --help for the names
       plot.py q4.csv --builds --variants vectorized rof                building the hash tables, not the probe pipeline

The PNG is written next to the CSV, with the chosen names at the end of its file name. --out sets another path.
"""
import argparse
import csv
import os
import textwrap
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
    "fused_parallel_lookups": ("#14213d", "X", "-"),
    "vectorized": ("#f47230", "s", "-"),
    "vectorized_prefetch": ("#a0143c", "v", "--"),  # dashed: it can lie exactly on top of vectorized
    "vectorized_autovec": ("#d6249f", "*", "--"),  # dashed: it can lie exactly on top of vectorized
    "vectorized_simd_sel": ("#a0143c", "v", "-"),
    "vectorized_simd_sel_nogather": ("#e6b800", "P", "-"),
    "vectorized_simd_compact": ("#00b894", "^", "-"),
    "rof_no_prefetch": ("#00b894", "^", "-"),
    "rof": ("#6a1b9a", "D", "--"),  # dashed: it can lie exactly on top of fused
    "optimal": ("#00b894", "^", "-"),
    "no_prefetch": ("#257de0", "o", "-"),  # the last two are from hashtable_build
    "prefetch": ("#6a1b9a", "D", "-"),
}
OLD_NAMES = {"vectorized_simd": "vectorized_simd_compact"}  # in older CSV files
# The titles of the panels. Not every query has all of these counters.
PANELS = {"ms": "Runtime (ms)", "ns_per_row": "Build time per row (ns)",  # the second one is from hashtable_build
          "task": "CPU time per row (ns)", "cycle": "Cycles per row",
          "kcycle": "Kernel cycles per row", "instr": "Instructions per row", "br-miss": "Branch misses per row",
          "L1-miss": "L1 misses per row", "L2-miss": "L2 misses per row", "c-miss": "LLC misses per row",
          "MLP": "MLP (reads in flight, no prefetches)",  # ORO / ORO-cycles, software prefetches aren't counted
          "stall-L1-miss": "Stalled on L1 misses (% of cycles)",
          "stall-L3-miss": "Stalled on L3 misses (% of cycles)",
          "ORO": "Waiting reads x cycles (per row)", "ORO-cycles": "Cycles with waiting reads (per row)",
          "TLB-miss-started": "TLB misses, walk started (per row)",
          "TLB-miss-finished": "TLB misses, walk finished (per row)", "walk-cycles": "Page walk cycles per row"}
# These don't see reads that a prefetch has already started, so they would be wrong for rof's builds.
NO_PREFETCHES = ["MLP", "stall-L3-miss", "ORO", "ORO-cycles"]
X_LABELS = {"selectivity": "Rows passing the filter (%)", "join_selectivity": "Rows of S with a partner in R (%)",
            "selectivity_per_join": "Rows passing each join (%)", "r1_selectivity": "Rows passing each join (%)",
            "ht_bytes": "Size of the hash table"}  # the last one is for hashtable_build
JOINS = [f"r{join}_selectivity" for join in range(1, 9)]  # q4 has the first four, q5 all of them
SIZES = {"s_bytes": "S", "r_bytes": "R", "t_bytes": "T", "d_bytes": "D", "ht_bytes": "hash table",
         "ht_r_bytes": "HT_R", **{f"ht_{join}_bytes": f"HT_{join}" for join in range(1, 9)}}  # no query has all of them
NBSP = "\N{NO-BREAK SPACE}"  # keeps the names and sizes of the tables on one line


def size(n):  # in the largest unit that fits
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{round(n, 1):g}{NBSP}{unit}"
        n /= 1024


parser = argparse.ArgumentParser(
    usage="plot.py <csv> [--builds] [--variants <name>...] [--counters <name>...] [--out <png>]")
parser.add_argument("csv")
parser.add_argument("--builds", action="store_true", help="plot building the hash tables, not the probe pipeline")
parser.add_argument("--variants", nargs="+", default=[], metavar="NAME", help=", ".join(VARIANTS))
parser.add_argument("--counters", nargs="+", default=[], metavar="NAME", help=", ".join(PANELS))
parser.add_argument("--out", metavar="PNG")
args = parser.parse_args()

names = [*["builds"] * args.builds, *args.variants, *args.counters]
out = args.out or "_".join([os.path.splitext(args.csv)[0], *names]) + ".png"
runs = defaultdict(lambda: defaultdict(float))  # (variant, counter, selectivities) -> repetition -> value
with open(args.csv) as f:
    for row in csv.DictReader(f):
        if (row.get("pipeline", "probe") != "probe") != args.builds:
            continue
        if "ORO" in row:
            row["MLP"] = float(row["ORO"]) / float(row["ORO-cycles"])
        for counter in [c for c in row if c.startswith("stall-")]:
            row[counter] = 100 * float(row[counter]) / float(row["cycle"])
        variant = OLD_NAMES.get(row["variant"], row["variant"])
        x = next(column for column in X_LABELS if column in row)
        selectivities = tuple(float(row[column]) for column in (JOINS if x in JOINS else [x]) if column in row)
        for counter in list(row)[list(row).index("rep") + 1:]:  # the runtime and all counters
            runs[variant, counter, selectivities][row["rep"]] += float(row[counter])  # the sum of all builds
        if x == "ht_bytes":  # hashtable_build
            setup = "Inserting all rows into an empty hash table. Allocating it is not included."
            caches = {"L2": int(row["l2_bytes"]), "L3": int(row["l3_bytes"])}
            continue
        setup = (f"{'Only the probe pipeline.  ' if 'pipeline' in row else ''}"
                 f"Sizes: {', '.join(name + NBSP + size(int(row[c])) for c, name in SIZES.items() if c in row)}.  "
                 f"Vector size: {row['vector_size']} rows, {size(8 * int(row['vector_size']))}")  # same in every row
        if args.builds:
            tables = [NBSP.join((SIZES[c], size(int(row[c])))) for c in row if c.startswith("ht_")]
            setup = (f"Only building the hash tables: runtime of all {len(tables)} together, counters per inserted "
                     f"row.  Sizes: {', '.join(tables)}")
points = sorted({s for _, _, s in runs})
xs, x_label = [p[0] for p in points], X_LABELS[x]
if any(len(set(p)) > 1 for p in points):  # the joins have different selectivities
    joins = range(len(points[0]))
    changing = [j for j in joins if len({p[j] for p in points}) > 1]
    if len(changing) == 1:
        x = changing[0]
        xs, x_label = [p[x] for p in points], f"Rows passing join {x + 1} (%)"
        setup += ".  Rows passing " + ", ".join(f"join {j + 1}: {points[0][j]:g}%" for j in joins if j != x)
    else:
        xs = ["\n".join(f"{s:g}" for s in p) for p in points]
        x_label = f"Rows passing joins 1 to {len(joins)}, top to bottom (%)"
measured = {v for v, _, _ in runs}
variants = args.variants or [v for v in VARIANTS if v in measured]
# all counters in the order of PANELS, new ones at the end
counters = args.counters or sorted(dict.fromkeys(c for _, c, _ in runs if not (args.builds and c in NO_PREFETCHES)),
                                   key=lambda c: [*PANELS, c].index(c))

plt.rcParams.update(STYLE)
places = len(counters) + (not args.builds)  # one more for the legend
cols = places if places < 5 else min((4, 3), key=lambda c: -places % c)  # the one that leaves fewer places empty
rows = -(-places // cols)
height = 0.5 + 0.25 * len(variants) if args.builds else 2.5
fig, axes = plt.subplots(rows, cols, figsize=(3.25 * cols, height * rows), sharex=not args.builds, squeeze=False,
                         layout="constrained")
for ax, counter in zip(axes.flat, counters):
    ax.set_title(PANELS.get(counter, counter))
    if args.builds:  # one bar per variant, because the builds don't depend on the selectivity
        for variant in variants:
            value = median(v for p in points for v in runs[variant, counter, p].values())
            if counter != "ms":
                value /= len(tables)
            bar = ax.barh(variant, value, height=0.6, color=VARIANTS[variant][0])
            ax.bar_label(bar, [f"{value:.0f}" if value >= 100 else f"{value:#.3g}"], padding=3)
        ax.margins(x=0.2)
        ax.invert_yaxis()  # the first variant on top
        ax.grid(False)
        ax.tick_params(left=False, bottom=False, labelbottom=False)  # the values are next to the bars
        ax.spines["bottom"].set_visible(False)
        continue
    for variant in variants:
        colour, marker, line = VARIANTS[variant]
        ax.plot(xs, [median(runs[variant, counter, p].values()) for p in points],
                color=colour, marker=marker, linestyle=line, markersize=5, linewidth=2, label=variant)
    ax.set_ylim(0, 1.06 * max(max(line.get_ydata()) for line in ax.lines))
if x == "ht_bytes":
    axes[0, 0].set_xscale("log", base=2)
    axes[0, 0].set_xticks(xs[::4], [size(n) for n in xs[::4]])
    for name, n in caches.items():
        axes[0, 0].axvline(n, color=AXIS, linewidth=1, zorder=0)
        axes[0, 0].text(n, 0, f" {name}", color=INK2, va="bottom")
for ax in axes.flat[len(counters):]:
    ax.axis("off")
if not args.builds:
    for ax in axes.flat[max(len(counters) - cols, 0):len(counters)]:  # the lowest panel of each column
        ax.set_xlabel(x_label)
        ax.tick_params(labelbottom=True)
    axes[-1, -1].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False)
fig.suptitle(textwrap.fill(setup, 45 * cols), x=0.01, ha="left", fontsize=10, color=INK2)
fig.savefig(out)
