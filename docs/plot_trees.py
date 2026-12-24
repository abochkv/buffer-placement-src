#!/usr/bin/env python3
"""Draws the relational trees of the queries in src/.

usage: python3 docs/plot_trees.py   (writes <query>_tree.png and .pdf next to this script)
"""
import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

plt.rcParams.update({"font.family": ["Latin Modern Roman", "Latin Modern Math", "DejaVu Serif"], "pdf.fonttype": 3,
                     "mathtext.fontset": "cm"})
GLYPH = {"σ": r"$\sigma$", "Γ": r"$\Gamma$", "π": r"$\pi$"}
INK, INK2, EDGE = "#191919", "#666666", "#8a8a8a"
PIPE = ["#257de0", "#f47230"]  # pipelines P1, P2

# sizes in points
SYM, TEXT, SMALL = 19, 9.5, 8.5
EDGE_LEN, GAP_X = 26, 20


class Node:
    """An operator (symbol, argument lines, hash table) or, without a symbol, a table."""

    def __init__(self, sym, lines, kids=(), ht=None, pipe=None, out="auto"):
        self.sym, self.lines, self.kids, self.ht, self.pipe = sym, list(lines), list(kids), ht, pipe
        # pipeline on the edge to the parent: the one of the probe (right) input, unless given
        self.out = out if out != "auto" else (pipe if pipe else kids[-1].out)


# At a join, the left input builds the hash table and the right input probes it.
TREES = {
    "q1_compute": Node(None, ["sort by grp"], [
        Node("Γ", ["grp;", "count(*), sum(val), sum(disc_price),", "sum(charge), avg(val)"], [
            Node("π", ["grp = key % 4", "disc_price = val · (100 − key % 10)",
                       "charge = disc_price · (100 + (key / 10) % 8)"], [
                Node("σ", ["val ≤ :condition"], [Node(None, ["S"], pipe=1)])])], out=None)], out=None),
    "q2_join": Node(None, ["sort by grp"], [
        Node("Γ", ["grp;", "count(*), sum(S.val)"], [
            Node("π", ["grp = R.val % 4"], [
                Node("⋈", ["S.fkey = R.key"], [Node(None, ["R"], pipe=1), Node(None, ["S"], pipe=2)],
                     ht="HT_R")])], out=None)], out=None),
}

MEASURE = FigureCanvasAgg(Figure())  # only for measuring text


def text_width(s, size, **kw):
    t = MEASURE.figure.text(0, 0, s, fontsize=size, **kw)
    w = t.get_window_extent(MEASURE.get_renderer()).width * 72 / MEASURE.figure.dpi
    t.remove()
    return w


def rows(n):
    """The text rows of a node: (text, size, height, style)."""
    if n.sym:
        r = [(GLYPH.get(n.sym, n.sym), SYM, 19, {"color": INK, "fontfamily": "Latin Modern Math"})]
        r += [(x, TEXT, 12, {"color": INK}) for x in n.lines]
        return r + ([(n.ht, SMALL, 11.5, {"color": INK2, "style": "italic"})] if n.ht else [])
    if n.pipe:
        return [(n.lines[0], 12, 15, {"color": INK}), (f"P{n.pipe}", SMALL, 16, {"color": INK, "tag": n.pipe})]
    return [(n.lines[0], 10.5, 13, {"color": INK})]


def layout(n):
    """Sets n.dx (offset to the parent) and returns the contour: per level the left and right extent around n."""
    n.h = sum(r[2] for r in rows(n))
    n.w = max(text_width(s, size, **{k: v for k, v in style.items() if k in ("fontfamily", "style")})
              for s, size, _, style in rows(n))
    cs = [layout(k) for k in n.kids]
    if len(cs) == 2:  # push the children apart until no level overlaps
        d = max(a[1] - b[0] for a, b in zip(*cs)) + GAP_X
        n.kids[0].dx, n.kids[1].dx = -d / 2, d / 2
    elif cs:
        n.kids[0].dx = 0
    out = [(-n.w / 2, n.w / 2)]
    for lv in range(max(map(len, cs), default=0)):
        e = [(c[lv][0] + k.dx, c[lv][1] + k.dx) for c, k in zip(cs, n.kids) if lv < len(c)]
        out.append((min(x[0] for x in e), max(x[1] for x in e)))
    return out


def draw(tree):
    contour = layout(tree)
    levels = []  # node height per level

    def measure(n, lv):
        if lv == len(levels):
            levels.append(0)
        levels[lv] = max(levels[lv], n.h)
        for k in n.kids:
            measure(k, lv + 1)

    measure(tree, 0)
    left, right = min(c[0] for c in contour) - 6, max(c[1] for c in contour) + 6
    width, height = right - left, sum(levels) + EDGE_LEN * (len(levels) - 1) + 8
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(left, right)
    ax.set_ylim(-height, 0)
    ax.axis("off")

    def place(n, x, top_y, lv):
        y = top_y
        for s, size, h, style in rows(n):
            if "tag" in style:
                ax.text(x, y - h / 2 - 1, s, fontsize=SMALL, ha="center", va="center", color=INK, zorder=3,
                        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": PIPE[style["tag"] - 1], "lw": 1.3})
            else:
                ax.text(x, y - h / 2, s, fontsize=size, ha="center", va="center", **style)
            y -= h
        below = top_y - levels[lv] - EDGE_LEN
        for k in n.kids:
            ax.plot([x, x + k.dx], [y - 2, below + 1], color=PIPE[k.out - 1] if k.out else EDGE,
                    lw=1.8 if k.out else 1.0, solid_capstyle="round", zorder=1)
            place(k, x + k.dx, below, lv + 1)

    place(tree, 0, -4, 0)
    return fig


here = os.path.dirname(os.path.abspath(__file__))
for query, tree in TREES.items():
    fig = draw(tree)
    fig.savefig(os.path.join(here, query + "_tree.pdf"))
    fig.savefig(os.path.join(here, query + "_tree.png"), dpi=160)
