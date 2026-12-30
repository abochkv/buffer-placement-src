#!/usr/bin/env python3
"""Draws the relational trees of the queries in src/.

usage: python3 docs/plot_trees.py   (writes <query>_tree.png and .pdf next to this script)

q3_star_join has one tree per placement, q3_star_join_rof and q3_star_join_optimal, with the buffers and prefetches on
the edges. q4_star_join shows the vectorized version, the fused one is the same tree without the buffers.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

plt.rcParams.update({"font.family": ["Latin Modern Roman", "Latin Modern Math", "DejaVu Serif"], "pdf.fonttype": 3,
                     "mathtext.fontset": "cm"})
GLYPH = {"σ": r"$\sigma$", "Γ": r"$\Gamma$", "π": r"$\pi$"}
INK, INK2, EDGE = "#191919", "#666666", "#8a8a8a"
BADGE = {"B": INK, "P": "#7b3fb5"}  # buffer, group prefetching
PIPE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#c2255c"]  # pipelines P1..P5

# sizes in points
SYM, TEXT, SMALL = 19, 9.5, 8.5
EDGE_LEN, GAP_X = 26, 20


class Node:
    """An operator (symbol, argument lines, hash table) or, without a symbol, a table."""

    def __init__(self, sym, lines, kids=(), ht=None, pipe=None, out="auto", gap=None):
        self.sym, self.lines, self.kids, self.ht, self.pipe = sym, list(lines), list(kids), ht, pipe
        # pipeline on the edge to the parent: the one of the probe (right) input, unless given
        self.out = out if out != "auto" else (pipe if pipe else kids[-1].out)
        self.gap = gap  # on the edge to the parent: "B" buffer, "P" group prefetching or None


def q3_star_join(after_r=None):
    return Node(None, ["sort by year, brand"], [
        Node("Γ", ["year = D.val % 7, brand = R.val % 40;", "sum(S.val)"], [
            Node("⋈", ["S.d_fkey = D.key"], [
                Node(None, ["D"], pipe=1),
                Node("⋈", ["S.t_fkey = T.key"], [
                    Node("σ", ["T.val ≤ :t_condition"], [Node(None, ["T"], pipe=2)], gap="B"),
                    Node("⋈", ["S.fkey = R.key"], [
                        Node("σ", ["R.val ≤ :r_condition"], [Node(None, ["R"], pipe=3)], gap="P"),
                        Node(None, ["S"], pipe=4, gap="P")], ht="HT_R, 128 MiB", gap=after_r)],
                     ht="HT_T, 128 KiB")], ht="HT_D, 128 KiB")], out=None)], out=None)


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
    "q3_star_join_rof": q3_star_join(),
    "q3_star_join_optimal": q3_star_join(after_r="B"),
    "q4_star_join": Node("Γ", ["∅;", "count(*), sum(S.val + R1.val + R2.val + R3.val + R4.val)"], [
        Node("⋈", ["S.r4_fkey = R4.key"], [
            Node(None, ["R4"], pipe=4),
            Node("⋈", ["S.r3_fkey = R3.key"], [
                Node(None, ["R3"], pipe=3),
                Node("⋈", ["S.r2_fkey = R2.key"], [
                    Node(None, ["R2"], pipe=2),
                    Node("⋈", ["S.r1_fkey = R1.key"], [Node(None, ["R1"], pipe=1), Node(None, ["S"], pipe=5)],
                         ht="HT_1", gap="B")], ht="HT_2", gap="B")], ht="HT_3", gap="B")], ht="HT_4", gap="B")]),
}
# title and the line below it, for the trees with buffers
TITLES = {
    "q3_star_join_rof": ("q3_star_join, ROF: -|B|P|P---", "only HT_R is larger than the L3 cache"),
    "q3_star_join_optimal": ("q3_star_join, optimal: -|B|P|PB--", "ROF + a buffer after the join with R"),
    "q4_star_join": ("q4_star_join, vectorized: -|-|-|-|-BBBB", "fused (compiled): the same tree without the buffers"),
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


def draw(tree, title=None):
    contour = layout(tree)
    levels, gaps = [], set()  # node height per level, badges in this tree

    def measure(n, lv):
        if lv == len(levels):
            levels.append(0)
        levels[lv] = max(levels[lv], n.h)
        gaps.add(n.gap)
        for k in n.kids:
            measure(k, lv + 1)

    measure(tree, 0)
    left, right = min(c[0] for c in contour) - 6, max(c[1] for c in contour) + 6
    head, foot = (46, 26) if title else (4, 4)
    width, height = right - left, sum(levels) + EDGE_LEN * (len(levels) - 1) + head + foot
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(left, right)
    ax.set_ylim(-height, 0)
    ax.axis("off")

    def badge(x, y, s):
        ax.text(x, y, s, fontsize=SMALL, ha="center", va="center_baseline", color="white", family="DejaVu Sans",
                weight="bold", bbox={"boxstyle": "square,pad=0.22", "fc": BADGE[s], "ec": "white", "lw": 0.8}, zorder=4)

    if title:
        ax.text(left + 6, -5, title[0], fontsize=13, va="top", color=INK)
        ax.text(left + 6, -23, title[1], fontsize=TEXT, va="top", color=INK2)
        for x, s, meaning in ((12, "B", "buffer"), (62, "P", "group prefetching")):
            if s in gaps:
                badge(left + x, 11 - height, s)
                ax.text(left + x + 10, 11 - height, meaning, fontsize=TEXT, va="center_baseline", color=INK)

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
            if k.gap:
                badge(x + k.dx / 2, (y - 2 + below + 1) / 2, k.gap)
            place(k, x + k.dx, below, lv + 1)

    place(tree, 0, -head, 0)
    return fig


here = os.path.dirname(os.path.abspath(__file__))
for query, tree in TREES.items():
    fig = draw(tree, TITLES.get(query))
    fig.savefig(os.path.join(here, query + "_tree.pdf"))
    fig.savefig(os.path.join(here, query + "_tree.png"), dpi=160)
