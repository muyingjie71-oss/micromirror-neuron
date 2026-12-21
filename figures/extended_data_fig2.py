"""Extended Data Fig. 2 | Narrowing the swing from 30 deg to 1 deg costs a plain glass surface 4 to 26 points of accuracy
and the prism at most 3.

Test accuracy against the swing on nine tasks, prism and plain glass surface, with the digital and linear networks.
Data: swing_networks.csv (five networks per setting).
Writes extended_data_fig2.svg (text as text), .pdf and .png to output/.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the figure is written here

from extended_data_common import *                        # noqa: E402,F401,F403
import matplotlib                                         # noqa: E402
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402,F401

ed_style()

S = ["s0", "s1", "s2", "s3", "s4"]
d = pd.read_csv(os.path.join(DATA, "swing_networks.csv"))
order = [("circles", "Circles"), ("moons", "Moons"), ("xor", "XOR"), ("spiral", "Two spirals"), ("vowel", "Spoken vowels"),
         ("blood", "Blood cells"), ("mnist", "MNIST"), ("fashion", "Fashion-MNIST"), ("cifar10", "CIFAR-10")]
SW = [30.0, 10.0, 3.0, 1.0]
fig = new_fig(183, 138)
x0, w, gx, h, gy, yb = 12.5, 48.5, 11.0, 36.0, 7.5, 10.0
for k, (key, name) in enumerate(order):
    r_, c_ = divmod(k, 3)
    ax = axes_mm(fig, x0 + c_ * (w + gx), yb + (2 - r_) * (h + gy), w, h)
    sub = d[d.dataset == key]
    lo, hi = [], []
    for surf, col, mk, ms in (("plain", C["plain"], "s", 3.2), ("tir", C["tir"], "o", 3.6)):
        t = sub[sub.surface == surf].set_index("swing").loc[SW]
        for xv, row in zip(SW, t[S].values):
            seeds_dots(ax, xv, row, col, logx=True, spread=0.05, size=3.5, alpha=0.5)
        ax.plot(SW, t[S].mean(axis=1).values, "-", marker=mk, ms=ms, color=col, zorder=4)
        lo.append(t[S].values.min()); hi.append(t[S].values.max())
    for surf, ls, col in (("relu", (0, (1, 1.3)), C["relu"]), ("linear", (0, (5, 1.5, 1, 1.5)), C["linear"])):
        v = float(sub[sub.surface == surf][S].values.mean())
        ax.axhline(v, color=col, lw=0.8, ls=ls, zorder=2); lo.append(v); hi.append(v)
    a, b = min(lo), max(hi); span = b - a
    ax.set_ylim(a - 0.08 * span, b + 0.22 * span)
    ax.set_xscale("log"); ax.set_xlim(45, 0.7); ax.minorticks_off()
    ax.set_xticks(SW); ax.set_xticklabels(["30", "10", "3", "1"] if r_ == 2 else [])
    loc = matplotlib.ticker.MaxNLocator(4, integer=True); y0, y1 = ax.get_ylim()
    ax.set_yticks([t_ for t_ in loc.tick_values(y0, y1) if y0 <= t_ <= min(y1, 100)]); ax.set_ylim(y0, y1)
    ax.text(0.04, 0.95, name, transform=ax.transAxes, fontsize=6.5, ha="left", va="top")
fig.text(2.0 / 183, (yb + 1.5 * (3 * h + 2 * gy)) / 2 / 138, "Test accuracy (%)", rotation=90, fontsize=7, ha="left", va="center")
fig.text((x0 + (3 * w + 2 * gx) / 2) / 183, 1.2 / 138, "Swing (°)", fontsize=7, ha="center", va="bottom")
H = [Line2D([], [], color=C["tir"], marker="o", ms=3.6, label="Prism (micromirror neuron)"),
     Line2D([], [], color=C["plain"], marker="s", ms=3.2, label="Plain glass surface"),
     Line2D([], [], color=C["relu"], lw=0.8, ls=(0, (1, 1.3)), label="ReLU"),
     Line2D([], [], color=C["linear"], lw=0.8, ls=(0, (5, 1.5, 1, 1.5)), label="Linear")]
fig.legend(handles=H, loc="upper left", bbox_to_anchor=(x0 / 183, 137.5 / 138), ncol=4, fontsize=6.5, columnspacing=1.6, borderaxespad=0)

save(fig, "extended_data_fig2")
plt.close(fig)
