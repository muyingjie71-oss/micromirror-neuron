"""Extended Data Fig. 5 | Straightening the response removes the gain from depth and leaves the signal-to-noise ratio of
the cascade.

Data: straightened_accuracy.csv, straightened_layers.csv, references_and_jitter_check.csv.
Writes extended_data_fig5.svg (text as text), .pdf and .png to output/.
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

acc = pd.read_csv(os.path.join(DATA, "straightened_accuracy.csv"))
snr = pd.read_csv(os.path.join(DATA, "straightened_layers.csv"))
refs = pd.read_csv(os.path.join(DATA, "references_and_jitter_check.csv"))
LIN = {}
for ds in ("fashion", "cifar10"):
    v = refs[(refs.part == "A") & (refs.dataset == ds) & (refs.kind == "linear")]
    v = v[v.lr == v.groupby("lr").size().idxmax()].test_acc     # the chosen rate, five networks (the others: seed 0 only)
    assert len(v) == 5
    LIN[ds] = v.mean()
CTRL = C["plain"]
LIN_LS = (0, (3.2, 1.2, 1.0, 1.2))
DOT = (0, (1, 1.3))
NAME = {"fashion": "Clothing (Fashion-MNIST)", "cifar10": "Natural images (CIFAR-10)"}
SUMMARY = {}

fig = new_fig(183, 112)

# a: one neuron's response (prism, swing 3 deg, Gaussian read beam 4.46 times narrower than the swing at half maximum)
SW, DGs = 3.0, 0.0005
g = np.arange(-1.5, 1.5 + 1e-9, DGs)                       # read-beam direction from the onset, in swings
T = prism_T(UC + g * SW)
if T[g > 0.5].mean() < T[g < -0.5].mean():                   # the passing side must be positive
    T = prism_T(UC - g * SW)
sig = (1 / 4.46) / 2.3548
k = np.arange(-int(4 * sig / DGs), int(4 * sig / DGs) + 1) * DGs
w = np.exp(-0.5 * (k / sig) ** 2); w /= w.sum()
Tb = 100 * np.convolve(np.pad(T, len(k) // 2, mode="edge"), w, mode="valid")
slope = np.gradient(Tb, DGs)
axa = axes_mm(fig, 14, 66, 46, 40)
win = (g >= -0.5) & (g <= 0.5)
axa.axhline(0, color="0.6", lw=0.5, zorder=1)
axa.axvline(0, color="0.6", lw=0.5, ls=DOT, zorder=1)
gg = np.linspace(-0.5, 0.5, 2001)
for wp in (0.10, -0.25):
    t0, s0 = float(np.interp(wp, g, Tb)), float(np.interp(wp, g, slope))
    yy = t0 + s0 * (gg - wp); keep = (yy >= -27) & (yy <= 79)        # the tangent within the axes
    axa.plot(gg[keep], yy[keep], color=CTRL, lw=0.8, ls=(0, (3, 1.6)), zorder=2)
    axa.plot([wp], [t0], marker="D", ms=3.4, color=CTRL, mec="white", mew=0.4, zorder=4)
    SUMMARY[f"working point {wp:+.2f} swing"] = (round(t0, 1), round(s0, 1))
axa.plot(g[win], Tb[win], color=C["tir"], lw=1.3, zorder=3)
SUMMARY["light passed at +0.5 swing (%)"] = round(float(np.interp(0.5, g, Tb)), 1)
axa.set_xlim(-0.55, 0.55); axa.set_ylim(-28, 80)
axa.set_xticks([-0.5, 0, 0.5]); axa.set_xticklabels(["−0.5", "0", "0.5"])
axa.set_yticks([-25, 0, 25, 50, 75]); axa.set_yticklabels(["−25", "0", "25", "50", "75"])
axa.set_xlabel("Read-beam direction from the onset (in swings)")
axa.set_ylabel("Light passed (% of read beam)")
axa.text(0.17, 58, "Micromirror neuron\n(swing 3°)", color=C["tir"], fontsize=6.5, ha="right", va="center", linespacing=1.1)
axa.text(-0.52, 12, "Linear response\n(control)", color=CTRL, fontsize=6.5, ha="left", va="bottom", linespacing=1.1)
letter(fig, 1, 111, "a")

# b, c: test accuracy against depth
def acc_panel(ax, ds, ylim, yt):
    for model, col, mk, ms in (("mirror", C["tir"], "o", 3.6), ("straightened", CTRL, "D", 3.2)):
        s = acc[(acc.model == model) & (acc.dataset == ds)]
        for L in (1, 2, 4, 8):
            v = s[s.depth == L].test.values
            assert len(v) == 5
            seeds_dots(ax, L, v, col, logx=True, spread=0.06, size=3.5, alpha=0.45)
        m, mo = s.groupby("depth").test.mean(), s.groupby("depth").noise_off.mean()
        ax.plot(mo.index, mo.values, color=col, lw=0.6, marker=mk, ms=ms - 0.2, mfc="white", mew=0.6, zorder=3)
        ax.plot(m.index, m.values, color=col, lw=1.0, marker=mk, ms=ms, zorder=4)
        SUMMARY[(ds, model)] = list(np.round(m.values, 2)), list(np.round(mo.values, 2))
    ax.axhline(LIN[ds], color=C["linear"], lw=0.7, ls=LIN_LS, zorder=1)
    SUMMARY[(ds, "linear model")] = round(LIN[ds], 2)
    ax.set_xscale("log", base=2); ax.set_xlim(0.8, 10); ax.minorticks_off()
    ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_ylim(*ylim); ax.set_yticks(yt)
    ax.set_xlabel("Number of layers"); ax.set_ylabel("Test accuracy (%)")
    ax.text(0.04, 0.96, NAME[ds], transform=ax.transAxes, fontsize=6.5, ha="left", va="top")

axb = axes_mm(fig, 78, 66, 40, 40); axc = axes_mm(fig, 137, 66, 40, 40)
acc_panel(axb, "fashion", (71, 92), [75, 80, 85, 90])
acc_panel(axc, "cifar10", (30, 56), [30, 35, 40, 45, 50, 55])
letter(fig, 66, 111, "b"); letter(fig, 125, 111, "c")

# d, e: signal-to-noise ratio carried to each layer of the 8-layer networks, relative to layer 1
axd = axes_mm(fig, 78, 10, 40, 40); axe = axes_mm(fig, 137, 10, 40, 40)
Lr = snr.layer.values
for ax, ds in ((axd, "fashion"), (axe, "cifar10")):
    ax.plot(Lr, 1 / np.sqrt(Lr), color="k", lw=0.8, ls=DOT, zorder=2)
    for col_, colr, mk, ms in ((f"straight_{ds}", CTRL, "D", 2.8), (f"mirror_{ds}", C["tir"], "o", 3.0)):
        r = snr[col_].values / snr[col_].values[0]
        ax.plot(Lr, r, color=colr, lw=1.0, marker=mk, ms=ms, zorder=3)
        SUMMARY[(ds, col_, "layer 8 / layer 1")] = round(float(r[-1]), 3)
    ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9)); ax.set_xlabel("Layer")
    ax.set_ylim(0, 1.08); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_ylabel("Signal-to-noise ratio\n(relative to layer 1)")
    ax.text(0.96, 0.05, NAME[ds], transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom")
letter(fig, 66, 55, "d"); letter(fig, 125, 55, "e")

# key, in the free corner under a
H = [Line2D([], [], color=C["tir"], lw=1.0, marker="o", ms=3.6),
     Line2D([], [], color=C["tir"], lw=0.6, marker="o", ms=3.4, mfc="white", mew=0.6),
     Line2D([], [], color=CTRL, lw=1.0, marker="D", ms=3.2),
     Line2D([], [], color=CTRL, lw=0.6, marker="D", ms=3.0, mfc="white", mew=0.6),
     Line2D([], [], color=C["linear"], lw=0.7, ls=LIN_LS),
     Line2D([], [], color="k", lw=0.8, ls=DOT)]
LAB = ["Micromirror neurons (swing 3°)", "Micromirror neurons, noise off", "Linear response (control)",
       "Linear response, noise off", "Linear model (one layer, no noise)", "1/√layer"]
fig.legend(H, LAB, loc="upper left", bbox_to_anchor=(6 / 183, 50 / 112), fontsize=6.5, handlelength=2.6,
           labelspacing=0.7, frameon=False)

save(fig, "extended_data_fig5")
plt.close(fig)
