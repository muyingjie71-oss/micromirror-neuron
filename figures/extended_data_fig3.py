"""Extended Data Fig. 3 | A read light of 6.8 mW per neuron lets eight layers keep their accuracy and signal-to-noise
ratio.

a, read light that each neuron of the eight-layer network without the light limit would need (example_cascade.npz).
b-d, accuracy, signal-to-noise ratio and swing used of eight-layer networks with the light limit
(light_limit_runs.json).
Writes extended_data_fig3.svg (text as text), .pdf and .png to output/.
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

z = np.load(os.path.join(DATA, "example_cascade.npz"))
G30, NOISE = 30 / 1.05, 0.01
need, src = [], []
for i in range(1, 8):
    W, sd = z[f"W.{i}"], z[f"sd{i-1}"]
    n_k = np.degrees(np.abs(W)).sum(0) / (G30 * sd)
    live = np.sqrt(np.clip(sd ** 2 - NOISE ** 2, 0, None)) > 1e-3
    need += list(n_k[live]); src += [i] * int(live.sum())
need, src = np.array(need), np.array(src)
R = json.load(open(os.path.join(DATA, "light_limit_runs.json")))["runs"]
LEV = [("1.7", "1.7 mW"), ("3.4", "3.4 mW"), ("6.8", "6.8 mW"), ("0", "No limit")]
STY = {"1.7": dict(color="#4292c6", marker="v", ms=3.6, ls="-"), "3.4": dict(color="#2171b5", marker="s", ms=3.2, ls="-"),
       "6.8": dict(color="#08519c", marker="o", ms=3.6, ls="-"), "0": dict(color="k", marker="o", ms=3.4, ls=(0, (3, 1.5)), mfc="white")}
fig = new_fig(183, 62)
axa = axes_mm(fig, 12, 10, 37, 48)
rng = np.random.default_rng(0)
for L in range(1, 8):
    v = need[src == L]
    axa.scatter(L + rng.uniform(-0.28, 0.28, len(v)), v, s=2.2, color="0.45", alpha=0.55, linewidths=0, zorder=2)
    axa.plot([L - 0.33, L + 0.33], [np.median(v)] * 2, color="k", lw=1.0, zorder=3)
for key in ("1.7", "3.4", "6.8"):
    axa.axhline(float(key), color=STY[key]["color"], lw=0.8, ls=(0, (3, 1.5)), zorder=1)
    axa.text(7.45, float(key), f"{key} mW", fontsize=6.5, color="k", ha="left", va="center")
axa.set_yscale("log"); axa.set_ylim(0.3, 30); axa.set_xlim(0.4, 7.4)
axa.set_yticks([0.5, 1, 2, 5, 10, 20]); axa.set_yticklabels(["0.5", "1", "2", "5", "10", "20"]); axa.minorticks_off()
axa.set_xticks(range(1, 8)); axa.set_xlabel("Layer"); axa.set_ylabel("Read light needed (mW)")
letter(fig, 1, 61, "a")
axb = axes_mm(fig, 70, 10, 28, 48)
xs = np.arange(4)
on = [100 * R[k]["test_acc"] for k, _ in LEV]; off = [100 * R[k]["quiet_test_acc"] for k, _ in LEV]
axb.plot(xs, off, "-", color=C["tir"], marker="o", ms=3.6, mfc="white", lw=0.6, zorder=3)
axb.plot(xs, on, "-", color=C["tir"], marker="o", ms=3.6, zorder=4)
axb.set_xticks(xs); axb.set_xticklabels(["1.7", "3.4", "6.8", "None"]); axb.set_xlim(-0.5, 3.5)
axb.set_ylim(84.5, 89.0); axb.set_yticks([85, 86, 87, 88, 89])
axb.set_xlabel("Read-light limit (mW)"); axb.set_ylabel("Test accuracy (%)")
axb.text(0.05, 0.96, "Noise off", transform=axb.transAxes, fontsize=6.5, color=C["tir"], ha="left", va="top")
axb.text(2.6, 86.8, "Noise on", fontsize=6.5, color=C["tir"], ha="center", va="top")
letter(fig, 57, 61, "b")
axc = axes_mm(fig, 111, 10, 30, 48); axd = axes_mm(fig, 152, 10, 30, 48)
L8 = np.arange(1, 9)
for key, lab in LEV:
    s = STY[key]
    axc.plot(L8, R[key]["snr_carried"], label=lab, lw=0.9, zorder=3 if key != "0" else 4, **s)
    axd.plot(L8, 100 * np.array(R[key]["swing_used"]), lw=0.9, zorder=3 if key != "0" else 4, **s)
axc.set_xlim(0.5, 8.5); axc.set_xticks(range(1, 9)); axc.set_ylim(0, 7.2); axc.set_yticks(range(0, 8))
axc.set_xlabel("Layer"); axc.set_ylabel("Signal-to-noise ratio")
axd.set_xlim(0.5, 8.5); axd.set_xticks(range(1, 9)); axd.set_ylim(0, 100); axd.set_yticks([0, 25, 50, 75, 100])
axd.set_xlabel("Layer"); axd.set_ylabel("Swing used (%)")
axc.legend(loc="lower right", fontsize=6.5, handlelength=2.2)
letter(fig, 100, 61, "c"); letter(fig, 141.5, 61, "d")

save(fig, "extended_data_fig3")
plt.close(fig)
