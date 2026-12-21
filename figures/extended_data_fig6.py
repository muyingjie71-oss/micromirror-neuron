"""Extended Data Fig. 6 | Cooling lowers the light per neuron in proportion to the temperature and lengthens the time per
operation as its inverse square root.

a, the least signal light per neuron against temperature (equation (4) of Methods). b, time per operation against
signal light for two mirror designs (equation (5)). Computed here.
Writes extended_data_fig6.svg (text as text), .pdf and .png to output/.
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

kB, c, eps, N, lam = 1.380649e-23, 2.998e8, 0.03, 5.02, 514e-9
def floor_mW(T, swing_factor=1.0):
    return 1e3 * 2 * kB * T * c / (eps ** 2 * N * swing_factor * lam)
K = {"40 µm mirror": 1.0516e-3 * (189.3e-6) ** 2, "10 µm mirror, 20 nm thick": 1.0516e-3 * (21.16e-6) ** 2}
TEMPS = [(295, "295 K"), (77, "77 K"), (4, "4 K")]
fig = new_fig(183, 64)
axa = axes_mm(fig, 13, 11, 62, 49)
Ts_ = np.logspace(np.log10(2), np.log10(400), 100)
axa.plot(Ts_, floor_mW(Ts_), color=C["tir"], lw=1.2, zorder=3)
axa.plot(Ts_, floor_mW(Ts_, 10), color=C["plain"], lw=1.0, ls=(0, (3, 1.5)), zorder=3)
for T, lab in TEMPS:
    axa.plot([T], [floor_mW(T)], "o", color=C["tir"], ms=3.8, zorder=4)
    axa.plot([T], [floor_mW(T, 10)], "s", color=C["plain"], ms=3.3, zorder=4)
axa.text(295 * 1.12, 1.05 * 1.45, "1.05 mW", fontsize=6.5, color=C["tir"], ha="right", va="bottom")
axa.text(77 * 1.12, 0.2745 * 1.45, "0.27 mW", fontsize=6.5, color=C["tir"], ha="right", va="bottom")
axa.text(4 * 1.18, 0.0143 * 0.62, "0.014 mW", fontsize=6.5, color=C["tir"], ha="left", va="top")
axa.set_xscale("log"); axa.set_yscale("log"); axa.minorticks_off()
axa.set_xlim(2, 450); axa.set_ylim(5e-4, 5)
axa.set_xticks([4, 10, 30, 77, 295]); axa.set_xticklabels(["4", "10", "30", "77", "295"])
axa.set_yticks([1e-3, 1e-2, 1e-1, 1]); axa.set_yticklabels(["0.001", "0.01", "0.1", "1"])
axa.set_xlabel("Temperature (K)"); axa.set_ylabel("Least signal light per neuron (mW)")
axa.text(2.6, 0.25, "Prism (any mirror size)", fontsize=6.5, color=C["tir"], ha="left", va="center")
axa.text(60, 1.2e-3, "Plain glass surface", fontsize=6.5, color=C["plain"], ha="left", va="center")
letter(fig, 1, 63, "a")
axb = axes_mm(fig, 108, 11, 62, 49)
P = np.logspace(-2.3, 1.3, 120)
cols = {"40 µm mirror": C["tir"], "10 µm mirror, 20 nm thick": "#4292c6"}
for name, k in K.items():
    axb.plot(P, 1e6 * np.sqrt(k / (1e-3 * P)), color=cols[name], lw=1.1, zorder=3)
    for T, lab in TEMPS:
        Pf = floor_mW(T); axb.plot([Pf], [1e6 * math.sqrt(k / (1e-3 * Pf))], "o", color=cols[name], ms=3.8, zorder=4)
axb.text(18, 30, "40 µm mirror", fontsize=6.5, color="k", ha="right", va="center")
axb.text(18, 2.7, "10 µm mirror,\n20 nm thick", fontsize=6.5, color="k", ha="right", va="center", linespacing=1.05)
for T, lab in TEMPS:
    axb.axvline(floor_mW(T), color="0.55", lw=0.5, ls=(0, (1, 1.3)), zorder=1)
    axb.text(floor_mW(T) * 1.08, 4500, lab, fontsize=6.5, ha="left", va="top")
axb.set_xscale("log"); axb.set_yscale("log"); axb.minorticks_off()
axb.set_xlim(5e-3, 20); axb.set_ylim(1.5, 6000)
axb.set_xticks([0.01, 0.1, 1, 10]); axb.set_xticklabels(["0.01", "0.1", "1", "10"])
axb.set_yticks([10, 100, 1000]); axb.set_yticklabels(["10", "100", "1,000"])
axb.set_xlabel("Signal light per neuron (mW)"); axb.set_ylabel("Time per operation (µs)")
letter(fig, 96, 63, "b")
print("ED6: floors (mW)", [round(floor_mW(T), 4) for T, _ in TEMPS], "| times at the floors (us)",
      {nm: [round(1e6 * math.sqrt(k / (1e-3 * floor_mW(T))), 1) for T, _ in TEMPS] for nm, k in K.items()})

save(fig, "extended_data_fig6")
plt.close(fig)
