"""Extended Data Fig. 4 | With 6.8 mW of read light, mirror networks keep their accuracy to 16 layers and their signal to 32.

Data: cascades_networks.csv, cascades_layers.csv, cascades_deep_networks.csv, cascades_deep_layers.csv,
cascades_without_light_limit_networks.csv.
Writes extended_data_fig4.svg (text as text), .pdf and .png to output/.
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

cas = pd.read_csv(os.path.join(DATA, "cascades_networks.csv"))
lay_cas = pd.read_csv(os.path.join(DATA, "cascades_layers.csv"))
nolim = pd.read_csv(os.path.join(DATA, "cascades_without_light_limit_networks.csv"))
nolim = nolim.assign(kind=np.where(nolim.model.str.startswith("total"), "mirror", "relu"), layers=nolim.depth, test=nolim.test_acc)
deep = pd.read_csv(os.path.join(DATA, "cascades_deep_networks.csv"))
lay_deep = pd.read_csv(os.path.join(DATA, "cascades_deep_layers.csv"))

# accuracy: micromirror networks of 1-8 layers (five each), 16 layers (five), 32 layers (best of four learning rates)
m = cas[(cas.kind == "mirror") & (cas.dataset == "fashion")]
m16 = pd.concat([m[m.layers == 16].test, deep[(deep.layers == 16)].test]).values
m32 = pd.concat([m[m.layers == 32][["lr", "test"]], deep[deep.layers == 32][["lr", "test"]]])
best32 = m32.loc[m32.test.idxmax()]
rf = nolim[(nolim.kind == "relu") & (nolim.dataset == "fashion")]
dg = cas[(cas.kind == "relu") & (cas.dataset == "fashion")]
dig16, dig32 = dg[dg.layers == 16].test.max(), dg[dg.layers == 32].test.max()

fig = new_fig(183, 62)
ax = axes_mm(fig, 12, 10, 46, 48)
for L in (1, 2, 4, 8):
    seeds_dots(ax, L, rf[rf.layers == L].test.values, "0.25", logx=True, spread=0.06, size=3.5, alpha=0.45)
for L, vals in [(1, None), (2, None), (4, None), (8, None), (16, m16)]:
    v = m[m.layers == L].test.values if vals is None else vals
    seeds_dots(ax, L, v, C["tir"], logx=True, spread=0.06, size=3.5, alpha=0.5)
xd = [1, 2, 4, 8, 16, 32]
yd = [rf[rf.layers == L].test.mean() for L in (1, 2, 4, 8)] + [dig16, dig32]
ax.plot(xd, yd, color="k", lw=0.9, ls=(0, (1, 1.3)), marker="x", ms=3.2, mew=0.8, zorder=3, label="Digital (ReLU), no noise")
ym = [m[m.layers == L].test.mean() for L in (1, 2, 4, 8)] + [m16.mean(), best32.test]
ax.plot(xd, ym, color=C["tir"], lw=1.0, marker="o", ms=3.6, zorder=4, label="Micromirror neurons, 6.8 mW")
ax.set_xscale("log", base=2); ax.set_xlim(0.75, 45); ax.minorticks_off()
ax.set_xticks(xd); ax.set_xticklabels([str(x) for x in xd]); ax.set_ylim(75, 90); ax.set_yticks([75, 80, 85, 90])
ax.set_xlabel("Number of layers"); ax.set_ylabel("Test accuracy (%)")
ax.legend(loc="lower left", fontsize=6.5, handlelength=2.0)
letter(fig, 1, 61, "a")

# per layer: 8 and 16 layers, mean of five networks; 32 layers at the best learning rate
l16 = pd.concat([lay_cas[lay_cas.net == "fashion 16"].assign(seed=0)[["seed", "layer", "snr_carried", "mean_light"]],
                 lay_deep[lay_deep.layers == 16][["seed", "layer", "snr_carried", "mean_light"]]])
l16 = l16.groupby("layer")[["snr_carried", "mean_light"]].mean().reset_index()
l32 = lay_deep[(lay_deep.layers == 32) & np.isclose(lay_deep.lr, best32.lr)][["layer", "snr_carried", "mean_light"]]
l8 = lay_cas[lay_cas.net == "fashion 8"][["layer", "snr_carried", "mean_light"]]
PER = {"8 layers": (l8, "o"), "16 layers": (l16, "s"), "32 layers": (l32, "^")}
axb = axes_mm(fig, 74, 10, 46, 48); axc = axes_mm(fig, 135, 10, 46, 48)
Lr = np.arange(1, 33)
axb.plot(Lr, 1 / np.sqrt(Lr), color="k", lw=0.8, ls=(0, (1, 1.3)), zorder=2, label="1/√layer")
for lab, (s, mk) in PER.items():
    fc = C["tir"] if lab == "8 layers" else "white"
    axb.plot(s.layer, s.snr_carried / s.snr_carried.iloc[0], "-", color=C["tir"], marker=mk, ms=2.6, lw=0.8, mfc=fc, label=lab, zorder=3)
    axc.plot(s.layer, 100 * s.mean_light, "-", color=C["tir"], marker=mk, ms=2.6, lw=0.8, mfc=fc, zorder=3)
for a_ in (axb, axc):
    a_.set_xlim(0, 33); a_.set_xticks([1, 8, 16, 24, 32]); a_.set_xlabel("Layer")
axb.set_ylim(0, 1.45); axb.set_yticks([0, 0.5, 1.0]); axb.set_yticklabels(["0", "0.5", "1"])
axb.set_ylabel("Signal-to-noise ratio (relative to layer 1)")
h, l = axb.get_legend_handles_labels(); axb.legend(h[1:] + h[:1], l[1:] + l[:1], loc="upper right", fontsize=6.5, handlelength=2.0)
axc.set_ylim(0, 50); axc.set_yticks([0, 10, 20, 30, 40, 50]); axc.set_ylabel("Light passed (% of read light)")
letter(fig, 63, 61, "b"); letter(fig, 124, 61, "c")
SUMMARY = dict(m16=m16, best32=best32, dig16=dig16, dig32=dig32, l8=l8, l16=l16, l32=l32)

save(fig, "extended_data_fig4")
plt.close(fig)
