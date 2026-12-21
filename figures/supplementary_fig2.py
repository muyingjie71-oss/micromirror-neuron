"""Supplementary Fig. 2 | Where the light of each image lands on the 64 mirrors of the clothing network.

Data: clothing_network.npz, task_examples.npz.
Writes supplementary_fig2.svg (text as text), supplementary_fig2.pdf, supplementary_fig2.png and the source data supplementary_fig2_data.csv to output/.
"""
import os
import sys
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, ART = os.path.join(HERE, "..", "data"), os.path.join(HERE, "illustrations")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the figure and its source data are written here
from style import plt, MM, axes_mm, save                                           # noqa: E402

W_MM = 180.0
SIGNED_CM = plt.get_cmap("PuOr_r")
NET = np.load(os.path.join(DATA, "clothing_network.npz"))
order = np.argsort(NET["mean_light_test"], kind="stable")
Wm = NET["W"].astype(float) / float(NET["xsd"])
NC, GT = 8, 1.2
TS = 18.5                                    # tile size: the page stays under 170 mm
XG0 = (W_MM - (NC * TS + (NC - 1) * GT)) / 2  # the grid centred across the page
KB = 11.0
H_MM = 2.0 + 8 * TS + 7 * GT + KB
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
OV = axes_mm(fig, 0, 0, W_MM, H_MM)
OV.set_xlim(0, W_MM); OV.set_ylim(0, H_MM); OV.axis("off")
rows = []
for k, n in enumerate(order):
    r, c = divmod(k, NC)
    x0, y0 = XG0 + c * (TS + GT), H_MM - 2.0 - (r + 1) * TS - r * GT
    big = float(np.abs(Wm[n]).max())
    m_ = Wm[n].reshape(28, 28) / big
    q = np.round((m_ + 1) / 2 * 40) / 40
    pv = TS / 28
    verts, fcs = [], []
    for rr in range(28):
        c0 = 0
        while c0 < 28:
            c1 = c0 + 1
            while c1 < 28 and q[rr, c1] == q[rr, c0]:
                c1 += 1
            xa, xb, yt = x0 + c0 * pv, x0 + c1 * pv, y0 + TS - rr * pv
            verts.append([(xa, yt - pv), (xb, yt - pv), (xb, yt), (xa, yt)]); fcs.append(SIGNED_CM(q[rr, c0]))
            c0 = c1
    OV.add_collection(PolyCollection(verts, facecolors=fcs, edgecolors=fcs, linewidths=0.1, zorder=3))
    OV.add_patch(Rectangle((x0, y0), TS, TS, fill=False, ec="0.55", lw=0.25, zorder=3.2))
    rows.append(dict(tile_row=r + 1, tile_column=c + 1, neuron=int(n), mean_light_on_test_set=round(float(NET["mean_light_test"][n]), 4),
                     largest_tilt_per_unit_brightness_deg=round(float(np.degrees(big) / 30.0), 5)))
kax = axes_mm(fig, W_MM / 2 - 15.0, 6.0, 30.0, 1.4)
vv = np.linspace(-20, 20, 161)
kax.pcolormesh(vv, [0, 1], (0.5 * (vv[:-1] + vv[1:]))[None, :], cmap=SIGNED_CM, vmin=-20, vmax=20, shading="flat",
               edgecolors="face", linewidth=0.1)
kax.set_xlim(-20, 20); kax.set_ylim(0, 1); kax.set_yticks([]); kax.set_xticks([-20, -10, 0, 10, 20])
kax.set_xticklabels(["−20", "−10", "0", "10", "20"])
kax.tick_params(axis="x", direction="out", length=1.4, width=0.5, labelsize=6, pad=0.8)
kax.open_frame = True
OV.text(W_MM / 2 - 18.6, 6.7, "Towards total reflection", fontsize=6, ha="right", va="center")
OV.text(W_MM / 2 + 18.6, 6.7, "Towards passing light", fontsize=6, ha="left", va="center")
OV.text(W_MM / 2, 1.0, "Landing point from the hinge axis (µm)", fontsize=6, ha="center", va="bottom")
pd.DataFrame(rows).to_csv("supplementary_fig2_data.csv", index=False)
problems = save(fig, "supplementary_fig2")
print("ED maps:", W_MM, "x", round(H_MM, 1), "mm; problems:", problems)
