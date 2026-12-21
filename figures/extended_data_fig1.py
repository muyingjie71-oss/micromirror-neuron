"""Extended Data Fig. 1 | At a narrow swing the prism passes most of the read beam and a plain glass surface passes little.

a, light paths at the end of a 3 deg swing through the prism and onto a plain glass surface. b,c, light passed against
the read-beam direction for swings of 30, 10, 3 and 1 deg. d, light passed at the end of the swing. Computed here.
Writes extended_data_fig1.svg (text as text), .pdf and .png to output/.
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

fig = new_fig(183, 72)
ax = axes_mm(fig, 0, 0, 62, 72); ax.set_xlim(0, 62); ax.set_ylim(0, 72); ax.set_aspect("equal"); ax.axis("off")
LW = 3.6
def beam(p, q, frac):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=C["read"], lw=LW * frac, solid_capstyle="butt", zorder=3)
Tp, cp = response("prism", 3); Rp, _ = response("prism", 3, what="R"); T3, Refl3 = at(Tp, cp + 15), at(Rp, cp + 15)
P0, L = np.array([13.0, 35.0]), 30.0
ax.add_patch(plt.Polygon([P0, P0 + [L, 0], P0 + [0, L]], closed=True, fill=False, ec="k", lw=0.6, zorder=2))
a_out = math.radians(UC + 1.5 + 22.5); a_in = math.asin(math.sin(a_out) / 1.5)
E = P0 + [0, 9.0]; d = np.array([math.cos(a_in), math.sin(a_in)])
Hp = E + (P0[0] + L + P0[1] - E[0] - E[1]) / (d[0] + d[1]) * d
n = np.array([1, 1]) / math.sqrt(2); th_t = math.asin(1.5 * math.sin(math.acos(d @ n)))
tang = d - (d @ n) * n; tang /= np.linalg.norm(tang)
tdir = math.sin(th_t) * tang + math.cos(th_t) * n; rdir = d - 2 * (d @ n) * n
B_ = Hp + (P0[1] - Hp[1]) / rdir[1] * rdir
a2 = math.asin(1.5 * math.sin(math.atan2(-rdir[0], -rdir[1]))); odir = np.array([-math.sin(a2), -math.cos(a2)])
start = E - 12 * np.array([math.cos(a_out), math.sin(a_out)])
beam(start, E, 1.0); beam(E, Hp, T3 + Refl3); beam(Hp, Hp + 16 * tdir, T3); beam(Hp, B_, Refl3); beam(B_, B_ + 7 * odir, Refl3)
ax.text(start[0], start[1] + 2.4, "Read\nbeam", fontsize=6.5, ha="left", va="bottom", linespacing=1.05)
q = Hp + 16 * tdir; ax.text(q[0] + 0.8, q[1], f"{100*T3:.0f}%", fontsize=6.5, ha="left", va="center", color=C["read"])
q2 = B_ + 7 * odir; ax.text(q2[0] + 1.4, q2[1] + 0.8, f"{100*Refl3:.0f}%", fontsize=6.5, ha="left", va="center", color=C["read"])
ax.text(P0[0] + 1.2, P0[1] + 1.2, "Prism", fontsize=6.5, ha="left", va="bottom")
yS, xS, inc = 13.0, 31.0, math.radians(80.0)
ax.add_patch(plt.Rectangle((6, 2), 50, yS - 2, fill=False, ec="k", lw=0.6, zorder=2))
Ts, cs = response("plain", 3); T3s = at(Ts, cs - 15)
din = np.array([math.sin(inc), -math.cos(inc)]); refr = math.asin(math.sin(inc) / 1.5)
p_in = np.array([xS, yS]) - 22 * din; pr = np.array([xS, yS]) + 22 * np.array([math.sin(inc), math.cos(inc)])
pt = np.array([xS, yS]) + 9 * np.array([math.sin(refr), -math.cos(refr)])
beam(p_in, (xS, yS), 1.0); beam((xS, yS), pr, 1 - T3s); beam((xS, yS), pt, T3s)
ax.text(p_in[0], p_in[1] + 1.4, "Read beam", fontsize=6.5, ha="left", va="bottom")
ax.text(pr[0], pr[1] + 1.4, f"{100*(1-T3s):.0f}%", fontsize=6.5, ha="right", va="bottom", color=C["read"])
ax.text(pt[0] + 1.0, pt[1], f"{100*T3s:.0f}%", fontsize=6.5, ha="left", va="center", color=C["read"])
ax.text(7.2, 3.0, "Plain glass surface", fontsize=6.5, ha="left", va="bottom")
letter(fig, 1, 71.5, "a")
def curves(axx, surface, cols, name):
    for s in (30, 10, 3, 1):
        T, c = response(surface, s)
        xx = (GRID - c) / 30.0 if surface == "prism" else (c - GRID) / 30.0
        m = (xx >= -0.5) & (xx <= 0.5); o = np.argsort(xx[m])
        axx.plot(xx[m][o], 100 * T[m][o], color=cols[s], lw=1.0, zorder=3)
        axx.text(0.53, 100 * T[m][o][-1], f"{s}°", fontsize=6.5, ha="left", va="center", color=cols[s])
    axx.axvline(0, color="0.55", lw=0.5, ls=(0, (2, 2)), zorder=1)
    axx.set_xlim(-0.55, 0.78); axx.set_ylim(-3, 103)
    axx.set_xticks([-0.5, 0, 0.5]); axx.set_xticklabels(["−0.5", "0", "0.5"]); axx.set_yticks([0, 25, 50, 75, 100])
    axx.text(-0.5, 97, name, fontsize=6.5, ha="left", va="top")
axb = axes_mm(fig, 74, 10, 33, 57); axc = axes_mm(fig, 109.5, 10, 33, 57)
curves(axb, "prism", SWING_BLUES, "Prism"); curves(axc, "plain", SWING_GREYS, "Plain glass surface")
axb.set_ylabel("Light passed (% of read beam)"); axc.set_yticklabels([])
fig.text((74 + 142.5) / 2 / 183, 1.6 / 72, "Read-beam direction from the onset (in swings)", fontsize=7, ha="center", va="bottom")
letter(fig, 65.5, 71.5, "b"); letter(fig, 108.0, 71.5, "c")
axd = axes_mm(fig, 152.5, 10, 29.5, 57)
sw = np.array([30, 10, 3, 1.0])
tp = [100 * at(response("prism", s)[0], UC + 15) for s in sw]; ts = [100 * at(response("plain", s)[0], GRAZE - 15) for s in sw]
axd.plot(sw, tp, "-o", color=C["tir"], ms=3.6, zorder=3); axd.plot(sw, ts, "-s", color=C["plain"], ms=3.3, zorder=3)
axd.set_xscale("log"); axd.set_xlim(45, 0.7); axd.set_ylim(-3, 103); axd.minorticks_off()
axd.set_xticks([30, 10, 3, 1]); axd.set_xticklabels(["30", "10", "3", "1"]); axd.set_yticks([0, 25, 50, 75, 100])
axd.set_xlabel("Swing (°)"); axd.set_ylabel("Light passed at the end of the swing (%)")
axd.text(34, 97.5, "Prism", fontsize=6.5, ha="left", va="center", color=C["tir"])
axd.text(34, 8, "Plain glass surface", fontsize=6.5, ha="left", va="center", color=C["plain"])
axd.text(8.0, 41, f"{ts[1]:.0f}%", fontsize=6.5, ha="left", va="bottom", color=C["plain"])
axd.text(1.0, tp[-1] - 4.5, f"{tp[-1]:.0f}%", fontsize=6.5, ha="center", va="top", color=C["tir"])
letter(fig, 144.0, 71.5, "d")
print("ED1: prism", [round(v, 1) for v in tp], "plain", [round(v, 1) for v in ts], "| a: passed", round(100 * T3, 1), "reflected", round(100 * Refl3, 1), "plain", round(100 * T3s, 1))

save(fig, "extended_data_fig1")
plt.close(fig)
