"""Supplementary Fig. 1 | The straight boundary drawn by each of the 64 neurons of Fig. 2.

Data: decision_maps.npz, two_dimensional_networks.npz.
Writes supplementary_fig1.svg (text as text), supplementary_fig1.pdf, supplementary_fig1.png and the source data supplementary_fig1_data.csv to output/.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, ART = os.path.join(HERE, "..", "data"), os.path.join(HERE, "illustrations")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the figure and its source data are written here
from style import plt, MM, axes_mm, save                                           # noqa: E402

W_MM = 180.0
LS = 6.5
HAIR = 0.4
LIGHT_CM = LinearSegmentedColormap.from_list("light", ["#03060D", "#0B1F3F", "#1F4E8C", "#3C7DC4", "#9CC3EA", "#FFFFFF"])
mz = np.load(os.path.join(DATA, "decision_maps.npz"))
NET = np.load(os.path.join(DATA, "two_dimensional_networks.npz"))
rows = []
t = "spiral"
gx, gy = mz["spiral_x"], mz["spiral_y"]
asp = float(gy[-1] - gy[0]) / float(gx[-1] - gx[0])
# ------------------------------------------------------------------ the seed-0 networks, from their weights
TAB = NET["T"].astype(float)
G0, DG, UC = float(NET["G0"]), float(NET["DG"]), float(NET["UC"])


def par(t, k):
    return NET[f"{t}_{k}"].astype(float)


def beam_angle(t, X):
    """Angle of each neuron's read beam (deg, on the 30-deg scale of the table) for inputs X (n x 2, the task's coordinates)."""
    xs = (np.atleast_2d(X) - par(t, "xmu")) / par(t, "xsd")
    return np.rad2deg(xs @ par(t, "W").T + par(t, "b") - par(t, "beta"))


def light(t, X):
    """Light passed by each of the 64 neurons (fraction)."""
    z = np.clip((beam_angle(t, X) - G0) / DG, 0, len(TAB) - 2)
    i = np.floor(z).astype(int)
    f = z - i
    return TAB[i] * (1 - f) + TAB[i + 1] * f


def readout(t, L):
    """Contribution of each neuron to the readout (orange class minus purple class) and the readout's constant, no noise."""
    dw = par(t, "out_w")[1] - par(t, "out_w")[0]
    return (L - par(t, "mu")) / par(t, "sd") * dw, float(par(t, "out_b")[1] - par(t, "out_b")[0])




def plane_mm(x0, y0, wt, ht):
    return (lambda X: x0 + (X - gx[0]) / (gx[-1] - gx[0]) * wt), (lambda Y: y0 + (Y - gy[0]) / (gy[-1] - gy[0]) * ht)


xt, lt = mz["spiral_test_points"], mz["spiral_test_labels"]
Lt = light(t, xt)
LMAX = 0.70
LEV = np.linspace(0.0, LMAX, 141)                         # 0.5 % steps
_f = plt.figure()
bnd_lines = _f.add_subplot().contour(gx, gy, mz["spiral_tir"], levels=[0.5]).allsegs[0]   # the decision boundary of b
plt.close(_f)
UU = G0 + DG * np.arange(len(TAB))                      # the light passed is set by the beam angle alone, and the beam
SEL = (UU > UC - 90) & (UU < UC + 90)                     # angle is linear in (x1, x2): every band of the shading is a strip
T_MONO = np.maximum.accumulate(TAB[SEL])                  # between two parallel lines, drawn exactly as a polygon
U_LEV = np.r_[-np.inf, np.interp(LEV[1:-1], T_MONO, UU[SEL]), np.inf]   # beam angle at each boundary between bands
assert np.all(np.diff(TAB[SEL][(UU[SEL] > UC - 40) & (UU[SEL] < UC + 40)]) >= -1e-9), "light passed must grow with the angle"
COLS = LIGHT_CM(0.5 * (LEV[:-1] + LEV[1:]) / LMAX)


def clip_half(poly, f):
    """Part of a convex polygon where the linear function f >= 0 (Sutherland-Hodgman)."""
    out = []
    for i in range(len(poly)):
        P, Q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = f(P), f(Q)
        if fp >= 0:
            out.append(P)
        if (fp >= 0) != (fq >= 0):
            out.append(P + fp / (fp - fq) * (Q - P))
    return out


def plane_mm(x0, y0, wt, ht):
    """Maps from the plane of the spirals to mm of the box (x0, y0, wt, ht)."""
    return (lambda X: x0 + (X - gx[0]) / (gx[-1] - gx[0]) * wt), (lambda Y: y0 + (Y - gy[0]) / (gy[-1] - gy[0]) * ht)


def draw_tile(ax, n, x0, y0, wt, ht, hair_lw=0.5, z=1):
    """Light passed by neuron n over the plane, drawn exactly into the box (x0, y0, wt, ht), in mm of ax. Each band is painted
    as the whole part of the tile above its lower boundary, over the bands below it, so no seam shows between bands.
    Returns the beam angle as a function of the position in mm, and the tile's corners."""
    corners_raw = np.array([[gx[0], gy[0]], [gx[-1], gy[0]], [gx[-1], gy[-1]], [gx[0], gy[-1]]])
    u_c = beam_angle(t, corners_raw)[:, n]
    du_dx, du_dy = (u_c[1] - u_c[0]) / wt, (u_c[3] - u_c[0]) / ht
    u_mm = lambda p: u_c[0] + du_dx * (p[0] - x0) + du_dy * (p[1] - y0)
    rect = [np.array(p, float) for p in ((x0, y0), (x0 + wt, y0), (x0 + wt, y0 + ht), (x0, y0 + ht))]
    i0 = int(np.searchsorted(U_LEV[1:], u_c.min(), side="right"))     # band at the darkest corner
    polys, cols = [np.array(rect)], [COLS[i0]]
    for i in range(i0 + 1, len(LEV) - 1):
        if U_LEV[i] >= u_c.max():
            break
        pg = clip_half(rect, lambda p, lo_=U_LEV[i]: u_mm(p) - lo_)
        if len(pg) >= 3:
            polys.append(np.array(pg)); cols.append(COLS[i])
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", linewidths=0, zorder=z, antialiased=True))
    sx, sy = plane_mm(x0, y0, wt, ht)
    for seg in bnd_lines:
        if len(seg) > 20:
            ax.plot(sx(seg[:, 0]), sy(seg[:, 1]), color="white", lw=hair_lw, zorder=z + 1, solid_capstyle="round",
                    path_effects=[pe.Stroke(linewidth=hair_lw + 0.5, foreground="#03060D"), pe.Normal()])
    return u_mm, rect




NC, GT = 8, 1.2
WT = (W_MM - 1.0 - 4.0 - (NC - 1) * GT) / NC
HT = WT * asp
KB = 9.0
H_MM = 2.0 + 8 * HT + 7 * GT + KB
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
OV = axes_mm(fig, 0, 0, W_MM, H_MM)
OV.set_xlim(0, W_MM); OV.set_ylim(0, H_MM); OV.axis("off")
a_dir = par(t, "W") / par(t, "xsd")
ang = np.degrees(np.arctan2(a_dir[:, 1], a_dir[:, 0])) % 360
order = np.lexsort((ang, Lt.mean(0)))
for k, n in enumerate(order):
    r, c = divmod(k, NC)
    x0, y0 = 4.0 + c * (WT + GT), H_MM - 2.0 - (r + 1) * HT - r * GT
    draw_tile(OV, n, x0, y0, WT, HT, hair_lw=0.45)
    rows.append(dict(tile_row=r + 1, tile_column=c + 1, neuron=int(n), mean_light_on_test_points=round(float(Lt[:, n].mean()), 4)))
kax = axes_mm(fig, W_MM / 2 - 15.0, 4.6, 30.0, 1.4)
vv = np.linspace(0, 70, 141)
kax.pcolormesh(vv, [0, 1], (0.5 * (vv[:-1] + vv[1:]))[None, :], cmap=LIGHT_CM, vmin=0, vmax=70, shading="flat", edgecolors="face",
               linewidth=0.1)
kax.set_xlim(0, 70); kax.set_ylim(0, 1); kax.set_yticks([]); kax.set_xticks([0, 35, 70])
kax.tick_params(axis="x", direction="out", length=1.4, width=0.5, labelsize=6, pad=0.8)
kax.open_frame = True
OV.text(W_MM / 2 - 17.0, 5.3, "Light passed (%)", fontsize=6.5, ha="right", va="center")
pd.DataFrame(rows).to_csv("supplementary_fig1_data.csv", index=False)
problems = save(fig, "supplementary_fig1")
print("ED tiles:", W_MM, "x", round(H_MM, 1), "mm; problems:", problems)
