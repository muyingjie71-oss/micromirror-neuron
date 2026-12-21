"""Fig. 2 | Decision boundaries of micromirror neurons.

One layer of 64 micromirror neurons at a 1 deg swing on four two-dimensional tasks: the light passed by
single neurons, the readout and the decision boundaries (seed-0 networks from their weights), and the test
accuracy against the swing beside the digital and linear networks of the same size.
Data: decision_maps.npz, two_dimensional_networks.npz, tasks_2d_and_vowels_*.csv, references_and_jitter_check.csv.
Writes fig2.svg (text as text), fig2.pdf, fig2.png and the source data fig2_data.csv to output/.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, ART = os.path.join(HERE, "..", "data"), os.path.join(HERE, "illustrations")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the figure and its source data are written here
from style import plt, MM, REF_LS, axes_mm, save                                   # noqa: E402
from palette import C                                                                    # noqa: E402
from layout_check import ink_overlaps                                                       # noqa: E402

W_MM = 180.0
LS = 6.5
HAIR = 0.4
LIGHT_CM = LinearSegmentedColormap.from_list("light", ["#03060D", "#0B1F3F", "#1F4E8C", "#3C7DC4", "#9CC3EA", "#FFFFFF"])
#          light passed: the light map of Figure 1d, the one light map of the paper
# the two classes: the one diverging map of the paper (PuOr, as Figure 3), no darker than medium so the points stay on top
READ_CM = LinearSegmentedColormap.from_list("readout", ["#7B6AAE", "#AEA5D0", "#D9D6EA", "#F7F7F7", "#FCDDB2", "#F6B160",
                                                        "#DE7F17"])
CL1, CL0 = "#D4720F", "#6A57A3"                          # lines of the two classes: orange (readout above zero) and purple
PT1, PT0 = "#9A4A06", "#45307F"                          # test points of the two classes, white rim
FILL1, FILL0 = "#FCE3C2", "#E1DDEE"                      # c: readout above and below zero
RLIM = 10.0                                              # readout at full colour (one scale for b, c, d)
DASH = (0, (3.0, 1.7))
TASKS = [("circles", "Circles"), ("moons", "Moons"), ("xor", "XOR"), ("spiral", "Two spirals")]
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
mz = np.load(os.path.join(DATA, "decision_maps.npz"))
NET = np.load(os.path.join(DATA, "two_dimensional_networks.npz"))
sw = pd.read_csv(os.path.join(DATA, "tasks_2d_and_vowels_summary.csv"))
seeds = pd.read_csv(os.path.join(DATA, "tasks_2d_and_vowels_networks.csv"))
REF_TABLE = pd.read_csv(os.path.join(DATA, "references_and_jitter_check.csv"))                    # the digital networks of e
REFS_CHECK = {"circles": 99.80, "moons": 99.67, "xor": 99.80, "spiral": 99.27}   # mean of the five ReLU networks (check)
rows, checks = [], []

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


def window(t):
    """The plane shown for task t: the grid of the maps for the spirals; a square around the test points for d."""
    if t == "spiral":
        return (float(mz["spiral_x"][0]), float(mz["spiral_x"][-1]), float(mz["spiral_y"][0]), float(mz["spiral_y"][-1]))
    p = mz[f"{t}_test_points"]
    lo, hi = p.min(0), p.max(0)
    c_, h_ = 0.5 * (lo + hi), 0.5 * float((hi - lo).max()) * 1.10
    return (c_[0] - h_, c_[0] + h_, c_[1] - h_, c_[1] + h_)


def readout_grid(t, n=200):
    x0, x1, y0, y1 = window(t)
    xx = np.linspace(x0, x1, n)
    yy = np.linspace(y0, y1, int(round(n * (y1 - y0) / (x1 - x0))))
    XX, YY = np.meshgrid(xx, yy)
    parts_, const_ = readout(t, light(t, np.c_[XX.ravel(), YY.ravel()]))
    return xx, yy, (parts_.sum(1) + const_).reshape(XX.shape)


# ------------------------------------------------------------------ layout (mm): one grid
t = "spiral"
gx, gy = mz["spiral_x"], mz["spiral_y"]
asp = float(gy[-1] - gy[0]) / float(gx[-1] - gx[0])
X0, X1 = 3.2, W_MM - 0.6                                  # left and right edges of the drawing
TB, TCAP = 3.4, 2.6                                       # band for the panel letters, letter baseline below its top
TN = 3.8                                                  # band over the maps of rows 1 and 2: letters and task names
ZLAB = 17.0                                               # a, left: the column of names beside the enlarged neuron
G1 = 6.5                                                  # gap between the three maps of row 1
WA = (X1 - X0 - ZLAB - 2 * G1) / 3                        # width of each map of row 1
H1 = WA * asp
UB = 10.0                                                 # under row 1: colour keys and the key of the edges
RG = 2.6
H2 = 33.0                                                 # row 2: c and the square maps of d
GD = 3.0
XD0 = X1 - 3 * H2 - 2 * GD                                # left edge of d
BXL = 12.0                                                # left edge of c (its labels sit left of it)
CW = XD0 - 9.5 - BXL
BOT2 = 8.4                                                # under c: tick labels and axis title
H3 = 29.0                                                 # row 3: the four plots of e
BOT3 = 8.6
H_MM = TN + H1 + UB + RG + TN + H2 + BOT2 + RG + TN + H3 + BOT3
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
y1t = H_MM - TN                                           # top of the maps of row 1
y1b = y1t - H1
y2t = y1b - UB - RG - TN                                  # top of c and of the maps of d
y2b = y2t - H2
y3t = y2b - BOT2 - RG - TN                                # top of the plots of e (task names above them)
y3b = y3t - H3
OV = axes_mm(fig, 0, 0, W_MM, H_MM)                       # keys, arrows and names (mm)
OV.set_xlim(0, W_MM); OV.set_ylim(0, H_MM); OV.set_xticks([]); OV.set_yticks([]); OV.axis("off"); OV.set_zorder(40)


def title(x, base, s):                                    # bold panel letter only
    fig.text(x / W_MM, base / H_MM, s, fontsize=8, fontweight="bold", ha="left", va="baseline")


def frame(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(HAIR); sp.set_color("0.25")


def draw_map(ax, tk, every=1, size=1.3, linear=True):
    """Readout of the network over the plane (orange: orange class, purple: purple class), its zero line, the linear model's
    boundary (dashed) and the test points. Returns the test accuracy of the seed-0 network without read noise."""
    xx, yy, S = readout_grid(tk)
    lev = np.linspace(-RLIM, RLIM, 97)                    # 0.21 readout units per band
    cs = ax.contourf(xx, yy, np.clip(S, -RLIM + 1e-6, RLIM - 1e-6), levels=lev, cmap=READ_CM, antialiased=False, zorder=0)
    cs.set_edgecolor("face"); cs.set_linewidth(0.12)
    ax.contour(xx, yy, S, levels=[0.0], colors=["k"], linewidths=0.8, zorder=2)
    if linear:
        ax.contour(mz[f"{tk}_x"], mz[f"{tk}_y"], mz[f"{tk}_linear"], levels=[0.5], colors=["#111111"], linewidths=0.6,
                   linestyles=[DASH], zorder=2.5)
    pts, lab = mz[f"{tk}_test_points"][::every], mz[f"{tk}_test_labels"][::every]
    ax.scatter(pts[lab == 1, 0], pts[lab == 1, 1], s=size, c=PT1, edgecolors="white", linewidths=0.22, zorder=3)
    ax.scatter(pts[lab == 0, 0], pts[lab == 0, 1], s=size, c=PT0, edgecolors="white", linewidths=0.22, zorder=3)
    ax.set_xlim(xx[0], xx[-1]); ax.set_ylim(yy[0], yy[-1])
    frame(ax)
    p_, c_ = readout(tk, light(tk, mz[f"{tk}_test_points"]))
    return float(np.mean(((p_.sum(1) + c_) > 0) == (mz[f"{tk}_test_labels"] == 1)))


def acc_label(x_right, base, tk):
    """Test accuracy with read noise (mean of five networks), above the map at its right edge (mm)."""
    acc = float(sw[(sw.dataset == tk) & (sw.swing_deg == 1.0)].iloc[0]["tir"])
    OV.text(x_right, base, f"{acc:.1f}%", fontsize=6.5, ha="right", va="baseline")
    return acc


def hkey(xc, y0, w, cmap, lo, hi, ticks=(), labels=(), left=None, right=None, name=None):
    """A small horizontal colour key centred at xc (mm); words at its ends, its name under it."""
    kax = axes_mm(fig, xc - w / 2, y0, w, 1.4)
    vv = np.linspace(lo, hi, 161)
    kax.pcolormesh(vv, [0, 1], (0.5 * (vv[:-1] + vv[1:]))[None, :], cmap=cmap, vmin=lo, vmax=hi, shading="flat",
                   edgecolors="face", linewidth=0.1)
    kax.set_xlim(lo, hi); kax.set_ylim(0, 1); kax.set_yticks([])
    kax.set_xticks(list(ticks)); kax.set_xticklabels(list(labels))
    kax.tick_params(axis="x", direction="out", length=1.4, width=0.5, labelsize=6, pad=0.8)
    for sp in kax.spines.values():
        sp.set_linewidth(HAIR)
    kax.open_frame = True
    if left:
        OV.text(xc - w / 2 - 1.4, y0 + 0.7, left, fontsize=6, ha="right", va="center")
    if right:
        OV.text(xc + w / 2 + 1.4, y0 + 0.7, right, fontsize=6, ha="left", va="center")
    if name:
        OV.text(xc, y0 - (4.4 if len(ticks) else 1.2), name, fontsize=6, ha="center", va="top")


# ================================================================== a, left: one neuron enlarged
XA1 = X0 + ZLAB                                           # left edge of the enlarged neuron
XA2 = XA1 + WA + G1                                       # left edge of the 64 edges
XB = XA2 + WA + G1                                        # left edge of b
xt, lt = mz["spiral_test_points"], mz["spiral_test_labels"]
Lt = light(t, xt)
LMAX = 0.50                                              # top of the colour key of a, set from the light in the window
KEY_T = [0, 35, 70] if LMAX >= 0.695 else [0, 25, 50] if abs(LMAX - 0.5) < 1e-6 else [0, 30, 60]
LEV = np.linspace(0.0, LMAX, int(round(LMAX / 0.005)) + 1)   # 0.5 % steps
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


def edge_on_box(n, rect, u_mm):
    """Where the critical angle of neuron n crosses the box: its two points (mm), or None."""
    cross = []
    for i in range(4):
        P, Q = rect[i], rect[(i + 1) % 4]
        uP, uQ = u_mm(P), u_mm(Q)
        if (uP - UC) * (uQ - UC) < 0:
            cross.append(P + (UC - uP) / (uQ - uP) * (Q - P))
    return cross if len(cross) == 2 else None


# the neuron enlarged: of the neurons whose edge crosses the left side of the plane in its middle third (the names of the two
# sides sit there) and that pass light on 30-70 % of the test points, the one with the largest readout weight (it matters for b)
dw = par(t, "out_w")[1] - par(t, "out_w")[0]
corners_raw = np.array([[gx[0], gy[0]], [gx[-1], gy[0]], [gx[-1], gy[-1]], [gx[0], gy[-1]]])
cand = []
for n in range(64):
    ub, ut = beam_angle(t, np.array([[gx[0], gy[0]], [gx[0], gy[-1]]]))[:, n]
    lit_share = float((Lt[:, n] > 0.02).mean())
    if (ub - UC) * (ut - UC) < 0:
        f_e = (UC - ub) / (ut - ub)                       # where the edge meets the left side, from the bottom (0) to the top (1)
        if 0.3 < f_e < 0.7 and 0.25 < lit_share < 0.75:
            cand.append((abs(dw[n]), n))
NZ = max(cand)[1]
axz = axes_mm(fig, XA1, y1b, WA, H1)
axz.set_xlim(XA1, XA1 + WA); axz.set_ylim(y1b, y1t); axz.set_xticks([]); axz.set_yticks([]); axz.axis("off")
u_mm, rect = draw_tile(axz, NZ, XA1, y1b, WA, H1, hair_lw=0.5)
cr = edge_on_box(NZ, rect, u_mm)
axz.plot([cr[0][0], cr[1][0]], [cr[0][1], cr[1][1]], color="white", lw=0.9, ls=(0, (2.4, 1.4)), zorder=5,
         path_effects=[pe.Stroke(linewidth=1.6, foreground="#03060D"), pe.Normal()])
axz.add_patch(Rectangle((XA1, y1b), WA, H1, fill=False, ec="0.25", lw=HAIR, zorder=6))
# names of the two sides and of the edge, left of the map
left_pt = [p for p in cr if abs(p[0] - XA1) < 1e-6]
ye = float(left_pt[0][1]) if left_pt else y1b + 0.5 * H1
OV.plot([XA1 - 1.3, XA1], [ye, ye], color="k", lw=0.45, zorder=5)
xl_ = XA1 - 1.6
OV.text(xl_, ye, "Critical angle", fontsize=LS, ha="right", va="center")
bright_up = u_mm((XA1, y1t)) > u_mm((XA1, y1b))
lab_up, lab_dn = ("Light passed", "Total internal\nreflection") if bright_up else ("Total internal\nreflection", "Light passed")
OV.text(xl_, 0.5 * (ye + y1t) + 0.4, lab_up, fontsize=LS, ha="right", va="center", linespacing=1.05)
OV.text(xl_, 0.5 * (y1b + ye) - 0.4, lab_dn, fontsize=LS, ha="right", va="center", linespacing=1.05)
hkey(XA1 + WA / 2, y1b - 3.0, 24.0, LIGHT_CM, 0, 100 * LMAX, KEY_T, [f"{v:g}" for v in KEY_T], name="Light passed (%)")
_corners = np.array([[gx[0], gy[0]], [gx[0], gy[-1]], [gx[-1], gy[0]], [gx[-1], gy[-1]]])
print("a: light of neuron", int(NZ), "over the drawn window: max", round(100 * float(light(t, _corners)[:, NZ].max()), 1),
      "%, over the test points: max", round(100 * float(Lt[:, NZ].max()), 1), "% | colour key to", round(100 * LMAX), "%")
rows.append(dict(panel="a (one neuron)", neuron=int(NZ), readout_weight=round(float(dw[NZ]), 4),
                 share_of_test_points_lit=round(float((Lt[:, NZ] > 0.02).mean()), 4)))
title(0.5, y1t + TN - TCAP, "a")

# ================================================================== a, right: the 64 edges on one plane
axe64 = axes_mm(fig, XA2, y1b, WA, H1)
axe64.set_xlim(XA2, XA2 + WA); axe64.set_ylim(y1b, y1t); axe64.set_xticks([]); axe64.set_yticks([]); axe64.axis("off")
rect2 = [np.array(p, float) for p in ((XA2, y1b), (XA2 + WA, y1b), (XA2 + WA, y1t), (XA2, y1t))]
sx2, sy2 = plane_mm(XA2, y1b, WA, H1)
WMAX = float(np.abs(dw).max())
n_drawn = 0
for n in np.argsort(np.abs(dw)):                          # the strongest on top
    u_c = beam_angle(t, corners_raw)[:, n]
    um = lambda p, u_c=u_c: u_c[0] + (u_c[1] - u_c[0]) / WA * (p[0] - XA2) + (u_c[3] - u_c[0]) / H1 * (p[1] - y1b)
    ce = edge_on_box(n, rect2, um)
    if ce is None:
        rows.append(dict(panel="a (64 edges)", neuron=int(n), edge_in_plane=False, readout_weight=round(float(dw[n]), 4)))
        continue
    n_drawn += 1
    w_ = 0.25 + 1.05 * abs(dw[n]) / WMAX
    axe64.plot([ce[0][0], ce[1][0]], [ce[0][1], ce[1][1]], color=CL1 if dw[n] > 0 else CL0, lw=w_,
               alpha=0.35 + 0.6 * abs(dw[n]) / WMAX, zorder=2, solid_capstyle="butt")
    rows.append(dict(panel="a (64 edges)", neuron=int(n), edge_in_plane=True, readout_weight=round(float(dw[n]), 4),
                     x1_a=round(float((ce[0][0] - XA2) / WA * (gx[-1] - gx[0]) + gx[0]), 4),
                     x2_a=round(float((ce[0][1] - y1b) / H1 * (gy[-1] - gy[0]) + gy[0]), 4),
                     x1_b=round(float((ce[1][0] - XA2) / WA * (gx[-1] - gx[0]) + gx[0]), 4),
                     x2_b=round(float((ce[1][1] - y1b) / H1 * (gy[-1] - gy[0]) + gy[0]), 4)))
u_c = beam_angle(t, corners_raw)[:, NZ]
umz = lambda p: u_c[0] + (u_c[1] - u_c[0]) / WA * (p[0] - XA2) + (u_c[3] - u_c[0]) / H1 * (p[1] - y1b)
cz = edge_on_box(NZ, rect2, umz)
axe64.plot([cz[0][0], cz[1][0]], [cz[0][1], cz[1][1]], color="k", lw=0.9, ls=(0, (2.4, 1.4)), zorder=4)
for seg in bnd_lines:
    if len(seg) > 20:
        axe64.plot(sx2(seg[:, 0]), sy2(seg[:, 1]), color="k", lw=1.1, zorder=3, solid_capstyle="round",
                   path_effects=[pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()])
axe64.add_patch(Rectangle((XA2, y1b), WA, H1, fill=False, ec="0.25", lw=HAIR, zorder=6))
# the plane: x1 to the right, x2 up, at the lower left of the 64 edges
O_ = (XA2 - 2.8, y1b - 2.6)
for (dx, dy), nm, (tx_, ty_, ha, va) in (((4.6, 0.0), r"$\mathit{x}_{1}$", (O_[0] + 5.0, O_[1], "left", "center")),
                                         ((0.0, 4.2), r"$\mathit{x}_{2}$", (O_[0] - 0.9, O_[1] + 3.8, "right", "center"))):
    OV.add_patch(FancyArrowPatch(O_, (O_[0] + dx, O_[1] + dy), arrowstyle="-|>,head_length=1.1,head_width=0.65",
                                 mutation_scale=1.0, lw=0.55, color="k", shrinkA=0, shrinkB=0))
    OV.text(tx_, ty_, nm, fontsize=LS, ha=ha, va=va)
# key of the edges, under the map
KY = y1b - 3.0 + 0.7
kx = XA2 + 9.5
for k_, (col_, lw_, ls_, txt_) in enumerate(((CL1, 1.0, "-", "Neuron pushing to orange"), (CL0, 1.0, "-", "Neuron pushing to purple"))):
    yk_ = KY - k_ * 2.9
    OV.plot([kx, kx + 4.2], [yk_, yk_], color=col_, lw=lw_, ls=ls_, solid_capstyle="butt")
    OV.text(kx + 5.4, yk_, txt_, fontsize=6, ha="left", va="center")
yk_ = KY - 2 * 2.9
OV.plot([kx, kx + 4.2], [yk_, yk_], color="k", lw=1.1, solid_capstyle="butt")
OV.text(kx + 5.4, yk_, "Decision boundary", fontsize=6, ha="left", va="center")

# ================================================================== b: the readout over the plane, with the cut of c
axb = axes_mm(fig, XB, y1b, WA, H1)
nf_acc = {t: draw_map(axb, t, size=1.3, linear=False)}
CUT = (float(xt[:, 0].min()), float(xt[:, 0].max()))      # the cut x2 = 0, over the extent of the test points
halo = [pe.Stroke(linewidth=1.9, foreground="k"), pe.Normal()]
axb.plot(CUT, [0, 0], color="white", lw=1.0, zorder=4, solid_capstyle="butt", path_effects=halo)
for xe in CUT:                                            # end marks of the cut
    axb.plot([xe, xe], [-0.05, 0.05], color="white", lw=1.0, zorder=4, solid_capstyle="butt", path_effects=halo)
acc_b = acc_label(XB + WA, y1t + 1.3, t)
OV.text(XB + WA / 2, y1t + 1.3, "Two spirals", fontsize=7, ha="center", va="baseline")
rows.append(dict(panel="b", dataset="Two spirals", model="Micromirror neurons (swing 1°)", mean=acc_b, n=5))
title(XB - 4.2, y1t + TN - TCAP, "b")
hkey(XB + WA / 2, y1b - 3.0, 20.0, READ_CM, -RLIM, RLIM, [-10, 0, 10], ["−10", "0", "10"], left="Purple class",
     right="Orange class", name="Readout (weighted sum)")

# ================================================================== c: the readout along the cut x2 = 0
axc = axes_mm(fig, BXL, y2b, CW, H2)
xl = np.linspace(CUT[0], CUT[1], 900)
parts, const = readout(t, light(t, np.c_[xl, np.zeros_like(xl)]))
total = parts.sum(1) + const
big = np.argsort(-np.abs(parts).max(0))
SHOW = [int(j) for j in big if dw[j] > 0][:3] + [int(j) for j in big if dw[j] < 0][:3]
for j in SHOW:
    axc.plot(xl, parts[:, j], color=CL1 if dw[j] > 0 else CL0, lw=0.7, zorder=2)
axc.fill_between(xl, 0, total, where=total > 0, interpolate=True, color=FILL1, lw=0, zorder=1)
axc.fill_between(xl, 0, total, where=total < 0, interpolate=True, color=FILL0, lw=0, zorder=1)
axc.plot(xl, total, color="k", lw=1.1, zorder=4)
axc.axhline(0.0, color="0.3", lw=0.6, ls=REF_LS, zorder=3)
CLIM = 10.0
axc.set_xlim(gx[0], gx[-1]); axc.set_ylim(-CLIM, CLIM + 4.0)          # room for the key above every line
axc.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0]); axc.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
axc.set_yticks([-5, 0, 5]); axc.set_yticklabels(["−5", "0", "5"])
axc.set_xlabel(r"$\mathit{x}_{1}$ along the white line in b ($\mathit{x}_{2}$ = 0)", labelpad=1.0)
axc.set_ylabel("Readout", labelpad=1.5)
h1, = axc.plot([], [], color="k", lw=1.1, label="Sum of 64")
h2, = axc.plot([], [], color=CL1, lw=0.7, label="To orange")
h3, = axc.plot([], [], color=CL0, lw=0.7, label="To purple")
axc.legend(handles=[h1, h2, h3], loc="upper center", frameon=False, fontsize=6, handlelength=1.4, borderaxespad=0.3, ncol=3,
           columnspacing=0.9, handletextpad=0.4)
for k in range(0, len(xl), 9):
    rows.append(dict(panel="c", x1=round(float(xl[k]), 4), readout_sum=round(float(total[k]), 4),
                     **{f"neuron_{j}": round(float(parts[k, j]), 4) for j in SHOW}))
crossings = xl[:-1][np.diff(np.sign(total)) != 0]
title(0.5, y2t + TN - TCAP, "c")

# ================================================================== d: three other tasks, one size
for i, (tk, tname) in enumerate(TASKS[:3]):
    x_ = XD0 + i * (H2 + GD)
    ax = axes_mm(fig, x_, y2b, H2, H2)
    nf_acc[tk] = draw_map(ax, tk, every=2, size=1.1)
    acc = acc_label(x_ + H2, y2t + 1.3, tk)
    OV.text(x_ + H2 / 2, y2t + 1.3, tname, fontsize=7, ha="center", va="baseline")
    rows.append(dict(panel="d", dataset=tname, model="Micromirror neurons (swing 1°)", mean=acc, n=5, window=str(np.round(window(tk), 3))))
title(XD0 - 4.2, y2t + TN - TCAP, "d")
# key of the two boundaries, on one line in the empty band under the three maps
hl = [Line2D([], [], color="k", lw=0.8), Line2D([], [], color="#111111", lw=0.6, ls=DASH)]
OV.legend(hl, ["Micromirror neurons", "Linear model"], loc="center", bbox_to_anchor=(XD0 + 1.5 * H2 + GD, y2b - 3.0),
          bbox_transform=OV.transData, ncol=2, frameon=False, fontsize=6, handlelength=1.8, handletextpad=0.4,
          columnspacing=1.6, borderaxespad=0.0, borderpad=0.0)

# ================================================================== e: test accuracy against the swing, one plot per task
EX0 = 15.0
GE = 3.0
EW = (X1 - EX0 - 3 * GE) / 4
SWINGS = [1.0, 3.0, 10.0, 30.0]
YLIM_E = (93.5, 100.6)
for i, (tk, tname) in enumerate(TASKS):
    ax = axes_mm(fig, EX0 + i * (EW + GE), y3b, EW, H3)
    sub = sw[sw.dataset == tk].set_index("swing_deg").loc[SWINGS]
    m_, s_ = sub["tir"].values, sub["tir_sd"].values
    _r = REF_TABLE[(REF_TABLE.part == "A") & (REF_TABLE.dataset == tk) & (REF_TABLE.kind == "relu")]
    _r = _r[_r.lr == _r.groupby("lr").size().idxmax()]                 # the five networks at the chosen learning rate
    assert len(_r) == 5
    relu_ = float(_r.test_acc.mean())                                   # the digital network used throughout the paper
    checks.append((tk, "relu (n = 5)", round(relu_, 2), REFS_CHECK[tk]))
    ax.fill_between(SWINGS, m_ - s_, np.minimum(m_ + s_, 100.0), color=C["tint"], alpha=0.75, lw=0, zorder=1)
    ax.axhline(relu_, color="k", lw=0.7, ls=REF_LS, zorder=2)
    ax.plot(SWINGS, m_, color=C["tir"], lw=1.1, marker="o", ms=3.4, mfc=C["tir"], mec="k", mew=0.4, zorder=4)
    for s1 in SWINGS:
        vv_ = seeds[(seeds.dataset == tk) & (seeds.setting == f"tir swing {s1:g}")].sort_values("seed").test_acc.values
        checks.append((tk, s1, round(float(np.mean(vv_)), 2), float(sub.loc[s1, "tir"])))
        rows += [dict(panel="e", dataset=tname, swing_deg=s1, seed=i_, test_acc=a_) for i_, a_ in enumerate(vv_)]
    rows += [dict(panel="e", dataset=tname, swing_deg=s1, mean=float(sub.loc[s1, "tir"]), sd=float(sub.loc[s1, "tir_sd"]), n=5)
             for s1 in SWINGS]
    rows.append(dict(panel="e", dataset=tname, model="Digital network (ReLU), no noise", mean=relu_))
    ax.set_xscale("log"); ax.set_xlim(0.75, 40)
    ax.set_xticks(SWINGS); ax.set_xticklabels([f"{s1:g}" for s1 in SWINGS]); ax.minorticks_off()
    ax.set_ylim(*YLIM_E); ax.set_yticks([94, 96, 98, 100])
    if i == 0:
        ax.set_ylabel("Test accuracy (%)", labelpad=1.5)
    else:
        ax.set_yticklabels([])
    OV.text(EX0 + i * (EW + GE) + EW / 2, y3t + 1.3, tname, fontsize=7, ha="center", va="baseline")
    if i == 3:
        hl = [Line2D([], [], color=C["tir"], lw=1.1, marker="o", ms=3.4, mfc=C["tir"], mec="k", mew=0.4),
              Line2D([], [], color="k", lw=0.7, ls=REF_LS)]
        ax.legend(hl, ["Micromirror neurons", "Digital network (ReLU)"], loc="lower right", frameon=False, fontsize=6,
                  handlelength=1.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3)
fig.text((EX0 + (4 * EW + 3 * GE) / 2) / W_MM, (y3b - 6.0) / H_MM, "Swing of the read beam (°)", fontsize=7, ha="center",
         va="top")
title(0.5, y3t + TN - TCAP, "e")

# ================================================================== data and checks
pd.DataFrame(rows).to_csv("fig2_data.csv", index=False)
problems = save(fig, "fig2")
problems += ink_overlaps(fig)
bad = [c_ for c_ in checks if abs(c_[2] - c_[3]) > 0.011]
print("a: one neuron", int(NZ), "| edges that cross the plane:", n_drawn, "of 64 | maps of row 1", round(WA, 1), "x", round(H1, 1), "mm")
print("c: sign changes of the readout along x2 = 0 at x1 =", np.round(crossings, 3), "| readout range",
      round(float(total.min()), 2), round(float(total.max()), 2), "| neurons shown", SHOW)
print("test accuracy of the seed-0 networks without read noise (sign of the readout):", {k: round(100 * v, 2) for k, v in nf_acc.items()})
print("seed means against the summary:", "all match" if not bad else bad)
print("figure", W_MM, "x", round(H_MM, 1), "mm")
print("problems:", problems)
