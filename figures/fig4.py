"""Fig. 4 | Cascadability of micromirror neurons.

a, an eight-layer network (rendering in illustrations/, shaded by example_cascade_layers.npz). b, light passed
against light received, with the read light of cascade_light.csv. c, the light of every layer for one ankle
boot and the class scores (ankle_boot_*.csv). d, signal-to-noise ratio of every layer (cascades_layers.csv).
e,f, test accuracy against the number of layers for micromirror networks (cascades_networks.csv), digital
networks and the straightened control (cascades_without_light_limit_*.csv, straightened_summary.csv,
images_100_epochs_networks.csv) and the linear model (references_and_jitter_check.csv).
Writes fig4.svg (text as text), fig4.pdf, fig4.png and the source data fig4_data.csv to output/.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, Patch
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, ART = os.path.join(HERE, "..", "data"), os.path.join(HERE, "illustrations")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the figure and its source data are written here
from style import plt, MM, REF_LS, axes_mm, save                                   # noqa: E402
from palette import C, MARK, tir_curve, at, UC, FWHM                                     # noqa: E402
from layout_check import ink_overlaps                                                       # noqa: E402

W_MM = 180.0
LS = 6.5
HAIR = 0.4
GREEN, BLUE = "#2E9D63", "#3C7DC4"                        # signal light and read light, as in Figures 1-3
FIELD_CM = LinearSegmentedColormap.from_list("field", ["#03060D", "#0B1F3F", "#1F4E8C", "#3C7DC4", "#9CC3EA", "#FFFFFF"])
#                                                          light passed: the light map of Figure 1d (black: no light)
SIG_CM = LinearSegmentedColormap.from_list("signal", ["#030604", "#0E2A1A", GREEN, "#9FE0B8", "#F2FFF6"])   # as in Figure 3a
CHIP_EDGE, PLATE_SIDE, PLATE_TOP, DET_BACK = "#14181c", "#5d6670", "#7b848e", "#3a4048"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
DEPTHS = [1, 2, 4, 8]
TASKS = [("fashion", "Clothing (Fashion-MNIST)", "Clothing"), ("cifar10", "Natural images (CIFAR-10)", "Natural images")]
SER = [("tir", "Micromirror neurons (swing 3°)"), ("straight", "Linear response (control)"), ("relu", "Digital network (ReLU)")]
s_nolim, d_nolim = pd.read_csv(os.path.join(DATA, "cascades_without_light_limit_summary.csv")), pd.read_csv(os.path.join(DATA, "cascades_without_light_limit_networks.csv"))
s_str, d_str = pd.read_csv(os.path.join(DATA, "straightened_summary.csv")), pd.read_csv(os.path.join(DATA, "images_100_epochs_networks.csv"))
d_cas = pd.read_csv(os.path.join(DATA, "cascades_networks.csv"))                    # micromirror networks with read beams of 6.8 mW (e, f)
lay_cas = pd.read_csv(os.path.join(DATA, "cascades_layers.csv"))                 # per-layer signal-to-noise ratio, mean of five networks (d)
F4C = pd.read_csv(os.path.join(DATA, "ankle_boot_through_cascade.csv"))              # seed 0, eight layers: light passed for the boot (c)
F4S = pd.read_csv(os.path.join(DATA, "ankle_boot_scores.csv"))             # its class scores for the boot (c)
REF_TABLE = pd.read_csv(os.path.join(DATA, "references_and_jitter_check.csv"))                    # the linear model drawn as a level line in e, f
LIN_LS = (0, (3.2, 1.2, 1.0, 1.2))                         # dash-dot, as the linear model of Figure 5c
EXAMPLE = np.load(os.path.join(DATA, "example_cascade_layers.npz"))
EXAMPLE_NET = np.load(os.path.join(DATA, "example_cascade.npz"))
ex = np.load(os.path.join(DATA, "task_examples.npz"))
rows, checks = [], []

# ------------------------------------------------------------------ grid (mm)
X_LEFT, X_RIGHT = 3.2, W_MM - 0.6
TB, TGAP = 3.4, 1.6                                       # letter band; letters this far above their plot
BM, HP = 8.6, 36.0                                        # plots of row 3: x titles, height
HP1 = 42.0                                                # row 1: a and b
KX, KY, TH_PLATE = 0.60, 0.25, 0.9                         # plates of the layer drawings
SM = 13.2                                                 # c: the input image and the eight maps of the layers
GM = 3.6                                                  # gap between two maps, which carries a small arrow
LABH = 3.6                                                # names above the maps
RAILB = 9.6                                               # under the maps: the read light and the mean light of each layer
GG = 14.6
GW = (X_RIGHT - 15.0 - 2 * GG) / 3                         # rows 1 and 3: plots on one column grid
XG = [15.0 + k * (GW + GG) for k in range(3)]
Y3 = BM                                                   # bottom of d, e, f
YP = Y3 + HP + TB + 3.6 + RAILB                           # bottom of the maps of c
Y1 = YP + SM + LABH + TB + 1.4 + BM                       # bottom of b (row 1)
H_MM = Y1 + HP1 + TB + 0.8
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
OV = axes_mm(fig, 0, 0, W_MM, H_MM)
OV.set_xlim(0, W_MM); OV.set_ylim(0, H_MM); OV.set_xticks([]); OV.set_yticks([]); OV.axis("off")
NL = 8                                                    # layers


def ink_w(s, size=6, weight="normal"):                    # width of the ink of a text (mm)
    return TextPath((0, 0), s, size=size, prop=FontProperties(weight=weight)).get_extents().width * 25.4 / 72


def title(x, base, s):                                    # bold panel letter only: the panels carry no titles
    fig.text(x / W_MM, base / H_MM, s, fontsize=8, fontweight="bold", ha="left", va="baseline")


_TA = None                                                # drawing of a -> its rendering, while a is drawn


def arrow(p0, p1, color, lw, head=(1.2, 0.7), z=5, alpha=1.0):
    if _TA is not None:
        p0, p1 = _TA(np.asarray([p0], float))[0], _TA(np.asarray([p1], float))[0]
    OV.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle=f"-|>,head_length={head[0]},head_width={head[1]}",
                                 mutation_scale=1.0, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z, capstyle="butt",
                                 joinstyle="miter", alpha=alpha))


def plate_pt(x0, y0, w, h, uu, vv):
    return np.array([x0 + uu * w * KX, y0 + vv * h + uu * w * KY])


def plate(x0, y0, w, h, colours, n, gap=0.0, back=DET_BACK, z=3):
    """A plate of n x n cells (row 0 at the top), seen at an angle, as in Figure 3a. Returns the centres of the cells."""
    corners = [plate_pt(x0, y0, w, h, a, b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    side = [corners[1], corners[2], corners[2] + (TH_PLATE, 0), corners[1] + (TH_PLATE, 0)]
    top = [corners[3], corners[2], corners[2] + (TH_PLATE, 0), corners[3] + (TH_PLATE, 0)]
    OV.add_patch(Polygon(side, closed=True, fc=PLATE_SIDE, ec=CHIP_EDGE, lw=0.3, zorder=z - 0.2))
    OV.add_patch(Polygon(top, closed=True, fc=PLATE_TOP, ec=CHIP_EDGE, lw=0.3, zorder=z - 0.2))
    OV.add_patch(Polygon(corners, closed=True, fc=back, ec=CHIP_EDGE, lw=0.45, zorder=z - 0.1))
    polys, cols, centres = [], [], np.zeros((n, n, 2))
    for r in range(n):
        for c in range(n):
            u0, u1 = (c + gap) / n, (c + 1 - gap) / n
            v0, v1 = 1 - (r + 1 - gap) / n, 1 - (r + gap) / n
            polys.append([plate_pt(x0, y0, w, h, a, b) for a, b in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])
            cols.append(colours[r, c])
            centres[r, c] = plate_pt(x0, y0, w, h, (c + 0.5) / n, 1 - (r + 0.5) / n)
    OV.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=cols if gap == 0 else "none",
                                     linewidths=0.12 if gap == 0 else 0, zorder=z))
    return centres


# ================================================================== a: two layers in a cascade, drawn by their light
# Three neurons per layer, side view, each prism traced as in Figure 1d and turned a quarter turn. A mirror whose neuron passes
# light is drawn tilted 5 deg (exaggerated); the mirror of a neuron that passes none is drawn at rest. Every beam is shaded by
# its light, as in Figure 3a: the read beams in full; at the long face, the light passed and the light reflected by their
# shares of the read beam, for three neurons each of layers 3, 4 and 5 of the network of c with the image of c. Fixed
# fan-out optics send the light passed by every neuron to every mirror of the next layer, each beam landing at its own place
# (its weight); the optics repeat between every two layers.
import ray_optics as no                                                              # noqa: E402

PRA = no.Prism(3.2, 4.0)
TRS = {t_: PRA.trace(t_, start_len=5.6, out_len=6.0, refl_len=1.5) for t_ in (0.0, 5.0)}
KA_, HLA, HTA = 2.1, 2.0, 0.22                            # mm per 10 um; half length and half thickness of a mirror (10 um)
_o = TRS[5.0]["out"]
D2A = np.asarray(_o[1]) - np.asarray(_o[0]); D2A = np.array([-D2A[1], D2A[0]]); D2A /= np.hypot(*D2A)
light = EXAMPLE["boot_light"]                                 # (8, 64): light passed, share of the read beam
LFULL = 0.70                                              # full shade at 70 % of the read beam (a, as in its rendering)


def shade(s_):                                            # share of the light -> line width (pt) and opacity
    s_ = float(np.clip(s_, 0.0, 1.0))                     # a wide range, so that the light of each beam shows
    return 0.25 + 1.05 * s_, 0.30 + 0.70 * s_


FADE_W, FADE_A = 0.6, 0.28                                # the paths not followed: thinner and paler (as Figure 5a)


def fd(w_, a_, hi):
    return (w_, a_) if hi else (FADE_W * w_, FADE_A * a_)


def tq(p, o):                                              # neuron frame (10 um) to the drawing (mm): a quarter turn
    return np.asarray(o, float) + np.array([-KA_ * p[1], KA_ * p[0]])


def line_(pts, color, lw, z=4, alpha=1.0, ls="-"):
    pts = np.asarray(pts, float)
    if _TA is not None:
        pts = _TA(pts)
    OV.add_line(Line2D(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=alpha, ls=ls, zorder=z, solid_capstyle="butt",
                       solid_joinstyle="round"))


def beam(p0, p1, color, lw, z=4.5, alpha=1.0):            # a beam ending in a small arrowhead
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = (p1 - p0) / np.hypot(*(p1 - p0)); hd = (0.95 + 0.3 * lw, 0.5 + 0.25 * lw)
    line_([p0, p1 - (hd[0] - 0.05) * v], color, lw, z=z, alpha=alpha)
    arrow(p1 - (hd[0] + 0.15) * v, p1, color, lw, head=hd, z=z + 0.1, alpha=alpha)


def pick(k, targets):                                     # neurons of layer k (0-based) whose light is nearest the targets
    used, out = set(), []
    for t_ in targets:
        j = min((j for j in range(light.shape[1]) if j not in used), key=lambda j: abs(light[k][j] - t_))
        used.add(j); out.append(j)
    return out


def geom_a(o, tilt=5.0):                                  # points of one neuron of a, mirror centre at o (no drawing)
    tr = TRS[tilt]
    return dict(S=tq(tr["incoming"][0], o), P2=tq(tr["inside"][1], o), A=tq(PRA.A, o), R=[tq(q, o) for q in tr["reflected"]])


def neuron_a(o, lp, hi=True):
    tilt = 5.0 if lp > 0.005 else 0.0
    tr = TRS[tilt]
    ta = np.radians(tilt)
    ua, na = np.array([np.cos(ta), np.sin(ta)]), np.array([-np.sin(ta), np.cos(ta)])
    slab = [tq(a * HLA * ua + b * HTA * na, o) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    A, B, Cc = (tq(q, o) for q in (PRA.A, PRA.B, PRA.C))
    A_SCENE["mirrors"].append(dict(c=[float(o[0]), float(o[1])], ang=float(90.0 + tilt), len=float(2 * HLA * KA_),
                                   th=float(2 * HTA * KA_)))
    A_SCENE["prisms"].append(dict(pts=[[float(q[0]), float(q[1])] for q in (A, B, Cc)], depth=DEPTH_A))
    if not RENDER_A:
        OV.add_patch(Polygon(slab, closed=True, fc="#a7b1bb", ec="#7c8792", lw=0.3, zorder=5))
        OV.add_patch(Polygon([A, B, Cc], closed=True, fc="#F2F6FA", ec="#AFBDCB", lw=0.4, zorder=3))
        line_([A, Cc], "#7F98B0", 0.6, z=3.5)             # the long face: the threshold
    S, back = tq(tr["incoming"][0], o), tq(-HTA * na, o)
    P1, P2 = tq(tr["inside"][0], o), tq(tr["inside"][1], o)
    w_, a_ = fd(*shade(1.0), hi)                            # the read beam, in full (paler where the path is not followed)
    line_([S, back, P1, P2], BLUE, w_, z=4.5 if hi else 4.2, alpha=a_)
    m = S + 0.5 * (back - S); v = (back - S) / np.hypot(*(back - S))
    arrow(m - 0.9 * v, m + 0.5 * v, BLUE, w_, head=(1.1, 0.62), z=4.6 if hi else 4.25, alpha=a_)
    R = [tq(q, o) for q in tr["reflected"]]                # the light reflected at the long face leaves the network: not drawn
    rows.append(dict(panel="a", item="neuron", light_passed=round(float(lp), 4), tilt_drawn_deg=tilt,
                     light_reflected=round(float(tr["T_entry"] - lp), 4)))
    return dict(P2=P2, S=S, R=R, lp=lp, front=lambda s_: tq(s_ * ua + HTA * na, o))


DYN = 12.2                                                 # spacing of the three neurons of a layer (mm)
XM1, XFO, XM2 = 33.0, 59.5, 84.0                           # mirrors of layer k, fan-out optics, mirrors of layer k + 1
XFO0, XFO2 = XM1 - (XM2 - XFO), XM2 + (XFO - XM1)          # the same optics before layer k and after layer k + 1
LANDM = [[-1.3, 0.25, 1.45], [0.95, -1.5, 0.1], [-0.35, 1.25, -1.6]]   # landing place of source i on mirror j: LANDM[j][i]
KS = {"k-1": 2, "k": 3, "k+1": 4}                          # layers 3, 4 and 5 (0-based 2, 3, 4) of the network of c
SEL = {"k-1": pick(2, [0.36, 0.62, 0.06]), "k": pick(3, [0.30, 0.0, 0.68]), "k+1": pick(4, [0.62, 0.24, 0.0])}
LV = {key: [float(light[KS[key]][j]) for j in SEL[key]] for key in SEL}
# fit the drawing between the top of row 1 and the band of b's x titles, leaving room for one line of names above and below
_y = [0.0, -DYN, -2 * DYN]
_g = [geom_a((XM1, y_)) for y_ in _y]
_hits = [g["P2"] + (XFO - g["P2"][0]) / D2A[0] * D2A for g in _g]
_lo = min(min(g["S"][1], g["R"][-1][1]) for g in _g)
_hi = max(max(h[1] for h in _hits) + 2.2, max(g["A"][1] for g in _g))
A_TOP, A_BOT = Y1 + HP1 - 4.2, Y1 - BM + 4.6               # names above A_TOP and below A_BOT
YOFF = 0.5 * (A_TOP + A_BOT) - 0.5 * (_hi + _lo)
YN = [y_ + YOFF for y_ in _y]
HY = [h[1] + YOFF for h in _hits]                          # heights where the light passed by a layer meets its fan-out optics
FO_LO, FO_HI = min(HY) - 2.2, max(HY) + 2.2


def fanout_plate(x_):
    lines = list(np.arange(FO_LO + 0.5, FO_HI - 0.3, 0.7))
    A_SCENE["plates"].append(dict(x0=float(x_ - 0.6), x1=float(x_ + 0.6), y0=float(FO_LO), y1=float(FO_HI), depth=DEPTH_A,
                                  lines=[float(v) for v in lines]))
    if RENDER_A:
        return
    OV.add_patch(Rectangle((x_ - 0.6, FO_LO), 1.2, FO_HI - FO_LO, fc="#EDF0F3", ec="#9AA5B0", lw=0.4, zorder=5))
    for yy in lines:                                      # a fixed grating: fine lines across the plate
        line_([(x_ - 0.6, yy), (x_ + 0.6, yy)], "#C3CAD1", 0.2, z=5.1)


def ta_text(x, y, s, **kw):                               # a label of a, where the rendering puts its place
    if _TA is not None:
        x, y = _TA(np.asarray([[x, y]], float))[0]
    OV.text(x, y, s, **kw)


# the rendering of a (blend_layout3d.py, scene written below): the drawing plane seen slightly from the right and above
DEPTH_A = 8.4                                              # depth of prisms, mirrors and plates (mm, as long as a mirror)
A_SCENE = dict(prisms=[], mirrors=[], plates=[])
RENDER_A = os.path.exists(os.path.join(ART, "fig4a.png")) and os.path.exists(os.path.join(ART, "fig4a.json"))
FRAME_A = [float(X_LEFT - 1.0), float(A_BOT - 5.0), float(XFO2 + 0.6 + 6.2 + 1.0), float(A_TOP + 4.0)]
CAM_A = dict(target=[0.5 * (FRAME_A[0] + FRAME_A[2]), 0.5 * (FRAME_A[1] + FRAME_A[3])], el=8, az=8, dist=485.0, lens=135)
if RENDER_A:
    import json as _json
    _R = _json.load(open(os.path.join(ART, "fig4a.json")))
    _W, _H = _R["res"]
    _px = np.asarray(_R["frame_px"], float)                # frame corners (drawing mm) -> pixels: a homography
    _fr = np.asarray([[FRAME_A[0], FRAME_A[1]], [FRAME_A[2], FRAME_A[1]], [FRAME_A[2], FRAME_A[3]], [FRAME_A[0], FRAME_A[3]]])
    _M = []
    for (x_, y_), (u_, v_) in zip(_fr, _px):
        _M += [[x_, y_, 1, 0, 0, 0, -u_ * x_, -u_ * y_, -u_], [0, 0, 0, x_, y_, 1, -v_ * x_, -v_ * y_, -v_]]
    _Hm = np.linalg.svd(np.asarray(_M))[2][-1].reshape(3, 3)
    _sx = (FRAME_A[2] - FRAME_A[0]) / (_px[:, 0].max() - _px[:, 0].min())   # mm of the figure per pixel
    _RX0 = FRAME_A[0] - _px[:, 0].min() * _sx
    _RY1 = 0.5 * (FRAME_A[1] + FRAME_A[3]) + 0.5 * (_px[:, 1].min() + _px[:, 1].max()) * _sx   # top edge of the rendering
    _axa = axes_mm(fig, _RX0, _RY1 - _H * _sx, _W * _sx, _H * _sx)
    _axa.imshow(plt.imread(os.path.join(ART, "fig4a.png")), extent=(0, _W * _sx, 0, _H * _sx), interpolation="none", aspect="auto")
    _axa.set_xlim(0, _W * _sx); _axa.set_ylim(0, _H * _sx); _axa.set_xticks([]); _axa.set_yticks([]); _axa.axis("off")
    OV.set_zorder(_axa.get_zorder() + 1)

    def _TA(p):
        p = np.asarray(p, float)
        q = np.c_[p, np.ones(len(p))] @ _Hm.T
        u_, v_ = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
        return np.c_[_RX0 + u_ * _sx, _RY1 - v_ * _sx]


HI_K, HI_K1 = int(np.argmax(LV["k"])), int(np.argmax(LV["k+1"]))   # the path followed: the brightest neuron of each layer
L1 = [neuron_a((XM1, y_), lp, j == HI_K) for j, (y_, lp) in enumerate(zip(YN, LV["k"]))]
L2 = [neuron_a((XM2, y_), lp, j == HI_K1) for j, (y_, lp) in enumerate(zip(YN, LV["k+1"]))]
for x_ in (XFO0, XFO, XFO2):
    fanout_plate(x_)
# light passed by three neurons of layer k - 1 reaches the first optics, which send it to every mirror of layer k
for i_, lp in enumerate(LV["k-1"]):
    w_, a_ = shade(lp / LFULL)
    p1 = np.array([XFO0 - 0.6, HY[i_]])
    line_([p1 - D2A * (p1[0] - X_LEFT) / D2A[0], p1], BLUE, w_, z=4.4, alpha=a_)
    for j_, nb in enumerate(L1):
        ww, aa = fd(0.7 * w_, a_, j_ == HI_K)
        beam((XFO0 + 0.6, HY[i_]), nb["front"](LANDM[j_][i_]), BLUE, ww, z=4.4 if j_ == HI_K else 4.2, alpha=aa)
# light passed by layer k: to the fan-out optics, then to every mirror of layer k + 1
for i_, nb in enumerate(L1):
    if nb["lp"] > 0.005:
        hi_ = i_ == HI_K
        w_, a_ = shade(nb["lp"] / LFULL)
        ww, aa = fd(w_, a_, hi_)
        line_([nb["P2"], (XFO - 0.6, HY[i_])], BLUE, ww, z=4.5 if hi_ else 4.2, alpha=aa)
        for j_, nb2 in enumerate(L2):
            ww, aa = fd(0.7 * w_, a_, hi_)
            beam((XFO + 0.6, HY[i_]), nb2["front"](LANDM[j_][i_]), BLUE, ww, z=4.4 if hi_ else 4.2, alpha=aa)
# light passed by layer k + 1: to the next optics, which send it on to every mirror of layer k + 2 (beyond the panel)
for i_, nb in enumerate(L2):
    if nb["lp"] > 0.005:
        hi_ = i_ == HI_K1
        w_, a_ = shade(nb["lp"] / LFULL)
        ww, aa = fd(w_, a_, hi_)
        line_([nb["P2"], (XFO2 - 0.6, HY[i_])], BLUE, ww, z=4.5 if hi_ else 4.2, alpha=aa)
        for j_, nb2 in enumerate(L2):
            d_ = nb2["front"](LANDM[j_][i_]) - np.array([XFO + 0.6, HY[i_]]); d_ /= np.hypot(*d_)
            ww, aa = fd(0.7 * w_, a_, hi_)
            beam((XFO2 + 0.6, HY[i_]), np.array([XFO2 + 0.6, HY[i_]]) + 6.2 * d_ / d_[0], BLUE, ww,
                 z=4.4 if hi_ else 4.2, alpha=aa)
for key in SEL:
    rows += [dict(panel="a", item=f"layer {KS[key] + 1}", neuron=int(j), light_passed=round(v_, 4)) for j, v_ in zip(SEL[key], LV[key])]
# names: one line above the drawing and one below it (aligned on the page)
def page(x, y):
    return _TA(np.asarray([[x, y]], float))[0] if _TA is not None else np.array([x, y])


XOUT = XFO2 + 0.6 + 6.2
TOPS_A = [("From layer k − 1", X_LEFT, "left"), ("Layer k", XM1 + 6.0, "center"), ("Layer k + 1", XM2 + 6.0, "center"),
          ("To layer k + 2", XOUT, "right")]
Y_TOP_A = max(page(x_, A_TOP + 1.3)[1] for _, x_, _ in TOPS_A)
for s_, x_, ha_ in TOPS_A:
    OV.text(page(x_, A_TOP + 1.3)[0], Y_TOP_A, s_, fontsize=7 if s_.startswith("Layer") else LS, ha=ha_, va="baseline")
Y_BOT_A = min(page(nb["S"][0] - 1.0, nb["S"][1] - 1.2)[1] for nb in (L1[-1], L2[-1]))
for nb in (L1[-1], L2[-1]):
    OV.text(page(nb["S"][0] - 1.0, nb["S"][1] - 1.2)[0], Y_BOT_A, "Read beams", fontsize=LS, ha="center", va="top")
ta_text(XFO, FO_LO - 1.2, "Fan-out\noptics", fontsize=LS, ha="center", va="top", linespacing=1.05)
top_p = max(nb["P2"][1] for nb in L1)
_hk = L1[HI_K]
_xr = XFO - 2.0                                            # right end of the label, above the beam of the path followed
_yb = _hk["P2"][1] + (_xr - _hk["P2"][0]) * (HY[HI_K] - _hk["P2"][1]) / (XFO - 0.6 - _hk["P2"][0])
ta_text(_xr, _yb + 1.2, "Light\npassed", fontsize=LS, ha="right", va="bottom", linespacing=1.05)
json.dump(dict(aspect=float((FRAME_A[3] - FRAME_A[1] + 6.0) / (FRAME_A[2] - FRAME_A[0] + 4.0)), camera=CAM_A, frame=FRAME_A,
               pitch=DYN, **A_SCENE), open("fig4a_scene.json", "w"))
_TA = None                                                 # the drawing of a ends here
title(0.5, Y1 + HP1 + TGAP, "a")

# ================================================================== b: one neuron driving the next: light passed against the light on its mirror
kB, TK, CL, LAM = 1.380649e-23, 295.0, 2.99792458e8, 514e-9
NRES = (30 / FWHM[6]) * 3.0 * np.sqrt(2 * np.log(2)) / np.pi    # beam directions that the swing resolves (N = 5.0), as in Figure 5
PFLOOR = 2 * kB * TK * CL / (0.03 ** 2 * NRES * LAM) * 1e3        # mW: signal light for the full swing, jitter 3 % of the swing


def passed(zoom):                                          # transmission across one swing centred on the critical angle
    return at(tir_curve(zoom=zoom, fwhm=FWHM[6]), np.linspace(UC - 15.0, UC + 15.0, 1201))


tt = passed(10.0)                                          # swing 30 / 10 = 3 deg, as in c-f
PIN = np.linspace(0.0, PFLOOR, tt.size)
PREAD = PFLOOR / (tt[-1] - tt[0])                          # read light whose light passed spans the input range of the next mirror
t40 = passed(30.0 / 3.70)
cl = pd.read_csv(os.path.join(DATA, "cascade_light.csv"))
ref40 = cl[(cl.mirror_um == 40) & (cl.jitter == 0.03) & (cl.ports == "transmitted only")].read_light_per_neuron_mW.iloc[0]
checks.append(("cascade", round(PFLOOR / (t40[-1] - t40[0]), 3), round(float(ref40), 3)))
axg = axes_mm(fig, XG[2], Y1, GW, HP1)
XMAX, YMAX = 1.10, 4.7
# read beams of exactly 1.7 mW (about the read light whose top output equals the full-swing input, PREAD = 1.68 mW)
# and 6.8 mW (the networks of c-f), so that the slopes drawn are those of the text (2.9 and 11.5)
PREADS = {1: 1.7, 2: 6.8}
# output = input as a dotted line, and the gain drawn where it is defined, as the tangent at the steepest point of each curve
axg.plot([0, XMAX], [0, XMAX], color="0.45", lw=0.6, ls=REF_LS, zorder=2)
_ang = np.degrees(np.arctan((HP1 / (YMAX + 0.08)) / (GW / (XMAX + 0.04))))      # slope of y = x on the page
axg.text(0.22, 0.22 + 0.15, "Output = input", fontsize=6, rotation=_ang, rotation_mode="anchor", ha="center", va="bottom",
         color="0.25")
GST = {1: dict(color=C["tir"], lw=1.1, ls="-", zorder=4), 2: dict(color="#5B86BD", lw=1.0, ls=(0, (3.2, 1.6)), zorder=3)}
gains = {}
for k_ in (2, 1):
    pout = PREADS[k_] * tt
    g = np.gradient(pout, PIN)
    i_ = int(g.argmax())
    gains[k_] = (float(g[i_]), float(PIN[i_]), float(pout[i_]))
    axg.plot(PIN, pout, **GST[k_])
    rows += [dict(panel="b", read_light_mW=PREADS[k_], signal_light_mW=round(float(a_), 5),
                  light_passed_mW=round(float(b_), 5)) for a_, b_ in zip(PIN[::10], pout[::10])]
y_cr = float(np.interp(PFLOOR / 2, PIN, PREADS[2] * tt))   # the critical angle: middle of the swing, up to the upper curve
axg.plot([PFLOOR / 2] * 2, [-0.08, y_cr], color="0.5", lw=0.5, ls=(0, (3.0, 2.0)), zorder=1)
g1, x1g, y1g = gains[1]
g2, x2g, y2g = gains[2]
TANG = [(g1, x1g, y1g, 0.13, (x1g + 0.05, y1g - 0.12), "left"),          # (slope, point, half length, label place)
        (g2, x2g, y2g, 0.06, (x2g - 0.05, y2g + 0.55), "right")]
for gk, xk, yk, half, (xl, yl), ha_ in TANG:
    xs_ = np.array([xk - half, xk + half])
    axg.plot(xs_, yk + gk * (xs_ - xk), color="k", lw=0.6, zorder=5, solid_capstyle="butt")
    axg.plot([xk], [yk], marker="o", ms=2.6, mfc="white", mec="k", mew=0.5, zorder=6)
    axg.text(xl, yl, f"slope {gk:.1f}", fontsize=6, ha=ha_, va="center", zorder=6)
hg = [Line2D([], [], **{kk: vv for kk, vv in GST[k_].items() if kk != "zorder"}) for k_ in (1, 2)]
hg += [Line2D([], [], color="0.5", lw=0.5, ls=(0, (3.0, 2.0)))]
axg.legend(hg, [f"Read beam {PREADS[1]:.1f} mW", f"Read beam {PREADS[2]:.1f} mW", "Critical angle"], loc="upper left",
           frameon=False, fontsize=6, handlelength=2.0, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.4)
axg.set_xlim(-0.04, XMAX); axg.set_ylim(-0.08, YMAX)
axg.set_xticks([0, 0.5, 1.0]); axg.set_yticks([0, 1.0, 2.0, 3.0, 4.0])
axg.set_xlabel("Light on the mirror (mW)"); axg.set_ylabel("Light passed (mW)")
title(XG[2] - 13.4, Y1 + HP1 + TGAP, "b")

# ================================================================== c: one image through eight layers, as light
# c shows the light itself, layer by layer, as flat maps, with the mean light of each layer under it
img = ex["fashion"][9].astype(float) / 255.0               # test image 0 of Fashion-MNIST: an ankle boot, as in Figure 3a
assert int(ex["fashion_label"][9]) == 9                  # c shows the first ankle boot of the test set, test image 0
_c = F4C.sort_values(["layer", "rank"])
assert (_c.groupby("layer").size() == 64).all() and sorted(_c.layer.unique()) == list(range(1, NL + 1))
order = [_c[_c.layer == k + 1].neuron.values for k in range(NL)]          # from the darkest to the brightest over the test set
light_c = [_c[_c.layer == k + 1].set_index("neuron").light_boot for k in range(NL)]   # light passed for the boot, by neuron
grids = [light_c[k].loc[order[k]].values.reshape(8, 8) for k in range(NL)]
score = F4S.sort_values("class_index").score.values
LFULL_C = 0.80                                            # colour key of c: full at 80 % (this network reaches 76 %)
best = int(np.argmax(score))
RL = 13.0
XR_B = X_RIGHT - ink_w(f"{100 * score[best]:.0f}%") - 0.8 - score[best] * RL
XR_N = XR_B - 1.0
NAMES_L = XR_N - max(ink_w(cl_, weight="bold" if k == best else "normal") for k, cl_ in enumerate(CLASSES))


def cmap_cells(m, x0, y0, size, cmap, back, gap=0.10, z=3.0):
    """An n x n map of separate cells, values in [0, 1], row 0 at the top (vector)."""
    n = m.shape[0]
    p = size / n
    g = gap * p / 2
    OV.add_patch(Rectangle((x0, y0), size, size, fc=back, ec="0.45", lw=0.3, zorder=z - 0.1))
    polys = [[(x0 + c * p + g, y0 + size - (r + 1) * p + g), (x0 + (c + 1) * p - g, y0 + size - (r + 1) * p + g),
              (x0 + (c + 1) * p - g, y0 + size - r * p - g), (x0 + c * p + g, y0 + size - r * p - g)]
             for r in range(n) for c in range(n)]
    cols = [cmap(float(np.clip(m[r, c], 0, 1))) for r in range(n) for c in range(n)]
    OV.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=z))


def cmap_image(m, x0, y0, size, cmap, levels=48, z=3.0):
    """A map with values in [0, 1] as vector squares (runs of equal colour merged), top row at the top."""
    h, w = m.shape
    p = size / w
    q = np.round(np.clip(m, 0, 1) * (levels - 1)) / (levels - 1)
    verts, fcs = [], []
    for r in range(h):
        c0_ = 0
        while c0_ < w:
            c1_ = c0_ + 1
            while c1_ < w and q[r, c1_] == q[r, c0_]:
                c1_ += 1
            xa, xb, yt = x0 + c0_ * p, x0 + c1_ * p, y0 + size - r * p
            verts.append([(xa, yt - p), (xb, yt - p), (xb, yt), (xa, yt)]); fcs.append(cmap(q[r, c0_]))
            c0_ = c1_
    OV.add_collection(PolyCollection(verts, facecolors=fcs, edgecolors=fcs, linewidths=0.1, zorder=z))
    OV.add_patch(Rectangle((x0, y0), size, size, fill=False, lw=0.3, ec="0.45", zorder=z + 0.1))


XM = [X_LEFT + 1.0 + k * (SM + GM) for k in range(NL + 1)]   # left edges: the input image, then layers 1-8
YMID = YP + SM / 2
cmap_image(img, XM[0], YP, SM, SIG_CM)
for k in range(NL):
    cmap_cells(grids[k] / LFULL_C, XM[k + 1], YP, SM, FIELD_CM, back="#03060D")
for k in range(NL):                                        # small arrows between the maps
    arrow((XM[k] + SM + 0.8, YMID), (XM[k + 1] - 0.8, YMID), "0.25", 0.6, head=(1.1, 0.6), z=4)
LAB_Y = YP + SM + 1.3
OV.text(XM[0] + SM / 2, LAB_Y, "Input image", fontsize=LS, ha="center", va="baseline")
for k in range(NL):
    OV.text(XM[k + 1] + SM / 2, LAB_Y, f"Layer {k + 1}", fontsize=LS, ha="center", va="baseline")
# read light: one line under the layers, and a short arrow up into each layer: every layer passes its own read light
YRL = YP - 2.6
OV.add_line(Line2D([XM[1] - 1.5, XM[NL] + SM / 2], [YRL, YRL], color=BLUE, lw=0.8, zorder=3, solid_capstyle="butt"))
for k in range(NL):
    xk_ = XM[k + 1] + SM / 2
    arrow((xk_, YRL), (xk_, YP - 0.25), BLUE, 0.8, head=(1.0, 0.6), z=4)
OV.text(XM[1] - 2.2, YRL, "Read light", fontsize=6, ha="right", va="center")
# mean light passed by each layer for this image (share of its read light)
YML = YP - 7.4
OV.text(XM[1] - 2.2, YML, "Mean light passed", fontsize=6, ha="right", va="center")
for k in range(NL):
    OV.text(XM[k + 1] + SM / 2, YML, f"{100 * float(light_c[k].mean()):.0f}%", fontsize=6, ha="center", va="center")
    rows.append(dict(panel="c", item="mean light passed", layer=k + 1, value=round(float(light_c[k].mean()), 4)))
# the readout: the ten class scores as small bars (the winner named)
XRB = XM[NL] + SM + 6.6                                   # left edge of the bars
BWR, BGR = 1.05, 0.35
for k_, s_ in enumerate(score):
    xk_ = XRB + k_ * (BWR + BGR)
    OV.add_patch(Rectangle((xk_, YP), BWR, max(float(s_), 0.004) * SM, fc=C["tir"] if k_ == best else "#9aa1a8", ec="none",
                           zorder=3))
    rows.append(dict(panel="c", item="class score", cls=CLASSES[k_], score=round(float(s_), 4)))
XRE = XRB + 10 * (BWR + BGR) - BGR
OV.add_line(Line2D([XRB - 0.4, XRE + 0.4], [YP, YP], color="0.3", lw=0.5, zorder=4))
xbest = XRB + best * (BWR + BGR) + BWR / 2
OV.text(xbest - 1.2, YP + score[best] * SM - 0.6, f"{CLASSES[best]}\n{100 * score[best]:.0f}%", fontsize=6, ha="right",
        va="top", linespacing=1.1)
OV.text(0.5 * (XRB + XRE), LAB_Y, "Class scores", fontsize=LS, ha="center", va="baseline")
OV.text(0.5 * (XRB + XRE), YP - 1.2, "10 classes", fontsize=6, ha="center", va="top")
arrow((XM[NL] + SM + 0.8, YMID), (XRB - 1.6, YMID), "0.25", 0.6, head=(1.1, 0.6), z=4)
for k in range(NL):
    rows += [dict(panel="c", layer=k + 1, cell=int(c_), neuron=int(n_), light_passed=round(float(light_c[k].loc[n_]), 4))
             for c_, n_ in enumerate(order[k])]
# colour key of the maps, at the right of the mean light
KXK = X_RIGHT - 14.5
kax = axes_mm(fig, KXK, YML - 0.65, 13.0, 1.3)
vv = np.linspace(0, 100 * LFULL_C, 121)
kax.pcolormesh(vv, [0, 1], (0.5 * (vv[:-1] + vv[1:]))[None, :], cmap=FIELD_CM, vmin=0, vmax=100 * LFULL_C, shading="flat",
               edgecolors="face", linewidth=0.1)
kax.set_xlim(0, 100 * LFULL_C); kax.set_ylim(0, 1); kax.set_yticks([]); kax.set_xticks([0, 40, 80]); kax.set_xticklabels(["0", "40", "80"])
kax.tick_params(axis="x", direction="out", length=1.4, width=0.5, labelsize=6, pad=0.8)
for sp in kax.spines.values():
    sp.set_linewidth(HAIR)
kax.open_frame = True
OV.text(KXK + 6.5, YML + 1.4, "Light passed (%)", fontsize=6, ha="center", va="bottom")
title(0.5, LAB_Y + 3.4, "c")


# ================================================================== d: signal-to-noise ratio of each layer
axb = axes_mm(fig, XG[0], Y3, GW, HP)
ell = np.arange(1, NL + 1)
for ds, _, short in TASKS:                                # mean of the five eight-layer networks of e and f
    v = lay_cas[lay_cas.net == f"{ds} 8"].sort_values("layer").snr_carried.values
    assert v.size == NL
    ref = v[0] / np.sqrt(ell)
    axb.plot(ell, ref, color="0.45", lw=0.6, ls=REF_LS, zorder=2)
    filled = ds == "fashion"
    axb.plot(ell, v, color=C["tir"], lw=1.1, marker="o", ms=3.4, mfc=C["tir"] if filled else "white",
             mec="k" if filled else C["tir"], mew=0.45 if filled else 0.75, zorder=4)
    rows += [dict(panel="d", dataset=ds, layer=int(a_), snr=float(b_), noise_adding_up=round(float(c_), 3))
             for a_, b_, c_ in zip(ell, v, ref)]
    checks.append(("snr", ds, round(float(v[-1] / v[0]), 2)))
hb = [Line2D([], [], color=C["tir"], lw=1.1, marker="o", ms=3.4, mfc=C["tir"], mec="k", mew=0.45),
      Line2D([], [], color=C["tir"], lw=1.1, marker="o", ms=3.4, mfc="white", mec=C["tir"], mew=0.75),
      Line2D([], [], color="0.45", lw=0.6, ls=REF_LS)]
axb.legend(hb, [short for _, _, short in TASKS] + ["If each layer's noise added up"], loc="upper right", frameon=False, fontsize=6,
           handlelength=2.0, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.4)
axb.set_xlim(0.5, NL + 0.5); axb.set_ylim(0, 10.2)
axb.set_xticks(ell); axb.set_yticks([0, 2, 4, 6, 8, 10])
axb.set_xlabel("Layer"); axb.set_ylabel("Signal-to-noise ratio")
title(0.5, Y3 + HP + TGAP, "d")

# ================================================================== e, f: test accuracy against the number of layers
XPOS = np.log2(DEPTHS)
OFF = np.array([-2, -1, 0, 1, 2]) * 0.05


TEXT_ACC = {("fashion", 1): 86.32, ("fashion", 2): 87.81, ("fashion", 4): 87.79, ("fashion", 8): 87.28,   # quoted in the text
          ("cifar10", 1): 47.92, ("cifar10", 2): 50.61, ("cifar10", 4): 51.22, ("cifar10", 8): 49.24}


def seeds(ds, key, dep):
    if key == "tir":                                      # micromirror networks with read beams of 6.8 mW
        v = d_cas[(d_cas.kind == "mirror") & (d_cas.dataset == ds) & (d_cas.layers == dep)].sort_values("seed").test.values
        checks.append((ds, key, dep, len(v), round(float(np.mean(v)), 2), TEXT_ACC[(ds, dep)]))
        return v, float(np.mean(v)), float(np.std(v, ddof=1))
    if key == "straight":
        v = d_str[(d_str.part == "C") & (d_str.dataset == ds) & (d_str.setting == "straightened") & (d_str.depth == dep)]
        mean, sd = s_str[(s_str.dataset == ds) & (s_str.depth == dep)][["straightened", "straightened_sd"]].iloc[0]
    else:
        mod = "total internal reflection" if key == "tir" else "ReLU, same amplifier, no noise"
        v = d_nolim[(d_nolim.dataset == ds) & (d_nolim.model == mod) & (d_nolim.depth == dep)]
        mean, sd = s_nolim[(s_nolim.dataset == ds) & (s_nolim.model == mod) & (s_nolim.depth == dep)][["mean", "sd"]].iloc[0]
    v = v.sort_values("seed").test_acc.values
    checks.append((ds, key, dep, len(v), round(float(np.mean(v)), 2), float(mean)))
    return v, float(mean), float(sd)


DATA = {(ds, k): [seeds(ds, k, d_) for d_ in DEPTHS] for ds, _, _ in TASKS for k, _ in SER}
LO_PAD, HI_PAD = 10.0, 4.6                                # room at the bottom for the key in e and in f
ext = {ds: (min(min(v) for k, _ in SER for v, _, _ in DATA[(ds, k)]), max(max(v) for k, _ in SER for v, _, _ in DATA[(ds, k)]))
       for ds, _, _ in TASKS}
SPAN = max(hi - lo for lo, hi in ext.values()) + LO_PAD + HI_PAD     # the same accuracy span in e and f
STY = {"tir": dict(color=C["tir"], marker=MARK["tir"], ms=3.6, mfc=C["tir"], mec="k", mew=0.45, lw=1.1, zorder=4),
       "straight": dict(color=C["straight"], marker=MARK["straight"], ms=3.0, mfc=C["straight"], mec="k", mew=0.45, lw=1.0,
                        zorder=3.5),
       "relu": dict(color=C["relu"], marker="o", ms=3.3, mfc="white", mec="k", mew=0.5, lw=0.6, ls=REF_LS, zorder=3)}
for j, (ds, head, _) in enumerate(TASKS):
    x0 = XG[1 + j]
    ax = axes_mm(fig, x0, Y3, GW, HP)
    hi = ext[ds][1] + HI_PAD
    ax.set_ylim(hi - SPAN, hi)
    mmpp = HP / SPAN
    for k, lab in SER:
        means = []
        for xp, (v, mean, sd) in zip(XPOS, DATA[(ds, k)]):
            ax.scatter(xp + OFF[:len(v)], v, s=2.6, color=C[k], alpha=0.45, lw=0, zorder=2)
            means.append(mean)
            rows += [dict(panel="ef"[j], dataset=ds, series=lab, layers=d_, seed=i_, test_acc=a_)
                     for d_, (i_, a_) in zip([int(round(2 ** xp))] * len(v), enumerate(v))]
            rows.append(dict(panel="ef"[j], dataset=ds, series=lab, layers=int(round(2 ** xp)), mean=mean, sd=sd, n=len(v)))
        ax.plot(XPOS, means, **STY[k])
    # the linear model as a level line (one linear layer, 100 epochs, mean of five)
    _l = REF_TABLE[(REF_TABLE.part == "A") & (REF_TABLE.dataset == ds) & (REF_TABLE.kind == "linear")]
    _l = _l[_l.lr == _l.groupby("lr").size().idxmax()]
    assert len(_l) == 5
    lin_ = float(_l.test_acc.mean())
    checks.append((ds, "linear", 1, 5, round(lin_, 2), {"fashion": 84.04, "cifar10": 41.33}[ds]))
    ax.axhline(lin_, color=C["linear"], lw=0.7, ls=LIN_LS, zorder=1)
    rows.append(dict(panel="ef"[j], dataset=ds, series="Linear model", mean=round(lin_, 4), n=5))
    ax.set_xlim(-0.4, 3.4)
    ax.set_xticks(XPOS, [str(d_) for d_ in DEPTHS])
    y0_, y1_ = ax.get_ylim()
    ax.set_yticks([t_ for t_ in np.arange(0, 101, 5) if y0_ <= t_ <= y1_])
    ax.set_xlabel("Number of layers")
    ax.set_ylabel("Test accuracy (%)")
    if True:                                              # the key in both e and f
        hd = [Line2D([], [], **{kk: vv for kk, vv in STY[k].items() if kk != "zorder"}) for k, _ in SER]
        hd += [Line2D([], [], color=C["linear"], lw=0.7, ls=LIN_LS)]
        ax.legend(hd, [lab for _, lab in SER] + ["Linear model"], loc="lower left", bbox_to_anchor=(0.02, 0.04), frameon=False, fontsize=6,
                  handlelength=2.0, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.0, borderpad=0.0)
    ax.text(-0.27, hi - 1.2 / mmpp, head, fontsize=6.5, ha="left", va="top")
    title(x0 - 13.4, Y3 + HP + TGAP, "ef"[j])

# ================================================================== data and checks
pd.DataFrame(rows).to_csv("fig4_data.csv", index=False)
problems = [p_ for p_ in save(fig, "fig4") if p_ != "bitmap in the SVG"] + ink_overlaps(fig)   # the renderings of a and c
acc = [c_ for c_ in checks if c_[0] not in ("snr", "cascade")]
bad = [c_ for c_ in acc if c_[3] != 5 or abs(c_[4] - c_[5]) > 0.011]
print("seed counts and means against the summaries:", "all n = 5 and match" if not bad else bad)
_n8 = d_cas[(d_cas.kind == "mirror") & (d_cas.dataset == "fashion") & (d_cas.layers == 8) & (d_cas.seed == 0)].iloc[0]
print("c: network of seed 0 (fashion, 8 layers): test accuracy", _n8.test, "% with noise,", _n8.noise_off, "% without; boot scores",
      {CLASSES[k]: round(100 * float(v), 1) for k, v in enumerate(score) if v > 0.005})
print("c: light passed for the boot, layer by layer: mean", [round(float(l_.mean()), 3) for l_ in light_c], "max",
      [round(float(l_.max()), 3) for l_ in light_c])
print("b: read light", PREADS[1], "mW: peak gain", round(g1, 3), "at", round(x1g, 3), "mW, top", round(PREADS[1] * float(tt[-1]), 3),
      "mW |", PREADS[2], "mW: peak gain", round(g2, 3), ", top", round(PREADS[2] * float(tt[-1]), 3),
      "mW | output = input at the top needs", round(PREAD, 4), "mW | 40 um mirror against cascade_light.csv:",
      [c_[1:] for c_ in checks if c_[0] == "cascade"])
print("d: signal-to-noise ratio at layer 8 over layer 1:", [c_[1:] for c_ in checks if c_[0] == "snr"])
print("figure", W_MM, "x", round(H_MM, 1), "mm")
print("problems:", problems)
