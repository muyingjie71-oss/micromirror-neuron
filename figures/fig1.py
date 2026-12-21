"""Fig. 1 | Micromirror neurons for all-optical neural networks.

a-c, the network, one neuron and its prism (renderings in illustrations/, labels placed from their camera
data). d, ray and wave optics of the read beam at the hypotenuse face of the prism (ray_optics.py,
wave_field.py). e, light passed against the tilt of the mirror, for the response of the networks.
Writes fig1.svg (text as text), fig1.pdf, fig1.png and the source data fig1_data.csv to output/.
"""
import os
import sys
import csv
import json
import numpy as np
import matplotlib.image as mpimg
from matplotlib.patches import Circle, FancyArrowPatch, Arc, Rectangle, Polygon, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, ART = os.path.join(HERE, "..", "data"), os.path.join(HERE, "illustrations")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the figure and its source data are written here
from style import plt, MM, REF_LS, axes_mm, save            # noqa: E402
from palette import C, UC, prism_T                               # noqa: E402
from ray_optics import Prism, TILT_CUT, N_GLASS              # noqa: E402
from layout_check import ink_overlaps                               # noqa: E402
from wave_field import gaussian_at_face, transmitted_fraction   # noqa: E402

THETA_C = float(np.degrees(np.arcsin(1 / N_GLASS)))
W_MM = 180.0
LS = 6.5
GREEN, BLUE, PALE = "#2E9D63", "#3C7DC4", "#8FB6E0"
LEAD = "0.3"
TILT = 5.0
META_A = json.load(open(os.path.join(ART, "fig1a.json")))
META_B = json.load(open(os.path.join(ART, "fig1b.json")))
META_C = json.load(open(os.path.join(ART, "fig1c.json")))
PRB = Prism(META_B["meta"]["prism_s"], META_B["meta"]["prism_a"])
LAND = [(-1.6, 1.0), (-0.75, 0.65), (0.6, 0.40), (1.5, 0.55)]   # the four signal beams: distance from the axis (10 um), power


def passed(tilt):
    return prism_T(UC + 2 * (np.asarray(tilt, float) - TILT_CUT))


# ------------------------------------------------------------------ layout (mm)
TB, TCAP, GAP = 3.4, 2.6, 2.0
WA_PX, HA_PX = META_A["res"]
_gy = [p[1] for k, v in META_A["groups"].items() for p in v]
A_T0 = max(0.0, min(_gy) - 0.03 * HA_PX)                       # the strip of a: cropped to its content
A_T1 = min(float(HA_PX), max(_gy) + 0.01 * HA_PX)
A_IMG = W_MM * (A_T1 - A_T0) / WA_PX
A_NAMES = 4.0                                                  # names under the parts of a
B_H = 69.0                                                     # row of b and c (made lower below if the page is too tall)
WB = B_H * META_B["res"][0] / META_B["res"][1]                 # width of b
XC0 = WB + 5.0                                                 # left edge of c
ROW3 = 46.0                                                    # row of d and e, with e's axis titles
AX_B, AX_H = 9.0, 35.0                                         # bottom and height of the maps of d and the plot of e
B_H = min(B_H, 169.8 - (TB + A_IMG + A_NAMES + GAP + TB + GAP + TB + ROW3))
WB = B_H * META_B["res"][0] / META_B["res"][1]
XC0 = WB + 5.0
H_MM = TB + A_IMG + A_NAMES + GAP + TB + B_H + GAP + TB + ROW3
yA = H_MM - TB - A_IMG                                         # bottom of the picture of a
yB = ROW3 + TB + GAP                                           # bottom of b and c
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
TOP = axes_mm(fig, 0, 0, W_MM, H_MM)                           # connecting lines and labels over every panel (mm)
TOP.set_xlim(0, W_MM); TOP.set_ylim(0, H_MM); TOP.axis("off"); TOP.set_zorder(50)


def title(x, base, s):                                         # bold panel letter only: the panels carry no titles (mm)
    fig.text(x / W_MM, base / H_MM, s, fontsize=8, fontweight="bold", ha="left", va="baseline")


def lead(ax, p_text, p_anchor, lw=0.4, color=LEAD, z=20):
    ln = Line2D([p_text[0], p_anchor[0]], [p_text[1], p_anchor[1]], color=color, lw=lw, zorder=z)
    ln.set_gid("leader")
    ax.add_line(ln)
    return ln


def arrow(ax, p0, p1, color, lw, z=6, head=(1.6, 0.9), alpha=1.0):
    a_ = FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle=f"-|>,head_length={head[0]},head_width={head[1]}",
                         mutation_scale=1.0, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z, alpha=alpha)
    ax.add_patch(a_)
    return a_


def render_panel(png, res, x, y, w, t0=0.0, t1=None):
    """A rendering w mm wide, its rows t0 to t1 shown (same scale both ways). Returns the axes, pixel -> mm, height."""
    Wp, Hp = res
    t1 = float(Hp) if t1 is None else t1
    img = mpimg.imread(png)[int(round(t0)):int(round(t1))]
    h = w * (t1 - t0) / Wp
    ax = axes_mm(fig, x, y, w, h)
    ax.imshow(img, extent=(0, w, 0, h), interpolation="none", aspect="auto")
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return ax, (lambda p: (p[0] / Wp * w, h - (p[1] - t0) / Wp * w)), h


def zoom_letter(ax, x, y, s, va="top"):
    """The letter of the panel that enlarges a dashed box, just outside the box's top-right corner, on the white or the
    clear glass beside it, with no white chips and no zoom lines (mm in ax)."""
    return ax.text(x, y, s, fontsize=7, fontweight="bold", ha="left", va=va, zorder=24)


def zoom_box(ax, patch):
    """A part that a later panel enlarges: dark dashes over a thin white line, so that the box reads on the dark silicon and
    the chip frames as well as on the white."""
    import copy
    under = copy.copy(patch)
    under.set(fill=False, ec="white", lw=1.5, ls="-", zorder=22, alpha=0.95)
    ax.add_patch(under)
    patch.set(fill=False, ec="0.1", lw=0.6, ls=(0, (2.0, 1.2)), zorder=22.5)
    ax.add_patch(patch)


def _homog(src, dst):                                          # plane-to-picture map from four points (for a's box)
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    return np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)


def connect(p_from, p_to, lw=0.35, color="0.62"):
    TOP.add_line(Line2D([p_from[0], p_to[0]], [p_from[1], p_to[1]], color=color, lw=lw, zorder=1))


# ================================================================== a: the network (the rendering, every beam)
axa, tma, hA = render_panel(os.path.join(ART, "fig1a.png"), META_A["res"], 0, yA, W_MM, A_T0, A_T1)
AA = {k: tma(v) for k, v in META_A["anchors"].items()}
G = {k: [tma(q) for q in v] for k, v in META_A["groups"].items()}
BEAM_A = {"image": (0.55, 1.0), "fan": (0.16, 0.5), "out": (0.55, 1.0), "det": (0.16, 0.5)}   # line width (pt), opacity at full power
n_src = {k: sum(b_["kind"] == k for b_ in META_A["beams"]) / (10 if k == "det" else 25) for k in ("fan0", "fan1", "fan2", "det")}
for bm in META_A["beams"]:
    lw_, a_max = BEAM_A[bm["kind"].rstrip("0123456789")]
    if bm["kind"] in n_src:                                    # meshes from more beams drawn fainter, as dark as the first
        a_max *= np.sqrt(n_src["fan0"] / n_src[bm["kind"]])
    col_ = GREEN if bm["color"] == "green" else BLUE
    al_ = a_max * (0.35 + 0.65 * bm["level"])
    for p0, p1 in bm["px"]:
        (x0_, y0_), (x1_, y1_) = tma(p0), tma(p1)
        axa.add_line(Line2D([x0_, x1_], [y0_, y1_], color=col_, lw=lw_, alpha=al_, zorder=3, solid_capstyle="round"))
        if bm["kind"] in ("image", "out"):                     # the beams of the image glow faintly: vector halos
            for k_, a_ in ((5.5, 0.05), (3.4, 0.08), (2.0, 0.13)):
                axa.add_line(Line2D([x0_, x1_], [y0_, y1_], color=col_, lw=lw_ * k_, alpha=a_ * al_, zorder=2.9,
                                    solid_capstyle="round"))
Y_NAMES = min(min(q[1] for q in G[k]) for k in ("image", "fan0", "layer1", "layer2", "layer3")) - 1.0
for text, key in (("Input image", "image"), ("Fan-out optics", "fan0"), ("Layer 1", "layer1"), ("Layer 2", "layer2"),
                  ("Layer 3", "layer3"), ("Detectors", "det")):
    pts = G[key]
    y_ = Y_NAMES if key != "det" else min(q[1] for q in pts) - 1.0
    axa.text(sum(q[0] for q in pts) / len(pts), y_, text, fontsize=LS, ha="center", va="top", zorder=21)
# the neuron shown in b: the top-left mirror of layer 1, so that its letter stands above the chip, on the white. Its corners
# come from the front face of the chip (scene_network3: 5 x 5 mirrors 1.30 wide at a pitch of 1.5, rim 0.30), mapped into the
# picture through the projected corners of that face (this map gives the box of the rendering's own anchors to 1 px)
_HF = 5 * 1.5 / 2 + 0.05 + 0.30
_H1 = _homog([(-_HF, -_HF), (-_HF, _HF), (_HF, -_HF), (_HF, _HF)], META_A["groups"]["layer1"][:4])


def _face_px(y, z):
    p = _H1 @ np.array([y, z, 1.0])
    return p[:2] / p[2]


_e = 1.30 / 2 + 0.1
BOX_A = [tma(_face_px(3.0 + sy * _e, 3.0 + sz * _e)) for sy, sz in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
zoom_box(axa, Polygon(BOX_A, closed=True))
_tr = BOX_A[2]                                                 # top-right corner of the box (y < 0 lies to the right)
zoom_letter(axa, _tr[0] + 0.35, _tr[1] + 0.9, "b", va="bottom")
title(0.6, H_MM - TCAP, "a")

# ================================================================== b: one mirror neuron
axb, tmb, hB = render_panel(os.path.join(ART, "fig1b.png"), META_B["res"], 0, yB, WB)
AB = {k: tmb(v) for k, v in META_B["anchors"].items()}
clip_b = Rectangle((0, 0), WB, hB, transform=axb.transData)
PIECES = {}
STY_B = {"read_in": (BLUE, 1.1, 1.0), "read_to_prism": (BLUE, 1.1, 1.0), "read_inside": (BLUE, 1.1, 1.0)}
for bm in META_B["beams"]:
    k = bm["kind"]
    lv = float(bm["level"])
    if k.startswith("signal"):
        col, lw, al = GREEN, 0.45 + 0.55 * lv, 1.0
    elif k == "passed":
        col, lw, al = BLUE, 0.3 + 0.8 * lv, 1.0
    elif k == "reflected":
        col, lw, al = PALE, 0.3 + 0.8 * lv, 1.0
    else:
        col, lw, al = STY_B[k]
    PIECES[k] = [(tmb(p0), tmb(p1)) for p0, p1 in bm["px"]]
    if k.startswith("signal"):                                 # start the signal beams a little under the top of b
        cut = hB - 3.6
        PIECES[k] = [((x0_ + (x1_ - x0_) * (cut - y0_) / (y1_ - y0_), cut) if y0_ > cut else (x0_, y0_), (x1_, y1_))
                     for (x0_, y0_), (x1_, y1_) in PIECES[k] if min(y0_, y1_) < cut]
    for (x0_, y0_), (x1_, y1_) in PIECES[k]:
        ln = Line2D([x0_, x1_], [y0_, y1_], color=col, lw=lw, alpha=al, zorder=4, solid_capstyle="butt")
        axb.add_line(ln); ln.set_clip_path(clip_b)
    if PIECES[k] and (k in ("read_in", "passed", "reflected") or k.startswith("signal")):
        q0, q1 = (np.array(q) for q in max(PIECES[k], key=lambda q: np.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1])))
        u = (q1 - q0) / np.hypot(*(q1 - q0))
        if k.startswith("signal"):                             # head on the mirror
            arrow(axb, q1 - 1.4 * u, q1, col, lw, z=5, head=(2.0, 1.15))
        else:
            m = q0 + 0.55 * (q1 - q0)
            arrow(axb, m - 1.0 * u, m + 0.4 * u, col, lw, z=5, head=(2.2, 1.3))
    PIECES[k + "_style"] = (col, lw)
for j in range(4):                                             # beam numbers above the beams, as in c
    (x0_, y0_), (x1_, y1_) = max(PIECES[f"signal{j}"], key=lambda q: max(q[0][1], q[1][1]))
    TOP.text(x0_ if y0_ > y1_ else x1_, yB + max(y0_, y1_) + 0.4, str(j + 1), fontsize=LS, ha="center", va="bottom")


def on_piece(kind, f=0.5):
    (x0_, y0_), (x1_, y1_) = max(PIECES[kind], key=lambda q: np.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]))
    return (x0_ + f * (x1_ - x0_), y0_ + f * (y1_ - y0_))


def label_b(text, anchor, at, ha):
    """A label of b at `at` (mm in b), with a leader to `anchor` from its near edge."""
    TOP.text(at[0], yB + at[1], text, fontsize=LS, ha=ha, va="center")
    if anchor is not None:
        x_edge = at[0] + (0.5 if ha == "left" else -0.5) * 0 + (-0.6 if ha == "left" else 0.6)
        lead(TOP, (x_edge, yB + at[1]), (anchor[0], yB + anchor[1]))


sig_top = max(PIECES["signal0"], key=lambda q: max(q[0][1], q[1][1]))
xs0 = min(sig_top[0][0], sig_top[1][0])
label_b("Signal beams", None, (xs0 - 1.6, hB - 6.5), "right")
me = AB["mirror_edge_m"]
label_b("Mirror, 40 µm", me, (me[0] - 7.0, me[1] - 6.0), "right")
hf = AB["hinge_far"]
hm_ = (0.5 * (hf[0] + AB["axis_a"][0]), 0.5 * (hf[1] + AB["axis_a"][1]))   # middle of the far hinge
label_b("Hinge", hm_, (hf[0] + 10.0, hB - 4.6), "left")
rin = on_piece("read_in", 0.10)
label_b("Read beam", None, (rin[0] + 2.0, rin[1]), "left")
rf_end = max(PIECES["reflected"], key=lambda q: -min(q[0][0], q[1][0]))
rfe = min(rf_end, key=lambda p: p[0])
_rf_mid = (rfe[0] + 0.35 * (max(rf_end, key=lambda p: p[0])[0] - rfe[0]), rfe[1] + 0.35 * (max(rf_end, key=lambda p: p[0])[1] - rfe[1]))
label_b("Reflected", _rf_mid, (16.0, rfe[1] + 5.0), "right")
pm = AB["prism_mid_H"]
label_b("Glass prism", pm, (WB - 12.5, pm[1] + 9.0), "left")
_lo = min(PIECES["passed"], key=lambda q: min(q[0][1], q[1][1]))                 # the passed beam, 3 mm above the foot of b
(_x0, _y0), (_x1, _y1) = _lo
_yl = 3.0
_xl = _x0 + (_x1 - _x0) * (_yl - _y0) / (_y1 - _y0)
label_b("Light passed", None, (_xl + 1.3, _yl), "left")
# dashed boxes: the mirror (c) and the long face where the read beam meets it (d)
zone = [AB[k] for k in ("mirror_edge_m", "mirror_edge_p", "land0", "land1", "land2", "land3", "axis_a", "axis_b")]
mx0, mx1 = min(p[0] for p in zone) - 1.0, max(p[0] for p in zone) + 1.0
my0, my1 = min(p[1] for p in zone) - 1.0, max(p[1] for p in zone) + 1.4
zoom_box(axb, Rectangle((mx0, my0), mx1 - mx0, my1 - my0))
px2, py2 = AB["P2"]
dz = 3.4
zoom_box(axb, Rectangle((px2 - dz, py2 - dz), 2 * dz, 2 * dz))
zoom_letter(axb, mx1 + 0.5, my1, "c")
zoom_letter(axb, px2 + dz + 0.5, py2 + dz, "d")
title(0.6, yB + B_H + TB - TCAP, "b")

# ================================================================== c: the weighted sum, seen from above
th = np.radians(TILT)
torque = np.array([-r * p for r, p in LAND])                    # beams left of the axis tilt the mirror one way, right of it the other
contrib = TILT * torque / torque.sum()
WPX, HPX = META_C["res"]
CS = 50.0                                                      # the picture of c (mm)
XCI = XC0 + (W_MM - XC0 - CS) / 2                              # its left edge
YCI = yB + B_H - CS - 1.0                                      # its bottom
axc = axes_mm(fig, XCI, YCI, CS, CS)
axc.imshow(mpimg.imread(os.path.join(ART, "fig1c.png"))[..., :3], extent=(0, CS, 0, CS), interpolation="none", aspect="auto")
axc.set_xlim(0, CS); axc.set_ylim(0, CS); axc.axis("off")
toc = lambda q: (XCI + q[0] / WPX * CS, YCI + CS - q[1] / HPX * CS)
AC = {k: toc(v) for k, v in META_C["anchors"].items()}
(xa_, ya_), (xb_, yb_) = AC["axis_a"], AC["axis_b"]
TOP.add_line(Line2D([xa_, xb_], [ya_, yb_], color="#1E1E1E", lw=0.55, ls=(0, (2.4, 1.6)), zorder=3))
xm_, ym_ = 0.5 * (xa_ + xb_), 0.5 * (ya_ + yb_)
RD = 0.5 * abs(AC["mirror_edge_p"][0] - AC["mirror_edge_m"][0])   # radius of the disc in c (mm)
TOP.text(xm_ + 1.0, max(ya_, yb_) + 0.6, "Hinge axis", fontsize=LS, ha="left", va="bottom")
for j, (r, p) in enumerate(LAND):                              # each beam: where it lands (its weight) and the tilt it gives
    xs, ys = AC[f"land{j}"]
    r0 = 1.35 * np.sqrt(p)                                     # spot radius (mm): its area in proportion to the power
    TOP.add_patch(Circle((xs, ys), r0, fc=GREEN, ec="white", lw=0.5, zorder=5))
    left = r < 0
    xt, ha = (XCI - 1.6, "right") if left else (XCI + CS + 1.6, "left")
    yl = ys + (3.6 if ys > ym_ else -3.6)
    lab_ = f"{10 * r:+g} µm   {j + 1}" if left else f"{j + 1}   {10 * r:+g} µm"    # the beam's number next to the spot
    TOP.text(xt, yl + 1.1, lab_.replace("-", "−"), fontsize=LS, ha=ha, va="center")
    TOP.text(xt, yl - 1.1, f"{contrib[j]:+.1f}°".replace("-", "−"), fontsize=LS, ha=ha, va="center")
    p0 = np.array([xt + (0.6 if left else -0.6), yl])
    u = np.array([xs, ys]) - p0
    u = u / np.hypot(*u)
    lead(TOP, tuple(p0), tuple(np.array([xs, ys]) - 1.25 * r0 * u), lw=0.4)
TOP.text(xm_ - 1.6, YCI - 1.2, "Positive weights", fontsize=LS, ha="right", va="top")
TOP.text(xm_ + 1.6, YCI - 1.2, "Negative weights", fontsize=LS, ha="left", va="top")
terms = " ".join(f"{'+' if c_ >= 0 else '−'} {abs(c_):.1f}" for c_ in contrib).lstrip("+ ")
TOP.text(xm_, YCI - 5.6, f"Tilt  =  {terms}  =  {contrib.sum():.1f}°", fontsize=LS, ha="center", va="top")
title(XC0, yB + B_H + TB - TCAP, "c")

# ================================================================== d: the field at the long face, at rest and tilted
wD = 88.0
tr_t = PRB.trace(TILT, start_len=1.0, out_len=6.0, refl_len=3.0)
tr_r = PRB.trace(0.0, start_len=1.0, out_len=6.0, refl_len=3.0)
W0 = 6.0                                                       # 1/e^2 radius of the beam on the face (wavelengths)
FIELD_CM = LinearSegmentedColormap.from_list("field", ["#03060D", "#0B1F3F", C["tir"], BLUE, "#9CC3EA", "#FFFFFF"])
NORM = PowerNorm(0.5, 0.0, 3.2)
BOX_W, BOX_H, BOX_Y = (wD - 3.0 - 3.0) / 2, AX_H, AX_B         # the maps line up with the plot of e
HX = 21.0 * BOX_W / BOX_H                                      # half width of the window, for equal scales (wavelengths)
XW, YW = np.linspace(-HX, HX, 840), np.linspace(-24, 18, 840)  # the window (wavelengths): glass below y = 0, air above
WH = "white"
t_share = {}
MAP_TEXTS = []                                                 # white labels on the field maps: on the image by design


def beam_arrow(ax, d_, s0, s1):
    p0, p1 = s0 * np.asarray(d_), s1 * np.asarray(d_)
    if s1 < s0:
        p0, p1 = p1, p0
    ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle="-|>,head_length=2.2,head_width=1.3", mutation_scale=1.0,
                                 lw=0.7, color=WH, shrinkA=0, shrinkB=0, zorder=6))


MAPS = []
for i, (tr_, lab) in enumerate(((tr_r, "Mirror at rest"), (tr_t, f"Mirror tilted {TILT:g}°"))):
    th_ = float(tr_["incidence_long"])
    I = gaussian_at_face(th_, W0, XW, YW)
    t_share[lab] = transmitted_fraction(th_, W0)
    ax = axes_mm(fig, 3.0 + i * (BOX_W + 3.0), BOX_Y, BOX_W, BOX_H)
    MAPS.append(ax)
    ax.imshow(I, extent=(XW[0], XW[-1], YW[0], YW[-1]), origin="lower", cmap=FIELD_CM, norm=NORM,
              interpolation="antialiased", aspect="auto", zorder=1)
    ax.set_xlim(XW[0], XW[-1]); ax.set_ylim(YW[0], YW[-1]); ax.axis("off")
    ax.axhline(0.0, color=WH, lw=0.6, zorder=3)                                       # the prism face
    ax.add_line(Line2D([0, 0], [-15.0, 7.0], color=WH, lw=0.45, ls=(0, (1, 1.3)), alpha=0.85, zorder=3))   # its normal
    tcr = np.radians(THETA_C)                                                          # the critical angle, in the glass
    ax.add_line(Line2D([0, -15.5 * np.sin(tcr)], [0, -15.5 * np.cos(tcr)], color=WH, lw=0.7, ls=(0, (4.0, 1.6)),
                       zorder=4))
    tr_rad = np.radians(th_)
    a0, a1 = -90.0 - th_, -90.0
    ax.add_patch(Arc((0, 0), 2 * 7.0, 2 * 7.0, theta1=a0, theta2=a1, lw=0.6, color=WH, zorder=4))
    am = np.radians((a0 + a1) / 2)
    MAP_TEXTS.append(ax.text(-0.8, -11.0, f"{th_:.1f}°", color=WH, fontsize=LS, ha="right",
                             va="center", zorder=7))
    r_in = min(-XW[0] / np.sin(tr_rad), -YW[0] / np.cos(tr_rad)) - 1.5               # far end of the incoming beam
    beam_arrow(ax, (np.sin(tr_rad), np.cos(tr_rad)), -r_in, -(r_in - 4.0))             # in
    if tr_["passed"] > 0.01:
        st = np.arcsin(1.5 * np.sin(tr_rad))
        beam_arrow(ax, (np.sin(st), np.cos(st)), 11.0, 15.0)                         # passed into the air
        MAP_TEXTS.append(ax.text(9.5, 14.5, "Passes", color=WH, fontsize=LS, ha="center", va="bottom", zorder=7))
    else:
        beam_arrow(ax, (np.sin(tr_rad), -np.cos(tr_rad)), 15.0, 19.0)                 # totally reflected
        MAP_TEXTS.append(ax.text(17.0, -7.0, "Totally\nreflected", color=WH, fontsize=LS, ha="right", va="center", zorder=7,
                                 linespacing=1.05))
    MAP_TEXTS.append(ax.text(XW[0] + 1.2, YW[-1] - 1.2, lab, color=WH, fontsize=LS, ha="left", va="top", zorder=7))
    MAP_TEXTS.append(ax.text(XW[0] + 1.2, 1.0, "Air", color=WH, fontsize=LS, ha="left", va="bottom", zorder=7))
    MAP_TEXTS.append(ax.text(XW[0] + 1.2, -1.0, "Glass", color=WH, fontsize=LS, ha="left", va="top", zorder=7))
    MAP_TEXTS.append(ax.text(-15.5 * np.sin(tcr) - 0.6, -15.5 * np.cos(tcr) - 0.4, "Critical\nangle", color=WH,
                             fontsize=LS, ha="right", va="top", zorder=7, linespacing=1.05))
    if tr_ is tr_t:                                                                    # scale: ten wavelengths
        ax.add_line(Line2D([XW[-1] - 11.5, XW[-1] - 1.5], [YW[0] + 2.0] * 2, color=WH, lw=1.0, solid_capstyle="butt",
                           zorder=7))
        MAP_TEXTS.append(ax.text(XW[-1] - 6.5, YW[0] + 3.0, "10 λ", color=WH, fontsize=LS, ha="center", va="bottom", zorder=7))
# colour key of the maps, under them on the white (the maps have no axes)
kx0 = 3.0 + BOX_W - 6.0
kax = axes_mm(fig, kx0, BOX_Y - 4.6, 14.0, 1.2)
vv = np.linspace(0, 3.2, 161)
kax.pcolormesh(vv, [0, 1], (0.5 * (vv[:-1] + vv[1:]))[None, :], cmap=FIELD_CM, norm=NORM, shading="flat", edgecolors="face",
               linewidth=0.1)
kax.set_xlim(0, 3.2); kax.set_ylim(0, 1); kax.set_yticks([]); kax.set_xticks([0, 1, 2, 3])
kax.tick_params(axis="x", direction="out", length=1.2, width=0.4, labelsize=6, pad=0.6)
for sp in kax.spines.values():
    sp.set_linewidth(0.4)
kax.open_frame = True
TOP.text(kx0 - 1.4, BOX_Y - 4.0, "Intensity (relative)", fontsize=6, ha="right", va="center")
title(0.6, ROW3 + TB - TCAP, "d")

# ================================================================== e: the response of the neuron
XE, WE = 103.0, 74.0
axe = axes_mm(fig, XE, AX_B, WE, AX_H)
t = np.linspace(-1, 7, 2401)
SW1, SW3 = (TILT_CUT - 0.25, TILT_CUT + 0.25), (TILT_CUT - 0.75, TILT_CUT + 0.75)   # swings 1 and 3 deg: tilts of 0.5 and 1.5 deg
axe.axvspan(*SW3, color=C["tint"], alpha=0.45, lw=0, zorder=0.5)
axe.axvspan(*SW1, color=C["tint"], alpha=0.95, lw=0, zorder=0.6)
axe.plot(t, 100 * passed(t), color=C["tir"], lw=1.1, zorder=3)
h_cut = axe.axvline(TILT_CUT, color="0.25", lw=0.6, ls=(0, (3.0, 1.8)), zorder=1)
v0, v5 = 100 * float(passed(0.0)), 100 * float(passed(TILT))
h_rest, = axe.plot([0.0], [v0], ls="none", marker="o", ms=4.0, mfc="white", mec=C["tir"], mew=0.8, zorder=4)
h_tilt, = axe.plot([TILT], [v5], ls="none", marker="o", ms=4.0, mfc=C["tir"], mec="k", mew=0.5, zorder=4)
axe.text(TILT + 0.2, v5 - 4.5, f"{v5:.0f}%", fontsize=LS, ha="left", va="top")
axe.set_xlim(-1, 7); axe.set_ylim(-5, 105)
axe.set_xticks([0, 2, 4, 6]); axe.set_yticks([0, 50, 100])
axe.set_xlabel("Tilt of the mirror (°)"); axe.set_ylabel("Light passed (%)")
hb1, hb3 = Patch(fc=C["tint"], alpha=0.95, ec="none"), Patch(fc=C["tint"], alpha=0.45, ec="none")
axe.legend(handles=[h_cut, h_rest, h_tilt, hb1, hb3],
           labels=["Critical angle", "Mirror at rest", f"Mirror tilted {TILT:g}°", "Networks, swing 1° (Figs 2, 3)",
                   "Networks, swing 3° (Figs 4, 5)"], loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=False,
           fontsize=6, handlelength=1.6,
           handletextpad=0.5, borderaxespad=0.4, labelspacing=0.3)
title(XE - 10.5, ROW3 + TB - TCAP, "e")

# ================================================================== data and checks
with open("fig1_data.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=["panel", "item", "series", "distance_um", "relative_power", "tilt_deg", "incidence_deg",
                                        "light_passed"])
    wr.writeheader()
    wr.writerow(dict(panel="b", item="light passed by the long face", tilt_deg=TILT, incidence_deg=round(META_B["meta"]["incidence_long"], 2),
                     light_passed=round(META_B["meta"]["passed"], 4)))
    wr.writerow(dict(panel="b", item="light reflected by the long face", tilt_deg=TILT, light_passed=round(META_B["meta"]["reflected"], 4)))
    for j, ((r, p), cdeg) in enumerate(zip(LAND, contrib)):
        wr.writerow(dict(panel="c", item=f"beam {j + 1}", distance_um=10 * r, relative_power=p, tilt_deg=round(float(cdeg), 3)))
    wr.writerow(dict(panel="c", item="sum", tilt_deg=round(float(contrib.sum()), 3)))
    for tr_, tl in ((tr_r, 0.0), (tr_t, TILT)):
        wr.writerow(dict(panel="d", item="tilted" if tl else "at rest", tilt_deg=tl, incidence_deg=round(tr_["incidence_long"], 2),
                         light_passed=round(tr_["passed"], 4)))
    wr.writerow(dict(panel="d", item="critical angle", incidence_deg=round(THETA_C, 2)))
    for lo_, hi_, s_ in ((SW1[0], SW1[1], "swing 1 deg"), (SW3[0], SW3[1], "swing 3 deg")):
        wr.writerow(dict(panel="e", item=f"working range, {s_}", series="tilt from", tilt_deg=lo_))
        wr.writerow(dict(panel="e", item=f"working range, {s_}", series="tilt to", tilt_deg=hi_))
    wr.writerows(dict(panel="e", series="activation: light passed against the tilt", tilt_deg=round(float(a_), 2),
                      light_passed=round(float(b_), 4)) for a_, b_ in zip(t[::30], passed(t[::30])))
ON_IMAGE = MAP_TEXTS
for t_ in ON_IMAGE:                                     # white labels on the maps: on images by design
    t_.set_visible(False)
ink = ink_overlaps(fig)
for t_ in ON_IMAGE:
    t_.set_visible(True)
problems = [p for p in save(fig, "fig1") if p != "bitmap in the SVG"]
problems += ink
fig.savefig("fig1.png", dpi=220)                       # the preview, under 1.5 MB
print("figure", W_MM, "x", round(H_MM, 1), "mm; a", round(A_IMG, 1), "mm high; b", round(WB, 1), "x", B_H, "mm")
print("b: passed", round(META_B["meta"]["passed"], 4), "reflected", round(META_B["meta"]["reflected"], 4), "| d: tilted",
      round(tr_t["incidence_long"], 2), "deg passes", round(tr_t["passed"], 4), "| at rest", round(tr_r["incidence_long"], 2))
print("c: tilt from each beam", [round(float(c), 2) for c in contrib], "sum", round(float(contrib.sum()), 2))
print("e: light passed at rest", round(v0, 2), "% | tilted", TILT, "deg", round(v5, 2), "% | at the ends of swing 1 deg",
      [round(100 * float(passed(x)), 1) for x in SW1], "| swing 3 deg", [round(100 * float(passed(x)), 1) for x in SW3])
print("problems:", problems)
