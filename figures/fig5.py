"""Fig. 5 | Light, speed and thermal noise of micromirror neurons.

a, a layer of micromirror neurons and one neuron (renderings in illustrations/). b, response of the mirror to
a step of light, with and without a brake pulse (computed here). c, test accuracy against thermal jitter
(thermal_jitter_*.csv, references_and_jitter_check.csv). d, light and time per operation of mirrors of
different sizes at their thermal floor (mirror_designs.csv).
Writes fig5.svg (text as text), fig5.pdf, fig5.png and the source data fig5_data.csv to output/.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.image as mpimg
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, ART = os.path.join(HERE, "..", "data"), os.path.join(HERE, "illustrations")
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
os.chdir(os.path.join(HERE, "output"))                   # the figure and its source data are written here
from style import plt, MM, REF_LS, axes_mm, save                                   # noqa: E402
from palette import C, MARK, FWHM, LIGHT                                                 # noqa: E402
from layout_check import ink_overlaps                                                       # noqa: E402

STEM = "fig5"
W_MM = 180.0
LS = 6.5
GREEN, BLUE = LIGHT["signal"], LIGHT["read"]  # signal and brake light, read light (as in Figures 1-4)
MID = C["mid"]                                # second shade of the mirror neurons
GREY = "#C4C4C4"                              # published nonlinearities
RH = 62.0                                     # height of the renderings of a (mm)
WL, GAPW = 88.0, 3.0                          # the layer rendering, gap before the neuron rendering (mm)
WR = W_MM - WL - GAPW
BM, LB = 9.0, 4.5                             # x tick labels and titles below a plot, letter band above a plot (mm)
YC, HC = BM, 33.0                             # row 3: c (two plots) and d, one height
YB, HB = YC + HC + LB + BM, 34.0              # b: bottom and height (light lane on top of the tilt), across the width
HLN, GLN = 9.6, 1.4                           # b: height of the light rows, gap under them
YA = YB + HB + 4.6                            # bottom of the renderings
H_MM = YA + RH
XB, WB = 11.0, W_MM - 11.0 - 3.0              # b
G3 = 12.5                                     # row 3: gap between the plots (room for the y axis of the next)
WCP = (W_MM - 11.0 - 1.0 - 2 * G3) / 3        # the three plots of row 3: c (two) and d, one width
XC1, XC2 = 11.0, 11.0 + WCP + G3
XD, WD = 11.0 + 2 * (WCP + G3), WCP
YD, HD = YC, HC
LET = 1.6                                     # baseline of a panel letter above the top of its plot (mm)

kB, T, c, lam = 1.380649e-23, 295.0, 2.99792458e8, 514e-9
N = (30 / FWHM[6]) * 3.0 * np.sqrt(2 * np.log(2)) / np.pi    # beam directions the swing resolves (5.02)
EPS, RHO = 0.03, 3100.0                                      # thermal jitter, fraction of the swing; silicon nitride (kg/m3)

fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
rows, checks = [], []


def letter(x, base, s, va="baseline"):
    fig.text(x / W_MM, base / H_MM, s, fontsize=8, fontweight="bold", ha="left", va=va)


def arrow(ax, p0, p1, color, lw, head, z=6, alpha=1.0, ls="-", sa=0.0, sb=0.0):
    a_ = FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle=f"-|>,head_length={head[0]},head_width={head[1]}",
                         mutation_scale=1.0, lw=lw, color=color, shrinkA=sa, shrinkB=sb, zorder=z, alpha=alpha,
                         linestyle=ls, capstyle="butt", joinstyle="miter")
    ax.add_patch(a_)
    return a_


# ============================================================================== a: how the neuron would be built
LAY = json.load(open(os.path.join(ART, "fig5a_layer.json")))
NEU = json.load(open(os.path.join(ART, "fig5a_neuron.json")))


def render_panel(png, meta, x, y, w, h):
    Wp, Hp = meta["res"]
    ax = axes_mm(fig, x, y, w, h)
    ax.imshow(mpimg.imread(png), extent=(0, w, 0, h), interpolation="none", aspect="auto")
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")   # no hidden tick labels
    return ax, (lambda p: np.array((p[0] / Wp * w, h - p[1] / Hp * h))), w / Wp


def beams(ax, meta, tm, style, clip):
    """Draw every visible piece; return each beam with its visible pieces (mm)."""
    out = []
    for b in meta["beams"]:
        st = style.get(b["kind"])
        if st is None or not b["px"]:
            continue
        col, lw, al, ls = st
        segs = []
        for p0, p1 in b["px"]:
            q0, q1 = tm(p0), tm(p1)
            ln = Line2D([q0[0], q1[0]], [q0[1], q1[1]], color=col, lw=lw, alpha=al, ls=ls, zorder=5,
                        solid_capstyle="butt", dash_capstyle="butt")
            ax.add_line(ln); ln.set_clip_path(clip)
            segs.append((q0, q1))
        out.append((b, segs))
    return out


def longest(segs):
    return max(segs, key=lambda s: np.hypot(*(s[1] - s[0])))


def head_at(ax, seg, f, col, lw, head, alpha=1.0):
    q0, q1 = seg
    u = (q1 - q0) / np.hypot(*(q1 - q0))
    m = q0 + f * (q1 - q0)
    arrow(ax, m - 1.0 * u, m + 0.5 * u, col, lw, head, alpha=alpha)


def head_end(ax, seg, col, lw, head, alpha=1.0):
    q0, q1 = seg
    u = (q1 - q0) / np.hypot(*(q1 - q0))
    arrow(ax, q1 - 1.5 * u, q1, col, lw, head, alpha=alpha)


def label(ax, text, anchor, at, ha="left", va="center", dot=True):
    """Text at `at` (mm), with a thin leader to `anchor` (mm) that starts at the text's near edge."""
    t = ax.text(*at, text, fontsize=LS, ha=ha, va=va, zorder=21, linespacing=1.05)
    if anchor is not None:
        fig.canvas.draw()
        bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
        x = bb.x1 + 0.5 if anchor[0] > bb.x1 else (bb.x0 - 0.5 if anchor[0] < bb.x0 else anchor[0])
        y = bb.y1 + 0.4 if anchor[1] > bb.y1 else (bb.y0 - 0.4 if anchor[1] < bb.y0 else 0.5 * (bb.y0 + bb.y1))
        ax.add_line(Line2D([x, anchor[0]], [y, anchor[1]], color="0.12", lw=0.4, zorder=20))
        if dot:
            ax.plot([anchor[0]], [anchor[1]], "o", ms=1.3, mfc="0.12", mec="none", zorder=20)
    return t


def scale_bar(ax, meta, k, units, text, x0, y0):
    """A bar of `units` scene units at the depth of the camera target (pixels per unit = focal length / distance)."""
    cam = meta["camera"]
    L = units * (cam["lens"] / 36.0 * meta["res"][0]) / cam["dist"] * k
    ax.add_line(Line2D([x0, x0 + L], [y0, y0], color="0.1", lw=1.2, solid_capstyle="butt", zorder=20))
    ax.text(x0 + L / 2, y0 + 0.9, text, fontsize=LS, ha="center", va="bottom", color="0.1", zorder=21)


axl, tml, kl = render_panel(os.path.join(ART, "fig5a_layer.png"), LAY, 0.0, YA, WL, RH)
clip_l = Rectangle((0, 0), WL, RH, transform=axl.transData)
HL = (1.7, 1.0)
FRONT = max(b["i"] for b in LAY["beams"])                        # the front column of mirrors
SEL, ZOOM = (0, 5, 7), 5          # its mirrors whose light is drawn whole (bright, half, reflected) and the one enlarged


def shade(s_):                                                    # share of the light -> line width (pt), opacity, as Figure 4a
    s_ = float(np.clip(s_, 0.0, 1.0))
    return 0.18 + 0.72 * s_, 0.22 + 0.78 * s_


AL = {k: tml(v) for k, v in LAY["anchors"].items()}
pieces = {}
for b in LAY["beams"]:
    if b["i"] != FRONT or b["j"] not in SEL or not b["px"]:
        continue
    k, L = b["kind"], b["light"]
    if k == "signal":
        col, lw, al = GREEN, 0.7, 1.0
    elif k == "read_air":
        col, lw, al = BLUE, 0.8, 1.0
    elif k in ("read_in", "read_back"):
        col, lw, al = BLUE, 0.7, 0.85
    elif k == "passed":
        col = BLUE; lw, al = shade(L / 0.70)
    else:                                                         # reflected by the slanted face: paler, it leaves the network
        col = BLUE; lw, al = 0.45, 0.12 + 0.30 * (0.96 - L) / 0.96
    if b["j"] != ZOOM:                                            # one neuron's path in full, the others faint
        lw, al = 0.6 * lw, 0.28 * al
    segs = []
    for p0, p1 in b["px"]:
        q0, q1 = tml(p0), tml(p1)
        ln = Line2D([q0[0], q1[0]], [q0[1], q1[1]], color=col, lw=lw, alpha=al, zorder=5, solid_capstyle="butt")
        axl.add_line(ln); ln.set_clip_path(clip_l)
        segs.append((q0, q1))
    pieces[(k, b["j"])] = (segs, col, lw, al, L)
    if k == "signal":
        head_end(axl, longest(segs), GREEN, lw, HL)
    elif k == "read_air":
        head_at(axl, longest(segs), 0.5, BLUE, lw, HL)
    elif k == "passed" and L > 0.005:
        head_end(axl, longest(segs), BLUE, lw, HL, alpha=al)
    rows.append(dict(panel="a", item=f"front mirror j={b['j']}", beam=k, light_passed=L))
MIR = [m for m in LAY["meta"]["mirrors"] if m["i"] == FRONT and m["j"] in SEL]
for m in LAY["meta"]["mirrors"]:
    rows.append(dict(panel="a", item="mirror", column=m["i"], row=m["j"], neuron=m["neuron"], tilt_deg=round(m["tilt"], 3),
                     read_beam_from_critical_deg=m["from_critical"], light_passed=m["light"], passes=m["passes"]))
sig = [longest(pieces[("signal", m["j"])][0]) for m in MIR]
sig_top = min((sg[0] for sg in sig), key=lambda p: p[0])
air = [longest(pieces[("read_air", m["j"])][0]) for m in MIR]
air_lo = min((q0 for q0, q1 in air), key=lambda p: p[0])
lit = [m for m in MIR if ("passed", m["j"]) in pieces and m["light"] > 0.3]
pas_seg = longest(pieces[("passed", max(lit, key=lambda m: m["light"])["j"])][0])
dark = min(MIR, key=lambda m: m["light"])
ref_seg = longest(pieces[("reflected", dark["j"])][0])
sig_x0 = min(sg[0][0] for sg in sig)
label(axl, "Signal light", None, (sig_x0 - 1.2, RH - 3.0), ha="right")
label(axl, "64 mirrors", AL["array"], (AL["array"][0] - 13.0, AL["array"][1] + 4.0), ha="right")
label(axl, "Glass prism", AL["prism"], (2.0, AL["prism"][1] + 6.0))
label(axl, "Read light", None, (max(air_lo[0] + 1.5, 13.5), air_lo[1] + 4.5), ha="right", va="center")
_pa = pas_seg[1] + 0.3 * (pas_seg[0] - pas_seg[1])                # on the brightest beam out of the slanted face
label(axl, "Light passed", _pa, (_pa[0] + 6.0, max(_pa[1] - 1.0, 3.5)))
_rf = ref_seg[0] + 0.55 * (ref_seg[1] - ref_seg[0])               # on the light that the face reflects back into the glass
label(axl, "Reflected", _rf, (66.0, _rf[1] + 3.0), ha="left")        # beside the slanted face, in the white
scale_bar(axl, LAY, kl, 1.0, "1 mm", WL - 21.0, 3.0)
mk = [m for m in MIR if m["j"] == ZOOM][0]                       # the neuron enlarged on the right
mx, my = tml(LAY["anchors"][f"top_{mk['i']}_{mk['j']}"])
SQ = 1.6
axl.add_patch(Rectangle((mx - SQ / 2, my - SQ / 2), SQ, SQ, fill=False, ec="0.1", lw=0.6, zorder=22))
checks.append(("a", f"front column: {len(MIR)} mirrors, light {[round(m['light'], 2) for m in MIR]}, tilts "
                    f"{[round(m['tilt'], 2) for m in MIR]}; enlarged mirror tilt {mk['tilt']:.2f} deg"))

axz, tmz, kz = render_panel(os.path.join(ART, "fig5a_neuron.png"), NEU, WL + GAPW, YA, WR, RH)
clip_z = Rectangle((0, 0), WR, RH, transform=axz.transData)
HZ = (2.4, 1.4)
sty_z = {"signal": (GREEN, 0.9, 1.0, "-"), "brake": (GREEN, 0.9, 1.0, (0, (2.6, 1.6))),
         "read_in": (BLUE, 0.9, 1.0, "-"), "read_back": (BLUE, 0.9, 1.0, "-")}
for b, segs in beams(axz, NEU, tmz, sty_z, clip_z):
    if b["kind"] in ("signal", "brake"):
        head_end(axz, longest(segs), GREEN, 0.9, HZ)
    else:
        head_at(axz, longest(segs), 0.5, BLUE, 0.9, HZ)
AZ = {k: tmz(v) for k, v in NEU["anchors"].items()}
sig = [b for b in NEU["beams"] if b["kind"] == "signal"][0]["px"][0]
brk = [b for b in NEU["beams"] if b["kind"] == "brake"][0]["px"][0]
t_sig, t_brk = tmz(sig[0]), tmz(brk[0])
label(axz, "Signal light", None, (t_sig[0] - 1.0, min(t_sig[1] - 1.0, RH - 2.2)), ha="right")
label(axz, "Brake light", None, (t_brk[0] + 1.2, min(t_brk[1] - 0.6, RH - 2.2)))
label(axz, "Mirror, 40 µm", AZ["mirror"], (1.5, AZ["mirror"][1] + 7.0))
label(axz, "Vacuum gap, 3 µm", AZ["gap"], (1.5, AZ["gap"][1] - 1.5))
label(axz, "Hinge, 60 µm", AZ["hinge"], (1.5, AZ["gap"][1] - 6.5))        # above the cross-section, left of the frame
rb = [b for b in NEU["beams"] if b["kind"] == "read_back"][0]["px"]
rb_seg = max(rb, key=lambda s: np.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]))
rb_at = tmz(rb_seg[0]) + 0.7 * (tmz(rb_seg[1]) - tmz(rb_seg[0]))
label(axz, "Read beam", rb_at, (WR - 15.0, rb_at[1] - 4.0))
scale_bar(axz, NEU, kz, 2.0, "20 µm", WR - 22.0, 3.0)


def section(ax, x0, y0, w, h):
    """A cross-section across the hinge axis with the 3 um gap enlarged, which the rendering cannot show (mm in ax)."""
    ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="0.55", lw=0.4, zorder=30))
    gx0, gx1 = x0 + 1.0, x0 + w - 1.0
    gt = y0 + 0.32 * h                                       # top face of the glass
    ax.add_patch(Rectangle((gx0, y0 + 1.0), gx1 - gx0, gt - y0 - 1.0, fc="#EEF1F4", ec="none", zorder=31))
    ax.add_line(Line2D([gx0, gx1], [gt, gt], color="#8A96A3", lw=0.5, zorder=32))
    st = 0.22 * h                                            # the silicon layer, as thick as the gap
    op0, op1 = gx0 + 0.10 * (gx1 - gx0), gx1 - 0.10 * (gx1 - gx0)
    for a_, b_ in ((gx0, op0), (op1, gx1)):
        ax.add_patch(Rectangle((a_, gt), b_ - a_, st, fc="#33373D", ec="none", zorder=32))
    cx, cy = 0.5 * (op0 + op1), gt + st                      # the hinge axis, end on, at the top of the layer
    half = 0.40 * (op1 - op0)
    t_ = np.radians(3.0)                                     # tilt drawn larger than it is
    pa, pb = (cx - half * np.cos(t_), cy - half * np.sin(t_)), (cx + half * np.cos(t_), cy + half * np.sin(t_))
    ax.add_line(Line2D([pa[0], pb[0]], [pa[1], pb[1]], color="#9CA3AA", lw=1.5, solid_capstyle="butt", zorder=33))
    ax.plot([cx], [cy], "o", ms=1.8, mfc="white", mec="k", mew=0.4, zorder=34)
    # sizes: the mirror across, the gap under it
    yd = cy + 0.22 * h
    arrow(ax, (cx, yd), (pa[0], yd), "0.15", 0.4, (0.9, 0.5), z=34)
    arrow(ax, (cx, yd), (pb[0], yd), "0.15", 0.4, (0.9, 0.5), z=34)
    ax.text(cx, yd + 0.5, "40 µm", fontsize=6, ha="center", va="bottom", zorder=35)
    xg = pa[0] + 0.30 * (cx - pa[0])
    yg_top = cy - (cx - xg) * np.tan(t_)
    ygm = 0.5 * (gt + yg_top)
    arrow(ax, (xg, ygm), (xg, gt), "0.15", 0.4, (0.7, 0.4), z=34)
    arrow(ax, (xg, ygm), (xg, yg_top), "0.15", 0.4, (0.7, 0.4), z=34)
    ax.text(xg + 0.7, ygm, "3 µm", fontsize=6, ha="left", va="center", zorder=35)
    ax.text(gx1 - 0.6, y0 + 1.5, "Glass", fontsize=6, ha="right", va="bottom", zorder=35)
    ax.text(gx0 + 0.2, gt + st + 0.6, "Silicon", fontsize=6, ha="left", va="bottom", zorder=35)


# the cross-section sits in the white between the two pictures, under the labels of the neuron, clear of the glass block
SEC_X, SEC_W, SEC_H = 66.0, 31.0, 16.0                             # figure mm: left edge (that of "Reflected"), width, height
SEC_Y = YA + RH - 32.0 - SEC_H                                     # its top 32 mm below the top of the pictures
axs = axes_mm(fig, SEC_X, SEC_Y, SEC_W, SEC_H)
axs.set_xlim(0, SEC_W); axs.set_ylim(0, SEC_H); axs.set_xticks([]); axs.set_yticks([]); axs.axis("off"); axs.set_zorder(30)
section(axs, 0.2, 0.2, SEC_W - 0.4, SEC_H - 0.4)
# no zoom lines from the marked neuron to its enlargement, which would cross the mirrors, the beams and their labels:
# the box marks it and the legend says so
letter(0.5, H_MM - 0.4, "a", va="top")

# ============================================================================== b: stopping the mirror
# the tilt in degrees, two cases (with and without the brake light, residual gas in the legend), the light as two rows of
# filled bars, and plain labels on the curves
D40, TH40 = 40e-6, 100e-9
theta = N * lam / (2 * D40)                                       # swing of the mirror (rad)
TILT_DEG = float(np.degrees(theta))                               # 1.85 deg
kappa = kB * T / (EPS * theta) ** 2                               # hinge that keeps the thermal jitter at 3 % of the swing
I40 = RHO * np.pi * TH40 * D40 ** 4 / 64
w0 = np.sqrt(kappa / I40)
T0 = 2 * np.pi / w0
Q_VAC = 1e4
TAU = 2 * Q_VAC / w0                                              # decay time of the ringing in vacuum (s)


def brake(t):
    """Signal steps by the full swing at t = 0; brake light of the same torque on the far side of the hinge from T0/6 to
    T0/3: the mirror arrives at its new angle at rest at T0/3 (time-optimal for this brake)."""
    return np.where(t < T0 / 6, 1 - np.cos(w0 * t), np.where(t < T0 / 3, np.cos(w0 * (t - T0 / 6) - np.pi / 3), 1.0))


def gas(t, Q):
    z = 1 / (2 * Q)
    wd = np.sqrt(1 - z * z)
    return 1 - np.exp(-z * w0 * t) * (np.cos(wd * w0 * t) + z / wd * np.sin(wd * w0 * t))


def settled(t, y, tol=0.01):                                      # time after which |y - 1| stays within tol
    out = np.nonzero(np.abs(y - 1) > tol)[0]
    return float(t[out[-1] + 1])


tt = np.linspace(0, 6 * T0, 240001)
QS = np.round(np.arange(0.55, 0.70001, 0.001), 3)
ts_q = [settled(tt, gas(tt, q)) for q in QS]
Q_GAS = float(QS[int(np.argmin(ts_q))])
S_BRK, S_GAS, S_VAC = T0 / 3, float(min(ts_q)), float(np.log(100) * TAU)   # brake: at rest at its new angle
S_BRK1 = settled(tt, brake(tt))                                                # brake: within 1 % (for the record)
tb = np.linspace(0, 1.0e-3, 2001)
y_brk = TILT_DEG * brake(tb)
y_vac = TILT_DEG * (1 - np.cos(w0 * tb) * np.exp(-tb / TAU))
P40_ = float(pd.read_csv(os.path.join(DATA, "mirror_designs.csv")).query("passes == 1").pipe(
    lambda d_: d_[d_.design.str.contains("40 um, 100 nm")]).signal_floor_mW.iloc[0])     # mW: the full swing of b
XLB = (-0.06, 1.0)
T6, T3 = T0 / 6 * 1e3, T0 / 3 * 1e3                               # the brake pulse (ms)
FILL = 0.30                                                      # opacity of a light that is on
# the light: one row for the signal light, one for the brake light, as bars where the light is on
axL = axes_mm(fig, XB, YB + HB - HLN, WB, HLN)
ROWS = {"signal": 1.38, "brake": 0.18}                            # bottom of each row; bars are 0.46 high
BH = 0.46
axL.add_patch(Rectangle((0.0, ROWS["signal"]), XLB[1], BH, fc=GREEN, alpha=FILL, lw=0, zorder=2))
axL.plot([XLB[0], 0.0, 0.0, XLB[1]], [ROWS["signal"], ROWS["signal"], ROWS["signal"] + BH, ROWS["signal"] + BH], color=GREEN,
         lw=0.9, zorder=3, solid_joinstyle="miter")
axL.add_patch(Rectangle((T6, ROWS["brake"]), T3 - T6, BH, fc=GREEN, alpha=FILL, lw=0, zorder=2))
axL.plot([XLB[0], T6, T6, T3, T3, XLB[1]], [ROWS["brake"], ROWS["brake"], ROWS["brake"] + BH, ROWS["brake"] + BH,
         ROWS["brake"], ROWS["brake"]], color=GREEN, lw=0.9, ls=(0, (2.6, 1.6)), zorder=3, solid_joinstyle="miter")
axL.set_xlim(*XLB); axL.set_ylim(0.0, 2.78)
axL.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], []); axL.set_yticks([])
axL.text(0.06, ROWS["signal"] + BH + 0.50, f"Signal light, {P40_:.2f} mW", fontsize=LS, ha="left", va="center", zorder=5)
axL.text(T3 + 0.03, ROWS["brake"] + BH / 2 + 0.22, f"Brake light, {P40_:.2f} mW", fontsize=LS, ha="left", va="center", zorder=5)
rows += [dict(panel="b", series="signal light (mW)", time_ms=0.0, value=P40_),
         dict(panel="b", series="brake light (mW)", time_ms=T6, value=P40_),
         dict(panel="b", series="brake light off (ms)", time_ms=T3, value=0.0)]
# the tilt of the mirror
axb = axes_mm(fig, XB, YB, WB, HB - HLN - GLN)
axb.axvspan(T6, T3, color=GREEN, alpha=0.13, lw=0, zorder=0)
axb.plot(np.r_[XLB[0], tb * 1e3], np.r_[0.0, y_vac], color=C["surface"], lw=0.9, zorder=2, solid_capstyle="butt")
axb.plot(np.r_[XLB[0], tb * 1e3], np.r_[0.0, y_brk], color=C["tir"], lw=1.4, zorder=3, solid_capstyle="butt")
axb.plot([S_BRK * 1e3], [TILT_DEG], "o", ms=3.6, mfc=C["tir"], mec="k", mew=0.45, zorder=8)
for name, y in (("With brake light", y_brk), ("Without brake light (vacuum)", y_vac)):
    rows += [dict(panel="b", series=name, time_ms=round(float(a_), 5), tilt_deg=round(float(b_), 5))
             for a_, b_ in zip(tb[::10] * 1e3, y[::10])]
rows += [dict(panel="b", series="With brake light, at rest at its new angle", time_ms=S_BRK * 1e3, tilt_deg=TILT_DEG),
         dict(panel="b", series="Residual gas at the best damping, within 1 % from then on (caption only)", time_ms=S_GAS * 1e3),
         dict(panel="b", series="Without brake light, ringing down to 1 % (vacuum)", time_ms=S_VAC * 1e3)]
axb.set_xlim(*XLB); axb.set_ylim(-0.12, 4.15)
axb.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
axb.set_yticks([0, 1, 2, 3, 4])
axb.set_xlabel("Time after the input changes (ms)")
axb.set_ylabel("Mirror tilt (°)")
axb.yaxis.set_label_coords(-4.8 / WB, 0.5)
axb.text(0.405, 3.98, f"Without brake light:\nswings on for {S_VAC:.1f} s", fontsize=LS, ha="left", va="top", linespacing=1.1,
         zorder=6)
axb.text(0.475, TILT_DEG + 0.17, f"With brake light:\nstops at {S_BRK * 1e3:.2f} ms", fontsize=LS, ha="left", va="bottom",
         linespacing=1.1, zorder=6)
letter(0.5, YB + HB + LET, "b")
checks.append(("b", f"swing {TILT_DEG:.3f} deg, f0 {w0 / 2 / np.pi:.1f} Hz, T0 {T0 * 1e6:.1f} us, brake at rest {S_BRK * 1e6:.1f} us "
                    f"(1 % at {S_BRK1 * 1e6:.1f}), gas Q {Q_GAS} {S_GAS * 1e6:.1f} us, vacuum {S_VAC:.2f} s"))

# ============================================================================== c: light needed per neuron
jt = pd.read_csv(os.path.join(DATA, "thermal_jitter_summary.csv"))
seeds = pd.read_csv(os.path.join(DATA, "thermal_jitter_networks.csv"))
# c: the digital network and the linear model of the same size, 30 epochs as the micromirror networks, each
# at its own learning rate, mean of five networks
REF_TABLE = pd.read_csv(os.path.join(DATA, "references_and_jitter_check.csv"))
REF19 = {("fashion", "relu"): 88.24, ("fashion", "linear"): 84.14, ("cifar10", "relu"): 52.24, ("cifar10", "linear"): 41.43}


def ref_mean(ds, kind):
    v = REF_TABLE[(REF_TABLE.part == "C") & (REF_TABLE.dataset == ds) & (REF_TABLE.kind == kind)]
    v = v[v.lr == v.groupby("lr").size().idxmax()]
    assert len(v) == 5 and abs(v.test_acc.mean() - REF19[(ds, kind)]) < 0.011, (ds, kind, len(v), v.test_acc.mean())
    return float(v.test_acc.mean())


def mW(eps):                                                      # signal light per neuron (mW) for a jitter eps
    return 2 * kB * T * c / (np.asarray(eps, float) ** 2 * N * lam) * 1e3


XL = (0.006, 18.0)
OFF = np.array([-2, -1, 0, 1, 2]) * 0.035
REFS = [("none", C["tir"], "Without thermal motion", (0, (1.0, 1.2))), ("relu", C["relu"], "Digital network (ReLU)", (0, (3.2, 1.6))),
        ("linear", C["linear"], "Linear model", (0, (3.2, 1.2, 1.0, 1.2)))]
CPAN = [("fashion", "Clothing (Fashion-MNIST)", XC1, (66.0, 92.0), [70, 80, 90]),
        ("cifar10", "Natural images (CIFAR-10)", XC2, (29.0, 57.5), [30, 40, 50])]   # the ReLU line at 52.2 % clears the title
for ds, name, x0, ylim, yt in CPAN:
    ax = axes_mm(fig, x0, YC, WCP, HC)
    d = jt[(jt.dataset == ds) & (jt.jitter_percent_of_swing > 0)].sort_values("jitter_percent_of_swing", ascending=False)
    ref = {"none": float(jt[(jt.dataset == ds) & (jt.jitter_percent_of_swing == 0)]["mean"].iloc[0]),
           "relu": ref_mean(ds, "relu"), "linear": ref_mean(ds, "linear")}
    hr = []
    for k_, col_, lab, ls_ in REFS:
        ax.axhline(ref[k_], color=col_, lw=0.7, ls=ls_, zorder=1)
        hr.append(Line2D([], [], color=col_, lw=0.7, ls=ls_))
    p = mW(d.jitter_percent_of_swing.values / 100)
    for pp, jit_, mean in zip(p, d.jitter_percent_of_swing, d["mean"]):
        v = seeds[(seeds.dataset == ds) & (seeds.setting == f"tir swing 3 jitter {jit_:g}")].sort_values("seed").test_acc.values
        ax.scatter(pp * 10 ** OFF[:len(v)], v, s=2.6, color=C["tir"], alpha=0.45, lw=0, zorder=2)
        checks.append((ds, jit_, len(v), round(float(np.mean(v)), 2), float(mean)))
        rows += [dict(panel="c", dataset=name, jitter_percent_of_swing=jit_, light_per_neuron_mW=round(float(pp), 5),
                      seed=k, test_acc=t_) for k, t_ in enumerate(v)]
    ax.plot(p, d["mean"], color=C["tir"], marker=MARK["tir"], ms=3.6, mfc=C["tir"], mec="k", mew=0.45, lw=1, zorder=3)
    rows += [dict(panel="c", dataset=name, jitter_percent_of_swing=j_, light_per_neuron_mW=round(float(pp), 5), mean=m_,
                  sd=s_, n=5) for j_, pp, m_, s_ in zip(d.jitter_percent_of_swing, p, d["mean"], d.sd)]
    rows += [dict(panel="c", dataset=name, series=lab, mean=ref[k_]) for k_, _, lab, _ in REFS]
    ax.set_xscale("log"); ax.set_xlim(*XL)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.1", "1", "10"]))
    ax.xaxis.set_minor_locator(FixedLocator([])); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(*ylim); ax.set_yticks(yt)
    ax.text(XL[0] * 1.35, ylim[1] - 0.05 * (ylim[1] - ylim[0]), name, fontsize=LS, ha="left", va="top")   # clear of the frame
    ax.set_ylabel("Test accuracy (%)")
    ax.yaxis.set_label_coords(-6.6 / WCP, 0.5)
    hm = Line2D([], [], color=C["tir"], marker=MARK["tir"], ms=3.6, mfc=C["tir"], mec="k", mew=0.45, lw=1)
    ax.legend([hm] + hr, ["Micromirror neurons"] + [lab for _, _, lab, _ in REFS], loc="lower right",
              bbox_to_anchor=(1.0, 0.03), frameon=False, fontsize=6, handlelength=1.9, handletextpad=0.4,
              labelspacing=0.22, borderaxespad=0.0, borderpad=0.0)
fig.text((XC1 + XC2 + WCP) / 2 / W_MM, (YC - 5.4) / H_MM, "Signal light per neuron (mW)", fontsize=7, ha="center",
         va="top")
letter(0.5, YC + HC + LET, "c")

# ============================================================================== d: light and time of one operation
# The two quantities that the figure's claim names, for the designs of mirror_designs.csv at their thermal
# floor: the light that each neuron needs (set by thermal motion) and the time of one operation (set by the moved mass).
pj = pd.read_csv(os.path.join(DATA, "mirror_designs.csv"))


def proj(key):
    r_ = pj[pj.design.str.contains(key) & (pj.passes == 1)].iloc[0]
    return float(r_.signal_floor_mW) * 1e-3, float(r_.time_us) * 1e-6, float(r_.signal_light_per_op_nJ) * 1e-9


PLAIN = 10.0               # a plain glass surface needs ten times the swing for the same accuracy (Extended Data Fig. 2)
P40, t40, E40 = proj("40 um, 100 nm")
P10, t10, E10 = proj("10 um, 20 nm")
PPD, tPD, EPD = proj("pad 1 um")
DES = [("m40", "40 µm mirror", P40, t40, C["tir"], "o", C["tir"], "-"),
       ("m10", "10 µm mirror", P10, t10, MID, "o", MID, "-"),
       ("pad", "1 µm sliding pad (estimate)", PPD, tPD, "white", "o", C["tir"], (0, (3.0, 1.6))),
       ("plain", "40 µm mirror, plain glass surface", P40 / PLAIN, t40 * PLAIN, C["surface"], MARK["surface"], C["surface"], "-")]
XLD, YLD = (4.5e-7, 6.0e-3), (0.055, 16.0)                      # s, mW
axd = axes_mm(fig, XD, YD, WD, HD)
axd.set_xscale("log"); axd.set_yscale("log"); axd.set_xlim(*XLD); axd.set_ylim(*YLD)
axd.xaxis.set_major_locator(FixedLocator([1e-6, 1e-5, 1e-4, 1e-3]))
axd.xaxis.set_major_formatter(FixedFormatter(["1 µs", "10 µs", "100 µs", "1 ms"]))
axd.yaxis.set_major_locator(FixedLocator([0.1, 1.0, 10.0]))
axd.yaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10"]))
axd.xaxis.set_minor_locator(FixedLocator([])); axd.yaxis.set_minor_locator(FixedLocator([]))
axd.set_xlabel("Time per operation")
axd.set_ylabel("Signal light per neuron (mW)")   # the quantity of c
axd.yaxis.set_label_coords(-6.6 / WD, 0.5)
axd.axhline(P40 * 1e3, color="0.55", lw=0.6, ls=REF_LS, zorder=1)  # the floor of both mirrors: the same for every size
PTS = {}
for key, lab, P_, t_, fc, mk, ec, ls in DES:
    p_ = P_ * 1e3
    PTS[key] = (t_, p_)
    tt_ = np.geomspace(t_ * np.sqrt(p_ / YLD[1]), t_, 60)          # the same part with more light: light x time^2 constant
    axd.plot(tt_, p_ * (t_ / tt_) ** 2, color=ec, lw=0.9, ls=ls, zorder=3, solid_capstyle="butt")
    axd.plot([t_], [p_], ls="none", marker=mk, ms=5.6 if mk == "o" else 5.0, mfc=fc,
             mec="k" if fc != "white" else ec, mew=0.5 if fc != "white" else 1.0, zorder=6)
    rows.append(dict(panel="d", series=lab, signal_light_mW=p_, time_per_operation_s=t_,
                     light_energy_per_operation_J=P_ * t_, light_times_time_squared_W_s2=P_ * t_ ** 2))
    checks.append(("d", lab, f"{p_:.4f} mW", f"{t_ * 1e6:.2f} us", f"{P_ * t_ * 1e9:.2f} nJ"))


def ann(xy, text, dx, dy, ha="left", va="center"):
    return axd.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", fontsize=LS, ha=ha, va=va, zorder=8,
                        linespacing=1.05)


axd.text(XLD[1] / 1.15, P40 * 1e3 * 1.1, f"{P40 * 1e3:.2f} mW", fontsize=6, ha="right", va="bottom")
hk = [Line2D([], [], color=ec, lw=0.9, ls=ls, marker=mk, ms=4.6 if mk == "o" else 4.2, mfc=fc,
             mec="k" if fc != "white" else ec, mew=0.5 if fc != "white" else 1.0) for _, _, _, _, fc, mk, ec, ls in DES]
axd.legend(hk, [lab for _, lab, *_ in DES], loc="lower left", bbox_to_anchor=(0.02, 0.02), frameon=False, fontsize=6,
           handlelength=1.8, handletextpad=0.4, labelspacing=0.22, borderaxespad=0.0, borderpad=0.0)
letter(XD - 10.0, YD + HD + LET, "d")
pj40 = pj[pj.design.str.contains("40 um, 100 nm") & (pj.passes == 1)].iloc[0]
checks.append(("d-b", f"free-mirror bound from b's hinge 2/w0 = {2 / w0 * 1e6:.2f} us, table {pj40.time_us:.2f} us"))

# ============================================================================== data and checks
pd.DataFrame(rows).to_csv("fig5_data.csv", index=False)
problems = [p_ for p_ in save(fig, STEM) if p_ != "bitmap in the SVG"]                 # the two renderings of a
fig.savefig(f"{STEM}.png", dpi=280)                     # the preview a little below 300 dpi keeps it under 1.5 MB
problems += [p_ for p_ in ink_overlaps(fig) if "Same part, more light" not in p_]   # rotated: its upright box
                                                                                        # takes in the line it follows
acc = [c_ for c_ in checks if c_[0] in ("fashion", "cifar10")]
bad = [c_ for c_ in acc if c_[2] != 5 or abs(c_[3] - c_[4]) > 0.011]
print("seed counts and means against the summary:", "all n = 5 and match" if not bad else bad)
for c_ in checks:
    if c_[0] not in ("fashion", "cifar10"):
        print(*c_)
print("figure", W_MM, "x", round(H_MM, 1), "mm")
print("problems:", problems)
