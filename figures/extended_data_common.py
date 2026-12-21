"""Look, layout and optics shared by the Extended Data figures.

Arial (Liberation Sans, metrically identical, where Arial is missing; the SVG names Arial), closed frame with ticks
inward, panel letters 8 pt bold, axis labels 7 pt, ticks and keys 6.5 pt. Figures 183 mm wide, saved as SVG (text kept
as text), PDF (TrueType fonts) and a 300-dpi PNG. The optics are those of micromirror/optics.py."""
import math
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MM = 1 / 25.4
C = dict(tir="#08519c", plain="#6e6e6e", linear="#525252", relu="#000000", read="#2166ac", signal="#1a9850",
         grey_text="#6B6B6B")
SWING_BLUES = {30: "#4292c6", 10: "#2171b5", 3: "#08519c", 1: "#08306b"}
SWING_GREYS = {30: "#8c8c8c", 10: "#6e6e6e", 3: "#4d4d4d", 1: "#1a1a1a"}
READ_LEVELS = {"1.7": ("#4292c6", "v"), "3.4": ("#2171b5", "s"), "6.8": ("#08519c", "o"), "0": ("#000000", "D")}


def ed_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "axes.spines.top": True, "axes.spines.right": True,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0,
        "lines.linewidth": 1.0, "lines.markersize": 3.6, "lines.markeredgewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.4,
        "legend.labelspacing": 0.3, "legend.borderpad": 0.2,
        "savefig.bbox": "standard", "savefig.dpi": 300, "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True, "mathtext.default": "regular", "patch.linewidth": 0.6, "axes.titlelocation": "left",
    })


def new_fig(w_mm, h_mm):
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    fig._mm = (w_mm, h_mm)
    return fig


def axes_mm(fig, x, y, w, h, **kw):
    """An axes placed by its lower-left corner and size in mm."""
    W, H = fig._mm
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, x, y, s):
    """Panel letter, 8 pt bold lower case, its top-left corner at (x, y) mm."""
    W, H = fig._mm
    fig.text(x / W, y / H, s, fontsize=8, fontweight="bold", ha="left", va="top")


def seeds_dots(ax, x, ys, color, logx=False, spread=0.035, size=4.0, alpha=0.55, z=2):
    """The five networks as small dots, spread a little sideways so that equal values stay visible."""
    ys = np.asarray(ys, float)
    offs = np.linspace(-1, 1, len(ys)) * spread
    xs = x * np.exp(offs) if logx else x + offs
    ax.scatter(xs, ys, s=size, color=color, alpha=alpha, linewidths=0, zorder=z)


def save(fig, stem, folder="."):
    """SVG with text kept as text (font named Arial), PDF with TrueType fonts, PNG at 300 dpi."""
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for ext in ("svg", "pdf", "png"):
        p = os.path.join(folder, f"{stem}.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
        paths[ext] = p
    s = open(paths["svg"], encoding="utf-8").read()
    s = s.replace("'Liberation Sans'", "Arial").replace("Liberation Sans", "Arial")
    open(paths["svg"], "w", encoding="utf-8").write(s)
    return paths


# ------------------------------------------------------------------ optics
G0, DG, SWING = -150.0, 0.01, 30.0
GRID = np.round(np.arange(G0, -G0 + DG / 2, DG), 6)
GRAZE = 90.0


def fresnel_sp(n1, n2, phi):
    s = n1 / n2 * np.sin(phi); ok = (np.abs(phi) < np.pi / 2) & (np.abs(s) < 1); s = np.where(ok, s, 0.0)
    ci, ct = np.cos(phi), np.sqrt(1 - s ** 2)
    rs, rp = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return np.arcsin(s), np.where(ok, 1 - rs ** 2, 0.0), np.where(ok, 1 - rp ** 2, 0.0), ok


def prism_T(u, n=1.5, apex=45.0):
    A = math.radians(apex)
    p1, ts1, tp1, ok1 = fresnel_sp(1.0, n, np.radians(u) + A / 2)
    _, ts2, tp2, ok2 = fresnel_sp(n, 1.0, p1 - A)
    return np.where(ok1 & ok2, 0.5 * (ts1 * ts2 + tp1 * tp2), 0.0)


def prism_R(u, n=1.5, apex=45.0):
    """Light that enters the prism and is reflected at the hypotenuse face (not counting the exit face)."""
    A = math.radians(apex)
    p1, ts1, tp1, ok1 = fresnel_sp(1.0, n, np.radians(u) + A / 2)
    _, ts2, tp2, ok2 = fresnel_sp(n, 1.0, p1 - A)
    ts2, tp2 = np.where(ok2, ts2, 0.0), np.where(ok2, tp2, 0.0)
    return np.where(ok1, 0.5 * (ts1 * (1 - ts2) + tp1 * (1 - tp2)), 0.0)


def surface_T(u, n=1.5):
    _, ts, tp, ok = fresnel_sp(1.0, n, np.radians(u))
    return np.where(ok, 0.5 * (ts + tp), 0.0)


def blur(T, sigma):
    k = np.arange(-int(4 * sigma / DG), int(4 * sigma / DG) + 1) * DG
    w = np.exp(-0.5 * (k / sigma) ** 2)
    return np.convolve(np.pad(T, len(k) // 2, mode="edge"), w / w.sum(), mode="valid")


BEAM_FWHM = 6.72      # width of the Gaussian read beam at half maximum on the 30 deg scale


UC = math.degrees(math.asin(1.5 * math.sin(math.radians(45.0) - math.asin(1 / 1.5)))) - 22.5


def response(surface, swing, what="T"):
    """Light passed (what='T') or reflected inside the prism (what='R') on the network's 30-degree scale for a swing of
    `swing` degrees: the curve compressed 30/swing times around its onset and averaged over the Gaussian read beam.
    Returns (curve on GRID, onset). The swing runs from onset - 15 to onset + 15 on this scale (prism) and from
    90 + 15 to 90 - 15 (plain surface, where light enters below grazing incidence)."""
    Z = SWING / swing; sig = BEAM_FWHM / 2.3548
    if surface == "prism":
        f = prism_T if what == "T" else prism_R
        return blur(f(UC + (GRID - UC) / Z), sig), UC
    T = surface_T(GRAZE + (GRID - GRAZE) / Z)
    return blur(T if what == "T" else 1 - T, sig), GRAZE


def at(curve, u):
    return float(np.interp(u, GRID, curve))
