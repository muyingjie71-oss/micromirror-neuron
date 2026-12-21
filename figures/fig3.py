"""Fig. 3 | Image and speech classification with one layer of micromirror neurons.

a,b, the clothing network at a 1 deg swing (clothing_network.npz) with test images from task_examples.npz.
c, test accuracy on four image tasks (100 epochs) and the spoken vowels (300 epochs), beside the digital and
linear networks of the same size.
Data: images_100_epochs_*.csv, tasks_2d_and_vowels_*.csv, references_and_jitter_check.csv.
Writes fig3.svg (text as text), fig3.pdf, fig3.png and the source data fig3_data.csv to output/.
"""
import os
import sys
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle, FancyArrowPatch, Patch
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
from style import plt, MM, axes_mm, save                                           # noqa: E402
from palette import C                                                                    # noqa: E402
from schematic import pixels                                                               # noqa: E402
from layout_check import ink_overlaps                                                       # noqa: E402

W_MM = 180.0
LS = 6.5
HAIR = 0.4
GREEN, BLUE = "#2E9D63", "#3C7DC4"                        # signal light and read light, as in every figure
LIGHT_CM = LinearSegmentedColormap.from_list("light", ["#03060D", "#0B1F3F", "#1F4E8C", "#3C7DC4", "#9CC3EA", "#FFFFFF"])
#          light passed: the light map of Figure 1d, the one light map of the paper
SIGNED_CM = plt.get_cmap("PuOr_r")                        # the one diverging map of the paper: purple below zero, orange above
SIG_CM = LinearSegmentedColormap.from_list("signal", ["#030604", "#0E2A1A", GREEN, "#9FE0B8", "#F2FFF6"])   # input light
GREY = "#CFCFCF"
BARS = [("linear", "Linear model", GREY), ("tir", "Micromirror neurons (swing 1°)", C["tir"]),
        ("relu", "Digital network (ReLU)", "white")]
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
# task, key in task_examples.npz, name, the test input shown (class index), source of the results
TASKS = [("mnist", "mnist", "Digits", 7, "images"), ("fashion", "fashion", "Clothing", 9, "images"),
         ("cifar10", "cifar", "Natural images", 3, "images"), ("blood", "blood", "Blood cells", 1, "images"),
         ("vowel", "vowel", "Spoken vowels", 6, "small")]
SOURCE = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10", "blood": "BloodMNIST", "vowel": "Deterding"}
NET = np.load(os.path.join(DATA, "clothing_network.npz"))
ex = np.load(os.path.join(DATA, "task_examples.npz"))
s_img, s_small = pd.read_csv(os.path.join(DATA, "images_100_epochs_summary.csv")), pd.read_csv(os.path.join(DATA, "tasks_2d_and_vowels_summary.csv"))
d_img, d_small = pd.read_csv(os.path.join(DATA, "images_100_epochs_networks.csv")), pd.read_csv(os.path.join(DATA, "tasks_2d_and_vowels_networks.csv"))
REF_TABLE = pd.read_csv(os.path.join(DATA, "references_and_jitter_check.csv"))                    # the linear model and the digital network of c
REFS_CHECK = {("mnist", "relu"): 97.73, ("mnist", "linear"): 92.47, ("fashion", "relu"): 88.16, ("fashion", "linear"): 84.04,
         ("cifar10", "relu"): 51.09, ("cifar10", "linear"): 41.33, ("blood", "relu"): 84.67, ("blood", "linear"): 81.27,
         ("vowel", "relu"): 59.65, ("vowel", "linear"): 45.76}            # mean of the five networks (check)


def ref_seeds(ds, kind):
    v = REF_TABLE[(REF_TABLE.part == "A") & (REF_TABLE.dataset == ds) & (REF_TABLE.kind == kind)]
    v = v[v.lr == v.groupby("lr").size().idxmax()]                       # the five networks at the chosen learning rate
    return v.sort_values("seed").test_acc.values
rows, checks = [], []

# ------------------------------------------------------------------ the trained Fashion-MNIST layer
TAB = NET["T"].astype(float)
G0, DG, UC = float(NET["G0"]), float(NET["DG"]), float(NET["UC"])
P = {k: NET[k].astype(float) for k in ("W", "b", "beta", "mu", "sd", "out_w", "out_b")}
img = ex["fashion"][9].astype(float) / 255.0              # test image 0 of Fashion-MNIST: an ankle boot
assert int(ex["fashion_label"][9]) == 9
xs = (img.reshape(1, -1) - float(NET["xmu"])) / float(NET["xsd"])
u = np.rad2deg(xs @ P["W"].T + P["b"] - P["beta"])[0]    # read beam angle of each neuron, on the 30-deg scale of the table
z = np.clip((u - G0) / DG, 0, len(TAB) - 2); i_ = np.floor(z).astype(int); f_ = z - i_
light = TAB[i_] * (1 - f_) + TAB[i_ + 1] * f_            # light passed by each neuron
logit = ((light - P["mu"]) / P["sd"]) @ P["out_w"].T + P["out_b"]
score = np.exp(logit - logit.max()); score /= score.sum()
from_crit = (u - UC) / 30.0                               # read beam from the critical angle (deg; the table is 30x the 1-deg swing)
order = np.argsort(NET["mean_light_test"], kind="stable") # neurons from the darkest to the brightest over the test set
grid = lambda v: v[order].reshape(8, 8)
TOP8 = np.argsort(-light, kind="stable")[:8]              # the eight neurons that pass the most light for this image

# ------------------------------------------------------------------ layout (mm)
TB, TCAP = 3.4, 2.6                                       # letter band; letter baseline below the top of its band
SA = 26.0                                                 # a: the image and the two maps
HEAD = 4.2                                                # a: names above the maps
KEYB = 11.0                                               # a: colour keys and their names under the maps
GAP_AB, GAP_BC = 4.0, 3.0
NB, GB = 8, 2.2                                           # b: eight maps
X_LEFT, X_RIGHT = 3.2, W_MM - 0.6
SB = (X_RIGHT - X_LEFT - (NB - 1) * GB) / NB
KEYBB = 9.0                                               # b: the colour key under the maps
HC = 58.0                                                 # c: the plot
BOT = 14.0                                                # c: test inputs and task names under the plot
THB, TH_GAP = 8.4, 1.8
H_MM = TB + HEAD + SA + KEYB + GAP_AB + TB + SB + KEYBB + GAP_BC + TB + HC + BOT
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
OV = axes_mm(fig, 0, 0, W_MM, H_MM)
OV.set_xlim(0, W_MM); OV.set_ylim(0, H_MM); OV.set_xticks([]); OV.set_yticks([]); OV.axis("off")
ya_t = H_MM - TB - HEAD                                   # top of the maps of a
ya_b = ya_t - SA
yb_t = ya_b - KEYB - GAP_AB - TB                          # top of the maps of b
yb_b = yb_t - SB
yc_t = yb_b - KEYBB - GAP_BC - TB                         # top of the plot of c
yc_b = yc_t - HC


def ink_w(s, size=6, weight="normal"):                    # width of the ink of a text (mm)
    return TextPath((0, 0), s, size=size, prop=FontProperties(weight=weight)).get_extents().width * 25.4 / 72


def title(x, base, s):                                    # bold panel letter only
    fig.text(x / W_MM, base / H_MM, s, fontsize=8, fontweight="bold", ha="left", va="baseline")


def cimage(m, x0, y0, size, cmap, levels=41, z=3.0, frame="0.45"):
    """A map with values in [0, 1] as vector squares (runs of equal colour merged), top row at the top."""
    h, w = m.shape
    p = size / w
    q = np.round(np.clip(m, 0, 1) * (levels - 1)) / (levels - 1)
    verts, fcs = [], []
    for r in range(h):
        c0 = 0
        while c0 < w:
            c1 = c0 + 1
            while c1 < w and q[r, c1] == q[r, c0]:
                c1 += 1
            xa, xb, yt = x0 + c0 * p, x0 + c1 * p, y0 + size - r * p
            verts.append([(xa, yt - p), (xb, yt - p), (xb, yt), (xa, yt)]); fcs.append(cmap(q[r, c0]))
            c0 = c1
    OV.add_collection(PolyCollection(verts, facecolors=fcs, edgecolors=fcs, linewidths=0.1, zorder=z))
    OV.add_patch(Rectangle((x0, y0), size, size, fill=False, lw=0.3, ec=frame, zorder=z + 0.1))


def cells(m, x0, y0, size, cmap, back, gap=0.10, z=3.0):
    """An n x n map of separate cells (detector pixels, mirrors), values in [0, 1], row 0 at the top."""
    n = m.shape[0]
    p = size / n
    g = gap * p / 2
    OV.add_patch(Rectangle((x0, y0), size, size, fc=back, ec="0.45", lw=0.3, zorder=z - 0.1))
    polys, cols = [], []
    for r in range(n):
        for c in range(n):
            x, y = x0 + c * p, y0 + size - (r + 1) * p
            polys.append([(x + g, y + g), (x + p - g, y + g), (x + p - g, y + p - g), (x + g, y + p - g)])
            cols.append(cmap(float(np.clip(m[r, c], 0, 1))))
    OV.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=z))


def hkey(xc, y0, w, cmap, lo, hi, ticks, labels, name=None, left=None, right=None):
    """A small horizontal colour key centred at xc (mm), its name under the tick labels, end words at its sides."""
    kax = axes_mm(fig, xc - w / 2, y0, w, 1.3)
    vv = np.linspace(lo, hi, 121)
    kax.pcolormesh(vv, [0, 1], (0.5 * (vv[:-1] + vv[1:]))[None, :], cmap=cmap, vmin=lo, vmax=hi, shading="flat",
                   edgecolors="face", linewidth=0.1)
    kax.set_xlim(lo, hi); kax.set_ylim(0, 1); kax.set_yticks([])
    kax.set_xticks(ticks); kax.set_xticklabels(labels)
    kax.tick_params(axis="x", direction="out", length=1.4, width=0.5, labelsize=6, pad=0.8)
    for sp in kax.spines.values():
        sp.set_linewidth(HAIR)
    kax.open_frame = True
    if name:
        OV.text(xc, y0 - 4.6, name, fontsize=6, ha="center", va="top", linespacing=1.05)
    if left:
        OV.text(xc - w / 2 - 3.6, y0 + 0.65, left, fontsize=6, ha="right", va="center", linespacing=1.05)
    if right:
        OV.text(xc + w / 2 + 3.6, y0 + 0.65, right, fontsize=6, ha="left", va="center", linespacing=1.05)


def flow_arrow(x0, x1, y, text):
    OV.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>,head_length=1.5,head_width=0.85", mutation_scale=1.0,
                                 lw=0.7, color="0.25", shrinkA=0, shrinkB=0, zorder=4))
    OV.text(0.5 * (x0 + x1), y + 1.3, text, fontsize=6, ha="center", va="bottom", linespacing=1.08)


# ================================================================== a: one image through the trained layer, as data
XA = [X_LEFT + 1.0, 0.0, 0.0]                             # left edges of the image and the two maps
AR = 17.0                                                 # length of the gaps that carry the arrows
XA[1] = XA[0] + SA + AR
XA[2] = XA[1] + SA + AR
YM = ya_b + SA / 2                                        # the arrows run at mid height of the maps
cimage(img, XA[0], ya_b, SA, SIG_CM, levels=48)
TILT_LIM = 2.0                                            # the key spans the data (-1.01 to 1.96 deg), no clipping
assert np.abs(from_crit).max() <= TILT_LIM
cells((np.clip(grid(from_crit), -TILT_LIM, TILT_LIM) + TILT_LIM) / (2 * TILT_LIM), XA[1], ya_b, SA, SIGNED_CM, back="white")
cells(grid(light) / 0.70, XA[2], ya_b, SA, LIGHT_CM, back="#03060D")
for x_, s_ in zip(XA, ("Input image", "Tilts of 64 mirrors", "Light passed by 64 prisms")):
    OV.text(x_ + SA / 2, ya_t + 1.2, s_, fontsize=LS, ha="center", va="bottom")
flow_arrow(XA[0] + SA + 1.6, XA[1] - 1.6, YM, "Weighted sum\n(mirrors)")
flow_arrow(XA[1] + SA + 1.6, XA[2] - 1.6, YM, "Threshold\n(prisms)")
OV.text(XA[0] + SA / 2, ya_b - 1.6, "784 signal beams", fontsize=6, ha="center", va="top")
hkey(XA[1] + SA / 2, ya_b - 3.2, 17.0, SIGNED_CM, -TILT_LIM, TILT_LIM, [-2, -1, 0, 1, 2], ["−2", "−1", "0", "1", "2"],
     name="Read beam from the\ncritical angle (°)")
hkey(XA[2] + SA / 2, ya_b - 3.2, 17.0, LIGHT_CM, 0, 70, [0, 35, 70], ["0", "35", "70"], name="Light passed (%)")
# the readout: ten class scores, added up by detectors and electronics
best = int(np.argmax(score))
RL = 24.0                                                 # length of a bar at a score of 100 % (mm)
XR_B = X_RIGHT - ink_w(f"{100 * score[best]:.0f}%") - 0.8 - score[best] * RL   # the winner's score ends at the right edge
XR_N, XR_E = XR_B - 1.0, XR_B + RL                        # right edge of the names; end of a bar at 100 %
NAMES_L = XR_N - max(ink_w(cl, weight="bold" if k == best else "normal") for k, cl in enumerate(CLASSES))
RS = (SA + 2.0) / 10                                      # row spacing (mm): the list as tall as the maps
RT = YM + 5 * RS
for k_, (cl, s_) in enumerate(zip(CLASSES, score)):
    yk = RT - (k_ + 0.5) * RS
    OV.text(XR_N, yk, cl, fontsize=6, ha="right", va="center", fontweight="bold" if k_ == best else "normal")
    OV.add_patch(Rectangle((XR_B, yk - 0.85), max(s_, 0.004) * (XR_E - XR_B), 1.7, fc=C["tir"] if k_ == best else "#9aa1a8",
                           ec="none", zorder=3))
    if s_ > 0.05:
        OV.text(XR_B + s_ * (XR_E - XR_B) + 0.8, yk, f"{100 * s_:.0f}%", fontsize=6, ha="left", va="center")
    rows.append(dict(panel="a", item="class score", cls=cl, score=round(float(s_), 4)))
OV.add_line(Line2D([XR_B, XR_B], [RT - 10 * RS, RT], color="0.3", lw=0.5, zorder=4))
OV.text(0.5 * (NAMES_L + X_RIGHT), ya_t + 1.2, "Class scores", fontsize=LS, ha="center", va="bottom")
flow_arrow(XA[2] + SA + 1.6, NAMES_L - 2.0, YM, "Detectors,\nweighted sum\n(electronics)")
rows += [dict(panel="a", item="neuron", cell=int(k), neuron=int(n), read_beam_from_critical_deg=round(float(from_crit[n]), 4),
              light_passed=round(float(light[n]), 4)) for k, n in enumerate(order)]
title(0.5, H_MM - TCAP, "a")

# ================================================================== b: the landing maps of eight neurons
Wm = P["W"] / float(NET["xsd"])                          # tilt per unit of pixel brightness
R_MIRROR = 20.0                                           # um: the radius of the mirror
for k_, n in enumerate(TOP8):
    x0 = X_LEFT + k_ * (SB + GB)
    big = float(np.abs(Wm[n]).max())
    m_ = Wm[n].reshape(28, 28) / big                      # landing point as a share of the radius: the largest at the edge
    cimage((m_ + 1) / 2, x0, yb_b, SB, SIGNED_CM, levels=41, frame="0.55")
    rows.append(dict(panel="b", position=k_ + 1, neuron=int(n), light_passed_for_the_image=round(float(light[n]), 4),
                     largest_tilt_per_unit_brightness_deg=round(float(np.degrees(big) / 30.0), 5),
                     share_of_pixels_beyond_half_radius=round(float((np.abs(m_) > 0.5).mean()), 4)))
hkey(0.5 * (X_LEFT + X_RIGHT), yb_b - 3.0, 30.0, SIGNED_CM, -R_MIRROR, R_MIRROR, [-20, -10, 0, 10, 20],
     ["−20", "−10", "0", "10", "20"], name=None, left="Towards total reflection", right="Towards passing light")
OV.text(0.5 * (X_LEFT + X_RIGHT), yb_b - 6.6, "Landing point from the hinge axis (µm)", fontsize=6, ha="center", va="top")
title(0.5, yb_t + TB - TCAP, "b")

# ================================================================== c: accuracy of the three models on five tasks
CX0 = 15.0                                                # room for the accuracy axis
CW = X_RIGHT - CX0
axc = axes_mm(fig, CX0, yc_b, CW, HC)
PITCH = CW / 5
col_c = lambda j: CX0 + PITCH * (j + 0.5)
axc.set_xlim(CX0, CX0 + CW)
BW_, BG_ = 7.6, 1.1
VMAX = float(np.abs(ex["vowel"]).max()) * 1.08
for j, (ds, keyx, name, sel, src) in enumerate(TASKS):
    if src == "images":
        s1 = s_img[(s_img.dataset == ds) & (s_img.swing_deg == 1.0)].iloc[0]
        sd_, part = d_img, {"linear": "B", "relu": "B", "tir": "A"}
    else:
        s1 = s_small[(s_small.dataset == ds) & (s_small.swing_deg == 1.0)].iloc[0]
        sd_, part = d_small, None
    for i, (m, bname, col) in enumerate(BARS):
        xc = col_c(j) + (i - 1) * (BW_ + BG_)
        if m == "tir":                                    # micromirror neurons
            mean = float(s1[m])
            setting = "tir swing 1"
            sel_ = (sd_.dataset == ds) & (sd_.setting == setting)
            if part:
                sel_ &= sd_.part == part[m]
            v = sd_[sel_].sort_values("seed").test_acc.values
            sd_m = float(s1[f"{m}_sd"])
            src_ = "one layer, 100 epochs" if src == "images" else "one layer, 300 epochs"
            checks.append((ds, m, len(v), round(float(np.mean(v)), 2), mean))
        else:                                             # linear model and digital network
            v = ref_seeds(ds, m)
            mean, sd_m = float(np.mean(v)), float(np.std(v, ddof=1))
            src_ = "reference networks, " + ("100 epochs" if src == "images" else "300 epochs")
            checks.append((ds, m, len(v), round(mean, 2), REFS_CHECK[(ds, m)]))
        axc.bar([xc], [mean], width=BW_, color=col, edgecolor="k", linewidth=HAIR, zorder=2)
        axc.scatter(xc + np.linspace(-2.4, 2.4, len(v)), v, s=4.0, facecolors="white", edgecolors="k", linewidths=0.35,
                    zorder=3, clip_on=False)
        axc.text(xc, max(mean, float(v.max())) + 1.4, f"{mean:.1f}", fontsize=6, ha="center", va="bottom", zorder=4)
        rows += [dict(panel="c", dataset=ds, model=bname, seed=i_, test_acc=a_) for i_, a_ in enumerate(v)]
        rows.append(dict(panel="c", dataset=ds, model=bname, mean=mean, sd=sd_m, n=len(v), source=src_))
    # one test input of the task under its bars, and the task's name
    x0, y0 = col_c(j) - THB / 2, yc_b - TH_GAP - THB
    if keyx == "vowel":                                   # the 10 acoustic features of one vowel, as bars about zero
        f = ex["vowel"][sel]
        OV.add_patch(Rectangle((x0, y0), THB, THB, fc="#f4f4f4", ec="0.45", lw=0.3, zorder=3))
        bw = THB / len(f)
        for q_, v_ in enumerate(f):
            hgt = v_ / VMAX * (THB / 2 - 0.4)
            OV.add_patch(Rectangle((x0 + q_ * bw + 0.12 * bw, y0 + THB / 2 + min(hgt, 0)), 0.76 * bw, abs(hgt), fc="0.3",
                                   ec="none", zorder=3.5))
        OV.add_line(Line2D([x0 + 0.3, x0 + THB - 0.3], [y0 + THB / 2] * 2, color="0.55", lw=0.3, zorder=3.4))
    else:
        pixels(OV, ex[keyx][sel], x0, y0, THB, frame="0.45")
    OV.text(col_c(j), y0 - 0.8, name, fontsize=6.5, ha="center", va="top")
    rows.append(dict(panel="c", dataset=ds, example_shown=int(sel), source_dataset=SOURCE[ds]))
axc.set_ylim(0, 105); axc.set_yticks([0, 25, 50, 75, 100])
axc.set_xticks([])
axc.set_ylabel("Test accuracy (%)", labelpad=1.5)
axc.legend(handles=[Patch(fc=col, ec="k", lw=HAIR, label=bname) for _, bname, col in BARS], ncol=1, loc="upper center",
           frameon=False, fontsize=6, handlelength=1.1, handleheight=0.8, handletextpad=0.5, labelspacing=0.35,
           borderaxespad=0.5)
title(0.5, yc_t + TB - TCAP, "c")

# ================================================================== data and checks
pd.DataFrame(rows).to_csv("fig3_data.csv", index=False)
problems = save(fig, "fig3")
problems += ink_overlaps(fig)
bad = [c_ for c_ in checks if c_[2] != 5 or abs(c_[3] - c_[4]) > 0.011]
print("a: class scores", {CLASSES[k]: round(100 * float(v), 1) for k, v in enumerate(score) if v > 0.005},
      "| mirrors past the critical angle:", int((from_crit > 0).sum()), "of 64; read beam from the critical angle",
      round(float(from_crit.min()), 2), "to", round(float(from_crit.max()), 2), "deg; most light", round(float(light.max()) * 100, 1), "%")
print("b: the eight brightest neurons", [int(n) for n in TOP8], "light", [round(float(light[n]), 3) for n in TOP8])
print("seed counts and means against the summaries:", "all n = 5 and match" if not bad else bad)
print("figure", W_MM, "x", round(H_MM, 1), "mm")
print("problems:", problems)
