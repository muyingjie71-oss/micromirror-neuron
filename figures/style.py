"""Figure style: Arial, sizes in millimetres, panel letters, layout checks and saving (SVG with text as text, PDF
with TrueType fonts, PNG preview)."""
import re
import subprocess
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

MM = 1 / 25.4
WIDTH = 180  # mm, double column
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.7, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.55, "ytick.minor.width": 0.55,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.7, "ytick.minor.size": 1.7,
    "xtick.major.pad": 2.4, "ytick.major.pad": 2.2, "axes.labelpad": 2.5,
    "lines.linewidth": 1.0, "lines.markersize": 3.5, "lines.markeredgewidth": 0.5,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.6,
    "legend.labelspacing": 0.3,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular",
    "axes.unicode_minus": True, "savefig.dpi": 300,
})

# One colour and one marker per entity, the same in every figure.
C = {
    "surface": "#08519c",    # refraction, one glass surface (proposed): dark blue
    "prism": "#6baed6",      # refraction, prism (proposed): light blue
    "straight": "#cb181d",   # the same device with the curve straightened (control): red
    "tir_edge": "#e08214",   # prism curve with only its total-reflection edge (ablation): orange
    "window": "#8073ac",     # flat window between the prism's cut-offs, lens and aperture (ablation): purple
    "linear": "0.45",        # linear model without noise (reference line): grey
    "relu": "0.0",           # ReLU network without noise (reference line): black
    "band": "0.85",          # shaded ranges in schematics
}
MARK = {"surface": "o", "prism": "D", "straight": "s", "tir_edge": "p", "window": "H"}
REF_LS = (0, (1, 1.3))       # dotted reference lines, 0.6 pt


def panel_letter(fig, x_mm, y_mm, letter):
    """Panel letter at a position in mm from the bottom-left corner of the figure."""
    w, h = fig.get_size_inches()
    fig.text(x_mm * MM / w, y_mm * MM / h, letter, fontsize=8, fontweight="bold", ha="left", va="top")


def axes_mm(fig, left, bottom, width, height):
    w, h = fig.get_size_inches()
    return fig.add_axes([left * MM / w, bottom * MM / h, width * MM / w, height * MM / h])


def check(fig):
    """Every text at least 6 pt, inside the figure, not overlapping another text, and not lying across an axes frame."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0]
    boxes = []
    problems = []
    for t in texts:
        bb = t.get_window_extent(r)
        if t.get_fontsize() < 6 - 1e-6:
            problems.append(f"text below 6 pt: {t.get_text()!r} ({t.get_fontsize()} pt)")
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            problems.append(f"text outside the figure: {t.get_text()!r}")
        boxes.append((t, bb))
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if b1.x0 < b2.x1 - 0.5 and b2.x0 < b1.x1 - 0.5 and b1.y0 < b2.y1 - 0.5 and b2.y0 < b1.y1 - 0.5:
            problems.append(f"texts overlap: {t1.get_text()!r} and {t2.get_text()!r}")
    for ax in fig.axes:
        ab = ax.get_window_extent(r)
        ticks = set(ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label])
        for t, bb in boxes:
            if t.axes is not ax or t in ticks:
                continue
            inside = bb.x0 >= ab.x0 and bb.x1 <= ab.x1 and bb.y0 >= ab.y0 and bb.y1 <= ab.y1
            outside = bb.x1 <= ab.x0 or bb.x0 >= ab.x1 or bb.y1 <= ab.y0 or bb.y0 >= ab.y1
            if not (inside or outside):
                problems.append(f"text across the frame: {t.get_text()!r}")
    return problems


def _numeric(labels):
    """True when every tick label is a plain number (a minus, %, ° or µm allowed)."""
    out = []
    for s in labels:
        s = s.replace("−", "-").replace("%", "").replace("°", "").strip()
        try:
            out.append(float(s))
        except ValueError:
            return False
    return len(out) > 0


def origin_axes(fig):
    """Every data plot as a graph exported from Origin: a closed frame, inward ticks on the left and bottom, minor ticks on
    numeric axes (one between the major ticks of a linear axis, every decade or 2-9 on a log axis), keys clear of the frame.
    Axes that are switched off, carry no ticks (pictures, maps) or have ax.open_frame = True are left alone."""
    fig.canvas.draw()
    for ax in fig.axes:
        if not ax.axison or getattr(ax, "open_frame", False):
            continue
        if len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0:
            continue
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp._bounds = None
            sp.set_linewidth(plt.rcParams["axes.linewidth"])
        for axis in (ax.xaxis, ax.yaxis):
            locs = [v for v in axis.get_majorticklocs() if np.isfinite(v)]
            ticks = axis.get_major_ticks()
            if len(locs) < 2 or not ticks or ticks[0].tick1line.get_markersize() == 0:
                continue                                          # categories, or ticks switched off by the plot
            if axis.get_scale() == "log":
                if getattr(axis.get_transform(), "base", 10) != 10:
                    continue
                step = np.median(np.diff(np.log10(sorted(locs))))
                axis.set_minor_locator(LogLocator(base=10, subs=(1.0,) if step > 1.01 else np.arange(2, 10), numticks=99))
                axis.set_minor_formatter(NullFormatter())
            elif axis.get_scale() == "linear":
                labels = [t.get_text() for t in axis.get_ticklabels()]
                d = np.diff(locs)
                count_like = np.allclose(locs, np.round(locs)) and np.allclose(d, 1.0)
                if _numeric(labels) and np.allclose(d, d[0], rtol=1e-6) and not count_like:
                    lo_, hi_ = sorted(axis.get_view_interval())       # one minor tick between majors, none past the last
                    mids = [v + d[0] / 2 for v in sorted(locs)[:-1]]
                    axis.set_minor_locator(FixedLocator([m for m in mids if lo_ <= m <= hi_]))
        ax.tick_params(which="both", direction="in", top=False, right=False)
        leg = ax.get_legend()
        if leg is not None:
            leg.borderaxespad = max(leg.borderaxespad, 0.6)


def save(fig, stem):
    """SVG (text as text, font named Arial), PDF (TrueType fonts), PNG preview; then the checks."""
    origin_axes(fig)
    problems = check(fig)
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    svg = open(f"{stem}.svg").read()
    svg = re.sub(r"font-family:\s*'?(Liberation Sans|DejaVu Sans)'?", "font-family: Arial", svg)
    svg = re.sub(r"font-family=\"(Liberation Sans|DejaVu Sans)\"", 'font-family="Arial"', svg)
    open(f"{stem}.svg", "w").write(svg)
    try:
        fonts = subprocess.run(["pdffonts", f"{stem}.pdf"], capture_output=True, text=True).stdout
    except FileNotFoundError:                               # pdffonts (poppler) not installed: font check skipped
        fonts = ""
    if "Type 3" in fonts:
        problems.append("Type 3 font in the PDF")
    if "<image" in svg:
        problems.append("bitmap in the SVG")
    return problems
