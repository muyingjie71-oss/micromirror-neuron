"""Placing text clear of what is drawn, and checking a finished figure for text on ink, shared by the figure scripts.

place_text tries candidate positions (x, y, ha, va) in order and keeps the first whose box stays inside a region and keeps a
margin (mm) from every drawn segment. ink_overlaps draws the figure once without its texts and leader lines and reports every
text box that covers ink (lines, shapes, renderings) and every leader that crosses another text. Axes used with place_text
must have data units of millimetres (equal aspect)."""
import os
import tempfile
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.text import Text

PT_MM = 25.4 / 72


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_seg(p, q, r, s):
    d1, d2, d3, d4 = _cross(r, s, p), _cross(r, s, q), _cross(p, q, r), _cross(p, q, s)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _pt_seg(c, p, q):
    p, q, c = np.asarray(p, float), np.asarray(q, float), np.asarray(c, float)
    d = q - p
    t = 0.0 if not d.any() else float(np.clip(np.dot(c - p, d) / np.dot(d, d), 0, 1))
    return float(np.hypot(*(p + t * d - c)))


def seg_rect_dist(p, q, rb):
    """Distance between the segment p-q and the box rb = (x0, y0, x1, y1); 0 when they touch."""
    x0, y0, x1, y1 = rb
    inside = lambda c: x0 <= c[0] <= x1 and y0 <= c[1] <= y1
    if inside(p) or inside(q):
        return 0.0
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if any(_seg_seg(p, q, corners[i], corners[(i + 1) % 4]) for i in range(4)):
        return 0.0
    dbox = lambda c: float(np.hypot(max(x0 - c[0], 0, c[0] - x1), max(y0 - c[1], 0, c[1] - y1)))
    return min(dbox(p), dbox(q), *(_pt_seg(c, p, q) for c in corners))


def text_box(ax, t):
    """Box of a text in the data units of its axes."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    return (bb.x0, bb.y0, bb.x1, bb.y1)


def place_text(ax, s, cands, segs, inside, margin=0.45, fontsize=6.5, **kw):
    """Put s at the first candidate (x, y, ha, va) whose box lies inside `inside` and keeps `margin` mm from every drawn
    segment (p, q, width in mm). Returns the text and its box."""
    for (x, y, ha, va) in cands:
        t = ax.text(x, y, s, fontsize=fontsize, ha=ha, va=va, linespacing=1.05, zorder=9, **kw)
        rb = text_box(ax, t)
        if (rb[0] >= inside[0] and rb[1] >= inside[1] and rb[2] <= inside[2] and rb[3] <= inside[3]
                and all(seg_rect_dist(p, q, rb) >= margin + w / 2 for p, q, w in segs)):
            return t, rb
        t.remove()
    raise RuntimeError(f"no clear place for {s!r}")


def ink_overlaps(fig, dpi=300, margin_mm=0.2, thresh=0.003, light=215):
    """Texts that sit on drawn lines, shapes or renderings, and leader lines (gid 'leader') that cross another text.
    The figure is drawn once without its texts and leaders, and the pixels under each text box (grown by margin_mm) must
    be blank: darker than `light` counts as ink, so pale fills do not. Returns a list of problems."""
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    leaders = [ln for ln in fig.findobj(Line2D) if ln.get_gid() == "leader"]
    for a in texts + leaders:
        a.set_visible(False)
    tmp = os.path.join(tempfile.mkdtemp(), "noText.png")
    fig.savefig(tmp, dpi=dpi)
    for a in texts + leaders:
        a.set_visible(True)
    from PIL import Image
    img = np.asarray(Image.open(tmp).convert("L"))
    Hp = img.shape[0]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = dpi / fig.dpi
    m = margin_mm / 25.4 * dpi
    out, boxes = [], []
    for t in texts:
        if t.axes is None and t.get_fontweight() == "bold" and len(t.get_text().strip()) == 1:
            continue                                            # panel letters, outside every axes
        bb = t.get_window_extent(r)
        boxes.append((t, bb))
        x0, x1 = int(bb.x0 * k - m), int(bb.x1 * k + m)
        y0, y1 = int(Hp - bb.y1 * k - m), int(Hp - bb.y0 * k + m)
        reg = img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if reg.size == 0:
            continue
        frac = float((reg < light).mean())
        if frac > thresh:
            out.append(f"text on ink: {t.get_text().replace(chr(10), ' ')!r} ({frac:.1%})")
    px_mm = fig.dpi / 25.4
    for ln in leaders:
        xy = ln.get_transform().transform(np.column_stack(ln.get_data()))
        p, q = xy[0], xy[-1]
        for t, bb in boxes:
            rb = (bb.x0, bb.y0, bb.x1, bb.y1)
            if seg_rect_dist(p, p, rb) < 1.5 * px_mm:
                continue                                        # the label the leader starts from
            g = margin_mm * px_mm
            if seg_rect_dist(p, q, (rb[0] - g, rb[1] - g, rb[2] + g, rb[3] + g)) == 0:
                out.append(f"leader crosses text: {t.get_text().replace(chr(10), ' ')!r}")
    return out
