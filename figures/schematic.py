"""Vector schematic elements for the light-tilted mirror figures. Everything is drawn in millimetres on an equal-aspect axes
(mm_axes) as plain vector paths: no bitmaps, no filters. Colours follow the paper: signal light green, read beam blue,
glass light blue, mirrors grey, detectors dark."""
import numpy as np
from matplotlib.patches import Polygon, Circle, Rectangle, FancyBboxPatch
from matplotlib.collections import PolyCollection
from palette import axes_mm

GREEN, BLUE = "#1a9850", "#2166ac"
GLASS, GLASS_EDGE = "#e2f0f6", "#8db5c9"
STEEL, STEEL_HI, STEEL_EDGE, HINGE = "#9da8b3", "#e1e6ea", "#4f5a65", "#3b444d"
DET, DET_WIN = "#2b2f36", "#4a6c96"
INK = "0.2"
N_GLASS = 1.5
THETA_C = np.degrees(np.arcsin(1 / N_GLASS))       # critical angle, 41.8 deg


def mm_axes(fig, left, bottom, width, height):
    """An axes whose data units are millimetres of the printed figure, with no frame."""
    ax = axes_mm(fig, left, bottom, width, height)
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    return ax


def vec(a):
    a = np.radians(a)
    return np.array([np.cos(a), np.sin(a)])


def rot(p, deg, c=(0.0, 0.0)):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(p, float) - c) @ R.T + np.asarray(c, float)


def cross(p, d, q, e):
    """Point where the line p + t d meets the line q + s e."""
    t, _ = np.linalg.solve(np.array([d, -np.asarray(e)]).T, np.asarray(q, float) - p)
    return np.asarray(p, float) + t * np.asarray(d, float)


def reflect(d, n):
    return d - 2 * np.dot(d, n) * n


def refract(d, n, n1, n2):
    """Snell's law in vector form; n is the unit normal on the side the light comes from. None for total internal reflection."""
    ci = -np.dot(n, d); eta = n1 / n2; k = 1 - eta ** 2 * (1 - ci ** 2)
    if k < 0:
        return None, 0.0
    ct = np.sqrt(k)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct); rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    t = eta * d + (eta * ci - ct) * n
    return t / np.linalg.norm(t), 1 - 0.5 * (rs ** 2 + rp ** 2)


def beam(ax, pts, color, lw=0.7, alpha=1.0, halo=2.8, z=5.0):
    """A light beam: a thin core with a soft, wider halo (two vector strokes)."""
    pts = np.asarray(pts, float)
    if halo:
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw * halo, alpha=0.16 * alpha, solid_capstyle="round", solid_joinstyle="round", zorder=z - 0.05)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=alpha, solid_capstyle="butt", solid_joinstyle="round", zorder=z)


def mirror(ax, c, length, angle, thick=0.5, z=6.0, hinge=True, alpha=1.0, lw=0.3):
    """A thin mirror plate centred on its hinge at c, its long side at `angle` deg from the x axis."""
    L, t = length / 2, thick / 2
    ax.add_patch(Polygon(rot([(-L, -t), (L, -t), (L, t), (-L, t)], angle) + c, closed=True, fc=STEEL, ec=STEEL_EDGE, lw=lw,
                         alpha=alpha, zorder=z))
    ax.add_patch(Polygon(rot([(-L, 0.1 * t), (L, 0.1 * t), (L, t), (-L, t)], angle) + c, closed=True, fc=STEEL_HI, ec="none",
                         alpha=alpha, zorder=z + 0.01))
    if hinge:
        ax.add_patch(Circle(c, thick * 0.85, fc=HINGE, ec="none", zorder=z + 0.02))


def glass(ax, pts, z=3.0, lw=0.45):
    ax.add_patch(Polygon(pts, closed=True, fc=GLASS, ec=GLASS_EDGE, lw=lw, zorder=z, joinstyle="round"))


def detector(ax, c, size, angle=0.0, z=6.0):
    s, w = size / 2, size * 0.27
    ax.add_patch(Polygon(rot([(-s, -s), (s, -s), (s, s), (-s, s)], angle) + c, fc=DET, ec="none", zorder=z))
    ax.add_patch(Polygon(rot([(-w, -w), (w, -w), (w, w), (-w, w)], angle) + c, fc=DET_WIN, ec="none", zorder=z + 0.01))


def pixels(ax, img, x0, y0, size, z=3.0, frame="0.6"):
    """An image as vector squares (runs of equal colour merged), top row at the top. Grey: 64 levels; colour: 32 per channel."""
    img = np.asarray(img, float) / 255.0
    h, w = img.shape[:2]
    p = size / w
    col = np.repeat(np.round(img * 63)[..., None] / 63, 3, axis=2) if img.ndim == 2 else np.round(img * 31) / 31
    verts, fcs = [], []
    for r in range(h):
        c0 = 0
        while c0 < w:
            c1 = c0 + 1
            while c1 < w and np.array_equal(col[r, c1], col[r, c0]):
                c1 += 1
            xa, xb, yt = x0 + c0 * p, x0 + c1 * p, y0 + size - r * p
            verts.append([(xa, yt - p), (xb, yt - p), (xb, yt), (xa, yt)]); fcs.append(col[r, c0])
            c0 = c1
    ax.add_collection(PolyCollection(verts, facecolors=fcs, edgecolors=fcs, linewidths=0.12, zorder=z))
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, lw=0.3, ec=frame, zorder=z + 0.1))


def arrow(ax, p0, p1, lw=0.6, color=INK, z=7.0, head=3.0):
    ax.annotate("", xy=p1, xytext=p0, zorder=z,
                arrowprops=dict(arrowstyle=f"-|>,head_length={0.42 * head},head_width={0.2 * head}", lw=lw, color=color,
                                shrinkA=0, shrinkB=0))


def label(ax, x, y, s, ha="left", va="center", size=6.5, **kw):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, color="k", zorder=12, **kw)


def box(ax, x, y, w, h, fc="#f2f3f5", ec="0.45", lw=0.5, z=2.0, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def neuron_unit(ax, O, tilt, scale=1.0, phi0=20.0, cut=0.0, mirror_len=5.2, read_in=6.0, z=4.0):
    """Side view of one neuron with its hinge at O: mirror at `tilt` deg, the read beam arriving from the lower right, reflected
    by the mirror's back into a glass prism whose far face reflects totally below the cut-off and passes light above it.
    Returns the exit point and direction of the passed beam (or None) and the fraction of light passed."""
    O = np.asarray(O, float); s = scale
    mirror(ax, O, mirror_len * s, 90 + tilt, thick=0.5 * s, z=z + 2)
    psi = phi0 + THETA_C - cut                                 # outward normal of the far face (deg)
    E = O + 3.0 * s * vec(phi0)                                # entry face, square to the beam at zero tilt
    Hc = E + 2.4 * s * vec(phi0)
    V1 = cross(E, vec(phi0 + 90), Hc, vec(psi - 90))           # apex
    V2 = E - 2.0 * s * vec(phi0 + 90)                          # lower end of the entry face
    V3 = cross(V2, vec(phi0), Hc, vec(psi - 90))               # lower face parallel to the beam, meeting the far face
    glass(ax, [V1, V2, V3], z=z - 1)
    d_in = vec(180 - phi0)                                     # read beam travelling towards the hinge
    phi = phi0 + 2 * tilt
    P1 = cross(O, vec(phi), E, vec(phi0 + 90))
    d1, t1 = refract(vec(phi), -vec(phi0), 1.0, N_GLASS)
    P2 = cross(P1, d1, Hc, vec(psi - 90))
    d2, t2 = refract(d1, -vec(psi), N_GLASS, 1.0)
    beam(ax, [O - read_in * s * d_in, O], BLUE, lw=0.6 * s, z=z)
    if d2 is None:                                             # total internal reflection: leaves through the lower face
        d3 = reflect(d1, vec(psi))
        P3 = cross(P2, d3, V2, V3 - V2)
        beam(ax, [O, P1, P2, P3, P3 + 1.4 * s * d3], BLUE, lw=0.6 * s, z=z)
        return None, 0.0
    beam(ax, [O, P1, P2], BLUE, lw=0.6 * s, z=z)
    return (P2, d2), t1 * t2
