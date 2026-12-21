"""Light passed by a micromirror neuron as a function of the direction of its read beam.

The read beam, reflected by the micromirror, enters a right-angle prism (n = 1.5, apex 45 deg) and leaves it through the
hypotenuse face, where total internal reflection sets a sharp threshold. The control is a plain glass surface lit from the air,
whose threshold is grazing incidence. Transmission is that of unpolarised light (the mean of s and p) from Snell's law and the
Fresnel equations, tabulated every 0.01 deg and averaged over a Gaussian read beam.

Angles inside the networks are measured on a fixed scale on which the swing, the full range of read-beam directions, always
spans 30 units. A physical swing of 3 deg therefore magnifies the response 10 times around its threshold, and a swing of 1 deg
30 times. On this scale the read beam is 6.72 units wide at half maximum, 4.46 times narrower than the swing.
"""
import math

import numpy as np

SCALE = 30.0                        # units of read-beam direction spanned by the swing
G0, DG = -150.0, 0.01               # first angle of the table and its step (units)
GRID = np.round(np.arange(G0, -G0 + DG / 2, DG), 6)
BEAM_FWHM = 6.72                    # width of the Gaussian read beam at half maximum (units)
INDEX, APEX = 1.5, 45.0             # refractive index and apex angle of the prism
GRAZING = 90.0                      # threshold of the plain surface: grazing incidence (deg)
# Threshold of the prism: the direction of incidence on its first face (relative to the symmetric direction) at which the
# beam meets the hypotenuse face at the critical angle, -17.71 deg.
CRITICAL = math.degrees(math.asin(INDEX * math.sin(math.radians(APEX) - math.asin(1 / INDEX)))) - APEX / 2


def fresnel_sp(n1, n2, phi):
    """Refraction angle and the s and p transmittances of one surface, for incidence angles phi (radians)."""
    s = n1 / n2 * np.sin(phi)
    ok = (np.abs(phi) < np.pi / 2) & (np.abs(s) < 1)
    s = np.where(ok, s, 0.0)
    ci, ct = np.cos(phi), np.sqrt(1 - s ** 2)
    rs, rp = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return np.arcsin(s), np.where(ok, 1 - rs ** 2, 0.0), np.where(ok, 1 - rp ** 2, 0.0), ok


def prism_transmission(u, n=INDEX, apex=APEX):
    """Light passed by the prism (entry face and hypotenuse face) for incidence u (deg) on its first face."""
    a = math.radians(apex)
    p1, ts1, tp1, ok1 = fresnel_sp(1.0, n, np.radians(u) + a / 2)
    _, ts2, tp2, ok2 = fresnel_sp(n, 1.0, p1 - a)
    return np.where(ok1 & ok2, 0.5 * (ts1 * ts2 + tp1 * tp2), 0.0)


def surface_transmission(u, n=INDEX):
    """Light passed by one air-to-glass surface for incidence u (deg)."""
    _, ts, tp, ok = fresnel_sp(1.0, n, np.radians(u))
    return np.where(ok, 0.5 * (ts + tp), 0.0)


def blur(table, sigma):
    """Average a table over a Gaussian spread of directions with standard deviation sigma (units)."""
    k = np.arange(-int(4 * sigma / DG), int(4 * sigma / DG) + 1) * DG
    w = np.exp(-0.5 * (k / sigma) ** 2)
    return np.convolve(np.pad(table, len(k) // 2, mode='edge'), w / w.sum(), mode='valid')


def response(surface='prism', swing=3.0):
    """Light passed against read-beam direction (units) for a swing in degrees, and the direction of the threshold.

    surface: 'prism' (total internal reflection) or 'plain' (a plain glass surface lit from the air).
    """
    zoom = SCALE / swing
    if surface == 'prism':
        centre = CRITICAL
        thin = prism_transmission(GRID) if zoom == 1 else prism_transmission(CRITICAL + (GRID - CRITICAL) / zoom)
    elif surface == 'plain':
        centre = GRAZING
        thin = surface_transmission(GRID) if zoom == 1 else surface_transmission(GRAZING + (GRID - GRAZING) / zoom)
    else:
        raise ValueError(surface)
    return blur(thin, BEAM_FWHM / 2.3548), centre


def table_at(table, u):
    """Light passed and its slope (per unit) at directions u, from a response table."""
    f = lambda v: np.interp(v, GRID, table)
    return f(u), (f(u + 0.05) - f(u - 0.05)) / 0.1
