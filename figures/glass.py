"""Transmission of unpolarised light (mean of s and p) as tabulated by the networks, for the figures.
surface_T(u): one air-to-glass surface, n = 1.5, u = angle of incidence (deg).
prism_T(u): glass prism, apex 45 deg, n = 1.5, u = beam angle used by the network (deg), incidence on the first face u + 22.5 deg,
total internal reflection at the exit face below u = -17.71 deg."""
import numpy as np

PRISM_OFFSET = 22.5   # angle of incidence on the first prism face minus the network's beam angle u (half the apex)


def fresnel_sp(n1, n2, phi):
    s = n1 / n2 * np.sin(phi); ok = (np.abs(phi) < np.pi / 2) & (np.abs(s) < 1); s = np.where(ok, s, 0.0)
    ci, ct = np.cos(phi), np.sqrt(1 - s ** 2)
    rs, rp = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return np.arcsin(s), np.where(ok, 1 - rs ** 2, 0.0), np.where(ok, 1 - rp ** 2, 0.0), ok


def surface_T(u, n=1.5):
    _, ts, tp, ok = fresnel_sp(1.0, n, np.radians(u))
    return np.where(ok, 0.5 * (ts + tp), 0.0)


def prism_T(u, n=1.5, apex=45.0):
    A = np.radians(apex)
    p1, ts1, tp1, ok1 = fresnel_sp(1.0, n, np.radians(u) + A / 2)
    _, ts2, tp2, ok2 = fresnel_sp(n, 1.0, p1 - A)
    return np.where(ok1 & ok2, 0.5 * (ts1 * ts2 + tp1 * tp2), 0.0)


if __name__ == "__main__":   # the notebooks' self-check: prism cut-offs -17.71 and 67.49 deg, peak 91.6 % at 12.53 deg
    g = np.round(np.arange(-90, 90.005, 0.01), 6); P = prism_T(g); on = g[P > 0]
    print(round(on.min(), 2), round(on.max(), 2), round(P.max(), 3), round(g[P.argmax()], 2))
