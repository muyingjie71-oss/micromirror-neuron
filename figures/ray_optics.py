"""Optics of one micromirror neuron in the y-z plane (y across the torsion axis, z up), for the renderings and
the drawings of Fig. 1. Units: 1 = 10 um.

The read beam meets the back of the mirror at ALPHA = 30 deg from its normal. The prism follows the model of
glass.prism_T: glass n = 1.5, apex 45 deg, the beam reflected by the mirror at rest enters the first face 1.79 deg off
its normal (u = UC - 3 deg) and meets the long face at 43.8 deg, beyond the critical angle of 41.8 deg. A tilt t turns
the reflected beam by 2t, and the long face passes light from t = 1.5 deg on."""
import math

N_GLASS = 1.5
UC = math.degrees(math.asin(1.5 * math.sin(math.radians(45.0) - math.asin(1 / 1.5)))) - 22.5   # -17.71 deg
TILT_CUT = 1.5
ALPHA = 30.0


def unit(a):
    return (math.cos(math.radians(a)), math.sin(math.radians(a)))


def ang(d):
    return math.degrees(math.atan2(d[1], d[0]))


def add(p, d, s=1.0):
    return (p[0] + s * d[0], p[1] + s * d[1])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def meet(p, d, q, e):
    """Point where the line p + s d meets the line q + t e."""
    den = d[0] * e[1] - d[1] * e[0]
    s = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return add(p, d, s)


def refract(d, n, n1, n2):
    """d: unit direction, n: unit normal facing the incoming ray. Returns (direction, unpolarised T) or (None, 0)."""
    ci = -dot(n, d)
    eta = n1 / n2
    k = 1 - eta * eta * (1 - ci * ci)
    if k < 0:
        return None, 0.0
    ct = math.sqrt(k)
    t = (eta * d[0] + (eta * ci - ct) * n[0], eta * d[1] + (eta * ci - ct) * n[1])
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return t, 1 - 0.5 * (rs * rs + rp * rp)


def reflect(d, n):
    k = 2 * dot(d, n)
    return (d[0] - k * n[0], d[1] - k * n[1])


class Prism:
    """Right-angle prism under the mirror. L1 faces the reflected beam, H is the long face (the cut-off edge)."""

    def __init__(self, s=7.0, a=8.0):
        u0 = UC - 2 * TILT_CUT
        self.d_rest = unit(-90 + ALPHA)
        self.n1_in = ang(self.d_rest) - (u0 + 22.5)          # inward normal of L1
        self.nH_out = self.n1_in + 45.0
        self.nL2_out = self.n1_in + 45.0 - 135.0
        Pe = add((0.0, 0.0), self.d_rest, s)
        t1 = unit(self.n1_in + 90)
        self.B = add(Pe, t1, -a / 2)
        self.A = add(Pe, t1, a / 2)
        self.C = add(self.B, unit(self.n1_in), a)

    def trace(self, tilt, start_len=19.0, out_len=9.0, refl_len=7.0):
        """Path of the read beam for a mirror tilt (deg): incoming, to the prism, through it, out of the long face.
        Returns dict of polylines (y, z) and fractions of power."""
        d_in = unit(90 - ALPHA)                                  # up and to the right, towards the mirror
        m = (math.sin(math.radians(tilt)), -math.cos(math.radians(tilt)))   # normal of the back of the mirror
        d_r = reflect(d_in, m)
        S = add((0.0, 0.0), d_in, -start_len)
        P1 = meet((0.0, 0.0), d_r, self.B, (self.A[0] - self.B[0], self.A[1] - self.B[1]))
        n1 = unit(self.n1_in + 180)                              # outward normal of L1 (faces the beam)
        d1, t1 = refract(d_r, n1, 1.0, N_GLASS)
        P2 = meet(P1, d1, self.A, (self.C[0] - self.A[0], self.C[1] - self.A[1]))
        nH = unit(self.nH_out)
        nH_in = (-nH[0], -nH[1])
        d2, t2 = refract(d1, nH_in, N_GLASS, 1.0)
        d3 = reflect(d1, nH_in)
        P3 = meet(P2, d3, self.B, (self.C[0] - self.B[0], self.C[1] - self.B[1]))
        nL2_in = unit(self.nL2_out + 180)
        d4, t4 = refract(d3, nL2_in, N_GLASS, 1.0)
        res = {"incoming": [S, (0.0, 0.0)], "to_prism": [(0.0, 0.0), P1], "inside": [P1, P2],
               "T_entry": t1, "T_long": t2, "passed": t1 * t2,
               "incidence_long": math.degrees(math.acos(max(-1, min(1, dot(d1, nH))))),
               "reflected": [P2, P3] + ([add(P3, d4, refl_len)] if d4 else []), "R_long": 1 - t2}
        if d2 is not None:
            res["out"] = [P2, add(P2, d2, out_len)]
        return res


