"""Colours, markers and response curves shared by the figures: one colour and one marker per kind of network,
the same in every figure."""
import os
import sys
import math
import numpy as np
from style import plt, MM, WIDTH, REF_LS, panel_letter, axes_mm, check, save   # noqa: E402,F401
from glass import surface_T, prism_T                                             # noqa: E402,F401

# One blue for the micromirror neurons, greys for every comparison, told apart by marker and
# line style. The two kinds of light keep their own colours: signal light green, read light blue.
C = {
    "tir": "#1F4E8C",        # total internal reflection edge, the mirror neurons (proposed): deep blue
    "mid": "#5B86BD",        # a second series of the mirror neurons: mid blue
    "tint": "#A9C3E0",       # fills and bands of the mirror neurons: light blue
    "surface": "#8C8C8C",    # plain glass surface near grazing incidence, no total internal reflection (control): grey
    "straight": "#4D4D4D",   # the same response with its bend removed (control): dark grey
    "thin": "#B3B3B3",       # ideal thin beam (control): light grey
    "linear": "0.45",        # linear model without noise (reference line): grey
    "relu": "0.0",           # digital network with ReLU (reference line): black
}
MARK = {"tir": "o", "surface": "s", "straight": "D", "thin": "^"}
LIGHT = {"signal": "#2E9D63", "read": "#3C7DC4"}                     # signal light green, read light blue
GLASS = {"fill": "#E6EDF3", "edge": "#8FA3B6"}                       # glass in the drawings
BLUES = {30: "#14365F", 10: "#1F4E8C", 3: "#5B86BD", 1: "#A9C3E0"}      # swing of the beam (deg), total internal reflection
ORANGES = {30: "#3A3A3A", 10: "#666666", 3: "#959595", 1: "#C2C2C2"}    # the same for the plain surface (greys)

# The response curves of the networks: tabulated every 0.01 deg from -150 to 150 deg.
G0, DG = -150.0, 0.01
GRID = np.round(np.arange(G0, 150.0 + DG / 2, DG), 6)
UC = math.degrees(math.asin(1.5 * math.sin(math.radians(45.0) - math.asin(1 / 1.5)))) - 22.5   # prism cut-off, -17.71 deg
GRAZE = 90.0                                                                                    # cut-off of a plain surface
SWING = 30.0
FWHM = {4: 13.66, 6: 6.72, 8: 4.44, 16: 1.90}     # beam width at half maximum (deg) for a 30 deg swing


def gauss_blur(T, fwhm):
    s = fwhm / 2.3548
    k = np.arange(-int(4 * s / DG), int(4 * s / DG) + 1) * DG
    w = np.exp(-0.5 * (k / s) ** 2)
    return np.convolve(np.pad(T, len(k) // 2, mode="edge"), w / w.sum(), mode="valid")


def tir_curve(zoom=1.0, fwhm=None):
    """Light passed by the prism against the magnified beam angle: swing 30 / zoom deg, beam `fwhm` deg wide at 30 deg scale."""
    T = prism_T(UC + (GRID - UC) / zoom)
    return T if fwhm is None else gauss_blur(T, fwhm)


def surface_curve(zoom=1.0, fwhm=None):
    T = surface_T(GRAZE + (GRID - GRAZE) / zoom)
    return T if fwhm is None else gauss_blur(T, fwhm)


def at(T, u):
    return np.interp(u, GRID, T)
