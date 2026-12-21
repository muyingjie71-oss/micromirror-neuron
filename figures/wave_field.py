"""The field of a Gaussian beam that meets a flat glass-air face from the glass, by plane-wave (angular spectrum) expansion.

Lengths are in vacuum wavelengths. The face is the line y = 0, glass (index n1) below it and air (n2) above it. The beam
has its waist, w0 wide (1/e^2 radius of the intensity), on the face at x = 0 and travels at `theta_deg` from the normal.
Each plane wave of the beam is reflected and transmitted with the Fresnel coefficients of s polarization (electric field
along the face, out of the plane drawn), evaluated at its own angle, so the field beyond the critical angle decays
evanescently in the air and the reflected beam is displaced along the face (Goos-Hanchen shift). Returns |E|^2 on the grid,
normalized to the peak of the incident beam alone."""
import numpy as np


def gaussian_at_face(theta_deg, w0, x, y, n1=1.5, n2=1.0, nq=801):
    k0 = 2 * np.pi
    k1 = n1 * k0
    th = np.radians(theta_deg)
    q = np.linspace(-4.0, 4.0, nq) * 2.0 / w0                     # transverse wavenumber in the frame of the beam
    dq = q[1] - q[0]
    amp = np.exp(-(q * w0) ** 2 / 4) * dq                         # waist on the face: exp(-xi^2 / w0^2) in amplitude
    beta = np.sqrt(k1 ** 2 - q ** 2)
    kx = q * np.cos(th) + beta * np.sin(th)
    ky1 = np.sqrt(k1 ** 2 - kx ** 2 + 0j)
    ky2 = np.sqrt((n2 * k0) ** 2 - kx ** 2 + 0j)                   # imaginary beyond the critical angle: decays in the air
    r = (ky1 - ky2) / (ky1 + ky2)
    t = 2 * ky1 / (ky1 + ky2)
    px = np.exp(1j * np.outer(kx, x))                              # (nq, nx)
    yg, ya = y[y <= 0], y[y > 0]
    inc = px.T @ (amp[:, None] * np.exp(1j * np.outer(ky1, yg)))
    ref = px.T @ ((amp * r)[:, None] * np.exp(-1j * np.outer(ky1, yg)))
    tra = px.T @ ((amp * t)[:, None] * np.exp(1j * np.outer(ky2, ya)))
    peak = np.abs(np.sum(amp)) ** 2                               # the incident beam alone, at its waist
    field = np.concatenate([inc + ref, tra], axis=1)               # (nx, ny), y increasing
    return np.abs(field.T) ** 2 / peak                             # (ny, nx)


def transmitted_fraction(theta_deg, w0, n1=1.5, n2=1.0, nq=4001):
    """Share of the beam's power that the face transmits (s polarization), from the same plane waves."""
    k0 = 2 * np.pi
    k1 = n1 * k0
    th = np.radians(theta_deg)
    q = np.linspace(-4.0, 4.0, nq) * 2.0 / w0
    w = np.exp(-(q * w0) ** 2 / 2)                                 # power per plane wave
    beta = np.sqrt(k1 ** 2 - q ** 2)
    kx = q * np.cos(th) + beta * np.sin(th)
    ky1 = np.sqrt(k1 ** 2 - kx ** 2 + 0j)
    ky2 = np.sqrt((n2 * k0) ** 2 - kx ** 2 + 0j)
    r = (ky1 - ky2) / (ky1 + ky2)
    return float(np.sum(w * (1 - np.abs(r) ** 2)) / np.sum(w))
