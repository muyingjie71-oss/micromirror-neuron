"""Layers of micromirror neurons, and the digital networks they are compared with.

Neuron j of a layer receives the light of the layer before. Where each beam lands on the mirror sets the sign and size of its
torque, so the tilt of the mirror, and with it the direction of the read beam, is a weighted sum of the inputs. The read beam
then meets the prism, and a photodiode reads the light that passes. In a cascade, this light drives the next layer.

In the code, the direction of the read beam of neuron j is u_j = (W x + b - beta)_j in units of the fixed scale of optics.py,
where W holds the weights, b a bias and beta the rest angle of the mirror. Every layer adds read noise of 1% of full scale and
an amplifier (offset and gain, fixed from 2,048 training images after every update) sets the scale of the next layer's inputs.
After every update, each neuron's weights are scaled down where needed so that four standard deviations of its weighted sum
fit into the swing (the swing limit), and in cascades with the light limit each neuron's weights on the next layer are scaled
down so that its read beam can supply them.

kind='mirror'   micromirror neurons
kind='relu'     digital reference: ReLU units with the same amplifier, no noise, no swing limit
kind='linear'   the same without an activation
With amplifier=False the reference networks have no amplifier (the plain linear model and ReLU network of the decision
maps in Fig. 2). The checks of the 32-layer network switch off the noise while training (train_noise=False, the noise stays
on when testing) or the swing and light limits (limits=False).
"""
import contextlib
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .optics import CRITICAL, DG, G0, SCALE, response, table_at

NOISE = 0.01                  # read noise, fraction of the full-scale reading
FLOOR = 0.01                  # s.d. floor of the amplifier of noise-free networks (keeps silent units finite)
FULL_SWING_POWER = 1.05       # mW of signal light at the mirror edge that sweeps the read beam through a 3 deg swing
GAIN = SCALE / FULL_SWING_POWER   # units of read-beam direction per mW at the mirror edge (3 deg swing)

_QUIET = {'on': False}


@contextlib.contextmanager
def noise_off():
    """Switch off the read noise and the thermal jitter, for analysis and for the noise-free test accuracy."""
    _QUIET['on'] = True
    try:
        yield
    finally:
        _QUIET['on'] = False


class Network(nn.Module):
    """Layers of the given widths and a linear readout.

    surface      'prism' or 'plain' (mirror neurons only)
    swing        swing of the read beam in degrees
    jitter       thermal jitter of the mirror tilt, as a fraction of the swing (drawn anew for every image)
    read_light   read light of each neuron in mW for the light limit of the fan-out (0: no limit)
    tangents     per layer [working points, light passed, slopes]: replaces each neuron's response by its tangent
                 (the straightened control)
    amplifier    False: no amplifier (reference networks only)
    train_noise  False: no thermal jitter and no read noise while training (both stay on when testing)
    limits       False: no swing limit and no light limit (the amplifiers still standardize every layer)
    """

    def __init__(self, n_in, widths, n_classes, seed, kind='mirror', surface='prism', swing=3.0, jitter=0.0,
                 read_light=0.0, tangents=None, amplifier=True, train_noise=True, limits=True):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        mirror = kind == 'mirror'
        self.kind, self.L = kind, len(widths)
        self.noise = NOISE if mirror else 0.0
        self.jit = jitter * SCALE if mirror else 0.0
        self.floor = self.noise if mirror else FLOOR
        self.read_light = float(read_light) if mirror else 0.0
        self.amp = amplifier or mirror
        self.train_noise, self.limits = train_noise, limits
        self.table, centre = response(surface, swing)
        lo, hi = centre - 15.0, centre + 15.0          # read beams start spread over 15 units on either side of the threshold
        dims = [n_in] + list(widths)
        self.W = nn.ParameterList([nn.Parameter(torch.randn(dims[i + 1], dims[i], generator=g) * 0.35 / math.sqrt(dims[i]))
                                   for i in range(self.L)])
        self.b = nn.ParameterList([nn.Parameter(torch.randn(dims[i + 1], generator=g) * 0.2) for i in range(self.L)])
        betas = []
        for i in range(self.L):
            torch.randn(dims[i + 1], generator=g)    # keeps the random stream of the starting weights unchanged
            betas.append(nn.Parameter(-torch.deg2rad(lo + (hi - lo) * torch.rand(dims[i + 1], generator=g))))
        self.beta = nn.ParameterList(betas)
        self.register_buffer('T', torch.tensor(np.append(self.table, self.table[-1]), dtype=torch.float32))
        torch.manual_seed(seed)
        self.out = nn.Linear(dims[-1], n_classes)
        self.straight = tangents is not None
        for i in range(self.L):
            self.register_buffer(f'mu{i}', torch.zeros(dims[i + 1]))
            self.register_buffer(f'sd{i}', torch.ones(dims[i + 1]))
            if self.straight:
                for name, v in zip(('uc', 'p0', 'k'), tangents[i]):
                    self.register_buffer(f'{name}{i}', torch.tensor(v, dtype=torch.float32))

    def noisy(self):
        """Whether the thermal jitter and the read noise are on."""
        return not _QUIET['on'] and (self.train_noise or not self.training)

    def drive(self, i, h):
        """Read-beam direction of layer i in units (mirror), or its weighted sum (relu, linear)."""
        if self.kind != 'mirror':
            return h @ self.W[i].T + self.b[i]
        return torch.rad2deg(h @ self.W[i].T + self.b[i] - self.beta[i])

    def reading(self, i, h):
        """Light passed by layer i before read noise (the activation of the reference networks)."""
        u = self.drive(i, h)
        if self.kind == 'relu':
            return F.relu(u)
        if self.kind == 'linear':
            return u
        if self.jit and self.noisy():
            u = u + self.jit * torch.randn_like(u)
        if self.straight:
            return getattr(self, f'p0{i}') + getattr(self, f'k{i}') * (u - getattr(self, f'uc{i}'))
        z = ((u - G0) / DG).clamp(0, len(self.T) - 2)
        k = z.floor().long()
        f = z - k
        return self.T[k] * (1 - f) + self.T[k + 1] * f

    def amplify(self, i, r):
        """Read noise, then the amplifier of layer i."""
        if not self.amp:
            return r
        if self.noise and self.noisy():
            r = r + self.noise * torch.randn_like(r)
        return (r - getattr(self, f'mu{i}')) / getattr(self, f'sd{i}')

    def forward(self, x):
        h = x
        for i in range(self.L):
            h = self.amplify(i, self.reading(i, h))
        return self.out(h)

    @torch.no_grad()
    def constrain(self, xref):
        """Swing limit, light limit and amplifiers, layer by layer, from the reference images xref."""
        h = xref
        for i in range(self.L):
            if self.kind == 'mirror' and self.limits:
                s = (h @ self.W[i].T).std(0)
                self.W[i].mul_((math.radians(SCALE) / 4 / s.clamp(min=1e-12)).clamp(max=1.0)[:, None])
                if self.read_light > 0 and i > 0:
                    need = torch.rad2deg(self.W[i]).abs().sum(0)          # summed over the mirrors that neuron k reaches
                    cap = GAIN * self.read_light * getattr(self, f'sd{i - 1}')   # what the read beam of neuron k can give
                    self.W[i].mul_((cap / need.clamp(min=1e-12)).clamp(max=1.0)[None, :])
            r = self.reading(i, h)
            if not self.amp:
                h = r
                continue
            getattr(self, f'mu{i}').copy_(r.mean(0))
            getattr(self, f'sd{i}').copy_((r.var(0) + self.floor ** 2).sqrt())
            h = (r - getattr(self, f'mu{i}')) / getattr(self, f'sd{i}')

    @torch.no_grad()
    def tangents(self, xref):
        """Working point (mean read-beam direction over xref), light passed and slope of every neuron of every layer."""
        out, h = [], xref
        with noise_off():
            for i in range(self.L):
                uc = self.drive(i, h).mean(0).cpu().numpy().astype(np.float64)
                p0, k = table_at(self.table, uc)
                out.append([uc.tolist(), p0.tolist(), k.tolist()])
                r = self.reading(i, h)
                h = (r - getattr(self, f'mu{i}')) / getattr(self, f'sd{i}')
        return out


@torch.no_grad()
def accuracy(net, x, y, bs=10000):
    """Share of correct classes, with the same draws of noise at every evaluation."""
    net.eval()
    torch.manual_seed(1234)
    return sum(int((net(x[k:k + bs]).argmax(1) == y[k:k + bs]).sum()) for k in range(0, len(y), bs)) / len(y)


@torch.no_grad()
def quiet_accuracy(net, x, y):
    with noise_off():
        return accuracy(net, x, y)


@torch.no_grad()
def layer_records(net, x):
    """For every layer: signal-to-noise ratios, share of dark outputs, silent neurons, swing used and mean light.

    The signal is the s.d. over the images x of each neuron's noise-free output. 'own' is the noise this layer adds to its
    noise-free input, 'carried' the difference between the noisy and the noise-free network at this layer, which holds the
    noise of every layer before. Ratios are medians over the neurons whose output changes.
    """
    net.eval()
    out = []
    mirror = net.kind == 'mirror'
    with noise_off():
        hc, rc, uc = [x], [], []
        for i in range(net.L):
            uc.append(net.drive(i, hc[i]))
            rc.append(net.reading(i, hc[i]))
            hc.append(net.amplify(i, rc[i]))
    torch.manual_seed(4321)
    hn = x
    qs = torch.tensor([0.05, 0.95], device=x.device)
    for i in range(net.L):
        sig = hc[i + 1].std(0)
        own = net.amplify(i, net.reading(i, hc[i])) - hc[i + 1]
        hn = net.amplify(i, net.reading(i, hn))
        carried = hn - hc[i + 1]
        live = rc[i].std(0) > 1e-3
        med = lambda a: round(float(a[live].median()), 3) if (mirror and bool(live.any())) else None
        q = torch.quantile(uc[i], qs, dim=0)
        out.append(dict(snr_own=med(sig / own.std(0).clamp(min=1e-12)),
                        snr_carried=med(sig / carried.std(0).clamp(min=1e-12)),
                        dark=round(float((uc[i] < (CRITICAL if mirror else 0.0)).float().mean()), 4),
                        never_changes=round(float(1 - live.float().mean()), 4),
                        swing_used=round(float(((q[1] - q[0]) / SCALE).median()), 4) if mirror else None,
                        mean_light=round(float(rc[i].mean()), 4) if mirror else None))
    return out


@torch.no_grad()
def read_light_needed(net):
    """Read light (mW) that each neuron of layers 1 to L-1 needs to supply its weights on the next layer."""
    out = []
    if net.kind != 'mirror':
        return out
    for i in range(1, net.L):
        sd = getattr(net, f'sd{i - 1}')
        need = torch.rad2deg(net.W[i]).abs().sum(0) / (GAIN * sd)
        live = (sd ** 2 - net.noise ** 2).clamp(min=0).sqrt() > 1e-3
        nl = need[live]
        out.append(dict(layer=i + 1, live=int(live.sum()), median_mW=round(float(nl.median()), 3) if nl.numel() else None,
                        max_mW=round(float(need.max()), 3)))
    return out

