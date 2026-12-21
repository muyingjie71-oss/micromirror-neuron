"""Figure data from the trained networks that the figures draw.

  maps        the seed-0 networks of the two-dimensional tasks at a 1 deg swing and their decision maps on a 200 x 200 grid
              (probability of class 1, averaged over 16 draws of the read noise), with the plain linear model and ReLU
              network for comparison (Fig. 2, Supplementary Fig. 1)
  clothing    the clothing network of Fig. 3a,b with the mean light of every neuron over the test set, and the confusion
              matrices of the prism and the plain surface at a 1 deg swing
  cascade     the light passed by every neuron of the eight-layer cascade of Fig. 4 for the first ankle boot of the test set
              and averaged over the test set, with the class scores for the boot (Fig. 4c), and the light of the eight-layer
              network without the light limit for the first test image, an ankle boot as well (the shading of Fig. 4a)

Run after the experiments that train these networks (single_layer.py and cascades.py). Files go to runs/figure_data/
under the names of the files in data/ that they reproduce.

    python experiments/figure_data.py --part maps clothing cascade
"""
import json
import pathlib

import numpy as np
import pandas as pd
import torch

from common import options, wanted

from micromirror import data
from micromirror.network import Network, accuracy, noise_off, quiet_accuracy
from micromirror.optics import CRITICAL, DG, G0
import settings as S

TASKS_2D = ('circles', 'moons', 'xor', 'spiral')
GRID_POINTS = 200


def load_network(path, n_in, n_classes, layers=1, **kw):
    """A trained network from its .npz weights (written by training.run)."""
    z = np.load(path)
    net = Network(n_in, (64,) * layers, n_classes, 0, **kw)
    state = {k: torch.tensor(z[k]) for k in z.files}
    state['T'] = net.T
    net.load_state_dict(state)
    return net.eval()


@torch.no_grad()
def prob_map(net, x, draws=16, bs=20000):
    """Probability of class 1, averaged over `draws` draws of the read noise (one pass for a network without noise)."""
    net.eval()
    n = draws if net.noise else 1
    p = torch.zeros(len(x), device=x.device)
    for k in range(n):
        torch.manual_seed(100 + k)
        p += torch.cat([torch.softmax(net(x[i:i + bs]), 1)[:, 1] for i in range(0, len(x), bs)])
    return (p / n).cpu().numpy()


@torch.no_grad()
def predictions(net, x, bs=10000):
    net.eval()
    torch.manual_seed(1234)            # the same read noise as the test accuracy
    return torch.cat([net(x[k:k + bs]).argmax(1) for k in range(0, len(x), bs)])


def maps(runs, a, out):
    nets, mz = dict(G0=G0, DG=DG, UC=CRITICAL, noise=0.01), {}
    for task in TASKS_2D:
        d = data.load(task, a.data, a.device)
        mu, sd = np.array(d['mu'], dtype=np.float32), np.array(d['sd'], dtype=np.float32)
        raw = d['xtr'].cpu().numpy() * sd + mu                  # the task's own coordinates
        lo, hi = raw.min(0), raw.max(0)
        lo, hi = lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)
        gx, gy = np.linspace(lo[0], hi[0], GRID_POINTS), np.linspace(lo[1], hi[1], GRID_POINTS)
        XX, YY = np.meshgrid(gx, gy)
        xg = torch.tensor(((np.c_[XX.ravel(), YY.ravel()] - mu) / sd).astype(np.float32), device=a.device)
        mz[f'{task}_x'], mz[f'{task}_y'] = gx.astype(np.float32), gy.astype(np.float32)
        mz[f'{task}_test_points'] = (d['xte'].cpu().numpy() * sd + mu).astype(np.float32)
        mz[f'{task}_test_labels'] = d['yte'].cpu().numpy()
        plan = [('tir', f'{task}_prism_swing1_seed0', dict(swing=1.0)),
                ('surface', f'{task}_plain_swing1_seed0', dict(surface='plain', swing=1.0)),
                ('linear', f'{task}_linear_without_amplifier_seed0', dict(kind='linear', amplifier=False)),
                ('relu', f'{task}_relu_without_amplifier_seed0', dict(kind='relu', amplifier=False))]
        for label, name, kw in plan:
            rec = json.loads((runs / 'single_layer' / f'{name}.json').read_text())
            net = load_network(runs / 'single_layer' / f'{name}.npz', 2, 2, **kw).to(a.device)
            mz[f'{task}_{label}'] = prob_map(net, xg).reshape(len(gy), len(gx)).astype(np.float32)
            mz[f'{task}_{label}_lr'], mz[f'{task}_{label}_test_acc'] = np.float32(rec['lr']), np.float32(rec['test_acc'])
            if label == 'tir':
                z = np.load(runs / 'single_layer' / f'{name}.npz')
                nets.update({f'{task}_W': z['W.0'], f'{task}_b': z['b.0'], f'{task}_beta': z['beta.0'], f'{task}_mu': z['mu0'],
                             f'{task}_sd': z['sd0'], f'{task}_out_w': z['out.weight'], f'{task}_out_b': z['out.bias'],
                             f'{task}_xmu': mu, f'{task}_xsd': sd})
                nets['T'] = net.T.cpu().numpy()
        print(f'{task}: maps of the prism, the plain surface, the linear model and the ReLU network', flush=True)
    np.savez_compressed(out / 'decision_maps.npz', **mz)
    np.savez_compressed(out / 'two_dimensional_networks.npz', **nets)


@torch.no_grad()
def clothing(runs, a, out):
    d = data.load('fashion', a.data, a.device)
    rows = []
    for surface, label in (('prism', 'tir'), ('plain', 'surface')):
        name = f'fashion_{surface}_swing1_30epochs_seed0'
        rec = json.loads((runs / 'single_layer' / f'{name}.json').read_text())
        net = load_network(runs / 'single_layer' / f'{name}.npz', 784, 10, surface=surface, swing=1.0).to(a.device)
        true, pred = d['yte'].cpu().numpy(), predictions(net, d['xte']).cpu().numpy()
        cm = np.zeros((10, 10), dtype=np.int64)
        np.add.at(cm, (true, pred), 1)
        rows += [dict(model=label, swing_deg=1.0, lr=rec['lr'], true=i, predicted=j, count=int(cm[i, j]))
                 for i in range(10) for j in range(10)]
        if surface == 'prism':
            with noise_off():
                light = net.reading(0, d['xte'])
            z = np.load(runs / 'single_layer' / f'{name}.npz')
            np.savez_compressed(out / 'clothing_network.npz', W=z['W.0'], b=z['b.0'], beta=z['beta.0'], mu=z['mu0'], sd=z['sd0'],
                                out_w=z['out.weight'], out_b=z['out.bias'], T=net.T.cpu().numpy(), G0=G0, DG=DG,
                                UC=CRITICAL, noise=0.01, xmu=d['mu'][0], xsd=d['sd'][0],
                                mean_light_test=light.mean(0).cpu().numpy(),
                                test_acc_noise_free=quiet_accuracy(net, d['xte'], d['yte']),
                                test_acc_recorded=rec['test_acc'])
    pd.DataFrame(rows).to_csv(out / 'clothing_confusion.csv', index=False)
    print('clothing network and confusion matrices written', flush=True)


@torch.no_grad()
def layer_light(net, x, image):
    """Noise-free light passed by every neuron of every layer for x, and the class scores for x[image]."""
    with noise_off():
        h, light = x, []
        for i in range(net.L):
            r = net.reading(i, h)
            light.append(r)
            h = net.amplify(i, r)
        scores = torch.softmax(net.out(h[image:image + 1]), 1)[0].cpu().numpy()
    return light, scores


def cascade(runs, a, out):
    d = data.load('fashion', a.data, a.device)
    yte = d['yte'].cpu().numpy()
    boot = int(np.flatnonzero(yte == 9)[0])                    # the first ankle boot of the test set
    name = f'fashion_mirror_8layers_read_light{S.READ_LIGHT:g}_lr0.0003_seed0'
    net = load_network(runs / 'cascades' / f'{name}.npz', 784, 10, layers=8, jitter=0.03, read_light=S.READ_LIGHT).to(a.device)
    light, scores = layer_light(net, d['xte'], boot)
    rows = []
    for i, r in enumerate(light):
        mean_k, boot_k = r.mean(0).cpu().numpy(), r[boot].cpu().numpy()
        for rank, k in enumerate(np.argsort(mean_k)):
            rows.append(dict(layer=i + 1, rank=rank + 1, neuron=int(k), light_boot=round(float(boot_k[k]), 5),
                             light_test_mean=round(float(mean_k[k]), 5)))
    pd.DataFrame(rows).to_csv(out / 'ankle_boot_through_cascade.csv', index=False)
    pd.DataFrame(dict(class_index=range(10), score=np.round(scores, 5))).to_csv(out / 'ankle_boot_scores.csv', index=False)
    print(f'ankle boot (test image {boot}) through the cascade of Fig. 4: test {100 * accuracy(net, d["xte"], d["yte"]):.2f}%',
          flush=True)

    # the eight-layer network without the light limit (Fig. 4a) and the working point of every neuron
    name = 'fashion_mirror_8layers_no_light_limit_seed0'
    net = load_network(runs / 'cascades' / f'{name}.npz', 784, 10, layers=8, jitter=0.03).to(a.device)
    light, scores = layer_light(net, d['xte'], 0)
    np.savez_compressed(out / 'example_cascade_layers.npz', boot_light=np.array([r[0].cpu().numpy() for r in light]),
                        boot_scores=scores, mean_light=np.array([r.mean(0).cpu().numpy() for r in light]),
                        boot_label=int(yte[0]), quiet_acc=quiet_accuracy(net, d['xte'], d['yte']))
    print('eight-layer network without the light limit: layer light written', flush=True)


if __name__ == '__main__':
    a = options(__doc__.split('\n')[0], parts=['maps', 'clothing', 'cascade'])
    runs = pathlib.Path(a.out)
    out = runs / 'figure_data'
    out.mkdir(parents=True, exist_ok=True)
    for part, fn in (('maps', maps), ('clothing', clothing), ('cascade', cascade)):
        if wanted(a, part=part):
            fn(runs, a, out)
