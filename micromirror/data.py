"""The nine tasks of the paper, standardised and split.

Images: MNIST, Fashion-MNIST (clothing) and CIFAR-10 (natural images) from torchvision, BloodMNIST (microscope images of
blood cells) from the medmnist package. Spoken vowels: the Deterding data (OpenML data set 307), 11 vowels described by 10
acoustic features, split by speaker as in the original (8 speakers for training, 7 others for testing). Two-dimensional
tasks: two circles, two moons, XOR and two spirals, 3,000 points each made with fixed seeds, a fifth kept for testing.

Inputs are standardised with the training-set mean and s.d. (of each colour channel for images, of each feature otherwise)
and flattened. A fixed tenth of the training set (seed 0) is held out for validation. Downloads are kept in `root`.
"""
import pathlib
import time

import numpy as np
import torch

IMAGES = ('mnist', 'fashion', 'cifar10', 'blood')
TASKS_2D = ('circles', 'moons', 'xor', 'spiral')
POINTS = 3000
TASK_SEED = {'circles': 1, 'moons': 2, 'xor': 3, 'spiral': 4}
VOWEL_TRAIN_SPEAKERS = ['Andrew', 'Bill', 'David', 'Mark', 'Jo', 'Kate', 'Penny', 'Rose']


def _torchvision(name, root):
    import torchvision
    cls = {'mnist': torchvision.datasets.MNIST, 'fashion': torchvision.datasets.FashionMNIST,
           'cifar10': torchvision.datasets.CIFAR10}[name]
    tr, te = cls(str(root), train=True, download=True), cls(str(root), train=False, download=True)
    arr = lambda d: (np.asarray(d.data, dtype=np.float32) / 255.0, np.asarray(d.targets, dtype=np.int64))
    return arr(tr), arr(te)


def _blood(root):
    f = root / 'bloodmnist.npz'
    if not f.is_file():
        import medmnist
        try:
            medmnist.BloodMNIST(split='train', download=True, root=str(root), size=28)
        except TypeError:                                   # medmnist before version 3
            medmnist.BloodMNIST(split='train', download=True, root=str(root))
    z = np.load(f)
    arr = lambda s: (z[f'{s}_images'].astype(np.float32) / 255.0, z[f'{s}_labels'].reshape(-1).astype(np.int64))
    return arr('train'), arr('test')


def _vowel(root):
    f = root / 'vowel_deterding.npz'
    if not f.is_file():
        from sklearn.datasets import fetch_openml
        fr = fetch_openml(data_id=307, as_frame=True, parser='auto').frame
        feats = [c for c in fr.columns if c.startswith('Feature_')]
        classes = list(fr['Class'].cat.categories) if hasattr(fr['Class'], 'cat') else sorted(fr['Class'].astype(str).unique())
        y = fr['Class'].astype(str).map({str(c): i for i, c in enumerate(classes)}).to_numpy(np.int64)
        x = fr[feats].to_numpy(np.float32)
        tr = fr['Speaker_Number'].astype(str).isin(VOWEL_TRAIN_SPEAKERS).to_numpy()
        assert len(feats) == 10 and len(classes) == 11 and tr.sum() == 528 and (~tr).sum() == 462
        np.savez(f, xtr=x[tr], ytr=y[tr], xte=x[~tr], yte=y[~tr], classes=np.array([str(c) for c in classes]))
    z = np.load(f)
    return (z['xtr'], z['ytr']), (z['xte'], z['yte'])


def make_task(name, n=POINTS, seed=None):
    """One of the four two-dimensional tasks: n points, the first half of class 0, a fifth kept for testing."""
    rng = np.random.default_rng(TASK_SEED[name] if seed is None else seed)
    h = n // 2
    k = np.arange(n) >= h
    if name == 'circles':      # two concentric rings, radii 1 and 0.5
        a = rng.uniform(0, 2 * np.pi, n)
        r = np.where(k, 0.5, 1.0)
        x = np.c_[r * np.cos(a), r * np.sin(a)] + rng.normal(0, 0.08, (n, 2))
    elif name == 'moons':      # two interleaved half circles
        a = rng.uniform(0, np.pi, n)
        x = np.where(k[:, None], np.c_[1 - np.cos(a), 0.5 - np.sin(a)], np.c_[np.cos(a), np.sin(a)]) + rng.normal(0, 0.1, (n, 2))
    elif name == 'xor':        # points in a square, the class set by the signs of the two coordinates
        x = rng.uniform(-1, 1, (n, 2))
        k = x[:, 0] * x[:, 1] > 0
    elif name == 'spiral':     # two interleaved spirals of one and a half turns
        t = np.sqrt(rng.uniform(0.02, 1, n))
        a = 3 * np.pi * t + np.pi * k
        x = np.c_[t * np.cos(a), t * np.sin(a)] + rng.normal(0, 0.03, (n, 2))
    else:
        raise ValueError(name)
    p = rng.permutation(n)
    x, y = x[p].astype(np.float32), k[p].astype(np.int64)
    nte = n // 5
    return (x[nte:], y[nte:]), (x[:nte], y[:nte])


def fetch(name, root):
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if name in ('mnist', 'fashion', 'cifar10'):
        return _torchvision(name, root)
    if name == 'blood':
        return _blood(root)
    if name == 'vowel':
        return _vowel(root)
    return make_task(name)


def prepare(name, root='datasets', device='cpu'):
    """Standardised, flattened tensors: xtr, ytr, xva, yva, xte, yte, the number of classes and the input mean and s.d."""
    (xtr, ytr), (xte, yte) = fetch(name, root)
    if xtr.ndim == 3:
        xtr, xte = xtr[..., None], xte[..., None]
    axes = tuple(range(xtr.ndim - 1))        # every axis but the last: per colour channel or per feature
    mu, sd = xtr.mean(axis=axes), xtr.std(axis=axes)
    flat = lambda x: ((x - mu) / sd).reshape(len(x), -1).astype(np.float32)
    idx = np.random.default_rng(0).permutation(len(xtr))
    nva = len(xtr) // 10
    va, tr = idx[:nva], idx[nva:]
    xs = flat(xtr)
    T = lambda a: torch.tensor(a, device=device)
    return dict(xtr=T(xs[tr]), ytr=T(ytr[tr]), xva=T(xs[va]), yva=T(ytr[va]), xte=T(flat(xte)), yte=T(yte),
                n_cls=int(ytr.max()) + 1, mu=[float(v) for v in np.ravel(mu)], sd=[float(v) for v in np.ravel(sd)])


_CACHE = {}


def load(name, root='datasets', device='cpu'):
    """prepare(), kept in memory for later calls."""
    key = (name, str(root), str(device))
    if key not in _CACHE:
        t0 = time.time()
        _CACHE[key] = d = prepare(name, root, device)
        print(f"{name}: train {len(d['ytr'])}, validation {len(d['yva'])}, test {len(d['yte'])}, inputs {d['xtr'].shape[1]}, "
              f"classes {d['n_cls']} ({time.time() - t0:.0f} s)", flush=True)
    return _CACHE[key]
