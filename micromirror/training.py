"""Training of one network, and the choice of learning rate by validation.

Adam with a weight decay of 1e-4, batches of 256, gradient clipping at a norm of 5 and a learning rate that decays as a
cosine to 5% of its initial value. After every update the swing limit, the light limit and the amplifiers are set again from
the first 2,048 training images. The epoch with the best validation accuracy is kept. For the checks of the 32-layer network,
the size of the gradient of every layer is also recorded at the start and at the end of training.
"""
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from .network import Network, accuracy, layer_records, quiet_accuracy, read_light_needed

BATCH, WEIGHT_DECAY, WIDTH = 256, 1e-4, 64
torch.backends.cuda.matmul.allow_tf32 = False    # full float32 precision on GPUs
LADDER = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]   # learning rates, steps of about 3
FIRST = [1e-3, 3e-3, 1e-2]                                         # tried first


def gradient_sizes(net, d, device, batches=8, size=256):
    """Mean size (Frobenius norm) of the gradient of the loss with respect to the weights of each layer, over 8 fixed
    batches of training images and with the noise that the network trains with, and the size of the weights."""
    net.train()
    grads = torch.zeros(net.L, device=device)
    weights = torch.stack([net.W[i].detach().norm() for i in range(net.L)])
    g = torch.Generator(device=device).manual_seed(99)
    for _ in range(batches):
        idx = torch.randint(0, len(d['ytr']), (size,), device=device, generator=g)
        net.zero_grad(set_to_none=True)
        F.cross_entropy(net(d['xtr'][idx]), d['ytr'][idx]).backward()
        grads += torch.stack([net.W[i].grad.detach().norm() for i in range(net.L)])
    net.zero_grad(set_to_none=True)
    return [dict(layer=i + 1, gradient=round(float(grads[i] / batches), 6), weights=round(float(weights[i]), 4))
            for i in range(net.L)]


def train(d, seed, lr, epochs, layers=1, kind='mirror', surface='prism', swing=3.0, jitter=0.0, read_light=0.0,
          tangents=None, amplifier=True, train_noise=True, limits=True, gradients=False, device='cpu', analyse=False):
    """Train one network on the prepared data d. Returns the network (at its best epoch) and a record of the run."""
    mirror = kind == 'mirror'
    N = len(d['ytr'])
    xref = d['xtr'][:2048]
    torch.manual_seed(seed)
    net = Network(d['xtr'].shape[1], (WIDTH,) * layers, d['n_cls'], seed, kind=kind, surface=surface, swing=swing,
                  jitter=jitter, read_light=read_light, tangents=tangents, amplifier=amplifier, train_noise=train_noise,
                  limits=limits).to(device)
    net.constrain(xref)
    start = gradient_sizes(net, d, device) if gradients else None
    params = [p for n, p in net.named_parameters() if mirror or not n.startswith('beta')]   # only mirrors have a rest angle
    opt = torch.optim.Adam(params, lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(N / BATCH), eta_min=lr * 0.05)
    g = torch.Generator(device=device).manual_seed(seed)
    best, curve, t0 = (-1.0, -1, None), [], time.time()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device, generator=g)
        for k in range(0, N, BATCH):
            net.train()
            idx = perm[k:k + BATCH]
            loss = F.cross_entropy(net(d['xtr'][idx]), d['ytr'][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            net.constrain(xref)
        va = accuracy(net, d['xva'], d['yva'])
        curve.append(round(va, 4))
        if va > best[0]:
            best = (va, ep, {k_: v.detach().clone() for k_, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    rec = dict(kind=kind, surface=surface if mirror else None, swing_deg=swing if mirror else None,
               jitter_of_swing=jitter if mirror else 0.0, read_light_mW=read_light if mirror else 0.0,
               straightened=tangents is not None, layers=layers, width=WIDTH, lr=lr, seed=seed, epochs=epochs,
               best_epoch=best[1] + 1, val_acc=best[0], test_acc=accuracy(net, d['xte'], d['yte']),
               noise_off_test_acc=quiet_accuracy(net, d['xte'], d['yte']), val_curve=curve,
               minutes=round((time.time() - t0) / 60, 2), device=str(device), torch=torch.__version__)
    if not amplifier and not mirror:
        rec['amplifier'] = False
    if not (train_noise and limits):
        rec.update(noise_while_training=train_noise, limits=limits)
    if gradients:
        rec['gradients'] = dict(start=start, end=gradient_sizes(net, d, device))
    if analyse:
        rec['layer_records'] = layer_records(net, d['xte'][:5000])
        rec['read_light_needed'] = read_light_needed(net)
        if mirror and tangents is None:
            rec['tangents'] = net.tangents(xref)            # for the straightened control of the same seed
    return net, rec


def run(folder, name, d, save_model=False, labels=None, **kw):
    """train(), with the record kept as folder/name.json (and the weights as folder/name.npz). A finished run is skipped.

    labels: extra fields for the record, such as the experiment and the dataset."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fj = folder / f'{name}.json'
    if fj.exists() and (not save_model or (folder / f'{name}.npz').exists()):
        return json.loads(fj.read_text())
    net, rec = train(d, **kw)
    rec = dict(name=name, **(labels or {}), **rec)
    if save_model:
        np.savez_compressed(folder / f'{name}.npz',
                            **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items() if k != 'T'})
    fj.write_text(json.dumps(rec, indent=1))
    print(f"{name}: test {100 * rec['test_acc']:.2f}%, noise off {100 * rec['noise_off_test_acc']:.2f}%, "
          f"validation {100 * rec['val_acc']:.2f}% (epoch {rec['best_epoch']}), {rec['minutes']:.1f} min", flush=True)
    return rec


def choose_lr(val_acc_of):
    """Learning rate by validation accuracy (seed 0): FIRST, then one step further along LADDER while the best is at an end.

    val_acc_of(lr) trains seed 0 at lr and returns its validation accuracy. Ties go to the smaller rate.
    """
    grid = list(FIRST)
    while True:
        vals = {lr: val_acc_of(lr) for lr in grid}
        best = max(grid, key=lambda lr: (vals[lr], -lr))
        i = LADDER.index(best)
        if best == grid[0] and i > 0:
            grid.insert(0, LADDER[i - 1])
        elif best == grid[-1] and i < len(LADDER) - 1:
            grid.append(LADDER[i + 1])
        else:
            return best
