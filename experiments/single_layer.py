"""One layer of 64 micromirror neurons on nine tasks (Figs 2 and 3, Extended Data Fig. 2).

The prism and a plain glass surface lit from the air, at swings of 30, 10, 3 and 1 deg, five seeds each. Seed 0 of every
setting keeps its weights. Two further parts train the networks drawn in the figures: the clothing network at a 1 deg swing
trained for 30 epochs (Fig. 3a,b, with its plain-surface counterpart), and the plain linear model and ReLU network of the
two-dimensional tasks (Fig. 2d, Extended Data Fig. 2).

    python experiments/single_layer.py                      # everything
    python experiments/single_layer.py --part swing --tasks circles --seeds 0

Records and weights go to runs/single_layer/. A finished network is skipped when the script runs again.
"""
from common import options, wanted

from micromirror import data
from micromirror.training import run
import settings as S

a = options(__doc__.split('\n')[0], parts=['swing', 'clothing-30-epochs', 'plain-references'])
out = f'{a.out}/single_layer'

if wanted(a, part='swing'):
    for (task, surface, swing), (lr, epochs) in S.SINGLE_LAYER.items():
        if not wanted(a, task=task):
            continue
        d = data.load(task, a.data, a.device)
        for seed in S.SEEDS:
            if wanted(a, seed=seed):
                run(out, f'{task}_{surface}_swing{swing:g}_seed{seed}', d, save_model=seed == 0,
                    labels=dict(experiment='single layer', task=task), seed=seed, lr=lr, epochs=epochs,
                    surface=surface, swing=swing, device=a.device)

if wanted(a, task='fashion', seed=0, part='clothing-30-epochs'):
    d = data.load('fashion', a.data, a.device)
    for surface, lr in S.CLOTHING_30_EPOCHS.items():
        run(out, f'fashion_{surface}_swing1_30epochs_seed0', d, save_model=True,
            labels=dict(experiment='single layer, 30 epochs', task='fashion'), seed=0, lr=lr, epochs=30,
            surface=surface, swing=1.0, device=a.device)

if wanted(a, part='plain-references'):
    for (task, kind), lr in S.PLAIN_REFERENCES.items():
        if not wanted(a, task=task):
            continue
        d = data.load(task, a.data, a.device)
        for seed in S.SEEDS:
            if wanted(a, seed=seed):
                run(out, f'{task}_{kind}_without_amplifier_seed{seed}', d, save_model=seed == 0,
                    labels=dict(experiment='reference without amplifier', task=task), seed=seed, lr=lr, epochs=300,
                    kind=kind, amplifier=False, device=a.device)
