"""Digital and linear networks of the same size, and the thermal-jitter check of the one-layer networks.

  references        ReLU networks and linear models with the same amplifier as the micromirror neurons and no noise, one
                    layer of 64 units, on the nine tasks (Figs 2-5, Extended Data Figs 2 and 5), five seeds. 100 epochs on
                    the images, 300 on the vowels and the two-dimensional tasks, and 30 epochs on clothing and natural
                    images for Fig. 5c.
  jitter-check      the micromirror networks of Figs 2 and 3 (1 deg swing) trained again without and with thermal jitter of
                    3% of the swing (Methods).

    python experiments/references.py --part references

Records go to runs/references/.
"""
from common import options, wanted

from micromirror import data
from micromirror.training import run
import settings as S

a = options(__doc__.split('\n')[0], parts=['references', 'jitter-check'])
out = f'{a.out}/references'

if wanted(a, part='references'):
    plan = [(task, kind, ep, lr) for (task, kind, ep), lr in S.REFERENCES.items()]
    plan += [(task, kind, 30, lr) for (task, kind), lr in S.REFERENCES_30_EPOCHS.items()]
    for task, kind, epochs, lr in plan:
        if not wanted(a, task=task):
            continue
        d = data.load(task, a.data, a.device)
        for seed in S.SEEDS:
            if wanted(a, seed=seed):
                run(out, f'{task}_{kind}_{epochs}epochs_seed{seed}', d, labels=dict(experiment='reference', task=task),
                    seed=seed, lr=lr, epochs=epochs, kind=kind, device=a.device)

if wanted(a, part='jitter-check'):
    for (task, jitter), lr in S.JITTER_CHECK.items():
        if not wanted(a, task=task):
            continue
        d = data.load(task, a.data, a.device)
        epochs = S.SINGLE_LAYER[(task, 'prism', 1.0)][1]
        for seed in S.SEEDS:
            if wanted(a, seed=seed):
                run(out, f'{task}_prism_swing1_jitter{100 * jitter:g}_seed{seed}', d,
                    labels=dict(experiment='jitter check', task=task), seed=seed, lr=lr, epochs=epochs, swing=1.0,
                    jitter=jitter, device=a.device)
