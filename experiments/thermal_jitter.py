"""One layer of 64 micromirror neurons at a 3 deg swing with thermal jitter of the mirror tilt (Fig. 5c).

Jitter of 0, 1, 3, 10 and 30% of the swing, drawn anew for every image in training and testing, on clothing (Fashion-MNIST)
and natural images (CIFAR-10), 30 epochs, five seeds each.

    python experiments/thermal_jitter.py

Records go to runs/thermal_jitter/.
"""
from common import options, wanted

from micromirror import data
from micromirror.training import run
import settings as S

a = options(__doc__.split('\n')[0])
for (task, jitter), lr in S.THERMAL_JITTER.items():
    if not wanted(a, task=task):
        continue
    d = data.load(task, a.data, a.device)
    for seed in S.SEEDS:
        if wanted(a, seed=seed):
            run(f'{a.out}/thermal_jitter', f'{task}_jitter{100 * jitter:g}_seed{seed}', d,
                labels=dict(experiment='thermal jitter', task=task), seed=seed, lr=lr, epochs=30, swing=3.0,
                jitter=jitter, device=a.device)
