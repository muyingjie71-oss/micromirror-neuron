"""Cascades of micromirror neurons with no electronics between layers (Fig. 4, Extended Data Figs 3-5).

All layers have 64 neurons at a 3 deg swing, thermal jitter of 3% of the swing and read noise of 1% of full scale, and train
for 100 epochs. The parts, in the order they run:

  no-light-limit  1, 2, 4 and 8 layers without the light limit of the fan-out, and digital ReLU networks with the same
                  amplifier, clothing and natural images, five seeds. Seed 0 of the eight-layer clothing network keeps its
                  weights (the network drawn in Fig. 4a).
  straightened    the same micromirror cascades with every neuron's response replaced by its tangent at its working point
                  in the network of the same seed above (needs no-light-limit first).
  light-limit     eight layers on clothing, seed 0, with the light limit for read beams of 1.7, 3.4 and 6.8 mW, and none.
  read-light      the cascades of Fig. 4: the light limit with read beams of 6.8 mW, 1 to 32 layers, and the digital ReLU
                  networks of the depth check. Seed 0 keeps its weights.
  32-layer-checks the 32-layer network of the depth check, trained without noise, without the swing and light limits,
                  and without either. Their records also hold the size of the gradient of every layer at the start and at
                  the end of training.

    python experiments/cascades.py --part no-light-limit straightened

Records (with the signal-to-noise ratio of every layer and the read light each neuron needs) go to runs/cascades/.
"""
import json
import pathlib

from common import options, wanted

from micromirror import data
from micromirror.training import run
import settings as S

a = options(__doc__.split('\n')[0], parts=['no-light-limit', 'straightened', 'light-limit', 'read-light',
                                                     '32-layer-checks'])
out = pathlib.Path(a.out) / 'cascades'
common = dict(epochs=100, swing=3.0, device=a.device, analyse=True)

if wanted(a, part='no-light-limit'):
    for (task, kind, layers), lr in S.NO_LIGHT_LIMIT.items():
        if not wanted(a, task=task):
            continue
        d = data.load(task, a.data, a.device)
        for seed in S.SEEDS:
            if wanted(a, seed=seed):
                keep = kind == 'mirror' and task == 'fashion' and layers == 8 and seed == 0
                run(out, f'{task}_{kind}_{layers}layers_no_light_limit_seed{seed}', d, save_model=keep,
                    labels=dict(experiment='cascade without light limit', task=task), seed=seed, lr=lr, layers=layers,
                    kind=kind, jitter=0.03 if kind == 'mirror' else 0.0, **common)

if wanted(a, part='straightened'):
    for (task, layers), lr in S.STRAIGHTENED.items():
        if not wanted(a, task=task):
            continue
        d = data.load(task, a.data, a.device)
        for seed in S.SEEDS:
            if not wanted(a, seed=seed):
                continue
            src = out / f'{task}_mirror_{layers}layers_no_light_limit_seed{seed}.json'
            if not src.exists():
                print(f'{src.name} is missing: run the part no-light-limit first')
                continue
            run(out, f'{task}_mirror_{layers}layers_straightened_seed{seed}', d,
                labels=dict(experiment='straightened control', task=task), seed=seed, lr=lr, layers=layers, jitter=0.03,
                tangents=json.loads(src.read_text())['tangents'], **common)

if wanted(a, task=S.LIGHT_LIMIT['task'], seed=S.LIGHT_LIMIT['seed'], part='light-limit'):
    L = S.LIGHT_LIMIT
    d = data.load(L['task'], a.data, a.device)
    for p in L['read_light']:
        run(out, f"{L['task']}_mirror_{L['layers']}layers_read_light{p:g}_seed{L['seed']}", d,
            labels=dict(experiment='light limit', task=L['task']), seed=L['seed'], lr=L['lr'], layers=L['layers'],
            jitter=0.03, read_light=p, **common)

if wanted(a, part='read-light'):
    for (kind, task, layers, lr), seeds in S.CASCADE_RUNS.items():
        if not wanted(a, task=task):
            continue
        d = data.load(task, a.data, a.device)
        mirror = kind == 'mirror'
        for seed in seeds:
            if wanted(a, seed=seed):
                run(out, f'{task}_{kind}_{layers}layers_read_light{S.READ_LIGHT if mirror else 0:g}_lr{lr:g}_seed{seed}', d,
                    save_model=seed == 0, labels=dict(experiment='cascade with light limit', task=task), seed=seed, lr=lr,
                    layers=layers, kind=kind, jitter=0.03 if mirror else 0.0, read_light=S.READ_LIGHT if mirror else 0.0,
                    **common)

if wanted(a, task=S.CHECKS_32_LAYERS['task'], seed=S.CHECKS_32_LAYERS['seed'], part='32-layer-checks'):
    C = S.CHECKS_32_LAYERS
    d = data.load(C['task'], a.data, a.device)
    for switch in C['switches']:
        name = (f"{C['task']}_mirror_{C['layers']}layers_read_light{S.READ_LIGHT:g}_lr{C['lr']:g}"
                f"{'' if switch['train_noise'] else '_no_noise_while_training'}{'' if switch['limits'] else '_no_limits'}"
                f"_seed{C['seed']}")
        run(out, name, d, labels=dict(experiment='32-layer check', task=C['task']), seed=C['seed'], lr=C['lr'],
            layers=C['layers'], jitter=0.03, read_light=S.READ_LIGHT, gradients=True, **switch, **common)
