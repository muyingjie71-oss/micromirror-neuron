"""Collect the records of all trained networks into one table, runs/networks.csv, with the columns of data/networks.csv.

    python experiments/collect.py
"""
import json
import pathlib

import pandas as pd

from common import ROOT, options

COLUMNS = ['experiment', 'task', 'kind', 'surface', 'swing_deg', 'jitter_percent', 'read_light_mW', 'layers', 'straightened',
           'amplifier', 'noise_while_training', 'limits', 'epochs', 'lr', 'seed', 'test_acc', 'noise_off_test_acc',
           'best_epoch']


def row(r):
    mirror = r['kind'] == 'mirror'
    return dict(experiment=r.get('experiment'), task=r.get('task'), kind=r['kind'], surface=r['surface'] if mirror else '',
                swing_deg=r['swing_deg'] if mirror else '', jitter_percent=round(100 * r['jitter_of_swing'], 6) if mirror else '',
                read_light_mW=r['read_light_mW'] if mirror else '', layers=r['layers'], straightened=r['straightened'],
                amplifier=r.get('amplifier', True), noise_while_training=r.get('noise_while_training', True),
                limits=r.get('limits', True), epochs=r['epochs'], lr=r['lr'], seed=r['seed'],
                test_acc=round(100 * r['test_acc'], 2), noise_off_test_acc=round(100 * r['noise_off_test_acc'], 2),
                best_epoch=r['best_epoch'])


if __name__ == '__main__':
    a = options(__doc__.split('\n')[0])
    runs = pathlib.Path(a.out)
    recs = [json.loads(f.read_text()) for f in sorted(runs.glob('*/*.json'))]
    table = pd.DataFrame([row(r) for r in recs if 'kind' in r], columns=COLUMNS)
    table.to_csv(runs / 'networks.csv', index=False)
    print(f'{len(table)} networks written to {runs / "networks.csv"}; the published ones are in {ROOT / "data" / "networks.csv"}')
