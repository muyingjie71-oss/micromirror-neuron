"""Command-line options shared by the experiments."""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def options(description, parts=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--device', default=None, help="'cuda' or 'cpu' (default: cuda when available)")
    p.add_argument('--data', default=str(ROOT / 'datasets'), help='folder for the downloaded datasets')
    p.add_argument('--out', default=str(ROOT / 'runs'), help='folder for the records and weights of the networks')
    p.add_argument('--seeds', type=int, nargs='*', default=None, help='only these seeds')
    p.add_argument('--tasks', nargs='*', default=None, help='only these tasks')
    if parts:
        p.add_argument('--part', choices=parts, nargs='*', default=None, help='only these parts (default: all)')
    a = p.parse_args()
    if a.device is None:
        import torch
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return a


def wanted(a, task=None, seed=None, part=None):
    return ((task is None or a.tasks is None or task in a.tasks) and (seed is None or a.seeds is None or seed in a.seeds)
            and (part is None or getattr(a, 'part', None) is None or part in a.part))
