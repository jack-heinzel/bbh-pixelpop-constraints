"""Upper percentiles of the primary mass distribution p(m1 | q in Q) (user, 2026-12-03): the m1 below which 99% and
99.9% of mergers lie, per posterior draw (windowed mass field, CDF linear in ln m1 within a bin), over all q and for
q in [0.8, 1] and [0.3, 0.65]; median and 90%. The figure is notebooks/paper_figs.py cdf.

    python macros/m1_percentiles.py   -> macros/m1_percentiles.tex (+ draft/macros/)

Macros \\mOnePct<Level><Q><Run>: Level in (NinetyNine, NinetyNineNine), Q in (All, Hi, Lo), Run in (Flex, Gauss).
"""
import os
import shutil
import sys

import numpy as np

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'notebooks')); sys.path.insert(0, HERE)
import analysis as A
from peak_excess import load_mass
from peak_fits import RUN_NAMES, fmt

LEVELS = {'NinetyNine': 0.99, 'NinetyNineNine': 0.999}
Q_RANGES = {'All': (0., 1.), 'Hi': (0.8, 1.), 'Lo': (0.3, 0.65)}


def quantiles(p_mass, q_range, levels):
    t = (A.q_c >= q_range[0]) & (A.q_c <= q_range[1])
    p = p_mass[:, :, t].astype(float).sum(2)
    c = np.concatenate([np.zeros((len(p), 1)), np.cumsum(p, 1)], 1)
    c /= c[:, -1:]
    return np.exp(np.stack([np.interp(levels, ci, A.lnm_edges) for ci in c]))


def main():
    lines = ['% Upper percentiles of p(m1 | q in Q) (macros/m1_percentiles.py): median and 90% over posterior draws, Msun']
    for run, suffix in RUN_NAMES.items():
        p = load_mass(run)
        for qn, qr in Q_RANGES.items():
            Q = quantiles(p, qr, list(LEVELS.values()))
            for k, name in enumerate(LEVELS):
                v = fmt(Q[:, k], 0) if np.median(Q[:, k]) >= 50 else fmt(Q[:, k], 1)
                lines.append(rf'\newcommand{{\mOnePct{name}{qn}{suffix}}}{{{v}}}')
                print(run, qn, name, v, flush=True)
        del p
    path = os.path.join(HERE, 'm1_percentiles.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    shutil.copy(path, os.path.join(REPO, 'draft', 'macros'))
    print('wrote', path)


if __name__ == '__main__':
    main()
