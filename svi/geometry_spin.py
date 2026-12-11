"""Spin latents in the whitened basis: per-mode posterior sd / mean / non-Gaussianity, for the k = 10 'field' model
(subset of modes: lowest 4 x 4 mass modes x lowest 25 x 25 spin modes) and the gauss k = 100 model (all 5 x 100 x 100).

    python svi/geometry_spin.py
"""
import os

import h5py
import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def summarize(name, W, extra=''):
    n = len(W)
    W = W.reshape(n, -1)
    sd, mu = W.std(0), W.mean(0)
    sk, ku = stats.skew(W, 0), stats.kurtosis(W, 0)
    print(f'\n== {name} ({W.shape[1]} sites, {n} draws) {extra}')
    for t in (.3, .5, .8, .9):
        print(f'  sd < {t}: {(sd < t).sum()}')
    print(f'  |mean| > .3: {(np.abs(mu) > .3).sum()}, > 1: {(np.abs(mu) > 1).sum()};  sum(1 - sd^2) = {np.sum(1 - sd ** 2):.1f}')
    inf = sd < .8
    if inf.any():
        print(f'  informed: |skew/se| > 4: {(np.abs(sk[inf]) > 4 * np.sqrt(6 / n)).sum()}, max |skew| {np.abs(sk[inf]).max():.2f};'
              f' |exkurt/se| > 4: {(np.abs(ku[inf]) > 4 * np.sqrt(24 / n)).sum()}, range [{ku[inf].min():.2f}, {ku[inf].max():.2f}]')
    print(f'  all: |skew/se| > 4: {(np.abs(sk) > 4 * np.sqrt(6 / n)).sum()}; |exkurt/se| > 4: {(np.abs(ku) > 4 * np.sqrt(24 / n)).sum()}')
    return sd, mu


def main():
    W = []
    for c in (0, 1):
        with h5py.File(f'{REPO}/results/ppc_gwtc5_k10/chain_{c}_samples.h5', 'r') as f:
            ds = f['_spin_sites']
            W.append(np.stack([ds[i, :4, :4][..., :25, :25] for i in range(ds.shape[0])]).astype(np.float64))
    W = np.concatenate(W)
    sd, mu = summarize('field k10 spin sites [:4, :4, :25, :25]', W)
    sd = sd.reshape(4, 4, 25, 25)
    print('  per mass mode (i, j): number of spin modes with sd < .8')
    print(np.array([[(sd[i, j] < .8).sum() for j in range(4)] for i in range(4)]))
    print('  mass mode (0,0) sd on lowest 6 x 6 spin modes:\n', np.array2string(sd[0, 0, :6, :6], precision=2))
    print('  mass mode (1,0) sd on lowest 6 x 6 spin modes:\n', np.array2string(sd[1, 0, :6, :6], precision=2))

    W, H = [], []
    for c in (1, 2):
        with h5py.File(f'{REPO}/results/ppc_gwtc5_k100_gauss/chain_{c}_samples.h5', 'r') as f:
            W.append(f['_gauss_sites'][:].astype(np.float64))
            H.append(f['lnsigma_gauss'][:])
    W = np.concatenate(W)
    for i, nm in enumerate(['mean chi_eff', 'mean chi_p', 'ln sd chi_eff', 'ln sd chi_p', 'atanh rho']):
        sd, mu = summarize(f'gauss k100 {nm}', W[:, i], f'lnsigma {np.concatenate(H)[:, i].mean():.2f}+-{np.concatenate(H)[:, i].std():.2f}')
        print('  sd lowest 5 x 5:\n', np.array2string(sd.reshape(100, 100)[:5, :5], precision=2))


if __name__ == '__main__':
    main()
