"""Low-mode block of the mass-field posterior (whitened sites): covariance spectrum, rank of the data term
P = C^-1 - I, and whether P has the form A V^T diag(d) V A of a likelihood whose curvature is diagonal in pixels
(d >= 0 on coarse pixel blocks). Chain 0 vs chain 1 gives the noise level. Writes plots/svi_geometry_modes.pdf.

    python svi/precision_block.py
"""
import os
import sys

import h5py
import numpy as np
from scipy.optimize import nnls

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, f'{REPO}/svi')
from geometry import VM, amplitude, B  # noqa: E402

RUN, CHAINS = 'ppc_gwtc5_k100_gauss', (1, 2)
KM, KQ = 16, 6                         # block: lowest 16 ln m1 x 6 q modes (DC dropped)
NB = 10                                # d on NB x NB pixel blocks


def load():
    out = []
    for c in CHAINS:
        with h5py.File(f'{REPO}/results/{RUN}/chain_{c}_samples.h5', 'r') as f:
            out.append(dict(w=f['_eigenbasis_sites'][:].astype(np.float64),
                            amp=np.stack([amplitude(*x) for x in zip(f['lnsigma'][:], f['log_nu_spde'][:], f['log_ranges'][:])])))
    return out


def block(w):
    return w[:, :KM, :KQ].reshape(len(w), -1)[:, 1:]


def main():
    ch = load()
    idx = [(i, j) for i in range(KM) for j in range(KQ)][1:]
    Cs = [np.cov(block(c['w']).T) for c in ch]
    Wall = np.concatenate([block(c['w']) for c in ch])
    C = np.cov(Wall.T)
    mu = Wall.mean(0)
    ev = [np.linalg.eigvalsh(x) for x in Cs + [C]]
    print(f'block {KM} x {KQ} - 1 = {len(idx)} modes')
    print('cov eigenvalues (all draws), smallest 12:', ev[2][:12].round(3))
    print('   chain 1:', ev[0][:12].round(3), '\n   chain 2:', ev[1][:12].round(3))
    print('number of eigenvalues < .9: all %d, chain1 %d, chain2 %d' % tuple((e < .9).sum() for e in ev))
    P = np.linalg.inv(C) - np.eye(len(idx))
    pe = np.linalg.eigvalsh(P)[::-1]
    print('data precision P = C^-1 - I, eigenvalues (largest 15):', pe[:15].round(2))
    print('  negative part (noise / prior-exceeding):', pe[-5:].round(2))
    print('  fraction of trace(P+) in top 5 / 10 / 20 eigenvalues: %.2f %.2f %.2f' % tuple(
        pe[:k].sum() / pe[pe > 0].sum() for k in (5, 10, 20)))
    # pixel-diagonal model: P_kl = a_k a_l sum_x d_x phi_k(x) phi_l(x), d piecewise constant on NB x NB blocks
    amp = np.concatenate([c['amp'] for c in ch]).mean(0)
    a = np.array([amp[i, j] for i, j in idx])
    phi = np.stack([np.outer(VM[:, i], VM[:, j]) for i, j in idx])                # (K, B, B)
    s = B // NB
    G = np.einsum('kab,lab->klab', phi, phi).reshape(len(idx), len(idx), NB, s, NB, s).sum((3, 5))
    G = a[:, None, None, None] * a[None, :, None, None] * G
    iu = np.triu_indices(len(idx))
    X = G[iu].reshape(len(iu[0]), -1)
    Pinv = [np.linalg.inv(x) - np.eye(len(idx)) for x in Cs]
    for name, target in [('all', P), ('chain 1', Pinv[0]), ('chain 2', Pinv[1])]:
        d, _ = nnls(X, target[iu], maxiter=20000)
        r = target[iu] - X @ d
        print(f'  pixel-diagonal fit to P ({name}): R^2 = {1 - r.var() / target[iu].var():.3f}')
    rr = Pinv[0][iu] - Pinv[1][iu]
    print(f'  chain 1 vs chain 2 agreement on P: R^2 = {1 - (rr.var() / 2) / P[iu].var():.3f}  (noise ceiling)')
    d, _ = nnls(X, P[iu], maxiter=20000)
    np.savez(f'{REPO}/svi/precision_block.npz', C=C, P=P, ev=ev[2], pe=pe, d=d.reshape(NB, NB), mu=mu, idx=np.array(idx))

    # ---- figure
    import matplotlib.pyplot as plt
    import plot_style
    plot_style.apply()
    g = np.load(f'{REPO}/svi/geometry_{RUN}.npz')
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    n = 24
    im = ax[0].pcolormesh(np.arange(n + 1), np.arange(n + 1), g['sd'][:n, :n].T, vmin=.5, vmax=1.05, cmap='viridis')
    fig.colorbar(im, ax=ax[0], label=r'posterior sd of $w_{k}$')
    ax[0].set_xlabel(r'$\ln m_1$ mode index'); ax[0].set_ylabel(r'$q$ mode index')
    im = ax[1].pcolormesh(np.arange(n + 1), np.arange(n + 1), g['mu'][:n, :n].T, vmin=-1.6, vmax=1.6, cmap='RdBu_r')
    fig.colorbar(im, ax=ax[1], label=r'posterior mean of $w_{k}$')
    ax[1].set_xlabel(r'$\ln m_1$ mode index'); ax[1].set_ylabel(r'$q$ mode index')
    for a_ in ax[:2]:
        a_.tick_params(direction='out')
    for e, lab, ls in [(ev[2], 'both chains', '-'), (ev[0], f'chain {CHAINS[0]}', ':'), (ev[1], f'chain {CHAINS[1]}', ':')]:
        ax[2].semilogy(np.arange(1, len(e) + 1), e, ls, label=lab)
    ax[2].axhline(1, color='k', lw=.8)
    ax[2].set_xlabel(f'eigenvalue rank (lowest {KM}' + r'$\times$' + f'{KQ} modes)')
    ax[2].set_ylabel('posterior covariance eigenvalue')
    ax[2].legend(**plot_style.LEG_KW)
    fig.tight_layout()
    plot_style.save(fig, 'svi_geometry_modes')


if __name__ == '__main__':
    main()
