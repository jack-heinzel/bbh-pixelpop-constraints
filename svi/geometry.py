"""Geometry of the PixelPop mass-field posterior in the whitened (white-noise) mode basis, to judge a functional SVI
guide  w = mu + F eps  (eps ~ N(0, I), F a linear operator on the 100 x 100 modes).

    python svi/geometry.py            # prints the summary, writes svi/geometry_<run>.npz

w are the `_eigenbasis_sites` (prior N(0, 1)); the field is L = sum_k a_k(theta) w_k v_k, a_k the Matern amplitude of
the hyperparameters theta = (lnsigma, log_nu_spde, log_ranges).
"""
import os

import h5py
import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {'ppc_gwtc5_k10': (0, 1), 'ppc_gwtc5_k100_gauss': (1, 2)}
B = 100


def path_eigs(n):
    adj = np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    w, v = np.linalg.eigh(np.diag(adj.sum(1)) - adj)
    w[0] = 0.
    return w, v


WM, VM = path_eigs(B)


def amplitude(lnsigma, log_nu, log_ranges):
    nu = np.exp(log_nu)
    g = np.exp(2 * log_ranges) / (8 * nu)
    lam = np.add.outer(g[0] * WM, g[1] * WM)
    s = (1. + lam) ** (-(nu + 1) / 2)
    s[0, 0] = 0.
    return np.exp(lnsigma) * np.sqrt(B * B / np.sum(s ** 2)) * s


def load(run, chains):
    out = {k: [] for k in ('w', 'lnsigma', 'log_nu', 'log_ranges', 'logp', 'lnL')}
    for c in chains:
        with h5py.File(f'{REPO}/results/{run}/chain_{c}_samples.h5', 'r') as f:
            out['w'].append(f['_eigenbasis_sites'][:].astype(np.float64))
            out['lnsigma'].append(f['lnsigma'][:])
            out['log_nu'].append(f['log_nu_spde'][:])
            out['log_ranges'].append(f['log_ranges'][:])
            out['logp'].append(f['log_p_mass'][:])
            out['lnL'].append(f['log_likelihood'][:])
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    for run, chains in RUNS.items():
        d = load(run, chains)
        w = d['w']
        n = len(w)
        print(f'\n===== {run}  chains {chains}  ({n} draws)')
        amp = np.stack([amplitude(*x) for x in zip(d['lnsigma'], d['log_nu'], d['log_ranges'])])
        # check: rebuild the field from sites and hyperparameters
        L = VM @ (amp * w) @ VM.T
        r = (L - L.mean((1, 2), keepdims=True)) - (d['logp'] - d['logp'].mean((1, 2), keepdims=True))
        print(f'reconstruction max |dL| (up to const): {np.abs(r[:20]).max():.2e}')
        a = amp * w                                                            # physical mode amplitudes
        mu, sd = w.mean(0), w.std(0)
        np.savez(f'{REPO}/svi/geometry_{run}.npz', mu=mu, sd=sd, amp_mean=amp.mean(0), a_mean=a.mean(0),
                 a_sd=a.std(0), hyp=np.c_[d['lnsigma'], d['log_nu'], d['log_ranges']])
        sdf = sd.ravel()[1:]
        print('hyper means/sd: lnsigma %.2f+-%.2f log_nu %.2f+-%.2f log_ranges %s +- %s' % (
            d['lnsigma'].mean(), d['lnsigma'].std(), d['log_nu'].mean(), d['log_nu'].std(),
            d['log_ranges'].mean(0).round(2), d['log_ranges'].std(0).round(2)))
        for t in (.3, .5, .8, .9, .95):
            print(f'  modes with posterior sd(w) < {t}: {(sdf < t).sum()}')
        print(f'  modes with |mean(w)| > 0.3: {(np.abs(mu.ravel()[1:]) > .3).sum()},  > 1: {(np.abs(mu.ravel()[1:]) > 1).sum()}')
        print('  sd(w) on the lowest 8 x 8 modes:\n', np.array2string(sd[:8, :8], precision=2, suppress_small=True))
        print('  mean(w) on the lowest 8 x 8 modes:\n', np.array2string(mu[:8, :8], precision=2, suppress_small=True))
        # whitened-space information: sum over modes of (1/sd^2 - 1) -> KL-ish measure of constrained dimensions
        print(f'  sum_k (1 - sd_k^2) = {np.sum(1 - sdf ** 2):.1f} effective constrained dims')
        # where the prior has no power, w is unconstrained by the data whatever a_k
        print('  prior amplitude a_k(theta-mean) at modes (0,1),(1,0),(5,5),(20,20),(50,50): ',
              [f'{amp.mean(0)[i, j]:.2e}' for i, j in ((0, 1), (1, 0), (5, 5), (20, 20), (50, 50))])

        # ---- funnel: how much of each mode's posterior variance do the hyperparameters explain
        H = np.c_[d['lnsigma'], d['log_nu'], d['log_ranges']]
        Hc = (H - H.mean(0)) / H.std(0)
        X = np.c_[np.ones(n), Hc]
        W = w.reshape(n, -1)[:, 1:]
        beta, *_ = np.linalg.lstsq(X, W, rcond=None)
        res = W - X @ beta
        r2 = 1 - res.var(0) / W.var(0)
        inf = sdf < .8
        print(f'  R^2 of w_k on hyperparameters: informed modes (sd<.8, {inf.sum()}): median {np.median(r2[inf]):.3f}'
              f' max {r2[inf].max():.3f};  others median {np.median(r2[~inf]):.3f}')
        corr = np.corrcoef(Hc.T, W[:, inf].T)[:4, 4:]
        print('  max |corr(w_k, hyper)| informed modes: lnsigma %.2f nu %.2f r_m %.2f r_q %.2f' % tuple(np.abs(corr).max(1)))
        # physical amplitude a vs whitened w: which is more Gaussian / less hyper-dependent
        A = a.reshape(n, -1)[:, 1:]
        beta_a, *_ = np.linalg.lstsq(X, A, rcond=None)
        r2a = 1 - (A - X @ beta_a).var(0) / A.var(0)
        print(f'  R^2 of a_k (physical) on hyper: informed median {np.median(r2a[inf]):.3f}; '
              f'others median {np.median(r2a[~inf]):.3f}')
        # hyperparameter correlations with lnL
        print('  corr(lnsigma, log_nu, r_m, r_q):\n', np.array2string(np.corrcoef(H.T), precision=2))

        # ---- per-mode non-Gaussianity
        sk, ku = stats.skew(W, 0), stats.kurtosis(W, 0)
        se_sk, se_ku = np.sqrt(6 / n), np.sqrt(24 / n)
        print(f'  per-mode skew: informed |z|>4: {(np.abs(sk[inf]) / se_sk > 4).sum()} / {inf.sum()},'
              f' max |skew| {np.abs(sk[inf]).max():.2f};  others |z|>4: {(np.abs(sk[~inf]) / se_sk > 4).sum()} / {(~inf).sum()}')
        print(f'  per-mode excess kurtosis: informed |z|>4: {(np.abs(ku[inf]) / se_ku > 4).sum()}, max {ku[inf].max():.2f}'
              f' min {ku[inf].min():.2f}; others |z|>4: {(np.abs(ku[~inf]) / se_ku > 4).sum()}')
        order = np.argsort(sdf)[:6]
        print('  six tightest modes (index, mean, sd, skew, exkurt):')
        for i in order:
            print(f'    {np.unravel_index(i + 1, (B, B))}  {W[:, i].mean():+.2f} {sdf[i]:.3f} {sk[i]:+.2f} {ku[i]:+.2f}')

        # ---- joint structure of the informed block: PCA, Gaussianity of the joint
        Wi = W[:, inf] - W[:, inf].mean(0)
        C = np.cov(Wi.T)
        ev, U = np.linalg.eigh(C)
        ev = ev[::-1]
        print(f'  informed-block covariance eigenvalues (prior = 1): smallest {ev[-5:].round(3)} largest {ev[:5].round(3)}')
        corrm = np.corrcoef(Wi.T)
        off = corrm - np.eye(len(corrm))
        print(f'  informed-block |corr| off-diagonal: median {np.median(np.abs(off[np.triu_indices_from(off, 1)])):.3f},'
              f' 99th pct {np.percentile(np.abs(off[np.triu_indices_from(off, 1)]), 99):.3f}, max {np.abs(off).max():.3f}'
              f'  (noise level ~{1 / np.sqrt(n):.3f} iid)')
        frob_off = np.sqrt((off ** 2).sum() - 0) / np.sqrt(len(corrm))
        print(f'  ||offdiag corr||_F / sqrt(dim) = {frob_off:.3f}')
        # Mahalanobis distances vs chi2 in the top-informed subspace (Gaussian fit to samples)
        for dsub in (5, 20, min(60, inf.sum())):
            idx = np.argsort(sdf)[:dsub]
            Z = W[:, idx] - W[:, idx].mean(0)
            Ci = np.linalg.inv(np.cov(Z.T))
            m2 = ((Z @ Ci) * Z).sum(1)
            ks = stats.kstest(m2, stats.chi2(dsub).cdf)
            # Mardia kurtosis
            b2 = np.mean(m2 ** 2)
            zb = (b2 - dsub * (dsub + 2)) / np.sqrt(8 * dsub * (dsub + 2) / n)
            print(f'  top-{dsub} tightest modes: Mahalanobis KS vs chi2 p={ks.pvalue:.2g}; Mardia kurtosis z={zb:+.1f}')
        # conditional covariance shift with lnsigma: compare cov of informed block in low/high lnsigma halves
        lo = d['lnsigma'] < np.median(d['lnsigma'])
        idx = np.argsort(sdf)[:20]
        s_lo, s_hi = W[lo][:, idx].std(0), W[~lo][:, idx].std(0)
        m_lo, m_hi = W[lo][:, idx].mean(0), W[~lo][:, idx].mean(0)
        print(f'  20 tightest modes, low vs high lnsigma half: sd ratio median {np.median(s_hi / s_lo):.2f} '
              f'range [{(s_hi / s_lo).min():.2f}, {(s_hi / s_lo).max():.2f}];  mean shift / sd median '
              f'{np.median(np.abs(m_hi - m_lo) / sdf[idx]):.2f} max {np.max(np.abs(m_hi - m_lo) / sdf[idx]):.2f}')

        # ---- pixel space: the field L (log density), where is it constrained, non-Gaussian
        Lc = L - np.log(np.exp(L - L.max((1, 2), keepdims=True)).sum((1, 2), keepdims=True)) - L.max((1, 2), keepdims=True)
        P = Lc.reshape(n, -1)
        skp = stats.skew(P, 0)
        print(f'  pixel log p: sd range {P.std(0).min():.2f}-{P.std(0).max():.2f}, median {np.median(P.std(0)):.2f};'
              f' |skew| > 0.5 in {(np.abs(skp) > .5).mean() * 100:.0f}% of pixels, median skew {np.median(skp):+.2f}')
        np.savez(f'{REPO}/svi/geometry_{run}.npz', mu=mu, sd=sd, amp_mean=amp.mean(0), a_mean=a.mean(0),
                 a_sd=a.std(0), hyp=H, r2=r2, skew=sk, kurt=ku, corr_inf=corrm, inf=inf, ev=ev,
                 pix_sd=P.std(0).reshape(B, B), pix_skew=skp.reshape(B, B))


if __name__ == '__main__':
    main()
