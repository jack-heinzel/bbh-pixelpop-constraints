"""Which Gaussian guide for the mass field's whitened sites w (10^4 modes, prior N(0, I))? Fit candidates to one chain's
draws, score the other chain's draws (held-out log density relative to the prior, nats per draw), then swap.

  diag        per-mode mean and sd (all modes, or a low-mode block; prior elsewhere)
  dense       full Gaussian on the lowest km x kq modes, prior elsewhere
  lis         likelihood-informed subspace from PCA in whitened coordinates: the r directions of the block whose posterior
              second moment differs most from the prior's (score lambda - 1 - ln lambda of E[w w^T]), a dense Gaussian
              on those r coordinates, prior on the complement
  func        functional guide (on the lowest 48 x 16 modes, prior above), precision I + B B^T, B(k) = tau(k) u(k) and mean tau(k) m(k), u, m one small MLP of the
              mode index k, tau a learned low-pass taper; fit by maximum likelihood on the draws (forward KL)
  free        as func but B (block x R) and the block mean free parameters

    python svi/fit_guide_to_chains.py [--plot-only]        # one GPU (svi/fit_guide.sbatch); writes svi/fit_guide.npz and plots/svi_guide_heldout.pdf
"""
import os
import sys
import time

import h5py
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
RUN, CHAINS = 'ppc_gwtc5_k100_gauss', (1, 2)
B = 100
KK = np.stack(np.meshgrid(np.arange(B), np.arange(B), indexing='ij'), -1).reshape(-1, 2)[1:]   # (ln m1, q) mode index
N = len(KK)
SUPPORT = (48, 16)       # func / free guides act on these modes only (all higher modes are at the prior)


def load():
    out = []
    for c in CHAINS:
        with h5py.File(f'{REPO}/results/{RUN}/chain_{c}_samples.h5', 'r') as f:
            out.append(f['_eigenbasis_sites'][:].reshape(-1, B * B)[:, 1:].astype(np.float64))   # DC site: no power
    return out


def in_block(km, kq):
    return (KK[:, 0] < km) & (KK[:, 1] < kq)


# ---------------------------------------------------------------- closed-form models: log q(x) - log prior(x)
def score_subspace(X, U, mu, S):
    """Gaussian N(mu, S) on coordinates a = U^T x (U orthonormal, N x r), prior on the complement."""
    a = X @ U
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, (a - mu).T).T
    return (-.5 * (z ** 2).sum(1) - np.log(np.diag(L)).sum() + .5 * (a ** 2).sum(1)).mean()


def fit_subspace(Xtr, U):
    a = Xtr @ U
    return a.mean(0), np.atleast_2d(np.cov(a.T))


def lis_basis(Xtr, mask, r):
    Xb = Xtr[:, mask]
    M = Xb.T @ Xb / len(Xb)                       # posterior second moment; prior's is I
    lam, V = np.linalg.eigh(M)
    order = np.argsort(-(lam - 1 - np.log(lam)))
    U = np.zeros((N, r))
    U[mask] = V[:, order[:r]]
    return U, lam[order[:r]]


def diag_score(Xtr, Xte, mask):
    mu, sd = Xtr[:, mask].mean(0), Xtr[:, mask].std(0)
    x = Xte[:, mask]
    return (-.5 * ((x - mu) / sd) ** 2 - np.log(sd) + .5 * x ** 2).sum(1).mean()


# ---------------------------------------------------------------- functional / free low-rank-precision models (jax)
def fit_precision_model(Xtr, Xte, kind, R, mask=None, steps=2000, lr=3e-3, seed=0, width=64):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    sup = in_block(*SUPPORT)                       # modes the learned models may touch; prior (score 0) outside
    Xtr_, Xte_ = jnp.asarray(Xtr[:, sup]), jnp.asarray(Xte[:, sup])
    Ks = KK[sup]
    Ns = int(sup.sum())
    feats = jnp.asarray(np.c_[Ks / B, np.log1p(Ks) / np.log(B)])
    rng = np.random.default_rng(seed)

    if kind == 'func':
        sizes = [feats.shape[1], width, width, R + 1]
        params = {'W': [jnp.asarray(rng.normal(size=(a, b)) / np.sqrt(a)) for a, b in zip(sizes[:-1], sizes[1:])],
                  'b': [jnp.zeros(b) for b in sizes[1:]],
                  'cut': jnp.asarray([np.log(16.), np.log(6.)]), 'lw': jnp.asarray(np.log(.3))}

        def make(p):
            h = feats
            for i, (W, b) in enumerate(zip(p['W'], p['b'])):
                h = h @ W + b
                if i < len(p['W']) - 1:
                    h = jnp.tanh(h)
            lk = jnp.log1p(jnp.asarray(Ks, float))
            tau = jax.nn.sigmoid((p['cut'] - lk) / jnp.exp(p['lw'])).prod(1)        # low-pass taper in ln(1 + k)
            return tau * h[:, 0], tau[:, None] * h[:, 1:]
    else:
        idx = np.flatnonzero(mask[sup])
        params = {'m': jnp.zeros(len(idx)), 'Bb': jnp.asarray(rng.normal(size=(len(idx), R)) * .1)}

        def make(p):
            return (jnp.zeros(Ns).at[idx].set(p['m']), jnp.zeros((Ns, R)).at[idx].set(p['Bb']))

    def rel_loglik(p, X):
        """log N(x; mu, (I + B B^T)^-1) - log N(x; 0, I), mean over draws."""
        mu, Bm = make(p)
        d = X - mu
        return (-.5 * ((d ** 2).sum(1) + ((d @ Bm) ** 2).sum(1)) + .5 * (X ** 2).sum(1)).mean() \
            + .5 * jnp.linalg.slogdet(jnp.eye(R) + Bm.T @ Bm)[1]

    _loss = jax.jit(jax.value_and_grad(lambda p, X: -rel_loglik(p, X)))
    _test = jax.jit(rel_loglik)

    def loss(p):
        return _loss(p, Xtr_)

    def test(p):
        return _test(p, Xte_)
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    best = (-np.inf, None, 0)
    for t in range(1, steps + 1):
        val, g = loss(params)
        m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g)
        v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, g)
        params = jax.tree.map(lambda p_, a, b: p_ - lr * (a / (1 - .9 ** t)) / (jnp.sqrt(b / (1 - .999 ** t)) + 1e-8),
                              params, m, v)
        if t % 100 == 0:
            te = float(test(params))
            best = max(best, (te, params, t), key=lambda x: x[0])
    final = float(test(params))
    mu, Bm = make(params)
    ev = np.linalg.eigvalsh(np.asarray(Bm.T @ Bm))[::-1]
    extra = ''
    if kind == 'func':
        extra = f" taper cut (ln m1, q) = {np.exp(np.asarray(params['cut'])) - 1}"
    return dict(train=-float(val), test=final, best_test=best[0], best_step=best[2], prec_ev=ev, extra=extra,
                n_params=int(sum(x.size for x in jax.tree.leaves(params))))


def main():
    Ws = load()
    blocks = [(16, 6), (24, 8), (32, 12)]
    ranks = [2, 5, 10, 15, 20, 30, 40, 60]
    res = {}
    cache = f'{REPO}/svi/fit_guide_closed.npz'

    def both(fn):
        return np.mean([fn(Ws[0], Ws[1]), fn(Ws[1], Ws[0])])

    if os.path.exists(cache):
        c = np.load(cache)
        res = dict(zip(c['names'], c['scores']))
    else:
        res = closed_form(Ws, blocks, ranks, both)
        np.savez(cache, names=list(res), scores=list(res.values()))
    for k, v in res.items():
        print(f'{k:28s} {v:+8.2f}')
    sys.stdout.flush()
    lis_stability(Ws)
    if '--plot-only' in sys.argv:                 # redraw from svi/fit_guide.npz
        c = np.load(f'{REPO}/svi/fit_guide.npz')
        fits = {k: [{'test': v}] for k, v in zip(c['fit_names'], c['fit_test'])}
        return plot(res, fits, blocks, ranks)
    fits = fit_all(Ws)
    finish(res, fits, blocks, ranks)


def closed_form(Ws, blocks, ranks, both):
    res = {}
    res['diag all'] = both(lambda a, b: diag_score(a, b, np.ones(N, bool)))
    for km, kq in blocks:
        mk = in_block(km, kq)
        res[f'diag {km}x{kq}'] = both(lambda a, b: diag_score(a, b, mk))
        U = np.eye(N)[:, mk]
        res[f'dense {km}x{kq} ({mk.sum()})'] = both(lambda a, b: score_subspace(b, U, *fit_subspace(a, U)))
        for r in ranks:
            def f(a, b, r=r, mk=mk):
                U, _ = lis_basis(a, mk, r)
                return score_subspace(b, U, *fit_subspace(a, U))
            res[f'lis {km}x{kq} r={r}'] = both(f)
    return res


def lis_stability(Ws):
    # stability of the LIS: principal angles between the r-dim subspaces from the two chains
    mk = in_block(24, 8)
    for r in (5, 10, 20, 30):
        U1, l1 = lis_basis(Ws[0], mk, r)
        U2, l2 = lis_basis(Ws[1], mk, r)
        cos = np.linalg.svd(U1.T @ U2, compute_uv=False)
        print(f'LIS 24x8 r={r}: chain-to-chain subspace cosines min {cos.min():.2f} median {np.median(cos):.2f};'
              f' second-moment eigenvalues {np.round(l1[:min(r, 8)], 3)}')
    sys.stdout.flush()


def fit_all(Ws):
    fits = {}
    for R in (10, 20, 40):
        for kind in ('func', 'free'):
            t0 = time.time()
            out = [fit_precision_model(a, b, kind, R, mask=in_block(24, 8)) for a, b in ((Ws[0], Ws[1]), (Ws[1], Ws[0]))]
            fits[f'{kind} R={R}'] = out
            print(f'{kind} R={R} ({out[0]["n_params"]} params): train {np.mean([o["train"] for o in out]):+.2f} '
                  f'held-out {np.mean([o["test"] for o in out]):+.2f} (best {np.mean([o["best_test"] for o in out]):+.2f} '
                  f'at steps {[o["best_step"] for o in out]}){out[0]["extra"]}  [{time.time() - t0:.0f} s]')
            sys.stdout.flush()
    return fits


def finish(res, fits, blocks, ranks):
    np.savez(f'{REPO}/svi/fit_guide.npz', names=list(res), scores=list(res.values()),
             fit_names=list(fits), fit_test=[np.mean([o['test'] for o in v]) for v in fits.values()],
             fit_best=[np.mean([o['best_test'] for o in v]) for v in fits.values()])
    plot(res, fits, blocks, ranks)


def plot(res, fits, blocks, ranks):

    import matplotlib.pyplot as plt
    import plot_style
    plot_style.apply()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, (km, kq) in enumerate(blocks):
        y = [res[f'lis {km}x{kq} r={r}'] for r in ranks]
        ax.plot(ranks, y, 'o-', color=f'C{i}', label=rf'LIS, lowest ${km}\times{kq}$ modes')
        d = [v for k, v in res.items() if k.startswith(f'dense {km}x{kq}')][0]
        ax.axhline(d, color=f'C{i}', ls=':', lw=1)
    for name, ls in (('func', 's--'), ('free', '^--')):
        Rs = [10, 20, 40]
        ax.plot(Rs, [np.mean([o['test'] for o in fits[f'{name} R={R}']]) for R in Rs], ls, color='k',
                label='functional (MLP)' if name == 'func' else r'free low-rank precision ($24\times8$)')
    ax.axhline(res['diag all'], color='gray', ls='-.', lw=1, label='per-mode, all modes')
    ax.axhline(0, color='k', lw=.8)
    ax.set_xlabel('rank $r$ (LIS) or $R$ (precision models)')
    ax.set_ylabel('held-out log density vs prior [nats/draw]')
    ax.legend(**plot_style.LEG_KW, loc='lower right')
    fig.tight_layout()
    plot_style.save(fig, 'svi_guide_heldout')


if __name__ == '__main__':
    main()
