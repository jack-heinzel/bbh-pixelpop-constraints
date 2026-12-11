"""Gradient-based likelihood-informed subspace (Zahm et al. 2018) of the mass field, with the actual likelihood.

In the whitened sites w (prior N(0, I)), H = E[g g^T] with g = grad_w ln L; its leading eigenvectors span the directions the
data inform. g comes from numpyro's log joint: grad_w ln p(w, rest, data) + w (the prior's gradient is -w). Evaluated at
  * the posterior draws of ppc_gwtc5_k100_gauss (every latent site at its drawn value), chains 1 and 2;
  * prior draws (all latent sites), as an SVI run would have before it has a posterior.
Compared with the sample-based LIS (PCA of the draws' second moment, svi/fit_guide_to_chains.py) by principal angles and by
held-out log density of a Gaussian on the r gradient directions (fit on one chain, scored on the other).

    python svi/gradient_lis.py [--n-prior 500]        # one GPU (svi/gradient_lis.sbatch); writes svi/gradient_lis.npz
"""
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, f'{REPO}/svi')
import run  # noqa: E402

RUN_ARGS = ['gwtc5', '--spin-mass-modes', '100', '--spin-model', 'gauss', '--device', '0', '--mem-fraction', '.9',
            '--cpus', '4']
CHAINS = (1, 2)
B = 100


def main():
    n_prior = int(sys.argv[sys.argv.index('--n-prior') + 1]) if '--n-prior' in sys.argv else 500
    args = run.make_parser().parse_args(RUN_ARGS)
    run.setup_environment(args)
    import h5py
    import jax
    import jax.numpy as jnp
    from numpyro.infer.util import log_density
    from fit_guide_to_chains import fit_subspace, in_block, lis_basis, score_subspace

    name = run.run_name(args)
    assert name == 'ppc_gwtc5_k100_gauss', name
    prob_model, init, posteriors, injections, pp = run.build(args, name)
    kw = {'posteriors': posteriors, 'injections': injections}
    keys = sorted(init)
    print('latent sites:', keys, flush=True)

    def joint(w, rest):
        return log_density(prob_model, (), kw, {**rest, '_eigenbasis_sites': w})[0]

    grad_lnL = jax.jit(lambda w, rest: jax.grad(joint)(w, rest) + w)
    lnL = jax.jit(lambda w, rest: joint(w, rest) + .5 * jnp.sum(w ** 2))

    def grads_at(draws, label):
        G, ll = [], []
        t0 = time.time()
        n = len(draws['_eigenbasis_sites'])
        for i in range(n):
            rest = {k: jnp.asarray(draws[k][i]) for k in keys if k != '_eigenbasis_sites'}
            w = jnp.asarray(draws['_eigenbasis_sites'][i])
            G.append(np.asarray(grad_lnL(w, rest)).ravel()[1:])          # DC site has no power: gradient 0
            ll.append(float(lnL(w, rest)))
            if i in (0, 9) or (i + 1) % 500 == 0:
                print(f'  {label}: {i + 1}/{n} ({time.time() - t0:.0f} s)', flush=True)
        return np.array(G), np.array(ll)

    # ---- posterior draws
    W, G = [], []
    for c in CHAINS:
        with h5py.File(f'{REPO}/results/{name}/chain_{c}_samples.h5', 'r') as f:
            missing = [k for k in keys if k not in f]
            assert not missing, missing
            draws = {k: f[k][:] for k in keys}
        g, ll = grads_at(draws, f'chain {c}')
        assert np.isfinite(g).all() and np.isfinite(ll).all()
        print(f'chain {c}: |g| median {np.median(np.linalg.norm(g, axis=1)):.1f}, ln L (+ const) median {np.median(ll):.1f}',
              flush=True)
        W.append(draws['_eigenbasis_sites'].reshape(len(g), -1)[:, 1:].astype(np.float64))
        G.append(g.astype(np.float64))

    # ---- prior draws
    key = jax.random.PRNGKey(7)
    from numpyro import handlers
    pdraws = {k: [] for k in keys}
    for i in range(n_prior):
        tr = handlers.trace(handlers.seed(prob_model, jax.random.fold_in(key, i))).get_trace(**kw)
        for k in keys:
            pdraws[k].append(np.asarray(tr[k]['value']))
    pdraws = {k: np.stack(v) for k, v in pdraws.items()}
    Gp, llp = grads_at(pdraws, 'prior')
    ok = np.isfinite(llp) & np.isfinite(Gp).all(1)
    print(f'prior draws: {ok.sum()} / {len(ok)} with finite ln L and gradient', flush=True)
    Gp, llp = Gp[ok].astype(np.float64), llp[ok]
    print(f'prior draws: |g| median {np.median(np.linalg.norm(Gp, axis=1)):.1f} (posterior ~34), ln L (+ const) '
          f'median {np.median(llp):.1f}, 5-95% {np.percentile(llp, 5):.0f} to {np.percentile(llp, 95):.0f}', flush=True)
    os.makedirs(f'{REPO}/results/svi', exist_ok=True)
    np.savez(f'{REPO}/results/svi/gradient_lis_grads.npz', G1=G[0].astype(np.float32), G2=G[1].astype(np.float32),
             Gprior=Gp.astype(np.float32), llprior=llp)

    # ---- spectra and subspaces
    def H_eig(g):
        _, s, Vt = np.linalg.svd(g, full_matrices=False)
        return s ** 2 / len(g), Vt.T                                     # eigenvalues, eigenvectors of E[g g^T]

    lam_all, V_all = H_eig(np.concatenate(G))
    lam_p, V_p = H_eig(Gp)
    blk = in_block(24, 8)
    print('\nH (posterior draws) eigenvalues, top 25:', np.round(lam_all[:25], 1))
    print('H (prior draws) eigenvalues, top 10:', np.round(lam_p[:10], 1))
    tr_all = lam_all.sum()
    for r in (1, 5, 10, 20, 30, 50, 100):
        print(f'  r={r:3d}: fraction of tr H in top r {lam_all[:r].sum() / tr_all:.3f};  Zahm bound on KL(post || '
              f'post_r) <= 1/2 sum_(i>r) lambda_i = {.5 * lam_all[r:].sum():.1f} nats;  energy of the r directions '
              f'inside the lowest 24x8 modes {np.mean((V_all[blk, :r] ** 2).sum(0)):.3f}')

    def cosines(U1, U2):
        return np.linalg.svd(U1.T @ U2, compute_uv=False)

    for r in (5, 10, 20):
        Ug1, Ug2 = H_eig(G[0])[1][:, :r], H_eig(G[1])[1][:, :r]
        Upca, _ = lis_basis(np.concatenate(W), blk, r)
        print(f'r={r}: grad-LIS chain 1 vs chain 2 cosines min {cosines(Ug1, Ug2).min():.2f} median '
              f'{np.median(cosines(Ug1, Ug2)):.2f}; grad-LIS vs PCA-LIS min {cosines(V_all[:, :r], Upca).min():.2f} '
              f'median {np.median(cosines(V_all[:, :r], Upca)):.2f}; grad-LIS(prior draws) vs grad-LIS(posterior) '
              f'min {cosines(V_p[:, :r], V_all[:, :r]).min():.2f} median {np.median(cosines(V_p[:, :r], V_all[:, :r])):.2f}')

    # how many posterior draws are enough: subspace from the first n draws of chain 1 vs from all draws
    for n in (5, 10, 20, 50, 100, 300):
        U = H_eig(G[0][:n])[1][:, :10]
        print(f'  grad-LIS r=10 from {n:3d} draws vs all: cosine min {cosines(U, V_all[:, :10]).min():.2f} '
              f'median {np.median(cosines(U, V_all[:, :10])):.2f}')

    # held-out score of a Gaussian on the r gradient directions (directions and Gaussian from one chain)
    print('\nheld-out log density vs prior [nats/draw] (fit on one chain, score the other; mean of both ways):')
    ranks = (2, 5, 10, 15, 20, 30, 40, 60, 100)
    scores = {}
    for r in ranks:
        sc = {}
        for tag, basis in (('grad', lambda i: H_eig(G[i])[1][:, :r]),
                           ('grad-prior', lambda i: V_p[:, :r]),
                           ('pca 24x8', lambda i: lis_basis(W[i], blk, r)[0])):
            vals = []
            for i in (0, 1):
                U = basis(i)
                vals.append(score_subspace(W[1 - i], U, *fit_subspace(W[i], U)))
            sc[tag] = np.mean(vals)
        scores[r] = sc
        print(f'  r={r:3d}: ' + '  '.join(f'{k} {v:+7.2f}' for k, v in sc.items()), flush=True)

    np.savez(f'{REPO}/svi/gradient_lis.npz', lam=lam_all, V=V_all[:, :100], lam_prior=lam_p, V_prior=V_p[:, :100],
             ranks=ranks, scores=np.array([[scores[r][k] for k in ('grad', 'grad-prior', 'pca 24x8')] for r in ranks]))

    # ---- figure: H spectrum and held-out scores
    import matplotlib.pyplot as plt
    import plot_style
    plot_style.apply()
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].semilogy(np.arange(1, 101), lam_all[:100], label='posterior draws')
    ax[0].semilogy(np.arange(1, 101), lam_p[:100], '--', label='prior draws')
    ax[0].set_xlabel('rank'); ax[0].set_ylabel(r'eigenvalue of $E[\nabla_w \ln L\, \nabla_w \ln L^{\rm T}]$')
    ax[0].legend(**plot_style.LEG_KW)
    for k, ls in (('grad', 'o-'), ('grad-prior', 's--'), ('pca 24x8', '^:')):
        ax[1].plot(ranks, [scores[r][k] for r in ranks], ls,
                   label={'grad': 'gradient LIS', 'grad-prior': 'gradient LIS, prior draws',
                          'pca 24x8': r'PCA LIS ($24\times8$)'}[k])
    ax[1].axhline(0, color='k', lw=.8)
    ax[1].set_xscale('log'); ax[1].set_xlabel('rank $r$'); ax[1].set_ylabel('held-out log density vs prior [nats/draw]')
    ax[1].legend(**plot_style.LEG_KW)
    n = 32
    e = (V_all[:, :10] ** 2).sum(1)
    E = np.zeros(B * B); E[1:] = e
    im = ax[2].pcolormesh(np.arange(n + 1), np.arange(n + 1), E.reshape(B, B)[:n, :n].T, cmap='viridis')
    fig.colorbar(im, ax=ax[2], label='weight of the top 10 directions')
    ax[2].set_xlabel(r'$\ln m_1$ mode index'); ax[2].set_ylabel(r'$q$ mode index'); ax[2].tick_params(direction='out')
    fig.tight_layout()
    plot_style.save(fig, 'svi_gradient_lis')


if __name__ == '__main__':
    main()
