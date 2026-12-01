"""How much do the low-chi_p 21 Msun events drive the low mean chi_p there? (user, 2026-11-30.) Importance
reweighting of the existing hyperposterior draws, no new chains: modify the PE samples of a minimal set of events,
rebuild the model on the modified catalog and weight draw n by exp(ln L_mod(Lambda_n) - ln L(Lambda_n)) (the full
model log density at the draw's latent sites; priors cancel, the selection term is unchanged). Exact up to Monte
Carlo while the weights' effective sample size stays large; a collapsed ESS means a real rerun is needed.

    GPU (macros/chip_erase.sbatch):  python macros/chip_erase.py prep   -> results/post_processing/chip_erase/erased_samples.npz
                                     python macros/chip_erase.py compute [<run> ...]  -> .../chip_erase/<run>.npz
    login node:    python macros/chip_erase.py report  [<run> ...]  (needs results/post_processing/chi_p_trends/<run>.npz)

Variants (EVENTS: '3' the three whose PE chi_p clearly sits below the (chi_eff, q)-conditioned prior, '5' adds two
milder ones (reweighted_chip_members20.pdf); 'all' every 21 Msun member with P > 0.3; '241011' the 2G-like member;
shifts only for '3' and '5'):
  erase<set>: chi_p information beyond chi_eff erased. Each sample keeps (m1, q, z, chi_eff) and redraws chi_p from the
    PE prior conditioned on (chi_eff, q) (isotropic spins, uniform magnitudes on [0, 1], as the collected prior; drawn
    from a Monte Carlo spin library, erase_row), the stored prior multiplied by pi(chi_eff, chi_p' | q) /
    pi(chi_eff, chi_p | q) (gwpopulation_pipe's analytic prior_chieff_chip_isotropic), so p_pop / prior estimates the
    likelihood L(m1, q, z, chi_eff) with chi_p marginalised (exact up to the library's q-bin and chi_eff-window
    approximation of the conditional).
  shift<set>: every chi_p sample + SHIFT (the likelihood translated; prior unchanged; samples pushed above 1 dropped:
    zero likelihood there, which changes ln L only by a draw-independent constant).
Dropped / unusable samples change an event's ln L by a constant (data.subsample), which cancels in the weights.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'notebooks')); sys.path.insert(0, HERE)

RUNS = ('ppc_gwtc5_k10', 'ppc_gwtc5_k100_gauss')
EVENTS = {'3': ('GW190412_053044', 'GW240930_035959', 'GW231114_043211'),
          '5': ('GW190412_053044', 'GW240930_035959', 'GW231114_043211', 'GW240527_230910', 'GW190828_065509')}
# every event with 21 Msun box membership P > 0.3 in either flagship run (reweight.py; sum P ~ 21 of the feature's ~21),
# most probable first (user, 2026-11-30: erase all the beyond-chi_eff information in the class)
EVENTS['all'] = ('GW231118_005626', 'GW240930_035959', 'GW190412_053044', 'GW230723_101834', 'GW231114_043211',
                 'GW240527_230910', 'GW241110_124123', 'GW190828_065509', 'GW240622_004008', 'GW240920_073424',
                 'GW190708_232457', 'GW241113_163507', 'GW240921_201835', 'GW240507_041632', 'GW190512_180714',
                 'GW231110_040320', 'GW241011_233834', 'GW230605_065343', 'GW230706_104333', 'GW200225_060421',
                 'GW151012_095443', 'GW231014_040532', 'GW230712_090405', 'GW240531_040326', 'GW240428_225440',
                 'GW190925_232845')
EVENTS['241011'] = ('GW241011_233834',)          # the 2G-like member alone: how much it lifts mu_chi_p
VARIANTS = {f'{op}{s}': (op, ev) for op in ('erase', 'shift') for s, ev in EVENTS.items()
            if op == 'erase' or s in ('3', '5')}
SHIFT = 0.1
OUT = os.path.join(REPO, 'results', 'post_processing', 'chip_erase')
ERASE_CACHE = os.path.join(OUT, 'erased_samples.npz')


def out_path(run):
    return os.path.join(OUT, f'{run}.npz')


def prior_chip(ce, cp, q):
    """PE prior density pi(chi_eff, chi_p | q) (isotropic, a_max = 1), numpy in and out, chunked."""
    import jax
    jax.config.update('jax_enable_x64', True)            # the series needs double precision (prep's own process)
    import jax.numpy as jnp
    import gwpopulation
    gwpopulation.set_backend('jax')                       # before importing the prior: maybe_jit and xp bind at import
    import importlib
    import gwpopulation_pipe.analytic_spin_prior as asp
    prior_chieff_chip_isotropic = importlib.reload(asp).prior_chieff_chip_isotropic
    ce, cp, q = np.broadcast_arrays(ce, cp, q)
    out = np.empty(ce.shape, float)
    flat = [x.ravel() for x in (ce, cp, q)]
    o = out.ravel()
    step = 1 << 16                                        # every call padded to this length: one compilation
    for a in range(0, len(o), step):
        m = min(step, len(o) - a)
        args = [jnp.asarray(np.pad(x[a:a + m], (0, step - m), constant_values=x[a])) for x in flat]
        o[a:a + m] = np.asarray(prior_chieff_chip_isotropic(*args))[:m]
    return out


LIB_Q_EDGES = np.linspace(0.02, 1., 99)       # erase_row's spin library: q bins of 0.01
LIB_N = 200000                                # spin draws per q bin
LIB_WIDTH = 0.01                              # chi_eff half-window


def erase_row(ce, cp, q, rng, lib=None):
    """(chi_p', prior factor): chi_p' drawn from pi(chi_p | chi_eff, q) by the spin library (reweight.chip_library,
    a_max = 1 as the collected prior; nearest q bin of LIB_Q_EDGES, chi_eff within +-LIB_WIDTH), factor
    pi(chi_eff, chi_p' | q) / pi(chi_eff, chi_p | q) from the analytic prior (two evaluations per sample; a grid
    sampler needing ~400 per sample was far too slow). The stored prior times the factor is the
    collected prior at chi_p'. nan (sample dropped) where the library window is empty or a density is not positive."""
    from reweight import chip_library
    lib = lib or chip_library(amax=1., q_edges=LIB_Q_EDGES, n=LIB_N)
    k = np.clip(np.searchsorted(LIB_Q_EDGES, q) - 1, 0, len(lib) - 1)
    new = np.full(len(ce), np.nan)
    for kk in np.unique(k):
        sel = np.flatnonzero(k == kk)
        e, p = lib[kk]
        lo, hi = np.searchsorted(e, ce[sel] - LIB_WIDTH), np.searchsorted(e, ce[sel] + LIB_WIDTH)
        ok = hi > lo
        j = lo + np.floor(rng.uniform(size=len(sel)) * (hi - lo)).astype(int)
        new[sel[ok]] = p[j[ok]]
    f1 = prior_chip(ce, np.nan_to_num(new, nan=0.5), q)
    f0 = prior_chip(ce, cp, q)
    good = np.isfinite(new) & (f0 > 0) & np.isfinite(f0) & (f1 > 0) & np.isfinite(f1)
    fac = np.where(good, f1 / np.where(good, f0, 1.), np.nan)
    return np.nan_to_num(new, nan=0.), fac


def modify(loaded, names, op, events):
    """In place on the loaded pickle dict (posteriors as numpy, linear 'prior')."""
    post, counts = loaded['posteriors'], np.asarray(loaded['event_counts'])
    for e in events:
        rows = [i for i, n in enumerate(names) if e in n]
        assert len(rows) == 1, (e, rows)
        i = rows[0]; n = counts[i]
        cp = np.asarray(post['chi_p'][i, :n], float).copy(); prior = np.asarray(post['prior'][i, :n], float).copy()
        if op == 'shift':
            cp = cp + SHIFT
            prior[cp > 1.] = np.inf
            cp = np.minimum(cp, 1.)
        else:
            c = np.load(ERASE_CACHE)
            assert int(c[f'{e}_n']) == n, (e, int(c[f'{e}_n']), n)
            cp, fac = c[f'{e}_chi_p'], c[f'{e}_factor']
            prior = np.where(np.isfinite(fac), prior * fac, np.inf)
        dropped = np.mean(~np.isfinite(prior))
        post['chi_p'] = np.array(post['chi_p']); post['prior'] = np.array(post['prior'])
        post['chi_p'][i, :n] = cp; post['prior'][i, :n] = prior
        print(f'  {op} {e}: {n} samples, {dropped:.2%} dropped, mean chi_p {np.mean(cp):.3f}', flush=True)


def prep():
    """The erased chi_p samples and prior factors of every EVENTS event (erase_row, seeded per event), run-independent,
    in their own process (x64) -> ERASE_CACHE."""
    import pickle
    import data as D
    with open(os.path.join(D.CATALOGS['gwtc5'], 'posteriors.pkl'), 'rb') as f:
        L = pickle.load(f)
    names = [str(n) for n in L['event_names']]
    post, counts = L['posteriors'], np.asarray(L['event_counts'])
    from reweight import chip_library
    lib = chip_library(amax=1., q_edges=LIB_Q_EDGES, n=LIB_N)
    out = {}
    for j, e in enumerate(sorted(set(sum(EVENTS.values(), ())))):
        t0 = time.time()
        i, = [k for k, n in enumerate(names) if e in n]
        n = counts[i]
        ce, cp, q = (np.asarray(post[k][i, :n], float) for k in ('chi_eff', 'chi_p', 'mass_ratio'))
        new, fac = erase_row(ce, cp, q, np.random.default_rng([0, j]), lib)
        out.update({f'{e}_chi_p': new, f'{e}_factor': fac, f'{e}_n': n})
        print(f'  {e}: {n} samples, chi_p mean {cp.mean():.3f} -> {new.mean():.3f}, {np.mean(~np.isfinite(fac)):.2%} '
              f'dropped, prior factor 1/50/99%: {np.nanpercentile(fac, [1, 50, 99]).round(3)}, {time.time() - t0:.0f} s',
              flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(ERASE_CACHE, **out)
    print('->', ERASE_CACHE)


def compute(runs):
    import pickle
    import h5py
    import jax
    from numpyro.infer.util import log_density
    import data as D
    import run as R
    from mc_systematics import latent_draws, run_args

    original = D.load_data
    os.makedirs(OUT, exist_ok=True)
    for run in runs:
        t0 = time.time()
        args = run_args(run)
        files = sorted(glob.glob(os.path.join(REPO, 'results', run, 'chain_*_samples.h5')))
        n_draws = min(len(h5py.File(f, 'r')['log_likelihood']) for f in files)
        out = {}
        for variant in ('base',) + tuple(VARIANTS):
            if variant == 'base':
                D.load_data = original
            else:
                op, events = VARIANTS[variant]

                def patched(catalog, exclude_events=(), op=op, events=events):
                    real_load = pickle.load

                    def load_and_modify(f):
                        obj = real_load(f)
                        if isinstance(obj, dict) and 'posteriors' in obj:
                            modify(obj, [str(n) for n in obj['event_names']], op, events)
                        return obj
                    pickle.load = load_and_modify
                    try:
                        return original(catalog, exclude_events)
                    finally:
                        pickle.load = real_load
                D.load_data = patched
            prob_model, init, posteriors, injections, pp = R.build(args, run)
            keys = sorted(init)
            kw = jax.device_put({'posteriors': posteriors, 'injections': injections})
            f = jax.jit(lambda lat, kw: log_density(prob_model, (), kw, lat)[0])
            ll = np.array([float(f(lat, kw)) for lat in latent_draws(run, keys, n_draws)])
            out[variant] = ll
            print(f'{run} {variant}: {len(ll)} draws, ln L {np.median(ll):.1f}, {time.time() - t0:.0f} s', flush=True)
            del prob_model, posteriors, injections, pp, kw, f
        D.load_data = original
        np.savez(out_path(run), **out)
        print(f'{run} -> {out_path(run)}', flush=True)


def mu21(run):
    """Per draw (latent_draws' order), as macros/chi_p_trends.py: mean chi_p at m1 = 21 Msun averaged over the windowed
    p(m1, q) for q in [0.3, 0.65], and the per-cell mean at (21 Msun, q = 0.5)."""
    import h5py
    import analysis as A
    qc = 0.5 * (A.q_edges[1:] + A.q_edges[:-1])
    im, iq = int(np.argmin(abs(A.m_c - 21.))), int(np.argmin(abs(qc - 0.5)))
    wq = ((qc >= 0.3) & (qc <= 0.65)).astype(float)
    win = A.mass_window()
    files = sorted(glob.glob(os.path.join(REPO, 'results', run, 'chain_*_samples.h5')))
    n = min(len(h5py.File(f, 'r')['log_likelihood']) for f in files)
    mu, cell = [], []
    for f in files:
        with h5py.File(f, 'r') as h:
            g = None if 'spin_moments' in h else h5py.File(A.post_path(run, f), 'r')
            for i in range(n):
                M = np.asarray(h['spin_moments'][i, ..., 2] if g is None else g['MOM'][i, ..., 2], float)
                lp = h['log_p_mass'][i].astype(float) + win
                p = np.exp(lp - lp.max())[im] * wq
                mu.append((p * M[im]).sum() / p.sum()); cell.append(M[im, iq])
    return np.array(mu), np.array(cell)


def report(runs):
    s = lambda x, w: '{:.2f} [{:.2f}, {:.2f}]'.format(*wq(x, w, (0.5, 0.05, 0.95)))
    for run in runs:
        L = dict(np.load(out_path(run)))
        mu, cell = mu21(run)
        assert len(mu) == len(L['base']), (len(mu), len(L['base']))
        print(f'\n== {run}: mean chi_p at 21 Msun (q 0.3-0.65) | cell (21, 0.5); median [90%], P(>= 0.54), ESS')
        one = np.ones(len(mu))
        print(f'  {"baseline":9s} {s(mu, one)}  P {np.mean(mu >= 0.54):.3f} | {s(cell, one)}  ESS {len(mu)}')
        for v in VARIANTS:
            d = L[v] - L['base']
            w = np.exp(d - d.max()); w /= w.sum()
            ess = 1. / np.sum(w ** 2)
            print(f'  {v:9s} {s(mu, w)}  P {np.sum(w * (mu >= 0.54)):.3f} | {s(cell, w)}  ESS {ess:.0f}'
                  f'  (Delta ln L sd {np.std(d):.2f})')


def wq(x, w, qs):
    o = np.argsort(x)
    c = np.cumsum(w[o]); c /= c[-1]
    return [x[o][min(np.searchsorted(c, q), len(x) - 1)] for q in qs]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('prep', 'compute', 'report'))
    ap.add_argument('runs', nargs='*', default=list(RUNS))
    a = ap.parse_args()
    prep() if a.what == 'prep' else (compute if a.what == 'compute' else report)(a.runs)
