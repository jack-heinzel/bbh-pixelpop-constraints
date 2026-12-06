"""Population-reweighted event posteriors (user, 2026-11-14): each event's PE samples reweighted by the inferred
population, the number of events in each mass feature, and PE against reweighted posteriors in (m1, q) and
(chi_eff, chi_p).

    python macros/reweight.py compute [<run> ...]    (GPU; macros/reweight.sbatch)
        -> results/post_processing/<run>_reweighted.npz
    python macros/reweight.py report [<run> ...]     (CPU, login node pinned, texlive loaded)
        -> macros/reweight.tex (+ draft/macros/), plots/reweighted_vs_pe{,_gaussian}.pdf,
           plots/reweighted_vs_pe_stacked{,_gaussian}.pdf, plots/reweighted_vs_pe_features{,_gaussian}.pdf,
           plots/reweighted_vs_pe_contours{,_gaussian}.pdf (per-event 90% contours, PE | reweighted),
           plots/reweighted_membership{,_gaussian}.pdf (how feature membership P_ik is determined, per feature),
           plots/reweighted_membership_contours{,_gaussian}.pdf (the same with per-event contours),
           plots/reweighted_membership_gauss{,_gaussian}.pdf (membership by the global fit's Gaussians, gauss_kernel)
    python macros/reweight.py membership [<run> ...] (the last figure only)
    python macros/reweight.py arc [<run> ...]        (the 2G+1G spin test: plots/reweighted_spin_arc{,_gaussian}.pdf)
    python macros/reweight.py chip [<run> ...]       (the Spinformation events' PE, reweighted and conditional-prior chi_p:
                                                      plots/reweighted_chip_informative{,_gaussian}.pdf; the 10 most
                                                      probable 21 Msun members: reweighted_chip_members20{,_gaussian}.pdf)

Weights. For posterior draw Lambda_n, the model's own per-sample event weights (model.setup_model(record_weights=True),
the draw's latent sites substituted, in analysis.load_light's draw order as macros/mc_systematics.py),
    ln w_nij = ln p_pop(theta_ij | Lambda_n) - ln pi_PE(theta_ij),
including the redshift model and the m2 > 3 Msun window, are normalized over each event's samples, w~_nij. The
population-reweighted posterior of event i is p(theta | d_i, data) = (1 / N) sum_n p(theta | d_i, Lambda_n): the
samples theta_ij with the draw-averaged weights W_ij = mean_n w~_nij, or equivalently one sample per draw drawn with
probabilities w~_nij (both saved). Normalizing within each draw divides out the event's own evidence Z_i(Lambda),
which is the factor Z_i / xi through which event i enters p(Lambda | data); so the average over the full hyperposterior
equals L(d_i | theta) int p(theta | Lambda) / xi(Lambda) p(Lambda | data without i) dLambda, the leave-one-out form
(Galaudage+ 2020, Moore & Gerosa 2021) and the exact marginal of theta_i in the joint hierarchical posterior: no double
counting (user, 2026-11-14). Averaging p(theta | Lambda) over draws first and then multiplying by L would double count.
The PE posterior is the unweighted usable samples (PE prior), as in the model.

Feature counts. Feature k is the region peak_excess.EVENT_WINDOWS[k] in m1 x the feature's own q range
(peak_fits.PEAKS). Per draw, P_nik = sum_j w~_nij [theta_ij in k] is event i's probability of lying in feature k,
and N_nk = sum_i P_nik the expected number of events there; the macros give its median and 90% interval over draws
(hyperposterior uncertainty; the Poisson-binomial scatter of which events are in, sum_i P (1 - P), is printed), and
the same sum for the PE posteriors (as peak_excess's NEventsPE; the PE prior there, so not a population statement).
Also the effective number of contributing events, Neff_k = (sum_i P_ik)^2 / sum_i P_ik^2 (user, 2026-11-14): N_k
when N_k events each have P = 1, larger when the count is spread thinly over many events (N_k / P for events of equal
P), so Neff_k / N_k shows how localized the support is.
Counts are sums of probabilities; the number of events with P > 0.5 is given alongside (user, 2026-12-01; 2026-11-14: not
alone): that can be small
or zero even when the data say a lot about a region, if single events are broad compared with it. The figures weight
events by P the same way.
"""
import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'notebooks')); sys.path.insert(0, HERE)

RUNS = ('ppc_gwtc5_k10', 'ppc_gwtc5_k100_gauss')
MODEL_LABELS = {'ppc_gwtc5_k10': 'Flexible', 'ppc_gwtc5_k100_gauss': 'Gaussian'}
PARAMS = ('mass_1', 'mass_ratio', 'chi_eff', 'chi_p', 'redshift')
# feature regions: Fig. 2's (paper_figs.SPIN_PEAK_REGIONS; user, 2026-11-18: 15-30 and 45-75 Msun for the ~20 and
# ~60 Msun features, were peak_excess.EVENT_WINDOWS' 15-25 and 50-70)
# (user, 2026-12-01) membership over all mass ratios: the m1 windows only (were q in [0.8, 1] for 10 and 35 Msun and
# [0.3, 0.65] for 20 and 60 Msun, as Fig. 2's spin regions). load() recomputes the membership from the saved weights.
# 20 Msun: 15-25 (user, 2026-12-01; 15-30 over all q takes in the low-mass side of the 33 Msun peak)
FEATURES = {'10': ((8., 12.), (0.0, 1.0), 'Ten'), '35': ((30., 40.), (0.0, 1.0), 'ThirtyFive'),
            '20': ((15., 25.), (0.0, 1.0), 'Twenty'), '60': ((45., 75.), (0.0, 1.0), 'Sixty')}
# the chi_p figures (SM Figs. chip members / chip events) keep the features' (m1, q) boxes of Fig. 2 (user, 2026-12-01)
CHIP_BOXES = {'10': ((8., 12.), (0.8, 1.0)), '35': ((30., 40.), (0.8, 1.0)),
              '20': ((15., 30.), (0.3, 0.65)), '60': ((45., 75.), (0.3, 0.65))}


def box_membership(d, boxes=CHIP_BOXES):
    """(nobs, K) draw-averaged probability of each event in each (m1, q) box, in FEATURES order."""
    m1, q = d['mass_1'], d['mass_ratio']
    masks = np.stack([(m1 >= a) & (m1 <= b) & (q >= c) & (q <= e) for (a, b), (c, e) in (boxes[f] for f in FEATURES)], -1)
    return ((masks & d['real'][..., None]) * d['W'][..., None]).sum(1)


FEATURE_COLOURS = {'10': 'C0', '35': 'C3', '20': 'C2', '60': 'C1'}
GREY_BELOW = 0.1               # figures: an event is coloured by its most probable feature if that P exceeds this
# (user, 2026-11-14) counts are sums of membership probabilities, never N(P > 0.5): with broad single-event
# posteriors N(P > 0.5) can be small or zero even when the data say a lot about the region


def out_path(run):
    return os.path.join(REPO, 'results', 'post_processing', f'{run}_reweighted.npz')


def feature_masks(m1, q):
    """(..., n_features) bool: each sample in each feature region."""
    return np.stack([(m1 >= a) & (m1 <= b) & (q >= c) & (q <= d) for (a, b), (c, d), _ in FEATURES.values()], -1)


# ------------------------------------------------------------------------------------------------ GPU: the weights
def compute(run, seed=0, n_max=None, path=None):
    import h5py
    import jax
    import jax.numpy as jnp
    from numpyro import handlers
    import data as D
    import run as R
    from mc_systematics import latent_draws, run_args

    t0 = time.time()
    args = run_args(run)
    prob_model, init, posteriors, injections, pp = R.build(args, run, record_weights=True)
    keys = sorted(init)
    files = sorted(glob.glob(os.path.join(REPO, 'results', run, 'chain_*_samples.h5')))
    n_draws = min(len(h5py.File(f, 'r')['log_likelihood']) for f in files)
    counts = np.asarray(pp.event_counts)
    nobs, npe = np.asarray(posteriors['mass_ratio']).shape
    real = np.arange(npe)[None] < counts[:, None]
    with open(os.path.join(D.CATALOGS[args.catalog], 'posteriors.pkl'), 'rb') as f:
        names = [os.path.basename(str(n)) for n in pickle.load(f)['event_names']]
    assert len(names) == nobs, (len(names), nobs)
    pe = {'mass_1': np.exp(np.asarray(posteriors['log_mass_1']))}
    pe.update({k: np.asarray(posteriors[k]) for k in PARAMS[1:]})
    box = np.stack([(pe['mass_1'] >= a) & (pe['mass_1'] <= b) & (pe['mass_ratio'] >= c) & (pe['mass_ratio'] <= e)
                    for (a, b), (c, e) in (CHIP_BOXES[f] for f in FEATURES)], -1)
    # per draw: membership in the m1 ranges over all q (FEATURES; the counts) and in the (m1, q) boxes (CHIP_BOXES)
    masks = jnp.asarray(np.concatenate([feature_masks(pe['mass_1'], pe['mass_ratio']), box], -1) & real[..., None],
                        jnp.float32)
    kw = jax.device_put({'posteriors': posteriors, 'injections': injections})
    print(f'{run}: {nobs} events x {npe} columns, {len(files)} chains x {n_draws} draws, built in '
          f'{time.time() - t0:.0f} s', flush=True)

    @jax.jit
    def step(lat, key, kw, masks):
        tr = handlers.trace(handlers.substitute(handlers.seed(prob_model, 0), data=lat)).get_trace(**kw)
        lw = tr['event_log_weights']['value']
        lw = lw - jax.scipy.special.logsumexp(lw, axis=1, keepdims=True)
        w = jnp.exp(lw)
        return (w, jnp.einsum('ij,ijk->ik', w, masks), 1. / jnp.sum(w ** 2, 1),
                jax.random.categorical(key, lw, axis=1))

    W = jnp.zeros((nobs, npe), jnp.float32)
    P, neff, idx = [], [], []
    key = jax.random.PRNGKey(seed)
    for n, lat in enumerate(latent_draws(run, keys, n_draws)):
        if n_max is not None and n >= n_max:
            break
        w, p, ne, j = step(lat, jax.random.fold_in(key, n), kw, masks)
        W = W + w
        P.append(np.asarray(p)); neff.append(np.asarray(ne)); idx.append(np.asarray(j))
        if (n + 1) % 200 == 0:
            print(f'  {n + 1} draws, {time.time() - t0:.0f} s', flush=True)
    N = len(P)
    W = np.asarray(W / N, np.float32)
    path = path or out_path(run)
    P = np.stack(P).astype(np.float32); K = len(FEATURES)
    np.savez_compressed(path, names=np.array(names), counts=counts, W=W, P_feature=P[..., :K], P_box=P[..., K:],
                        neff=np.stack(neff).astype(np.float32), resample_index=np.stack(idx).astype(np.int32),
                        features=np.array(list(FEATURES)), **{k: v.astype(np.float32) for k, v in pe.items()})
    print(f'{run}: {N} draws -> {path} ({time.time() - t0:.0f} s)', flush=True)


# ------------------------------------------------------------------------------------------------ CPU: the report
def load(run):
    d = dict(np.load(out_path(run)))
    d['real'] = np.arange(d['W'].shape[1])[None] < d['counts'][:, None]
    d['W_pe'] = d['real'] / d['counts'][:, None].astype(np.float32)
    # membership in the current FEATURES (CPU, from the saved weights; the GPU's P_feature used the old q ranges):
    # Pbar_ik = sum_j W_ij [theta_ij in k] (the draw-averaged weights, exact); per draw, the one resampled reweighted
    # sample per event (resample_index) gives a realized count, sum_i [theta_n,i in k]
    if 'P_box' in d:                        # computed with both memberships (since 2026-12-01): use them directly
        d['Pbar_W'] = d['P_feature'].mean(0); d['P_is_prob'] = True
        return d
    d['P_box'] = d['P_feature']             # per draw, the GPU's membership in the (m1, q) boxes (= CHIP_BOXES)
    masks = feature_masks(d['mass_1'], d['mass_ratio']) & d['real'][..., None]              # (nobs, npe, K)
    d['Pbar_W'] = (masks * d['W'][..., None]).sum(1)
    ev = np.arange(masks.shape[0])
    d['P_feature'] = np.stack([masks[ev, j] for j in d['resample_index']]).astype(np.float32)   # (N, nobs, K)
    return d


def weighted_quantiles(x, w, qs):
    """Per event (rows) weighted quantiles of x."""
    o = np.argsort(x, 1)
    xs, c = np.take_along_axis(x, o, 1), np.cumsum(np.take_along_axis(w, o, 1), 1)
    c /= c[:, -1:]
    return np.stack([xs[np.arange(len(x)), np.argmax(c >= q, 1)] for q in qs], -1)


def counts_table(d):
    """{feature: dict} of the reweighted and PE counts."""
    P = d['P_feature'].astype(float)                                            # (N, nobs, K)
    Pbar = d['Pbar_W'] if 'Pbar_W' in d else P.mean(0)
    Ppe = (feature_masks(d['mass_1'], d['mass_ratio']) * d['W_pe'][..., None]).sum(1)     # (nobs, K)
    out = {}
    for k, name in enumerate(FEATURES):
        Nk = P[:, :, k].sum(1)
        neff = np.full(len(P), Pbar[:, k].sum() ** 2 / (Pbar[:, k] ** 2).sum())   # from Pbar (P per draw is 0 / 1)
        out[name] = dict(N=np.percentile(Nk, [5, 50, 95]), N_pe=Ppe[:, k].sum(),
                         neff=np.percentile(neff, [5, 50, 95]), neff_pe=Ppe[:, k].sum() ** 2 / (Ppe[:, k] ** 2).sum(),
                         scatter=np.sqrt((Pbar[:, k] * (1 - Pbar[:, k])).sum()),
                         half=(np.percentile((P[:, :, k] > 0.5).sum(1), [5, 50, 95]) if d.get('P_is_prob')
                               else int((Pbar[:, k] > 0.5).sum())),     # per draw if P_nik are probabilities
                         half_pe=int((Ppe[:, k] > 0.5).sum()),
                         top=sorted(zip(Pbar[:, k], Ppe[:, k], d['names']), reverse=True))
    return out, Pbar, Ppe


def write_tex(tables):
    from peak_fits import RUN_NAMES
    lines = ['% Population-reweighted event counts per feature (macros/reweight.py): m1 window x the feature\'s q range;',
             '% NRw: expected number of events (sum of membership probabilities), median and 90% over draws;',
             '% NPe: the sum of membership probabilities of the PE posteriors (PE prior);',
             '% NeffRw, NeffPe: effective number of contributing events, (sum_i P_i)^2 / sum_i P_i^2 (per draw: median, 90%)',
             '% NHalfRw, NHalfPe: number of events with membership probability P > 0.5 (per draw: median, 90%; user, 2026-12-01)',
             '% regions: the m1 windows over all q (user, 2026-12-01); NRw per draw from one reweighted sample per event']
    for run, tab in tables.items():
        sfx = RUN_NAMES[run]
        for name, t in tab.items():
            tex = FEATURES[name][2]
            lo, med, hi = t['N']
            nlo, nmed, nhi = t['neff']
            lines += [rf'\newcommand{{\rw{tex}NRw{sfx}}}{{{med:.0f}^{{+{hi - med:.0f}}}_{{-{med - lo:.0f}}}}}',
                      rf'\newcommand{{\rw{tex}NeffRw{sfx}}}{{{nmed:.0f}^{{+{nhi - nmed:.0f}}}_{{-{nmed - nlo:.0f}}}}}']
            h = t['half']
            lines.append(rf'\newcommand{{\rw{tex}NHalfRw{sfx}}}{{{h:d}}}' if np.isscalar(h) else
                         rf'\newcommand{{\rw{tex}NHalfRw{sfx}}}{{{h[1]:.0f}^{{+{h[2] - h[1]:.0f}}}_{{-{h[1] - h[0]:.0f}}}}}')
            if sfx == 'Flex':
                lines += [rf'\newcommand{{\rw{tex}NPe}}{{{t["N_pe"]:.0f}}}',
                          rf'\newcommand{{\rw{tex}NeffPe}}{{{t["neff_pe"]:.0f}}}',
                          rf'\newcommand{{\rw{tex}NHalfPe}}{{{t["half_pe"]:d}}}']
    text = '\n'.join(lines) + '\n'
    for path in (os.path.join(HERE, 'reweight.tex'), os.path.join(REPO, 'draft', 'macros', 'reweight.tex')):
        with open(path, 'w') as f:
            f.write(text)
        print(f'wrote {path}')


def event_styles(Pbar):
    """Per event: the colour of its most probable feature (grey if that probability is below GREY_BELOW), an opacity
    growing with that probability, and the probability (to draw the most probable last)."""
    k = np.argmax(Pbar, 1)
    p = Pbar.max(1)
    cols = np.where(p > GREY_BELOW, np.array([FEATURE_COLOURS[f] for f in FEATURES])[k], '0.6')
    alpha = np.where(p > GREY_BELOW, 0.2 + 0.75 * p, 0.3)
    return cols, alpha, p


def shift_figure(d, Pbar, label):
    """Each event's PE median (open) and reweighted median (filled), joined, in (m1, q) and (chi_eff, chi_p); colour:
    its most probable feature (event_styles), opacity growing with that probability. Feature regions as rectangles."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from paper_figs import LEG, TWO_COL, feature_masses
    cols, alpha, pmax = event_styles(Pbar)
    med = {k: (weighted_quantiles(d[k], d['W_pe'], [0.5])[:, 0], weighted_quantiles(d[k], d['W'], [0.5])[:, 0])
           for k in PARAMS[:4]}
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 3.0))
    order = np.argsort(pmax)                                   # most probable members on top
    for ax, (x, y) in zip(axes, (('mass_1', 'mass_ratio'), ('chi_eff', 'chi_p'))):
        for z, i in enumerate(order):
            z = 2 + z / len(order)
            ax.plot([med[x][0][i], med[x][1][i]], [med[y][0][i], med[y][1][i]], color=cols[i], lw=0.5,
                    alpha=alpha[i], zorder=z)
            ax.scatter(med[x][0][i], med[y][0][i], s=7, facecolor='none', edgecolor=cols[i], lw=0.5, alpha=alpha[i],
                       zorder=z)
            ax.scatter(med[x][1][i], med[y][1][i], s=7, color=cols[i], lw=0, alpha=alpha[i], zorder=z)
    for name, ((a, b), (c, e), _) in FEATURES.items():
        axes[0].add_patch(Rectangle((a, c), b - a, e - c, fill=False, ec=FEATURE_COLOURS[name], lw=0.7, ls='--',
                                    zorder=1))
    fx = feature_masses()
    ticks = [5., 10., 20., 30., 50., 100.]
    axes[0].set_xscale('log'); axes[0].set_xlim(5., 150.); axes[0].set_ylim(0., 1.)
    axes[0].set_xticks(ticks, [f'${t:g}$' for t in ticks]); axes[0].minorticks_off()
    axes[0].set_xlabel(r'median $m_1\,[\textrm{M}_\odot]$'); axes[0].set_ylabel(r'median $q$')
    axes[1].set_xlim(-0.4, 0.6); axes[1].set_ylim(0., 1.)
    axes[1].set_xlabel(r'median $\chi_\mathrm{eff}$'); axes[1].set_ylabel(r'median $\chi_\mathrm{p}$')
    axes[1].text(0.97, 0.95, label, transform=axes[1].transAxes, va='top', ha='right',
                 bbox=dict(facecolor='w', alpha=0.8, edgecolor='none', pad=1.5))
    h = [Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=3, mew=0.5),
         Line2D([], [], marker='o', ls='', color='k', ms=3)]
    h += [Line2D([], [], marker='o', ls='', color=FEATURE_COLOURS[f], ms=3) for f in FEATURES]
    lab = ['PE', 'population-reweighted'] + [rf'${fx[f]}\,\textrm{{M}}_\odot$ feature' for f in FEATURES]
    fig.legend(h, lab, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.2 / fig.get_figheight()))
    return fig


HIST = {'mass_1': (np.geomspace(3., 200., 81), r'$m_1\,[\textrm{M}_\odot]$', True),
        'mass_ratio': (np.linspace(0., 1., 41), r'$q$', False),
        'chi_eff': (np.linspace(-1., 1., 81), r'$\chi_\mathrm{eff}$', False),
        'chi_p': (np.linspace(0., 1., 41), r'$\chi_\mathrm{p}$', False)}


def stacked(ax, d, k, w, ev, **kw):
    """Sum over events of their posteriors in parameter k (sample weights w), each event weighted by ``ev`` (bool or
    membership probability), as a step histogram (density per unit of the axis: per ln m1 for m1)."""
    edges, _, logx = HIST[k]
    x = d[k].ravel(); ww = (w * np.asarray(ev, float)[:, None]).ravel()
    h, _ = np.histogram(x, edges, weights=ww)
    width = np.diff(np.log(edges)) if logx else np.diff(edges)
    ax.stairs(h / width, edges, **kw)


def stacked_figure(d, label):
    """The summed posteriors of all events, PE (grey) against reweighted (black), in m1, q, chi_eff, chi_p."""
    import matplotlib.pyplot as plt
    from paper_figs import LEG, TWO_COL
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 4, figsize=(TWO_COL, 1.9))
    allev = np.ones(len(d['names']), bool)
    for ax, k in zip(axes, HIST):
        stacked(ax, d, k, d['W_pe'], allev, color='0.55', lw=0.9)
        stacked(ax, d, k, d['W'], allev, color='k', lw=0.9)
        edges, xl, logx = HIST[k]
        ax.set_xlabel(xl); ax.set_xlim(edges[0], edges[-1])
        if logx:
            ax.set_xscale('log'); ax.set_xlim(5., 150.)
            t = [5., 10., 20., 50., 100.]
            ax.set_xticks(t, [f'${v:g}$' for v in t]); ax.minorticks_off()
        if k == 'chi_eff':
            ax.set_xlim(-0.6, 0.8)
        ax.set_yticks([])
    axes[0].set_ylabel('summed posteriors')
    fig.legend([Line2D([], [], color='0.55'), Line2D([], [], color='k')], ['PE', f'population-reweighted ({label})'],
               loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.2 / fig.get_figheight()))
    return fig


def features_figure(d, Pbar, label):
    """Rows: features; columns: m1, q, chi_eff, chi_p. The posteriors of all events summed with weights P_ik, their
    (reweighted) probability of lying in feature k: PE (grey) against reweighted (feature colour), the same events and
    weights in both, so both integrate to sum_i P_ik; the feature region dashed."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from paper_figs import LEG, TWO_COL, feature_masses
    fx = feature_masses()
    fig, axes = plt.subplots(len(FEATURES), 4, figsize=(TWO_COL, 1.15 * len(FEATURES) + 0.5))
    for k, (row, (name, ((a, b), (c, e), _))) in enumerate(zip(axes, FEATURES.items())):
        sel = Pbar[:, k]
        col = FEATURE_COLOURS[name]
        for ax, p in zip(row, HIST):
            stacked(ax, d, p, d['W_pe'], sel, color='0.55', lw=0.9)
            stacked(ax, d, p, d['W'], sel, color=col, lw=1.0)
            edges, xl, logx = HIST[p]
            ax.set_xlim(edges[0], edges[-1]); ax.set_yticks([])
            if logx:
                ax.set_xscale('log'); ax.set_xlim(5., 150.)
                t = [5., 10., 20., 50., 100.]
                ax.set_xticks(t, [f'${v:g}$' for v in t]); ax.minorticks_off()
            if p == 'chi_eff':
                ax.set_xlim(-0.6, 0.8)
            if k == len(FEATURES) - 1:
                ax.set_xlabel(xl)
            else:
                ax.set_xticklabels([])
        for v in (a, b):
            row[0].axvline(v, color=col, lw=0.6, ls='--')
        for v in (c, e):
            row[1].axvline(v, color=col, lw=0.6, ls='--')
        row[0].set_ylabel(rf'{fx[name]}$\,\textrm{{M}}_\odot$' + '\n' + rf'$\sum P = {sel.sum():.1f}$', fontsize=7)
    fig.legend([Line2D([], [], color='0.55'), Line2D([], [], color='k')],
               ['PE', f'population-reweighted ({label}); each event weighted by its probability of being in the '
                'feature'],
               loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.22 / fig.get_figheight())); fig.subplots_adjust(hspace=0.1, wspace=0.05)
    return fig


MEMBER_ZOOM = {'10': ((5., 20.), (0.3, 1.)), '20': ((9., 50.), (0., 1.)), '35': ((18., 65.), (0.3, 1.)),
               '60': ((28., 130.), (0., 1.))}                      # membership_figure: (m1, q) range of each column
MEMBER_MIN = 0.02                                                 # events below this mean P are not drawn
EXAMPLE_P = (0.95, 0.5, 0.15)                                     # example events: mean P nearest these
EXAMPLE_MARKERS = ('o', 's', '^')
EXAMPLE_LS = ('-', '--', ':')
MEMBER_CMAP = 'plasma_r'                                          # contour version: colour by P_ik
ODD, ODD_COLOUR = 'odd', '0.35'                                   # last column: outside every feature (user, 2026-11-19)
MEMBER_ZOOM[ODD] = ((5., 150.), (0., 1.))


def short_name(n):
    import re
    m = re.search(r'GW\d{6}(_\d{6})?', str(n))
    return m.group(0) if m else str(n)


def membership_figure(d, Pbar, label, contours=False, kernel=None, fits=None):
    """How feature membership is determined (user, 2026-11-19). Columns: features (by mass). Top: the reweighted
    posterior samples (one per hyperposterior draw, resample_index) of every event with mean P_ik > MEMBER_MIN in
    (m1, q); samples inside the feature box in the feature's colour, outside it grey; P_ik is the fraction inside.
    Three example events (mean P nearest EXAMPLE_P) have their reweighted 90% contour drawn and a marker. Middle: P_ik
    per event (mean over draws), sorted, with sum_i P_ik and Neff (medians over draws). Bottom: the in-box samples in
    (chi_eff, chi_p), so the spins the feature's events carry. With ``contours`` (user, 2026-11-19), each event's
    reweighted 90% contour instead of its samples, coloured by P_ik (MEMBER_CMAP, colour bar; the bars too), and in the
    bottom row its reweighted spin 90% contour (<chi_p> is still over the in-box samples). Last column (user,
    2026-11-19): the "odd balls", membership 1 - sum_k P_ik of lying outside every feature box.
    With ``kernel`` (draws, events, K) and ``fits`` (gauss_kernel), membership is the fitted Gaussian's overlap instead
    of the box (user, 2026-11-19): P_ik = mean over draws of K_nk at the event's sample for that draw; the odd balls
    prod_k (1 - K_nk); the fitted Gaussians' 1 and 2 sigma ellipses (median parameters) replace the boxes."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from paper_figs import TWO_COL, feature_masses
    fx = feature_masses()
    order = sorted(FEATURES, key=lambda f: FEATURES[f][0][0])
    idx = d['resample_index']                                                     # (draws, events)
    ev = np.arange(len(d['names']))
    S = {k: d[k][ev[None], idx] for k in PARAMS[:4]}                              # (draws, events)
    inbox = feature_masks(S['mass_1'], S['mass_ratio'])                           # (draws, events, K)
    Pd = d['P_feature']
    if kernel is not None:
        Pd, Pbar = kernel, kernel.mean(0)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('member', plt.get_cmap(MEMBER_CMAP)(np.linspace(0.1, 0.95, 256)))
    pcol = lambda p: cmap(np.clip(p, 0., 1.))
    box = feature_masks(d['mass_1'], d['mass_ratio'])                             # (events, samples, K)
    K = len(FEATURES)                                                             # column K: outside every feature
    if kernel is None:
        Pbar = np.concatenate([Pbar, 1. - Pbar.sum(1, keepdims=True)], 1)
        Pd = np.concatenate([Pd, 1. - Pd.sum(2, keepdims=True)], 2)
        inbox = np.concatenate([inbox, ~inbox.any(-1, keepdims=True)], -1)
    else:
        Pd = np.concatenate([Pd, np.prod(1. - Pd, 2, keepdims=True)], 2)
        Pbar = Pd.mean(0)
        inbox = Pd                                                                # sample weights
    fig, axes = plt.subplots(3, len(order) + 1, figsize=(1.25 * TWO_COL, 6.3),
                             gridspec_kw=dict(height_ratios=(1.25, 0.8, 1.)))
    for col, name in zip(axes.T, order + [ODD]):
        k = K if name == ODD else list(FEATURES).index(name)
        boxes = [FEATURES[f][:2] for f in order] if name == ODD else [FEATURES[name][:2]]
        c = ODD_COLOUR if name == ODD else FEATURE_COLOURS[name]
        mem = np.where(Pbar[:, k] > MEMBER_MIN)[0]
        mem = mem[np.argsort(-Pbar[mem, k])]
        ex = []
        for p in EXAMPLE_P:
            j = mem[np.argmin(np.abs(Pbar[mem, k] - p))]
            if j not in ex:
                ex.append(j)
        ax = col[0]
        for i in mem[::-1]:
            if contours:
                if i not in ex:
                    p = Pbar[i, k]
                    event_contour(ax, d, i, d['W'], 'mass', colors=[pcol(p)], linewidths=0.3 + 0.6 * p,
                                  alpha=0.35 + 0.6 * p, zorder=1 + p)
                continue
            x, y, inn = S['mass_1'][:, i], S['mass_ratio'][:, i], inbox[:, i, k]
            ax.scatter(x[~inn], y[~inn], s=0.4, color='0.7', lw=0, alpha=0.25, rasterized=True, zorder=1)
            ax.scatter(x[inn], y[inn], s=0.4, color=c, lw=0, alpha=0.25, rasterized=True, zorder=2)
        if kernel is None:
            for (a, b), (qa, qb) in boxes:
                ax.add_patch(Rectangle((a, qa), b - a, qb - qa, fill=False, ec='k', lw=1.0, zorder=4))
        else:
            for f in (order if name == ODD else [name]):
                mu, sg, mq, sq = (np.nanmedian(fits[f][:, j]) for j in range(4))
                tt = np.linspace(0, 2 * np.pi, 200)
                for ns, ls in ((1, '-'), (2, '--')):
                    ax.plot(mu + ns * sg * np.cos(tt), mq + ns * sq * np.sin(tt), color='k', lw=1.0, ls=ls, zorder=4)
        for j, mk, ls in zip(ex, EXAMPLE_MARKERS, EXAMPLE_LS):
            event_contour(ax, d, j, d['W'], 'mass', colors=['k'], linewidths=0.7, linestyles=[ls], zorder=5)
            mx = weighted_quantiles(d['mass_1'][j:j + 1], d['W'][j:j + 1], [0.5])[0, 0]
            my = weighted_quantiles(d['mass_ratio'][j:j + 1], d['W'][j:j + 1], [0.5])[0, 0]
            ax.plot(mx, my, mk, mfc='w', mec='k', ms=4, mew=0.7, zorder=6)
        (m0, m1_), (q0, q1) = MEMBER_ZOOM[name]
        ax.set_xscale('log'); ax.set_xlim(m0, m1_); ax.set_ylim(q0, q1)
        t = [v for v in ((5, 10, 20, 40, 80) if name == ODD else (5, 8, 10, 12, 15, 20, 30, 40, 50, 60, 80, 100))
             if m0 <= v <= m1_]
        ax.set_xticks(t, [f'${v:g}$' for v in t]); ax.minorticks_off()
        ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$', labelpad=1)
        # P_ik per event
        ax = col[1]
        r = np.arange(len(mem))
        ax.bar(r, Pbar[mem, k], width=1.0, color=pcol(Pbar[mem, k]) if contours else c, lw=0)
        for n, (j, mk) in enumerate(zip(ex, EXAMPLE_MARKERS)):
            rr = int(np.where(mem == j)[0][0])
            ax.plot(rr, Pbar[j, k] + 0.09, mk, mfc='w', mec='k', ms=3.5, mew=0.6)
            y = 0.93 - 0.11 * n                                                    # key, top left
            ax.plot(0.04, y, mk, mfc='w', mec='k', ms=3.5, mew=0.6, transform=ax.transAxes, clip_on=False)
            ax.text(0.08, y, short_name(d['names'][j]).split('_')[0] + rf': ${Pbar[j, k]:.2f}$', fontsize=6,
                    va='center', ha='left', transform=ax.transAxes)
        Nk = Pd[:, :, k].sum(1)
        has = Nk > 0                                          # draws with the peak (the global fit can lose one)
        neff = np.median(Nk[has] ** 2 / (Pd[has][:, :, k] ** 2).sum(1))
        frac = '' if has.all() else '\n' + rf'(peak in {has.mean():.0%} of draws)'.replace('%', r'\%')
        col[0].set_title((r'outside every feature' if name == ODD else rf'${fx[name]}\,\textrm{{M}}_\odot$ feature') + '\n'
                         + rf'$\sum_i P_{{ik}} = {np.median(Nk[has]):.1f}$, $N_{{\rm eff}} = {neff:.0f}${frac}',
                         fontsize=7, pad=3)
        ax.set_xlim(-0.5, max(len(mem), 10)); ax.set_ylim(0, 1.45); ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel(r'event (sorted by $P_{ik}$)', labelpad=1)
        # spins of the in-box samples
        ax = col[2]
        if contours:
            Wk = d['W']                                     # the full reweighted spin posterior (smooth for every P)
            for i in mem[::-1]:
                if i not in ex:
                    p = Pbar[i, k]
                    event_contour(ax, d, i, Wk, 'spin', colors=[pcol(p)], linewidths=0.3 + 0.6 * p,
                                  alpha=0.35 + 0.6 * p, zorder=1 + p)
            for j, ls in zip(ex, EXAMPLE_LS):
                event_contour(ax, d, j, Wk, 'spin', colors=['k'], linewidths=0.7, linestyles=[ls], zorder=5)
        for i in ([] if contours else mem):
            inn = inbox[:, i, k]
            ax.scatter(S['chi_eff'][inn, i], S['chi_p'][inn, i], s=0.4, color=c, lw=0, alpha=0.2, rasterized=True)
        w = inbox[:, :, k].astype(float)                                          # the in-box (kernel-weighted) samples
        me, mp = (S['chi_eff'] * w).sum() / w.sum(), (S['chi_p'] * w).sum() / w.sum()
        ax.plot(me, mp, '+', color='k', ms=6, mew=1.0)
        ax.text(0.97, 0.95, rf'$\langle\chi_\mathrm{{p}}\rangle = {mp:.2f}$', transform=ax.transAxes, ha='right',
                va='top', fontsize=7)
        ax.set_xlim(-0.6, 0.8); ax.set_ylim(0, 1)
        ax.set_xlabel(r'$\chi_\mathrm{eff}$', labelpad=1)
    for ax in axes[1:, 1:].flat:                    # the top row keeps its labels: the q ranges differ
        ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel(r'$q$'); axes[1, 0].set_ylabel(r'$P_{ik}$'); axes[2, 0].set_ylabel(r'$\chi_\mathrm{p}$')
    fig.text(0.99, 0.995, f'population-reweighted ({label})', ha='right', va='top', fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.subplots_adjust(hspace=0.42, wspace=0.14)
    if contours:
        fig.subplots_adjust(right=0.91)
        top, bot = axes[0, -1].get_position(), axes[-1, -1].get_position()
        cax = fig.add_axes([0.925, bot.y0, 0.012, top.y1 - bot.y0])
        fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0., 1.), cmap), cax=cax,
                     label=r'membership probability $P_{ik}$')
    return fig


CHI_F = 0.69                                       # 2G primary spin (remnant of a near-equal-mass 1G merger)
ARC_MIN_P = 0.5                                    # arc_figure: members with box P above this get a chi_1 interval
ARC_MAX_SHOWN = 25                                 # ... at most this many (the narrowest PE intervals)
ARC_INFORMATIVE = 0.4                              # PE chi_1 90% interval narrower than this: informative
ARC_BAND = (0.55, 0.85)                            # shaded band around CHI_F


def implied_chi1(d):
    """The primary spin magnitude implied by (chi_eff, chi_p, q) for a nonspinning secondary,
    chi_1 = sqrt[((1 + q) chi_eff)^2 + chi_p^2] (exact then: chi_eff = chi_1 cos(t) / (1 + q), chi_p = chi_1 sin(t))."""
    return np.sqrt(((1 + d['mass_ratio']) * d['chi_eff']) ** 2 + d['chi_p'] ** 2)


def arc_figure(d, Pbar, label):
    """The 2G+1G spin test per feature (user, 2026-11-24). Columns: features by mass. Top: each member's reweighted
    90% contour in ((1 + q) chi_eff, chi_p), coloured by box membership (MEMBER_CMAP); an isotropic 2G primary of spin
    CHI_F with a nonspinning secondary lies on the arc of radius CHI_F (band: ARC_BAND). Bottom: the implied chi_1
    (implied_chi1) of the members with P > ARC_MIN_P, at most ARC_MAX_SHOWN of them (the narrowest PE intervals),
    ordered by reweighted median: PE 90% interval (grey, the data alone) and reweighted (colour; filled where CHI_F
    is inside it). Text: membership-weighted fractions of events consistent with CHI_F (90%), for the PE and the
    reweighted posteriors, and for the PE-informative members (PE interval < ARC_INFORMATIVE)."""
    import matplotlib
    import matplotlib.pyplot as plt
    from paper_figs import TWO_COL, feature_masses
    fx = feature_masses()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('member', plt.get_cmap(MEMBER_CMAP)(np.linspace(0.1, 0.95, 256)))
    d = dict(d, chi1=implied_chi1(d), xarc=(1 + d['mass_ratio']) * d['chi_eff'])
    rw = weighted_quantiles(d['chi1'], d['W'], [0.05, 0.5, 0.95])
    pe = weighted_quantiles(d['chi1'], d['W_pe'], [0.05, 0.5, 0.95])
    inside = lambda c: (c[:, 0] <= CHI_F) & (c[:, 2] >= CHI_F)
    informative = (pe[:, 2] - pe[:, 0]) < ARC_INFORMATIVE
    order = sorted(FEATURES, key=lambda f: FEATURES[f][0][0])
    fig, axes = plt.subplots(2, len(order), figsize=(TWO_COL, 5.6), gridspec_kw=dict(height_ratios=(0.75, 1.5)))
    tt = np.linspace(0, np.pi, 200)
    out = {}
    for col, name in zip(axes.T, order):
        k = list(FEATURES).index(name)
        P = Pbar[:, k]
        ax = col[0]
        ax.fill_between(np.concatenate([ARC_BAND[1] * np.cos(tt), ARC_BAND[0] * np.cos(tt[::-1])]),
                        np.concatenate([ARC_BAND[1] * np.sin(tt), ARC_BAND[0] * np.sin(tt[::-1])]), color='0.88',
                        lw=0, zorder=0)
        ax.plot(CHI_F * np.cos(tt), CHI_F * np.sin(tt), 'k--', lw=0.8, zorder=1)
        for i in np.argsort(P):
            if P[i] > 0.1:
                event_contour(ax, d, i, d['W'], 'arc', colors=[cmap(P[i])], linewidths=0.3 + 0.7 * P[i],
                              alpha=0.35 + 0.6 * P[i], zorder=2 + P[i])
        ax.set_xlim(-0.8, 1.0); ax.set_ylim(0, 1); ax.set_aspect('equal')
        ax.set_xlabel(r'$(1 + q)\,\chi_\mathrm{eff}$', labelpad=1)
        ax.set_title(rf'${fx[name]}\,\textrm{{M}}_\odot$ feature', fontsize=7, pad=3)
        ax = col[1]
        mem = np.where(P > ARC_MIN_P)[0]
        mem = mem[np.argsort(pe[mem, 2] - pe[mem, 0])][:ARC_MAX_SHOWN]                 # the most informative
        mem = mem[np.argsort(rw[mem, 1])]
        ok = inside(rw[mem])
        ax.axvspan(*ARC_BAND, color='0.88', lw=0, zorder=0); ax.axvline(CHI_F, color='k', ls='--', lw=0.8)
        for yy, (i, good) in enumerate(zip(mem, ok)):
            c = cmap(P[i])
            ax.plot([pe[i, 0], pe[i, 2]], [yy + 0.25, yy + 0.25], color='0.6', lw=0.7)
            ax.plot(pe[i, 1], yy + 0.25, '|', color='0.45', ms=3.5, mew=0.7)
            ax.plot([rw[i, 0], rw[i, 2]], [yy, yy], color=c, lw=1.1)
            ax.plot(rw[i, 1], yy, 'o', ms=3.2, mfc=c if good else 'w', mec=c, mew=0.8)
            ax.text(1.01, yy, short_name(d['names'][i]).split('_')[0][2:], fontsize=4.5, va='center', ha='left',
                    color='k' if good else '0.55', transform=ax.get_yaxis_transform())
        ax.set_xlim(0, 1.05); ax.set_ylim(-0.8, max(len(mem), 1)); ax.set_yticks([])
        ax.set_xlabel(r'implied $\chi_1$', labelpad=1)
        w = P / P.sum()
        f_pe, f_rw = (w * inside(pe)).sum(), (w * inside(rw)).sum()
        n_inf = (P * informative).sum()
        f_inf = (P * informative * inside(pe)).sum() / max(n_inf, 1e-9)
        out[name] = dict(N=P.sum(), f_pe=f_pe, f_rw=f_rw, n_inf=n_inf, f_inf=f_inf)
        txt = (rf'consistent with ${CHI_F:g}$:' + '\n' + rf'PE {f_pe:.0%}, reweighted {f_rw:.0%}' + '\n'
               + rf'PE-informative: {f_inf:.0%} of {n_inf:.1f}').replace('%', r'\%')
        ax.text(0.02, 1.01, txt, transform=ax.transAxes, fontsize=5.5, va='bottom', ha='left')
    axes[0, 0].set_ylabel(r'$\chi_\mathrm{p}$')
    for ax in axes[0, 1:]:
        ax.tick_params(labelleft=False)
    axes[1, 0].set_ylabel(rf'members ($P_{{ik}} > {ARC_MIN_P:g}$)')
    fig.text(0.5, 0.995, rf'dashed: $\chi_1 = {CHI_F:g}$ (2G primary, nonspinning secondary); contours and coloured bars: '
             rf'population-reweighted ({label}); grey: PE', ha='center', va='top', fontsize=6)
    fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.subplots_adjust(hspace=0.32, wspace=0.3)
    return fig, out


# ---------------------------------------------------------- chi_p against its prior conditioned on (chi_eff, q)
A_MAX = 0.99                                       # PE prior: isotropic spins, magnitudes uniform on [0, A_MAX]
COND_Q_EDGES = np.linspace(0.05, 1., 39)           # library q bins
COND_N = 400000                                    # library spin draws per q bin
CHIP_BINS = np.linspace(0., 1., 41)


def chip_library(seed=0, amax=A_MAX, q_edges=COND_Q_EDGES, n=COND_N):
    """Per q bin of q_edges: (chi_eff, chi_p) of n isotropic, uniform-magnitude (on [0, amax]) spin draws at the bin
    centre, sorted by chi_eff, so p(chi_p | chi_eff, q) under the PE prior is a window in chi_eff."""
    rng = np.random.default_rng(seed)
    lib = []
    for q in 0.5 * (q_edges[1:] + q_edges[:-1]):
        a1, a2 = rng.uniform(0, amax, (2, n))
        c1, c2 = rng.uniform(-1, 1, (2, n))
        ce = (a1 * c1 + q * a2 * c2) / (1 + q)
        cp = np.maximum(a1 * np.sqrt(1 - c1 ** 2), (3 + 4 * q) / (4 + 3 * q) * q * a2 * np.sqrt(1 - c2 ** 2))
        o = np.argsort(ce)
        lib.append((ce[o], cp[o]))
    return lib


def cond_prior_chip(lib, chi_eff, q, n_per=20, width=0.01, seed=1):
    """Draws from pi(chi_p | chi_eff, q) under the PE prior, n_per for each (chi_eff, q) sample (Spinformation's
    conditioned prior, Plunkett+ 2026, marginalized to chi_p): library spins at the nearest q bin with chi_eff within
    +-width."""
    rng = np.random.default_rng(seed)
    k = np.clip(np.searchsorted(COND_Q_EDGES, q) - 1, 0, len(lib) - 1)
    out = []
    for kk, e in zip(k, chi_eff):
        ce, cp = lib[kk]
        lo, hi = np.searchsorted(ce, [e - width, e + width])
        if hi <= lo:
            continue
        out.append(cp[rng.integers(lo, hi, n_per)])
    return np.concatenate(out) if out else np.array([])


def event_chip(d, lib, i, n=5000, seed=2):
    """Event i: chi_p samples of the PE posterior, the reweighted posterior, and the conditional prior for each
    ((chi_eff, q) from the PE, and from the reweighted posterior), and KL(PE chi_p || conditional prior) in bits."""
    rng = np.random.default_rng(seed + i)
    out = {}
    for tag, w in (('pe', d['W_pe'][i]), ('rw', d['W'][i])):
        j = rng.choice(len(w), n, p=w / w.sum())
        out[tag] = d['chi_p'][i, j]
        out[tag + '_prior'] = cond_prior_chip(lib, d['chi_eff'][i, j], d['mass_ratio'][i, j], seed=seed + i)
    h = lambda x: np.histogram(x, CHIP_BINS)[0] + 0.5
    p, r = h(out['pe']), h(out['pe_prior'])
    p, r = p / p.sum(), r / r.sum()
    out['kl'] = float(np.sum(p * np.log2(p / r)))
    return out


SHOW_BITS = False   # per-event chi_p information in bits on the SM figures: off (user, 2026-12-02, not discussed in the paper)
# Spinformation (Plunkett, Heinzel, Wolfe, Gerosa & Vitale 2026, arXiv:2610.18973), Table 1: KL_p, KL_eff [bits] of
# the GWTC-5 BBHs with KL_p > 0.25 (component-spin information beyond (chi_eff, chi_p) and beyond chi_eff alone), plus
# GW250114 from their text (KL_p = 0.08, ~2.2 bits beyond chi_eff). By the chain rule, KL_eff - KL_p ~ the information
# carried by chi_p. Per-event values for the other events are not released; the table selects on KL_p, so events whose
# extra information is all in chi_p (KL_eff > 0.25, KL_p < 0.25) are missing apart from GW250114.
SPINFORMATION = {'GW231123_135430': (2.28, 3.85), 'GW241011_233834': (1.62, 2.69), 'GW191109_010717': (0.97, 1.29),
                 'GW190517_055101': (0.59, 1.07), 'GW240920_124024': (0.53, 0.76), 'GW190412_053044': (0.37, 1.52),
                 'GW191204_171526': (0.31, 0.40), 'GW230814_230901': (0.27, 1.12), 'GW231226_101520': (0.27, 0.48),
                 'GW241225_042553': (0.26, 0.33), 'GW250114_082203': (0.08, 2.2)}
CHIP_MIN_P = 0.3                                   # chip_figure: an event's feature is its most probable one above this


def chip_figure(d, Pbar, label, lib=None):
    """Population-reweighted against PE chi_p for the Spinformation events (user, 2026-11-24), grouped by feature
    (most probable box membership above CHIP_MIN_P; else 'outside every feature'), in mass order: per event, the chi_p
    prior conditioned on its PE (chi_eff, q) (grey, filled; isotropic spins, magnitudes uniform: what chi_p would be with
    no information beyond chi_eff, Spinformation's reference), the PE posterior (black) and the reweighted posterior
    (feature colour), annotated with Spinformation's KL_eff - KL_p (and KL_eff, KL_p), and the chi_p a 2G primary of
    spin CHI_F would have at the event's median (chi_eff, q) (dotted, where defined)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from paper_figs import LEG, TWO_COL, feature_masses
    fx = feature_masses()
    lib = lib or chip_library()
    names = [str(n) for n in d['names']]
    order = sorted(FEATURES, key=lambda f: FEATURES[f][0][0])
    picks = []
    for ev, (klp, kle) in SPINFORMATION.items():
        i = [j for j, n in enumerate(names) if ev in n][0]
        k = int(np.argmax(Pbar[i]))
        f = list(FEATURES)[k] if Pbar[i, k] > CHIP_MIN_P else ODD
        picks.append(((order + [ODD]).index(f), -(kle - klp), f, i, klp, kle))
    picks.sort()
    ncol = 3
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TWO_COL, 1.3 * nrow + 0.45), sharex=True)
    axes = axes.ravel()
    for ax, (_, _, f, i, klp, kle) in zip(axes, picks):
        c = ODD_COLOUR if f == ODD else FEATURE_COLOURS[f]
        o = event_chip(d, lib, i)
        ax.hist(o['pe_prior'], CHIP_BINS, density=True, color='0.85', lw=0)
        ax.hist(o['pe'], CHIP_BINS, density=True, histtype='step', color='k', lw=1.0)
        ax.hist(o['rw'], CHIP_BINS, density=True, histtype='step', color=c, lw=1.3)
        ce = weighted_quantiles(d['chi_eff'][i:i + 1], d['W_pe'][i:i + 1], [0.5])[0, 0]
        qq = weighted_quantiles(d['mass_ratio'][i:i + 1], d['W_pe'][i:i + 1], [0.5])[0, 0]
        x2 = CHI_F ** 2 - ((1 + qq) * ce) ** 2
        if x2 > 0:
            ax.axvline(np.sqrt(x2), color='k', ls=':', lw=0.8)
        where = 'outside every feature' if f == ODD else rf'${fx[f]}\,\textrm{{M}}_\odot$, $P = {Pbar[i, list(FEATURES).index(f)]:.2f}$'
        ax.text(0.97, 0.95, short_name(d['names'][i]) + '\n' + where + '\n'
                + rf'$\chi_\mathrm{{p}}$: {kle - klp:.2f} bits ({kle:.2f} $-$ {klp:.2f})' + '\n'
                + rf'$\chi_\mathrm{{eff}} = {ce:.2f}$, $q = {qq:.2f}$', transform=ax.transAxes, ha='right', va='top',
                fontsize=5.3, bbox=dict(fc='w', ec='none', alpha=0.8, pad=1), zorder=10)
        ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    for ax in axes[len(picks):]:
        ax.axis('off')
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel(r'$\chi_\mathrm{p}$')
    for j in range(max(0, len(picks) - ncol), len(picks)):
        axes[j].tick_params(labelbottom=True)
        axes[j].set_xlabel(r'$\chi_\mathrm{p}$')
    h = [Patch(color='0.85'), Line2D([], [], color='k'), Line2D([], [], color='0.4', lw=1.3),
         Line2D([], [], color='k', ls=':')]
    fig.legend(h, [r'prior given $(\chi_\mathrm{eff}, q)$', 'PE', f'reweighted ({label}; feature colour)',
                   rf'2G primary, $\chi_1 = {CHI_F:g}$'], loc='upper center', ncol=4, **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight())); fig.subplots_adjust(hspace=0.12, wspace=0.05)
    return fig


CONTOUR_GRIDS = {'arc': (('xarc', np.linspace(-1.2, 1.2, 97), False), ('chi_p', np.linspace(0., 1., 51), False)),
                 'mass': (('mass_1', np.geomspace(3., 200., 121), True), ('mass_ratio', np.linspace(0., 1., 61), False)),
                 'spin': (('chi_eff', np.linspace(-1., 1., 101), False), ('chi_p', np.linspace(0., 1., 51), False))}
CRED = 0.9                                         # credible level of the per-event contours


def event_contour(ax, d, i, w, space, cred=CRED, **kw):
    """Event i's CRED credible contour (highest-density region of a weighted 2D histogram, smoothed by 1.2 bins with
    reflection at the edges) in ``space`` ('mass': (ln m1, q), 'spin': (chi_eff, chi_p))."""
    from scipy.ndimage import gaussian_filter
    (kx, ex, logx), (ky, ey, _) = CONTOUR_GRIDS[space]
    n = d['counts'][i]
    x, y, ww = d[kx][i, :n], d[ky][i, :n], w[i, :n]
    H, _, _ = np.histogram2d(np.log(x) if logx else x, y, [np.log(ex) if logx else ex, ey], weights=ww)
    H = gaussian_filter(H, 1.2, mode='reflect')
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    level = h[min(np.searchsorted(c, cred), len(h) - 1)]
    xc = 0.5 * (ex[1:] + ex[:-1]) if not logx else np.sqrt(ex[1:] * ex[:-1])
    ax.contour(xc, 0.5 * (ey[1:] + ey[:-1]), H.T, levels=[level], **kw)


def contour_figure(d, Pbar, label):
    """2 x 2: per-event CRED contours, PE (left) against population-reweighted (right), in (m1, q) (top) and
    (chi_eff, chi_p) (bottom); colour: the event's most probable feature, opacity growing with that probability
    (event_styles)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from paper_figs import LEG, TWO_COL, feature_masses
    fx = feature_masses()
    cols, alpha, pmax = event_styles(Pbar)
    fig, axes = plt.subplots(2, 2, figsize=(TWO_COL, 5.6), sharex='row', sharey='row')
    order = np.argsort(pmax)                                       # most probable members drawn last (on top)
    for row, space in zip(axes, ('mass', 'spin')):
        for ax, w, title in zip(row, (d['W_pe'], d['W']), ('PE', f'population-reweighted ({label})')):
            for i in order:
                event_contour(ax, d, i, w, space, colors=[cols[i]], linewidths=0.35 + 0.35 * pmax[i],
                              alpha=alpha[i])
    t = [5., 10., 20., 30., 50., 100.]
    axes[0, 0].set_xscale('log'); axes[0, 0].set_xlim(5., 150.); axes[0, 0].set_ylim(0., 1.)
    axes[0, 0].set_xticks(t, [f'${v:g}$' for v in t]); axes[0, 0].minorticks_off()
    axes[1, 0].set_xlim(-0.6, 0.8); axes[1, 0].set_ylim(0., 1.)
    axes[1, 0].set_xticks([-0.4, -0.2, 0., 0.2, 0.4, 0.6])
    for ax in axes[0]:
        ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    for ax in axes[1]:
        ax.set_xlabel(r'$\chi_\mathrm{eff}$')
    axes[0, 0].set_ylabel(r'$q$'); axes[1, 0].set_ylabel(r'$\chi_\mathrm{p}$')
    h = [Line2D([], [], color=FEATURE_COLOURS[f], lw=0.8) for f in FEATURES] + [Line2D([], [], color='0.6', lw=0.6)]
    lab = [rf'${fx[f]}\,\textrm{{M}}_\odot$ feature' for f in FEATURES] + ['other events']
    fig.legend(h, lab, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.38 / fig.get_figheight())); fig.subplots_adjust(hspace=0.22, wspace=0.05)
    for ax, head in zip(axes[0], ('PE', f'population-reweighted ({label})')):
        pos = ax.get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), pos.y1 + 0.008, head, ha='center', va='bottom', fontsize=8)
    return fig


def gauss_kernel(d, run):
    """Membership by the fitted Gaussians of macros/global_fit.py (user, 2026-11-19): per draw n and feature k,
    K_nk(m1, q) = exp(-[(m1 - mu)^2 / sigma^2 + (q - mu_q)^2 / sigma_q^2] / 2), the draw's peak Gaussian scaled to 1 at
    its centre (no mixture weights: 1 at the centre, 0.61 at 1 sigma, 0.14 at 2 sigma; 0 in draws without the peak),
    at event i's reweighted sample for that draw (resample_index). Returns K (draws, events, features) and
    {feature: (draws, 4) mu, sigma, mu_q, sigma_q}."""
    g = np.load(os.path.join(REPO, 'results', 'post_processing', f'{run}_global_fit.npz'))
    cols = list(g['columns'])
    idx = d['resample_index']
    n = len(idx)
    assert len(g['P']) == n, (len(g['P']), n)
    ev = np.arange(idx.shape[1])
    m1, q = d['mass_1'][ev[None], idx], d['mass_ratio'][ev[None], idx]
    fits, K = {}, []
    for f in FEATURES:
        par = np.stack([g['P'][:, cols.index(f'{c}_{f}')] for c in ('mu', 'sigma', 'mu_q', 'sigma_q')], 1)
        fits[f] = par
        mu, sg, mq, sq = (par[:, j:j + 1] for j in range(4))
        z2 = ((m1 - mu) / sg) ** 2 + ((q - mq) / sq) ** 2
        K.append(np.nan_to_num(np.exp(-0.5 * z2), nan=0.))
    return np.stack(K, -1).astype(np.float32), fits


CHIP_ALWAYS = ('GW241011',)                        # chip_members_figure: shown even outside the top n (user, 2026-11-24)


def member_picks(d, Pbar, k, n):
    """The n most probable members of feature k (box P), then any CHIP_ALWAYS event not among them."""
    top = list(np.argsort(-Pbar[:, k])[:n])
    names = [str(x) for x in d['names']]
    return top + [i for e in CHIP_ALWAYS for i, x in enumerate(names) if e in x and i not in top]


def rank_note(Pbar, k, i, n):
    r = int(np.sum(Pbar[:, k] > Pbar[i, k])) + 1
    return f' (rank {r})' if r > n else ''


def chip_members_figure(d, Pbar, label, feature='20', n=10, lib=None, d_gauss=None):
    """chi_p of the n most probable members of a feature (box P; user, 2026-11-24), as chip_figure: PE (black),
    population-reweighted (feature colour), prior given the event's PE (chi_eff, q) (grey), and the chi_p of a 2G
    primary of spin CHI_F at the event's median (chi_eff, q) (dotted). Spinformation's KL_eff - KL_p where published.
    With ``d_gauss`` (the Gaussian model's load(); user, 2026-12-01, the SM version): PE (grey fill), reweighted with
    each model (feature colour; black), the isotropic 2G+1G expectation (chi_p = CHI_F sin(theta), dashed, behind),
    no conditional prior, and only the name and the box membership P (median and 90% over draws)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from paper_figs import LEG, TWO_COL, feature_masses
    fx = feature_masses()
    lib = lib or chip_library()
    k = list(FEATURES).index(feature)
    c = FEATURE_COLOURS[feature]
    top = member_picks(d, Pbar, k, n)
    ncol = 4
    nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TWO_COL, 1.35 * nrow + 0.45), sharex=True)
    for ax in axes.ravel()[len(top):]:
        ax.axis('off')
    if d_gauss is not None:
        import plot_style
        CF, CG = plot_style.MODEL_COLOURS['Flexible'], plot_style.MODEL_COLOURS['Gaussian']   # one colour per model (MM)
        NF, NG = plot_style.model_name('Flexible'), plot_style.model_name('Gaussian')
        # isotropic 2G primary, nonspinning secondary: chi_p = CHI_F sin(theta), cos(theta) uniform ->
        # p(chi_p) = chi_p / (CHI_F sqrt(CHI_F^2 - chi_p^2)) on [0, CHI_F), mean pi CHI_F / 4 (user, 2026-12-02)
        HIGHLIGHT = ('GW241011', 'GW241110')                # last, with heavier frames (user, 2026-12-02)
        hl = [next(j for j, x in enumerate(d['names']) if h in str(x)) for h in HIGHLIGHT]
        top = [j for j in top if j not in hl] + hl
        xg = np.linspace(0, CHI_F, 2000, endpoint=False)
        pg = xg / (CHI_F * np.sqrt(CHI_F ** 2 - xg ** 2))
        xg = np.concatenate([xg, [CHI_F, CHI_F, 1.]])       # the edge at chi_p = CHI_F, where the density drops to 0
        pg = np.concatenate([pg, [1e6, 0., 0.]])
        rng = np.random.default_rng(3)
        for ax, i in zip(axes.ravel(), top):
            pe = d['chi_p'][i, rng.choice(d['W_pe'].shape[1], 5000, p=d['W_pe'][i] / d['W_pe'][i].sum())]
            rf = d['chi_p'][i, rng.choice(d['W'].shape[1], 5000, p=d['W'][i] / d['W'][i].sum())]
            rg = d_gauss['chi_p'][i, rng.choice(d_gauss['W'].shape[1], 5000, p=d_gauss['W'][i] / d_gauss['W'][i].sum())]
            ax.axvline(np.pi * CHI_F / 4, color='0.35', ls='--', lw=0.8, zorder=1)     # the 2G+1G mean only (user, 2026-12-02)
            top_y = max(ax.hist(x, CHIP_BINS, density=True, zorder=z, **kw)[0].max() for x, z, kw in (
                (pe, 0.5, dict(color='0.8', lw=0)), (rf, 3, dict(histtype='step', color=CF, lw=1.2)),
                (rg, 4, dict(histtype='step', color=CG, lw=1.0))))
            lo, md, hi = np.percentile(d['P_box'][:, i, k], [5, 50, 95])
            ax.set_title(short_name(d['names'][i]).replace('_', r'\_') + ', '
                         + rf'$P = {md:.2f}^{{+{hi - md:.2f}}}_{{-{md - lo:.2f}}}$', fontsize=6.5, pad=5)
            ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, 1.25 * top_y)     # the 2G spike is clipped
            if i in hl:
                for sp in ax.spines.values():
                    sp.set_linewidth(1.6); sp.set_color('k')
            ax.set_xticks([0.25, 0.5, 0.75])
        for j in range(max(0, len(top) - ncol), len(top)):
            axes.ravel()[j].tick_params(labelbottom=True)
            axes.ravel()[j].set_xlabel(r'$\chi_\mathrm{p}$')
        h = [Patch(color='0.8'), Line2D([], [], color=CF, lw=1.2), Line2D([], [], color=CG, lw=1.0),
             Line2D([], [], color='0.35', ls='--', lw=0.8)]
        fig.legend(h, ['PE', f'reweighted ({NF})', f'reweighted ({NG})',
                       rf'2G+1G mean, isotropic, $\chi_1 = {CHI_F:g}$'], loc='upper center', ncol=4, **LEG)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight())); fig.subplots_adjust(hspace=0.45, wspace=0.05)
        return fig
    for ax, i in zip(axes.ravel(), top):
        o = event_chip(d, lib, i)
        ax.hist(o['pe_prior'], CHIP_BINS, density=True, color='0.85', lw=0)
        ax.hist(o['pe'], CHIP_BINS, density=True, histtype='step', color='k', lw=1.0)
        ax.hist(o['rw'], CHIP_BINS, density=True, histtype='step', color=c, lw=1.3)
        ce = weighted_quantiles(d['chi_eff'][i:i + 1], d['W_pe'][i:i + 1], [0.5])[0, 0]
        qq = weighted_quantiles(d['mass_ratio'][i:i + 1], d['W_pe'][i:i + 1], [0.5])[0, 0]
        x2 = CHI_F ** 2 - ((1 + qq) * ce) ** 2
        if x2 > 0:
            ax.axvline(np.sqrt(x2), color='k', ls=':', lw=0.8)
        name = short_name(d['names'][i])
        kl = next((f'\n{v[1] - v[0]:.2f} bits' for e, v in SPINFORMATION.items() if e in str(d['names'][i])), '') if SHOW_BITS else ''
        ax.text(0.97, 0.95, name.split('_')[0] + '\n' + rf'$P = {Pbar[i, k]:.2f}$' + rank_note(Pbar, k, i, n) + '\n'
                + rf'$\chi_\mathrm{{eff}} = {ce:.2f}$' + '\n' + rf'$q = {qq:.2f}$' + kl, transform=ax.transAxes,
                ha='right', va='top', fontsize=5.3, bbox=dict(fc='w', ec='none', alpha=0.8, pad=1), zorder=10)
        ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
        ax.set_xticks([0.25, 0.5, 0.75])
    for j in range(max(0, len(top) - ncol), len(top)):
        axes.ravel()[j].tick_params(labelbottom=True)
        axes.ravel()[j].set_xlabel(r'$\chi_\mathrm{p}$')
    h = [Patch(color='0.85'), Line2D([], [], color='k'), Line2D([], [], color=c, lw=1.3), Line2D([], [], color='k', ls=':')]
    fig.legend(h, [r'prior given $(\chi_\mathrm{eff}, q)$', 'PE', f'reweighted ({label})',
                   rf'2G primary, $\chi_1 = {CHI_F:g}$'], loc='upper center', ncol=4, **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight())); fig.subplots_adjust(hspace=0.1, wspace=0.05)
    return fig


def chip_features_figure(d, Pbar, label, n=3, lib=None, d_gauss=None):
    """chi_p of the n most probable members (box P) of each feature (user, 2026-11-30; SM Fig. chip events), one row per
    feature in mass order, panels as chip_members_figure: PE (black), population-reweighted (feature colour), prior given
    the event's PE (chi_eff, q) (grey), the chi_p of a 2G primary of spin CHI_F at the PE medians (dotted), and
    Spinformation's KL_eff - KL_p where published. With ``d_gauss``, the SM style of chip_members_figure (user,
    2026-12-03): PE (grey fill, behind), reweighted with each model (feature colour; black), the 2G+1G mean chi_p
    (dashed), no conditional prior, the name and box membership P (median and 90%) as panel titles, feature per row."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from paper_figs import LEG, TWO_COL, feature_masses
    fx = feature_masses()
    lib = lib or chip_library()
    order = sorted(FEATURES, key=lambda f: FEATURES[f][0][0])
    if d_gauss is not None:
        import plot_style
        CF, CG = plot_style.MODEL_COLOURS['Flexible'], plot_style.MODEL_COLOURS['Gaussian']   # one colour per model (MM)
        NF, NG = plot_style.model_name('Flexible'), plot_style.model_name('Gaussian')
        fig, axes = plt.subplots(len(order), n, figsize=(TWO_COL, 1.35 * len(order) + 0.45), sharex=True)
        rng = np.random.default_rng(3)
        for row, f in zip(axes, order):
            k = list(FEATURES).index(f)
            c = FEATURE_COLOURS[f]
            for j, (ax, i) in enumerate(zip(row, np.argsort(-Pbar[:, k])[:n])):
                pe = d['chi_p'][i, rng.choice(d['W_pe'].shape[1], 5000, p=d['W_pe'][i] / d['W_pe'][i].sum())]
                rf = d['chi_p'][i, rng.choice(d['W'].shape[1], 5000, p=d['W'][i] / d['W'][i].sum())]
                rg = d_gauss['chi_p'][i, rng.choice(d_gauss['W'].shape[1], 5000,
                                                    p=d_gauss['W'][i] / d_gauss['W'][i].sum())]
                ax.axvline(np.pi * CHI_F / 4, color='0.35', ls='--', lw=0.8, zorder=1)
                top_y = max(ax.hist(x, CHIP_BINS, density=True, zorder=z, **kw)[0].max() for x, z, kw in (
                    (pe, 0.5, dict(color='0.8', lw=0)), (rf, 3, dict(histtype='step', color=CF, lw=1.2)),
                    (rg, 4, dict(histtype='step', color=CG, lw=1.0))))
                lo, md, hi = np.percentile(d['P_box'][:, i, k], [5, 50, 95])
                ax.set_title(short_name(d['names'][i]).replace('_', r'\_') + ', '
                             + rf'$P = {md:.2f}^{{+{hi - md:.2f}}}_{{-{md - lo:.2f}}}$', fontsize=6.5, pad=5)
                ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, 1.25 * top_y)
                ax.set_xticks([0.25, 0.5, 0.75])
                if j == 0:
                    ax.set_ylabel(rf'${fx[f]}\,\textrm{{M}}_\odot$')
        for ax in axes[-1]:
            ax.set_xlabel(r'$\chi_\mathrm{p}$')
        h = [Patch(color='0.8'), Line2D([], [], color=CF, lw=1.2), Line2D([], [], color=CG, lw=1.0),
             Line2D([], [], color='0.35', ls='--', lw=0.8)]
        fig.legend(h, ['PE', f'reweighted ({NF})', f'reweighted ({NG})',
                       rf'2G+1G mean, isotropic, $\chi_1 = {CHI_F:g}$'], loc='upper center', ncol=4, **LEG)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight())); fig.subplots_adjust(hspace=0.45, wspace=0.05)
        return fig
    fig, axes = plt.subplots(len(order), n, figsize=(TWO_COL, 1.25 * len(order) + 0.45), sharex=True)
    for row, f in zip(axes, order):
        k = list(FEATURES).index(f)
        c = FEATURE_COLOURS[f]
        for ax, i in zip(row, np.argsort(-Pbar[:, k])[:n]):
            o = event_chip(d, lib, i)
            ax.hist(o['pe_prior'], CHIP_BINS, density=True, color='0.85', lw=0)
            ax.hist(o['pe'], CHIP_BINS, density=True, histtype='step', color='k', lw=1.0)
            ax.hist(o['rw'], CHIP_BINS, density=True, histtype='step', color=c, lw=1.3)
            ce = weighted_quantiles(d['chi_eff'][i:i + 1], d['W_pe'][i:i + 1], [0.5])[0, 0]
            qq = weighted_quantiles(d['mass_ratio'][i:i + 1], d['W_pe'][i:i + 1], [0.5])[0, 0]
            x2 = CHI_F ** 2 - ((1 + qq) * ce) ** 2
            if x2 > 0:
                ax.axvline(np.sqrt(x2), color='k', ls=':', lw=0.8)
            kl = next((f', {v[1] - v[0]:.2f} bits' for e, v in SPINFORMATION.items() if e in str(d['names'][i])), '') if SHOW_BITS else ''
            ax.text(0.97, 0.95, short_name(d['names'][i]) + '\n'
                    + rf'${fx[f]}\,\textrm{{M}}_\odot$, $P = {Pbar[i, k]:.2f}$' + kl + '\n'
                    + rf'$\chi_\mathrm{{eff}} = {ce:.2f}$, $q = {qq:.2f}$', transform=ax.transAxes, ha='right',
                    va='top', fontsize=5.3, bbox=dict(fc='w', ec='none', alpha=0.8, pad=1), zorder=10)
            ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
            ax.set_xticks([0.25, 0.5, 0.75])
    for ax in axes[-1]:
        ax.set_xlabel(r'$\chi_\mathrm{p}$')
    h = [Patch(color='0.85'), Line2D([], [], color='k'), Line2D([], [], color='0.4', lw=1.3),
         Line2D([], [], color='k', ls=':')]
    fig.legend(h, [r'prior given $(\chi_\mathrm{eff}, q)$', 'PE', f'reweighted ({label}; feature colour)',
                   rf'2G primary, $\chi_1 = {CHI_F:g}$'], loc='upper center', ncol=4, **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight())); fig.subplots_adjust(hspace=0.1, wspace=0.05)
    return fig


def chip_members_2d_figure(d, Pbar, label, feature='20', n=10):
    """(chi_eff, chi_p) of the member_picks events (user, 2026-11-24): 50% and 90% contours of the PE (black) and the
    population-reweighted posterior (feature colour), and the arc a 2G primary of spin CHI_F with a nonspinning
    secondary traces over isotropic orientations, chi_p = sqrt(CHI_F^2 - ((1 + q) chi_eff)^2), at the event's PE median q
    (dashed)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from paper_figs import LEG, TWO_COL
    k = list(FEATURES).index(feature)
    c = FEATURE_COLOURS[feature]
    top = member_picks(d, Pbar, k, n)
    ncol = 4
    nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TWO_COL, 1.6 * nrow + 0.45), sharex=True, sharey=True)
    for ax in axes.ravel()[len(top):]:
        ax.axis('off')
    for ax, i in zip(axes.ravel(), top):
        for w, col, lw in ((d['W_pe'], 'k', 0.9), (d['W'], c, 1.2)):
            for cred in (0.5, 0.9):
                event_contour(ax, d, i, w, 'spin', cred=cred, colors=[col], linewidths=lw if cred == 0.9 else 0.6 * lw)
        qq = weighted_quantiles(d['mass_ratio'][i:i + 1], d['W_pe'][i:i + 1], [0.5])[0, 0]
        ce = np.linspace(-CHI_F, CHI_F, 400) / (1 + qq)
        ax.plot(ce, np.sqrt(np.maximum(CHI_F ** 2 - ((1 + qq) * ce) ** 2, 0)), 'k--', lw=0.7)
        name = short_name(d['names'][i])
        kl = next((f'\n{v[1] - v[0]:.2f} bits' for e, v in SPINFORMATION.items() if e in str(d['names'][i])), '') if SHOW_BITS else ''
        ax.text(0.03, 0.95, name.split('_')[0] + '\n' + rf'$P = {Pbar[i, k]:.2f}$' + rank_note(Pbar, k, i, n) + '\n'
                + rf'$q = {qq:.2f}$' + kl, transform=ax.transAxes, ha='left', va='top', fontsize=5.3,
                bbox=dict(fc='w', ec='none', alpha=0.8, pad=1), zorder=10)
        ax.set_xlim(-0.6, 0.6); ax.set_ylim(0, 1)
        ax.set_xticks([-0.4, 0., 0.4]); ax.set_yticks([0.25, 0.5, 0.75])
    for j in range(max(0, len(top) - ncol), len(top)):
        axes.ravel()[j].tick_params(labelbottom=True)
        axes.ravel()[j].set_xlabel(r'$\chi_\mathrm{eff}$')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\chi_\mathrm{p}$')
    h = [Line2D([], [], color='k'), Line2D([], [], color=c, lw=1.2), Line2D([], [], color='k', ls='--', lw=0.7)]
    fig.legend(h, ['PE', f'reweighted ({label})', rf'2G primary, $\chi_1 = {CHI_F:g}$, isotropic'],
               loc='upper center', ncol=3, **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight())); fig.subplots_adjust(hspace=0.08, wspace=0.05)
    return fig


def chip(runs):
    """chip_figure -> plots/reweighted_chip_informative{,_gaussian}.pdf."""
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plot_style
    from paper_figs import SMALL_RC
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    lib = chip_library()
    for run in runs:
        d = load(run)
        Pbar = box_membership(d)                            # the (m1, q) boxes, not the counts' m1 ranges
        sfx = '' if run == 'ppc_gwtc5_k10' else '_gaussian'
        plot_style.save(chip_figure(d, Pbar, MODEL_LABELS[run], lib), f'reweighted_chip_informative{sfx}')
        plot_style.save(chip_members_figure(d, Pbar, MODEL_LABELS[run], lib=lib), f'reweighted_chip_members20{sfx}')
        plot_style.save(chip_members_2d_figure(d, Pbar, MODEL_LABELS[run]), f'reweighted_spin_members20{sfx}')
        plot_style.save(chip_features_figure(d, Pbar, MODEL_LABELS[run], lib=lib), f'reweighted_chip_features{sfx}')
        if run == 'ppc_gwtc5_k10' and 'ppc_gwtc5_k100_gauss' in RUNS:       # the SM figures: both models (user, 2026-12-01)
            dg = load('ppc_gwtc5_k100_gauss')
            plot_style.save(chip_members_figure(d, Pbar, MODEL_LABELS[run], n=11, lib=lib, d_gauss=dg),   # fills 4 x 3
                            'reweighted_chip_members20_models')
            plot_style.save(chip_features_figure(d, Pbar, MODEL_LABELS[run], lib=lib, d_gauss=dg),
                            'reweighted_chip_features_models')


def arc(runs):
    """Only arc_figure -> plots/reweighted_spin_arc{,_gaussian}.pdf, and the per-feature fractions printed."""
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plot_style
    from paper_figs import SMALL_RC
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    for run in runs:
        d = load(run)
        _, Pbar, _ = counts_table(d)
        fig, out = arc_figure(d, Pbar, MODEL_LABELS[run])
        for name, o in out.items():
            print(f'{run} {name:>2} Msun: sum P {o["N"]:.1f}; consistent with chi_1 = {CHI_F} (90%): PE {o["f_pe"]:.2f}, '
                  f'reweighted {o["f_rw"]:.2f}; PE-informative {o["n_inf"]:.1f} events, of which consistent {o["f_inf"]:.2f}')
        sfx = '' if run == 'ppc_gwtc5_k10' else '_gaussian'
        plot_style.save(fig, f'reweighted_spin_arc{sfx}')


def membership(runs):
    """Only membership_figure -> plots/reweighted_membership{,_gaussian}.pdf."""
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plot_style
    from paper_figs import SMALL_RC
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    for run in runs:
        d = load(run)
        _, Pbar, _ = counts_table(d)
        sfx = '' if run == 'ppc_gwtc5_k10' else '_gaussian'
        plot_style.save(membership_figure(d, Pbar, MODEL_LABELS[run]), f'reweighted_membership{sfx}')
        plot_style.save(membership_figure(d, Pbar, MODEL_LABELS[run], contours=True),
                        f'reweighted_membership_contours{sfx}')
        if os.path.exists(os.path.join(REPO, 'results', 'post_processing', f'{run}_global_fit.npz')):
            try:
                K, fits = gauss_kernel(d, run)
            except AssertionError as e:
                print(f'{run}: global fit does not cover every draw {e}; no Gaussian-membership figure')
                continue
            plot_style.save(membership_figure(d, Pbar, MODEL_LABELS[run], contours=True, kernel=K, fits=fits),
                            f'reweighted_membership_gauss{sfx}')


def report(runs):
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plot_style
    from paper_figs import SMALL_RC
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    tables = {}
    for run in runs:
        d = load(run)
        tab, Pbar, Ppe = counts_table(d)
        tables[run] = tab
        ne = d['neff']
        print(f'{run}: {d["P_feature"].shape[0]} draws; reweighted Neff per event per draw: median '
              f'{np.median(ne):.0f}, min over events of the median {np.median(ne, 0).min():.0f} '
              f'({d["names"][np.argmin(np.median(ne, 0))]})')
        for name, t in tab.items():
            lo, med, hi = t['N']
            print(f'  {name:>2} Msun feature {FEATURES[name][:2]}: reweighted N = {med:.1f} ({lo:.1f}-{hi:.1f}), '
                  f'Neff {t["neff"][1]:.1f} ({t["neff"][0]:.1f}-{t["neff"][2]:.1f}), membership scatter '
                  f'+-{t["scatter"]:.1f}; PE N = {t["N_pe"]:.1f}, Neff {t["neff_pe"]:.1f}')
            for p, ppe, nm in t['top'][:12]:
                if p < 0.1:
                    break
                print(f'      {nm:<40} P_rw {p:.2f}  P_pe {ppe:.2f}')
        sfx = '' if run == 'ppc_gwtc5_k10' else '_gaussian'
        lab = MODEL_LABELS[run]
        plot_style.save(shift_figure(d, Pbar, lab), f'reweighted_vs_pe{sfx}')
        plot_style.save(stacked_figure(d, lab), f'reweighted_vs_pe_stacked{sfx}')
        plot_style.save(features_figure(d, Pbar, lab), f'reweighted_vs_pe_features{sfx}')
        plot_style.save(contour_figure(d, Pbar, lab), f'reweighted_vs_pe_contours{sfx}')
        plot_style.save(membership_figure(d, Pbar, lab), f'reweighted_membership{sfx}')
        plot_style.save(membership_figure(d, Pbar, lab, contours=True), f'reweighted_membership_contours{sfx}')
    write_tex(tables)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('compute', 'report', 'membership', 'arc', 'chip'))
    ap.add_argument('runs', nargs='*', default=list(RUNS))
    ap.add_argument('--n', type=int, default=None, help='compute: first N draws only (a test; written to --out)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.what == 'compute':
        for run in a.runs:
            compute(run, n_max=a.n, path=a.out)
    elif a.what == 'chip':
        chip(a.runs)
    elif a.what == 'arc':
        arc(a.runs)
    elif a.what == 'membership':
        membership(a.runs)
    else:
        report(a.runs)
