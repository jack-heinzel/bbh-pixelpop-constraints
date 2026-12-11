"""Variance-cut comparison for the Supplemental Material (user, 2026-12-01: why no cut at sigma^2_lnL < 1, which
Heinzel & Vitale show is stronger than necessary): the baseline runs (event Neff floor 100, no variance cut) against
the soft cuts sigma^2_lnL < 4 and < 1, per spin model, and the convergence / Monte Carlo summary of the baseline runs.

    python macros/cut_compare.py     (login node: pinned, texlive loaded; a few minutes, one run in memory at a time)
        -> plots/likelihood_cuts_compare.pdf   rows: spin models; columns: p(m1 | 0.8 < q < 1), p(m1 | 0.3 < q < 0.65), sigma_chieff(m1)
                                               (q-averaged), sigma_chieff(q) (m1-averaged); core |chi_eff| < 0.8;
                                               baseline 90% band + median, cuts unfilled 90%
           macros/cut_compare.tex, draft/macros/cut_compare.tex
                                               \\cut{Base,VarFour,VarOne}{Var,LnL,SdQLo,SdQHi,Prob}{Flex,Gauss}
           macros/convergence.tex, draft/macros/convergence.tex
                                               \\conv<Quantity>{Rhat,Ess,Syst}{Flex,Gauss}: split R-hat (max over the
                                               chains' components), bulk ESS (numpyro), sigma_syst / sigma_stat
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'notebooks')); sys.path.insert(0, HERE)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import glob
import gc

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_style
import analysis as A
from paper_figs import (GRID, LEG, SMALL_RC, TWO_COL, ext, m1_averaged_moments, m1_axis, mx, q5, vis)

MODELS = {'Flex': ('ppc_gwtc5_k10', r'\textsc{Flexible}'), 'Gauss': ('ppc_gwtc5_k100_gauss', r'\textsc{Gaussian}')}
CUTS = (('Base', '', r'baseline ($N_{\mathrm{eff}, i} \geq 100$, no variance cut)', 'C0'),
        ('VarFour', '_varcut4', r'$\sigma^2_{\ln\mathcal{L}} < 4$', 'C1'),
        ('VarOne', '_varcut1', r'$\sigma^2_{\ln\mathcal{L}} < 1$', 'C3'))
EXTRA = (('NeffFifty', '_neff50'), ('NeffThirty', '_neff30'))   # per-event N_eff thresholds: numbers only
Q_LO = (0.3, 0.65)
Q_HI = (0.8, 1.0)
QX = np.concatenate([[A.q_edges[0]], A.q_c, [A.q_edges[-1]]])   # q-bin centres extended to the edges: lines, not steps (MM, 2026-12-09)


def chains(run, key):
    """(chains, draws, ...) of a sampled site, equal lengths."""
    files = sorted(glob.glob(os.path.join(REPO, 'results', run, 'chain_*_samples.h5')))
    xs = [h5py.File(f, 'r')[key][:] for f in files]
    n = min(len(x) for x in xs)
    return np.stack([x[:n] for x in xs])


def summaries(run):
    r = A.load_light(run)
    pm = A.p_m1_given_q_range(r, Q_LO)
    sdm = A.q_averaged_moments(r, None, names=('chi_eff',), core=True)['chi_eff']['sd']
    sdq = m1_averaged_moments(r, True)['sd']
    iq = lambda q: int(np.argmin(abs(A.q_c - q)))
    out = dict(pm=q5(pm), pm_hi=q5(A.p_m1_given_q_range(r, Q_HI)), sdm=q5(sdm), sdq=q5(sdq), sd_lo=sdq[:, iq(0.35)], sd_hi=sdq[:, iq(0.85)],
               var=chains(run, 'log_likelihood_variance').ravel(), lnl=chains(run, 'log_likelihood').ravel())
    del r; gc.collect()
    return out


def figure(S):
    """One 2 x 2 block per spin model, stacked (user, 2026-12-02): left, p(m1 | 0.8 < q < 1) above p(m1 | 0.3 < q <
    0.65); right, sigma_chieff(m1) above sigma_chieff(q). Baseline: 90% band and median; cuts: unfilled 90%."""
    fig = plt.figure(figsize=(TWO_COL, 6.6))
    outer = fig.add_gridspec(len(MODELS), 1, hspace=0.22, left=0.09, right=0.98, top=0.95, bottom=0.07)
    panels = (('pm_hi', 0, 0), ('pm', 1, 0), ('sdm', 0, 1), ('sdq', 1, 1))
    st = lambda y: np.concatenate([[y[0]], y, [y[-1]]])
    for i, (sfx, (run, name)) in enumerate(MODELS.items()):
        cols = outer[i].subgridspec(1, 2, wspace=0.22)
        left = cols[0].subgridspec(2, 1, hspace=0.08)          # the mass pair shares its m1 axis
        right = cols[1].subgridspec(2, 1, hspace=0.45)         # the spin pair: different x axes, each labelled
        axes = {key: fig.add_subplot((left if c == 0 else right)[r]) for key, r, c in panels}
        for c, (tag, _, _, col) in enumerate(CUTS):
            s = S[sfx][tag]
            for key, ax in axes.items():
                lo, md, hi = s[key]
                if key == 'sdq':
                    x, lo, md, hi = QX, st(lo), st(md), st(hi)
                else:
                    x, lo, md, hi = mx, ext(lo), ext(md), ext(hi)
                if c == 0:
                    ax.fill_between(x, lo, hi, color=col, alpha=0.3, lw=0); ax.plot(x, md, color=col, lw=1.0)
                else:
                    ax.plot(x, lo, color=col, lw=0.8); ax.plot(x, hi, color=col, lw=0.8)
        for key, lab in (('pm_hi', r'$p(m_1 \mid 0.8 < q < 1)$'), ('pm', r'$p(m_1 \mid 0.3 < q < 0.65)$')):
            ax = axes[key]
            ax.set_yscale('log'); ax.set_ylabel(lab)
            top = np.nanmax(S[sfx]['Base'][key][2][vis]); ax.set_ylim(top * 1e-4, top * 3)
        for key, lab in (('sdm', r'$\sigma_{\chi_\mathrm{eff}}(m_1)$'), ('sdq', r'$\sigma_{\chi_\mathrm{eff}}(q)$')):
            ax = axes[key]
            ax.set_yscale('log'); ax.set_ylim(0.03, 0.6); ax.set_ylabel(lab)
            ax.set_yticks((0.05, 0.1, 0.2, 0.5), ['$0.05$', '$0.1$', '$0.2$', '$0.5$'])
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.grid(True, which='major', axis='y', **GRID)
        m1_axis(axes['pm_hi'], False); m1_axis(axes['pm'], True); m1_axis(axes['sdm'], True)
        axes['pm_hi'].tick_params(labelbottom=False)
        axes['sdq'].set_xlim(0.1, 1); axes['sdq'].set_xlabel('$q$')
        axes['pm_hi'].text(0.97, 0.92, name, transform=axes['pm_hi'].transAxes, va='top', ha='right',
                           bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    handles = [(Patch(color=CUTS[0][3], alpha=0.3, lw=0), Line2D([], [], color=CUTS[0][3], lw=1.0))] + \
              [Line2D([], [], color=c[3], lw=0.8) for c in CUTS[1:]]
    fig.legend(handles, [CUTS[0][2] + r', median and 90\%'] + [c[2] + r', 90\%' for c in CUTS[1:]],
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0), **LEG)
    return fig


def fmt(x, d=2):
    lo, md, hi = np.percentile(x, [5, 50, 95])
    f = f'{{:.{d}f}}'
    return f'{f.format(md)}^{{+{f.format(hi - md)}}}_{{-{f.format(md - lo)}}}'


def write(path_name, lines):
    text = '\n'.join(lines) + '\n'
    for d in (HERE, os.path.join(REPO, 'draft', 'macros')):
        with open(os.path.join(d, path_name), 'w') as f:
            f.write(text)
    print('wrote', path_name)


def cut_tex(S):
    lines = ['% likelihood-cut comparison (macros/cut_compare.py): Var = sigma^2_lnL, LnL = ln L (median, 90%);',
             '% SdQLo, SdQHi: m1-averaged core sd chi_eff at q = 0.35, 0.85; Prob: P(sd(0.85) < sd(0.35)) [%]']
    for sfx in MODELS:
        for tag in [c[0] for c in CUTS] + [e[0] for e in EXTRA]:
            if tag not in S[sfx]:
                continue
            s = S[sfx][tag]
            vals = dict(Var=fmt(s['var'], 1), LnL=fmt(s['lnl'], 0), SdQLo=fmt(s['sd_lo']), SdQHi=fmt(s['sd_hi']),
                        Prob=f'{100 * np.mean(s["sd_hi"] < s["sd_lo"]):.0f}')
            for k, v in vals.items():
                lines.append(rf'\newcommand{{\cut{tag}{k}{sfx}}}{{{v}}}')
            print(sfx, tag, vals)
    write('cut_compare.tex', lines)


# convergence: hyperparameters sampled by both models, and reported quantities
HYPER = (('Lamb', 'lamb', r'\lambda'), ('Amp', 'lnsigma', r'\ln s_{\rm mass}'), ('Nu', 'log_nu_spde', r'\ln\nu_{\rm mass}'),
         ('Range', 'log_ranges', r'\ln\ell_{\rm mass}'), ('LnL', 'log_likelihood', r'\ln\mathcal{L}'))


def rhat_ess(x):
    """x: (chains, draws[, k]) -> (max rank-normalized split R-hat, min bulk ESS) over the components (arviz: Vehtari
    et al. 2021, the larger of the bulk and folded rank-normalized R-hats; user, 2026-12-03, replacing numpyro's
    classic split Gelman-Rubin R-hat and ESS)."""
    import arviz as az
    x = np.asarray(x, float)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    rh = [float(az.rhat(x[:, :, k], method='rank')) for k in range(x.shape[2])]
    es = [float(az.ess(x[:, :, k], method='bulk')) for k in range(x.shape[2])]
    return max(rh), min(es)


def convergence_tex():
    from joint_fits import npz_path
    from mc_systematics import out_path
    lines = ['% convergence (macros/cut_compare.py): rank-normalized split R-hat and bulk ESS (arviz, Vehtari+ 2021; max / min over components),',
             '% the chains as run (Flexible chains 0, 1; Gaussian chains 1, 2), and sigma_syst / sigma_stat (mc_syst)']
    for sfx, (run, _) in MODELS.items():
        files = sorted(glob.glob(os.path.join(REPO, 'results', run, 'chain_*_samples.h5')))
        n = min(len(h5py.File(f, 'r')['log_likelihood']) for f in files)
        nc = len(files)
        for tag, key, _ in HYPER:
            rh, es = rhat_ess(chains(run, key))
            lines += [rf'\newcommand{{\conv{tag}Rhat{sfx}}}{{{rh:.3f}}}', rf'\newcommand{{\conv{tag}Ess{sfx}}}{{{es:.0f}}}']
            print(sfx, tag, round(rh, 3), round(es))
        # reported quantities: the peak fit locations (joint fits, per draw in chain order) and the q-band sd
        d = np.load(npz_path(run)); syst = np.load(out_path(run))
        for name, tex in (('10', 'Ten'), ('20', 'Twenty'), ('35', 'ThirtyFive'), ('60', 'Sixty')):
            mu = d[name][:, 1].reshape(nc, n)
            ok = np.all(np.isfinite(mu), 0)
            rh, es = rhat_ess(mu[:, ok])
            ratio = float(syst[f'ratio/jointpeak{name}_mu'])            # sigma_syst of the joint-fit mu (Table 1)
            lines += [rf'\newcommand{{\convPeak{tex}Rhat{sfx}}}{{{rh:.3f}}}', rf'\newcommand{{\convPeak{tex}Ess{sfx}}}{{{es:.0f}}}',
                      rf'\newcommand{{\convPeak{tex}Syst{sfx}}}{{{ratio:.2f}}}']
            print(sfx, 'peak', name, round(rh, 3), round(es), ratio)
        r = A.load_light(run)
        sdq = m1_averaged_moments(r, True)['sd']
        del r; gc.collect()
        for q, tex in ((0.35, 'SdQLo'), (0.85, 'SdQHi')):
            k = int(np.argmin(abs(A.q_c - q)))
            rh, es = rhat_ess(sdq[:, k].reshape(nc, n))
            ratio = float(syst['ratio/sd_eff_core_q'][k])          # the m1-averaged core sd at this q
            lines += [rf'\newcommand{{\conv{tex}Rhat{sfx}}}{{{rh:.3f}}}', rf'\newcommand{{\conv{tex}Ess{sfx}}}{{{es:.0f}}}',
                      rf'\newcommand{{\conv{tex}Syst{sfx}}}{{{ratio:.2f}}}']
            print(sfx, tex, round(rh, 3), round(es))
    write('convergence.tex', lines)


if __name__ == '__main__':
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    import pickle
    cache = os.path.join(REPO, 'results', 'post_processing', 'likelihood_cuts_summaries.pkl')
    if os.path.exists(cache):
        with open(cache, 'rb') as f:
            S = pickle.load(f)
    else:
        S = {sfx: {tag: summaries(run + rs) for tag, rs, _, _ in CUTS} for sfx, (run, _) in MODELS.items()}
        with open(cache, 'wb') as f:
            pickle.dump(S, f)
    if any('pm_hi' not in S[sfx][c[0]] for sfx in MODELS for c in CUTS):      # added later (user, 2026-12-01)
        for sfx, (run, _) in MODELS.items():
            for tag, rs, _, _ in CUTS:
                if 'pm_hi' not in S[sfx][tag]:
                    r = A.load_light(run + rs)
                    S[sfx][tag]['pm_hi'] = q5(A.p_m1_given_q_range(r, Q_HI))
                    del r; gc.collect()
        with open(cache, 'wb') as f:
            pickle.dump(S, f)
    if any(tag not in S[sfx] for sfx in MODELS for tag, _ in EXTRA):
        for sfx, (run, _) in MODELS.items():
            for tag, rs in EXTRA:
                if tag not in S[sfx] and os.path.isdir(os.path.join(REPO, 'results', run + rs)):
                    S[sfx][tag] = summaries(run + rs)
        with open(cache, 'wb') as f:
            pickle.dump(S, f)
    plot_style.apply(); plt.rcParams.update(SMALL_RC)           # again: the summaries' imports reset rcParams
    plot_style.save(figure(S), 'likelihood_cuts_compare')
    cut_tex(S)
    convergence_tex()
