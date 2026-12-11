"""Compare the inferred BBH population (Flexible and Gaussian spin models, all posterior draws) with the McFacts AGN-disk
merger population (data/population_blackholes_merged.txt, from Barry McKernan; 1564 mergers, intrinsic: no
selection, no redshift).

Both sides are intrinsic merger populations, so they are compared directly, on the paper's definitions:
- masses: p(m1, q) with the m2 > 3 Msun window (McFacts has m2 > 5 Msun throughout); m1 = the heavier of the 20 Hz
  component masses, q = m2 / m1;
- spins: chi_eff and chi_p as given by McFacts; chi_eff moments in the |chi_eff| < 0.8 core (as Table II), chi_p
  moments over everything;
- regions: the four feature regions of Fig. 2 / Table II (paper_figs.SPIN_PEAK_REGIONS).

Outputs (simulation-comparison/agn/plots/): mcfacts_mass.pdf (p(m1, q in range) and p(q), inferred 90% bands against McFacts histograms),
mcfacts_m1q.pdf (inferred median p(m1, q) with the McFacts mergers on top, by generation), mcfacts_spins.pdf
(p(chi_eff), p(chi_p), and the q-averaged chi_eff mean and width and chi_p mean against m1), and
simulation-comparison/mcfacts_regions.csv (per region: population fraction, <q>, spin moments; inferred median and
90% for both models, McFacts value with a bootstrap 90% interval and the number of mergers).

Run on a login node (module load texlive/20240312, for usetex): taskset -c 0 python simulation-comparison/compare_mcfacts.py (about 3 GB; both runs' caches
must exist, results/post_processing/for_plotting/<run>/)."""
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, os.path.join(REPO, 'notebooks'), os.path.join(REPO, 'macros')]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import analysis as A
import plot_style
from paper_figs import SPIN_PEAK_REGIONS, feature_masses
from peak_spins import region_moments

RUNS = {'Flexible': 'ppc_gwtc5_k10', 'Gaussian': 'ppc_gwtc5_k100_gauss'}
DATA = os.path.join(HERE, 'data', 'population_blackholes_merged.txt')
SIM_COLOUR = 'k'
Q_RANGES = ((0.8, 1.0), (0.3, 0.65))
N_BOOT = 2000
RNG = np.random.default_rng(1)


def load_mcfacts(path=DATA):
    d = pd.read_csv(path, sep=r'\s+')
    d.columns = [c.split('::')[0] for c in d.columns]
    a, b = d['mass_1_20hz'].to_numpy(), d['mass_2_20hz'].to_numpy()
    m1, m2 = np.maximum(a, b), np.minimum(a, b)
    swap = b > a
    g1 = np.where(swap, d['gen_2'], d['gen']).astype(int)           # the generation of the heavier component
    g2 = np.where(swap, d['gen'], d['gen_2']).astype(int)
    out = pd.DataFrame({'m1': m1, 'm2': m2, 'q': m2 / m1, 'chi_eff': d['chi_eff'].to_numpy(),
                        'chi_p': d['chi_p'].to_numpy(), 'gen1': g1, 'gen2': g2})
    inside = (out.m1 >= A.MIN_M) & (out.m1 <= A.MAX_M) & (out.m2 >= A.MIN_M)
    print(f'McFacts: {len(out)} mergers, {inside.sum()} inside the inferred m1 range and window; '
          f'generations (primary): {out.gen1.value_counts().sort_index().to_dict()}')
    return out[inside].reset_index(drop=True)


def load_inferred(run):
    """Windowed p(ln m1, q) (draws, Bm, Bq), the per-cell spin moments MOM, MOM_CORE, and the windowed spin marginal
    P_win (draws, Be, Bp) over all masses, every draw of every chain."""
    r = A.load_light(run)
    files = sorted(glob.glob(os.path.join(REPO, 'results', run, 'chain_*_samples.h5')))
    r.MOM = np.concatenate([h5py.File(A.post_path(run, f), 'r')['MOM'][:r.n_draws] for f in files])
    for k in ('P_win', 'PE_M', 'PP_M'):           # PE_M, PP_M: per-bin p(chi | m1), averaged over the windowed p(q | m1)
        setattr(r, k, np.concatenate([h5py.File(A.post_path(run, f), 'r')[k][:r.n_draws] for f in files]))
    print(f'{run}: {len(r.p_mass)} draws')
    return r


def boot(x, stat, n=N_BOOT):
    """McFacts value and bootstrap 90% interval of stat over the mergers x (rows of a DataFrame or an array)."""
    idx = RNG.integers(0, len(x), (n, len(x)))
    vals = np.array([stat(x.iloc[i] if hasattr(x, 'iloc') else x[i]) for i in idx])
    return stat(x), *np.nanpercentile(vals, [5, 95])


# ---------------------------------------------------------------------------------------------------------- regions
def region_table(R, sim):
    rows = []
    for (mr, qr) in SPIN_PEAK_REGIONS:
        sel = (sim.m1 >= mr[0]) & (sim.m1 <= mr[1]) & (sim.q >= qr[0]) & (sim.q <= qr[1])
        s = sim[sel]
        core = s[np.abs(s.chi_eff) < A.CHI_CORE]
        name = f'm1 {mr[0]:g}-{mr[1]:g}, q {qr[0]:g}-{qr[1]:g}'
        sim_stats = {'fraction': boot(sim, lambda x: np.mean((x.m1 >= mr[0]) & (x.m1 <= mr[1]) & (x.q >= qr[0])
                                                                 & (x.q <= qr[1]))),
                     'mean chi_eff (core)': boot(core.chi_eff.to_numpy(), np.mean),
                     'sd chi_eff (core)': boot(core.chi_eff.to_numpy(), np.std),
                     'mean chi_p': boot(s.chi_p.to_numpy(), np.mean),
                     'sd chi_p': boot(s.chi_p.to_numpy(), np.std),
                     '2G+ primary fraction': boot(s.gen1.to_numpy(), lambda g: np.mean(g > 1))}
        for k, (v, lo, hi) in sim_stats.items():
            rows.append({'region': name, 'quantity': k, 'source': 'McFacts', 'median': v, 'lo5': lo, 'hi95': hi,
                         'n': len(s)})
        for label, r in R.items():
            s_m, t_q = (A.m_c >= mr[0]) & (A.m_c <= mr[1]), (A.q_c >= qr[0]) & (A.q_c <= qr[1])
            frac = r.p_mass[:, s_m][:, :, t_q].sum((1, 2)) * A.dlnm * A.dq
            mom = region_moments(r.p_mass, r.MOM, r.MOM_CORE, (mr, qr))
            for k, x in (('fraction', frac), ('mean chi_eff (core)', mom['EffMeanCore']),
                         ('sd chi_eff (core)', mom['EffSdCore']), ('mean chi_p', mom['PMean']),
                         ('sd chi_p', mom['PSd'])):
                lo, md, hi = np.percentile(x, [5, 50, 95])
                rows.append({'region': name, 'quantity': k, 'source': label, 'median': md, 'lo5': lo, 'hi95': hi,
                             'n': np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------ figures
def sim_density_m1(sim, sel, edges):
    """McFacts p(m1, q in range) per Msun on log-spaced edges, normalized over all McFacts mergers, with Poisson
    90% errors."""
    n, _ = np.histogram(sim.m1[sel], edges)
    w = np.diff(edges) * len(sim)
    return n / w, 1.645 * np.sqrt(n) / w


def mass_figure(R, sim):
    fig, axes = plt.subplots(1, 3, figsize=(plot_style_width(2), 2.3), gridspec_kw=dict(wspace=0.3))
    edges = np.geomspace(5, 120, 26)
    centres = np.sqrt(edges[1:] * edges[:-1])
    for ax, qr in zip(axes[:2], Q_RANGES):
        t = (A.q_c >= qr[0]) & (A.q_c <= qr[1])
        for label, r in R.items():
            p = r.p_mass[:, :, t].sum(2) * A.dq / A.m_c[None]                 # p(m1, q in range), per Msun
            lo, md, hi = np.percentile(p, [5, 50, 95], axis=0)
            c = plot_style.MODEL_COLOURS[label]
            ax.fill_between(A.m_c, lo, hi, color=c, alpha=0.25, lw=0)
            ax.plot(A.m_c, md, color=c, lw=0.9)
        sel = (sim.q >= qr[0]) & (sim.q <= qr[1])
        y, e = sim_density_m1(sim, sel, edges)
        ok = y > 0
        ax.errorbar(centres[ok], y[ok], yerr=e[ok], fmt='o', ms=2.2, color=SIM_COLOUR, lw=0.7, capsize=0)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(5, 120); ax.set_ylim(1e-5, 0.3)
        ax.set_xlabel(r'$m_1\,[M_\odot]$')
        ax.text(0.96, 0.95, rf'${qr[0]:g} < q < {qr[1]:g}$', transform=ax.transAxes, ha='right', va='top')
        for m in feature_masses().values():
            ax.axvline(float(m), color='0.75', lw=0.5, zorder=0)
    axes[0].set_ylabel(r'$p(m_1, q \in Q)\,[M_\odot^{-1}]$')
    ax = axes[2]
    for label, r in R.items():
        p = r.p_mass.sum(1) * A.dlnm
        lo, md, hi = np.percentile(p, [5, 50, 95], axis=0)
        c = plot_style.MODEL_COLOURS[label]
        ax.fill_between(A.q_c, lo, hi, color=c, alpha=0.25, lw=0); ax.plot(A.q_c, md, color=c, lw=0.9)
    qe = np.linspace(0, 1, 21)
    n, _ = np.histogram(sim.q, qe)
    ax.errorbar(0.5 * (qe[1:] + qe[:-1]), n / (len(sim) * np.diff(qe)), yerr=1.645 * np.sqrt(n) / (len(sim) * np.diff(qe)),
                fmt='o', ms=2.2, color=SIM_COLOUR, lw=0.7)
    ax.set_xlabel(r'$q$'); ax.set_ylabel(r'$p(q)$'); ax.set_xlim(0, 1); ax.set_yscale('log'); ax.set_ylim(1e-2, 30)
    fig.legend(*legend_handles(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.04), frameon=False)
    return fig


def m1q_figure(R, sim):
    fig, axes = plt.subplots(1, 2, figsize=(plot_style_width(2), 2.6), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (label, r) in zip(axes, R.items()):
        med = np.median(r.p_mass, 0)
        pcm = ax.pcolormesh(np.exp(A.lnm_edges), A.q_edges, np.where(med > 0, med, np.nan).T,
                            norm=LogNorm(1e-4 * np.nanmax(med), np.nanmax(med)), cmap='Blues', rasterized=True)
        for g, mk, c in ((1, '.', 'k'), (2, 'o', 'C1'), (3, 's', 'C3')):
            s = sim[sim.gen1 == g]
            ax.scatter(s.m1, s.q, s=1.5 if g == 1 else 8, marker=mk, c=c, lw=0, alpha=0.5 if g == 1 else 0.9,
                       label=f'McFacts, {g}G primary ({len(s)})')
        ax.set_xscale('log'); ax.set_xlim(A.MIN_M, A.MAX_M); ax.set_ylim(0, 1)
        ax.set_xlabel(r'$m_1\,[M_\odot]$'); ax.text(0.03, 0.04, plot_style.model_name(label), transform=ax.transAxes)
    axes[0].set_ylabel('$q$')
    fig.legend(*axes[1].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(0.45, 1.05),
               frameon=False, markerscale=2)
    cb = fig.colorbar(pcm, ax=axes, pad=0.01, fraction=0.03)
    cb.set_label(r'median $p(\ln m_1, q)$')
    return fig


def sim_binned(sim, edges, col, stat, min_n=15):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = sim[(sim.m1 >= a) & (sim.m1 < b)]
        if col == 'chi_eff':
            s = s[np.abs(s.chi_eff) < A.CHI_CORE]
        x = s[col].to_numpy()
        out.append(boot(x, stat) if len(x) >= min_n else (np.nan,) * 3)
    return np.array(out).T


def spins_figure(R, sim):
    fig, axes = plt.subplots(1, 5, figsize=(plot_style_width(2), 2.1), gridspec_kw=dict(wspace=0.62))
    # global marginals
    for label, r in R.items():
        c = plot_style.MODEL_COLOURS[label]
        p_e, p_p = A.spin_1d(r.P_win.astype(float))
        for ax, x, p in ((axes[0], A.e_c, p_e), (axes[1], A.p_c, p_p)):
            lo, md, hi = np.percentile(p, [5, 50, 95], axis=0)
            ax.fill_between(x, lo, hi, color=c, alpha=0.25, lw=0); ax.plot(x, md, color=c, lw=0.9)
    for ax, col, rng in ((axes[0], 'chi_eff', (-1, 1)), (axes[1], 'chi_p', (0, 1))):
        e = np.linspace(*rng, 41)
        n, _ = np.histogram(sim[col], e)
        w = len(sim) * np.diff(e)
        ax.errorbar(0.5 * (e[1:] + e[:-1]), n / w, yerr=1.645 * np.sqrt(n) / w, fmt='o', ms=2, color=SIM_COLOUR, lw=0.6)
        ax.set_yscale('log'); ax.set_ylim(1e-2, 20); ax.set_xlim(*rng)
    axes[0].set_xlabel(r'$\chi_\mathrm{eff}$'); axes[0].set_ylabel(r'$p(\chi_\mathrm{eff})$')
    axes[1].set_xlabel(r'$\chi_p$'); axes[1].set_ylabel(r'$p(\chi_p)$')
    # q-averaged moments against m1
    edges = np.geomspace(5, 100, 13)
    centres = np.sqrt(edges[1:] * edges[:-1])
    panels = ((axes[2], 'chi_eff', 'mean', np.mean, r'$\mu_{\chi_\mathrm{eff}}(m_1)$'),
              (axes[3], 'chi_eff', 'sd', np.std, r'$\sigma_{\chi_\mathrm{eff}}(m_1)$'),
              (axes[4], 'chi_p', 'mean', np.mean, r'$\mu_{\chi_p}(m_1)$'))
    for label, r in R.items():
        c = plot_style.MODEL_COLOURS[label]
        Qc = A.q_averaged_moments(r, core=True)['chi_eff']
        Qp = A.q_averaged_moments(r, names=('chi_p',))['chi_p']
        for ax, col, key, _, _ in panels:
            x = (Qc if col == 'chi_eff' else Qp)[key]
            lo, md, hi = np.nanpercentile(x, [5, 50, 95], axis=0)
            ax.fill_between(A.m_c, lo, hi, color=c, alpha=0.25, lw=0); ax.plot(A.m_c, md, color=c, lw=0.9)
    for ax, col, key, stat, ylabel in panels:
        v, lo, hi = sim_binned(sim, edges, col, stat)
        ok = np.isfinite(v)
        ax.errorbar(centres[ok], v[ok], yerr=[v[ok] - lo[ok], hi[ok] - v[ok]], fmt='o', ms=2.2, color=SIM_COLOUR,
                    lw=0.7)
        ax.set_xscale('log'); ax.set_xlim(5, 100); ax.set_xlabel(r'$m_1\,[M_\odot]$'); ax.set_ylabel(ylabel)
    axes[2].set_ylim(-0.2, 0.3); axes[3].set_ylim(0, 0.5); axes[4].set_ylim(0, 0.8)
    fig.legend(*legend_handles(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.06), frameon=False)
    return fig


M1_BINS = ((8., 12.), (15., 25.), (28., 40.), (45., 75.))     # the feature windows' m1 ranges, all q
SPINS = (('chi_eff', 'PE_M', 'e_c', 'de', (-1., 1.), r'\chi_\mathrm{eff}'),
         ('chi_p', 'PP_M', 'p_c', 'dp', (0., 1.), r'\chi_p'))


def p_spin_given_m1_range(r, key, m_range, d):
    """p(chi | m1 in m_range) per draw (density): p(chi | m1) weighted by the windowed p(ln m1) over the range."""
    s = (A.m_c >= m_range[0]) & (A.m_c <= m_range[1])
    w = r.p_lnm[:, s].astype(float)
    P = (w[..., None] * getattr(r, key)[:, s]).sum(1) / w.sum(1, keepdims=True)
    return P / d


def spin_mass_slices_figure(R, sim):
    """Rows chi_eff, chi_p; columns the m1 ranges of the four features (all q): inferred p(chi | m1 in range), median
    and 90%, against the McFacts histograms of the mergers in the same m1 range."""
    fig, axes = plt.subplots(2, len(M1_BINS), figsize=(plot_style_width(2), 3.6),
                             gridspec_kw=dict(wspace=0.08, hspace=0.38), sharey='row')
    for row, (col, key, xc, dx, rng, tex) in enumerate(SPINS):
        x, d = getattr(A, xc), getattr(A, dx)
        for j, mr in enumerate(M1_BINS):
            ax = axes[row, j]
            for label, r in R.items():
                c = plot_style.MODEL_COLOURS[label]
                lo, md, hi = np.percentile(p_spin_given_m1_range(r, key, mr, d), [5, 50, 95], axis=0)
                ax.fill_between(x, lo, hi, color=c, alpha=0.25, lw=0); ax.plot(x, md, color=c, lw=0.9)
            v = sim[col][(sim.m1 >= mr[0]) & (sim.m1 <= mr[1])].to_numpy()
            e = np.linspace(*rng, 21 if col == 'chi_eff' else 16)
            n, _ = np.histogram(v, e)
            w = max(len(v), 1) * np.diff(e)
            ok = n > 0
            ax.errorbar(0.5 * (e[1:] + e[:-1])[ok], (n / w)[ok], yerr=(1.645 * np.sqrt(n) / w)[ok], fmt='o', ms=2,
                        color=SIM_COLOUR, lw=0.6)
            ax.set_yscale('log'); ax.set_ylim(1e-2, 30); ax.set_xlim(*rng)
            ax.set_xticks((-0.5, 0., 0.5) if col == 'chi_eff' else (0.25, 0.5, 0.75))
            ax.set_xlabel(f'${tex}$')
            if row == 0:
                ax.text(0.04, 0.95, rf'$m_1 \in [{mr[0]:g}, {mr[1]:g}]\,M_\odot$', transform=ax.transAxes,
                        va='top', fontsize=6.5)
            ax.text(*((0.04, 0.80, 'left') if row == 0 else (0.96, 0.95, 'right'))[:2], rf'$N_{{\rm BBH}} = {len(v)}$',
                    transform=ax.transAxes, va='top', ha='left' if row == 0 else 'right',
                    fontsize=6.5, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='k', lw=0.5))
        axes[row, 0].set_ylabel(rf'$p({tex} \mid m_1)$')
    fig.legend(*legend_handles(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False)
    return fig


def spin_mass_map_figure(R, sim):
    """Median p(chi | m1) (each m1 column a density in chi; averaged over the windowed p(q | m1)) for both models,
    with the McFacts mergers on top by generation."""
    fig, axes = plt.subplots(2, 2, figsize=(plot_style_width(2), 4.0), sharex=True,
                             gridspec_kw=dict(wspace=0.06, hspace=0.08))
    for row, (col, key, xc, dx, rng, tex) in enumerate(SPINS):
        edges = getattr(A, xc[0] + '_edges')
        for j, (label, r) in enumerate(R.items()):
            ax = axes[row, j]
            med = np.median(getattr(r, key), 0) / getattr(A, dx)
            pcm = ax.pcolormesh(np.exp(A.lnm_edges), edges, med.T, norm=LogNorm(1e-2, 30), cmap='Blues',
                                rasterized=True)
            for g, mk, c in ((1, '.', 'k'), (2, 'o', 'C1'), (3, 's', 'C3')):
                s_ = sim[sim.gen1 == g]
                ax.scatter(s_.m1, s_[col], s=1.5 if g == 1 else 8, marker=mk, c=c, lw=0, alpha=0.5 if g == 1 else 0.9,
                           label=f'McFacts, {g}G primary ({len(s_)})')
            ax.set_xscale('log'); ax.set_xlim(A.MIN_M, A.MAX_M); ax.set_ylim(*rng)
            ax.tick_params(direction='out', which='both')
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(f'${tex}$')
            if row == 0:
                ax.text(0.03, 0.04, plot_style.model_name(label), transform=ax.transAxes)
            else:
                ax.set_xlabel(r'$m_1\,[M_\odot]$')
    cb = fig.colorbar(pcm, ax=axes, pad=0.01, fraction=0.03)
    cb.set_label(r'median $p(\chi \mid m_1)$')
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(0.45, 0.97),
               frameon=False, markerscale=2)
    return fig


def legend_handles():
    h = [(Patch(color=plot_style.MODEL_COLOURS[k], alpha=0.25, lw=0), Line2D([], [], color=plot_style.MODEL_COLOURS[k]))
         for k in RUNS]
    h.append(Line2D([], [], marker='o', ms=3, ls='', color=SIM_COLOUR))
    return h, [plot_style.model_name(k) + ', median and 90\\%' for k in RUNS] + ['McFacts (AGN disk), 90\\%']


def plot_style_width(cols):
    from paper_figs import ONE_COL, TWO_COL
    return TWO_COL if cols == 2 else ONE_COL


def main():
    sim = load_mcfacts()
    R = {k: load_inferred(run) for k, run in RUNS.items()}
    T = region_table(R, sim)
    path = os.path.join(HERE, 'mcfacts_regions.csv')
    T.to_csv(path, index=False, float_format='%.4g')
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(T.pivot_table(index=['region', 'quantity'], columns='source', values='median').round(3))
    print('wrote', path)
    from paper_figs import SMALL_RC
    plot_style.apply(); plt.rcParams.update(SMALL_RC)       # here: loading the runs imports pixelpop, which resets usetex
    for name, f in (('mcfacts_mass', mass_figure), ('mcfacts_m1q', m1q_figure), ('mcfacts_spins', spins_figure),
                    ('mcfacts_spin_m1_slices', spin_mass_slices_figure), ('mcfacts_spin_m1_map', spin_mass_map_figure)):
        fig = f(R, sim)
        out = os.path.join(HERE, 'agn', 'plots', f'{name}.pdf')
        fig.savefig(out, bbox_inches='tight'); plt.close(fig)
        print('saved', out)


if __name__ == '__main__':
    main()
