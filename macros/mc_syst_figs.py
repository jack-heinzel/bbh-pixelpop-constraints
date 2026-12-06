"""Figures and macros for the Monte Carlo systematics (macros/mc_systematics.py's results/post_processing/<run>_mc_syst.npz)
for the Supplemental Material (user, 2026-11-18):

    python macros/mc_syst_figs.py        (login node: pinned, texlive loaded; seconds)
        -> plots/mc_systematics_maps.pdf     sigma_syst / sigma_stat across (m1, q): ln p(m1, q) and the chi_eff mean and
                                             sd; rows = spin models; two columns. Grey where m2 < 3 Msun (undefined).
           plots/mc_systematics_curves.pdf   the same for the one-dimensional quantities: ln p(m1 | q range), the
                                             q-averaged chi_eff mean and sd against m1, the m1-averaged ones against q
           macros/mc_syst.tex, draft/macros/mc_syst.tex
                                             \\mcPrecision{Flex,Gauss} (bits), \\mc{Ten,...}{Mu,Sigma}{Flex,Gauss}
                                             (the Table 1 peak fits), \\mcMax{Map,Curve}{Flex,Gauss}
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'notebooks')); sys.path.insert(0, HERE)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import plot_style
import analysis as A
from mc_systematics import out_path
from paper_figs import feature_masses, EXCLUDED_GREY, LEG, SMALL_RC, TWO_COL, COLS, Q_NAMES, m_edges
from peak_fits import RUN_NAMES
from reweight import FEATURES, FEATURE_COLOURS

RUNS = {'ppc_gwtc5_k10': plot_style.model_name('Flexible'), 'ppc_gwtc5_k100_gauss': plot_style.model_name('Gaussian')}
VMAX = 0.5
TICKS = (5, 10, 20, 35, 60, 100)
MAPS = (('ln_p_m1_q', r'$\ln p(m_1, q)$'), ('mu_eff_m1_q', r'$\mu_{\chi_{\rm eff}}(m_1, q)$'),
        ('sd_eff_m1_q', r'$\sigma_{\chi_{\rm eff}}(m_1, q)$'))
PEAK_TEX = {name: v[2] for name, v in FEATURES.items()}


def load(run):
    d = np.load(out_path(run))
    return {k[len('ratio/'):]: d[k] for k in d.files if k.startswith('ratio/')}, float(d['precision_bits'])


def m_axis(ax):
    ax.set_xscale('log'); ax.set_xlim(A.MIN_M, 150.)
    ax.set_xticks(TICKS, [f'${t:g}$' for t in TICKS]); ax.minorticks_off()


def fill_edge(img):
    """Cells with any part above the m2 = MIN_M curve but undefined (NaN: centre excluded) take the first finite cell
    above them in q, so the grey curve, not a staircase of blank cells, marks the edge (user, 2026-12-02)."""
    img = np.array(img, float)
    ok = A.q_edges[None, 1:] * m_edges[1:, None] >= A.MIN_M
    for i in range(img.shape[0]):
        good = np.isfinite(img[i])
        if good.any():
            img[i, ok[i] & ~good & (np.arange(img.shape[1]) < np.argmax(good))] = img[i, np.argmax(good)]
    return img


def maps_figure(R):
    mm = np.geomspace(m_edges[0], m_edges[-1], 2000)
    fig, axes = plt.subplots(len(R), len(MAPS), figsize=(TWO_COL, 1.95 * len(R) + 0.75), sharex=True, sharey=True)
    for row, (run, (ratio, _)) in zip(axes, R.items()):
        for ax, (key, lab) in zip(row, MAPS):
            pc = ax.pcolormesh(m_edges, A.q_edges, fill_edge(ratio[key]).T, vmin=0., vmax=VMAX, cmap='viridis',
                               rasterized=True)
            ax.set_facecolor(EXCLUDED_GREY)          # undefined (NaN) edge cells, as the excluded region
            ax.fill_between(mm, 0., np.minimum(A.MIN_M / mm, 1.), color=EXCLUDED_GREY, lw=0, zorder=1.5)   # m2 < 3 Msun (user, 2026-12-01: no feature boxes)
            m_axis(ax); ax.set_ylim(0, 1)
            ax.text(0.04, 0.95, lab, transform=ax.transAxes, ha='left', va='top', color='w')
        row[0].set_ylabel(rf'{RUNS[run]}' '\n' r'$q$')
    for ax in axes[-1]:
        ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.09, top=0.87, wspace=0.06, hspace=0.08)
    x0, x1 = axes[0, 0].get_position().x0, axes[0, -1].get_position().x1      # colour bar above, full width
    cax = fig.add_axes([x0 + 0.25 * (x1 - x0), 0.905, 0.5 * (x1 - x0), 0.018])
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal')
    cax.xaxis.set_ticks_position('top'); cax.xaxis.set_label_position('top'); cax.tick_params(direction='out')
    cb.set_label(r'$\sigma_{\rm syst} / \sigma_{\rm stat}$', labelpad=4)
    return fig


def curves_figure(R):
    """One row per spin model, one column per quantity (headers above the top row): ln p(m1 | q range), the q-averaged
    chi_eff mean and sd against m1 (all q and the two q ranges, as Fig. 1's colours), and the m1-averaged moments
    against q (chi_eff black, chi_p purple; mean dashed, sd solid). The features' m1 windows shaded grey and labelled."""
    from matplotlib.ticker import MultipleLocator
    fig, axes = plt.subplots(len(R), 4, figsize=(TWO_COL, 1.6 * len(R) + 0.75), sharey=True)
    tags = [''] + [f'_q{a:g}-{b:g}' for a, b in A.SUMMARY_Q_RANGES]
    cols, names = ['k'] + COLS, ['all $q$'] + Q_NAMES
    heads = (r'$\ln p(m_1 \mid q)$', r'$\mu_{\chi_{\rm eff}}(m_1)$, $q$-averaged',
             r'$\sigma_{\chi_{\rm eff}}(m_1)$, $q$-averaged', r'$m_1$-averaged spin moments')
    x = A.m_c
    qc = 0.5 * (A.q_edges[1:] + A.q_edges[:-1])
    for r, (row, (run, (ratio, _))) in enumerate(zip(axes, R.items())):
        for tag, c in zip(tags, cols):
            for ax, key in zip(row[:3], ('ln_p_m1', 'mu_eff_m1', 'sd_eff_m1')):
                ax.plot(x, ratio[f'{key}{tag}'], c=c, lw=0.9)
        for key, c, ls in (('mu_eff_q', 'k', '--'), ('sd_eff_q', 'k', '-'), ('mu_p_q', 'C4', '--'),
                           ('sd_p_q', 'C4', '-')):
            row[3].plot(qc, ratio[key], c=c, ls=ls, lw=0.9)
        for ax in row[:3]:
            m_axis(ax)
            for name, ((a, b), _, _) in FEATURES.items():
                ax.axvspan(a, b, color='0.9', lw=0, zorder=0)
                if r == 0 and ax is row[0]:
                    ax.text(np.sqrt(a * b), 0.97 * VMAX, f'${feature_masses()[name]}$', ha='center', va='top', fontsize=6,
                            color='0.35')
        row[3].set_xlim(0, 1); row[3].xaxis.set_major_locator(MultipleLocator(0.25))
        row[0].set_ylabel(rf'{RUNS[run]}' '\n' r'$\sigma_{\rm syst} / \sigma_{\rm stat}$')
    for ax, h in zip(axes[0], heads):
        ax.set_title(h, fontsize=7, pad=3)
    for ax in axes.flat:
        ax.set_ylim(0, VMAX); ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.grid(True, axis='y', color='0.85', lw=0.4)
    for ax in axes[-1, :3]:
        ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    axes[-1, 3].set_xlabel(r'$q$')
    for ax in axes[:-1].flat:
        ax.tick_params(labelbottom=False)
    h = [Line2D([], [], c=c, lw=0.9) for c in cols]
    fig.legend(h, names, loc='upper left', ncol=3, bbox_to_anchor=(0.08, 1.0), **LEG)
    h2 = [Line2D([], [], c='k', lw=0.9), Line2D([], [], c='C4', lw=0.9), Line2D([], [], c='0.4', lw=0.9),
          Line2D([], [], c='0.4', ls='--', lw=0.9)]
    fig.legend(h2, [r'$\chi_{\rm eff}$', r'$\chi_{\rm p}$', 'sd', 'mean'], loc='upper right', ncol=4,
               bbox_to_anchor=(0.995, 1.0), **LEG)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.1, top=0.875, wspace=0.06, hspace=0.1)
    return fig


def write_tex(R):
    lines = ['% Monte Carlo systematics (macros/mc_syst_figs.py from macros/mc_systematics.py): sigma_syst / sigma_stat;',
             '% Precision: population-error precision statistic [bits]; {Mu,Sigma}: Table 1 peak fits;',
             '% MaxMap: largest ratio over the (m1, q) maps of ln p, chi_eff mean, sd; MaxCurve: over the 1D quantities']
    for run, (ratio, prec) in R.items():
        sfx = RUN_NAMES[run]
        lines.append(rf'\newcommand{{\mcPrecision{sfx}}}{{{prec:.1f}}}')
        for name, tex in PEAK_TEX.items():
            for p, P in (('mu', 'Mu'), ('sigma', 'Sigma')):
                lines.append(rf'\newcommand{{\mc{tex}{P}{sfx}}}{{{ratio[f"peak{name}_{p}"].item():.2f}}}')
        mx_map = max(np.nanmax(ratio[k]) for k, _ in MAPS)
        mx_cur = max(np.nanmax(v) for k, v in ratio.items() if v.ndim == 1 and v.size > 1)
        lines += [rf'\newcommand{{\mcMaxMap{sfx}}}{{{mx_map:.2f}}}', rf'\newcommand{{\mcMaxCurve{sfx}}}{{{mx_cur:.2f}}}']
        print(f'{run}: precision {prec:.2f} bits, max map {mx_map:.2f}, max 1D {mx_cur:.2f}, peaks',
              {k: round(float(v.item()), 3) for k, v in ratio.items() if k.startswith('peak')})
    text = '\n'.join(lines) + '\n'
    for path in (os.path.join(HERE, 'mc_syst.tex'), os.path.join(REPO, 'draft', 'macros', 'mc_syst.tex')):
        with open(path, 'w') as f:
            f.write(text)
        print('wrote', path)


if __name__ == '__main__':
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    R = {run: load(run) for run in RUNS}
    plot_style.save(maps_figure(R), 'mc_systematics_maps')
    plot_style.save(curves_figure(R), 'mc_systematics_curves')
    write_tex(R)
