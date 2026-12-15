"""Paper figures at journal column widths (user, 2026-10-26), drawn at their final size with small fonts instead of shrinking the summary
figure:

    python notebooks/paper_figs.py [mass|chi|m2|spin|book|talk|all] [--core] [--mean-asinh W]
        -> plots/mass_ratio_m1.pdf         Fig. 1: p(m1 | q range) above p(q | m1), the flexible run, one column
           plots/mass_ratio_m1_mode.pdf    Fig. 1 with intervals of the mode of p(q | m1) instead of <q>
           plots/mass_ratio_m1_mode_gaussian.pdf   the same for the Gaussian spin model's run
           plots/mass_ratio_m1_hpd50.pdf   Fig. 1 with the 50% highest-density set of p(q | m1) instead of <q>
           plots/chi_eff_mean_m1.pdf       mu_chi_eff(m1), one row per spin model, one column
           plots/chi_eff_sd_m1.pdf         sigma_chi_eff(m1), one row per spin model, one column
           plots/chi_eff_mean_sd_m1.pdf    both: rows = spin models, columns = mean, sd; two columns
           plots/chi_p_{mean,sd,mean_sd}_m1.pdf   the same for chi_p (rows = spin models)
           --prior: the chi / chip figures with the empirical-Bayes spin prior (macros/spin_prior.py) overlaid,
           suffix _prior
           plots/m2_q_ranges.pdf           p(m2 | q range) for the two q ranges with the all-q 90% (black), and
                                           p(m1 | q range) on the right; one row per spin model (user, 2026-10-26,
                                           2026-11-13); two columns
           plots/m2_m1_windows.pdf         p(m2 | m1 in a window around each peak), one row per spin model; one
                                           column
           plots/m2_fixed_m1_and_m1_q_hi.pdf   (m2fix) p(m2 | m1) at m1 = 21, 59 Msun (fixed m1, interpolated in
                                           ln m1) above p(m1 | 0.8 < q < 1); one column
           plots/m1_q_hi_vs_m2_q_lo.pdf    (m1m2) p(m1 | 0.8 < q < 1) against p(m2 | 0.3 < q < 0.65); one column
           plots/m1_q_hi_vs_m2_q0p5.pdf    (m1m2) the same with p(m2 | q = 0.5), a slice at fixed q
                                           (both: the flexible run; _gaussian: the Gaussian spin model's)
           plots/m1_q_and_m2_q{,_gaussian}.pdf   (m2q) median p(ln m1, q) and p(ln m2, q) side by side, with lines of
                                           constant m1 (21, 59) and constant m2 (10, 33) on both; two columns
           plots/spin_peak_regions.pdf     Fig. 2: p(chi_eff, chi_p) in the four peak regions, the flexible model's
                                           median (heatmap) and the Gaussian model's (contours); two columns
           plots/spin_peak_regions_slices.pdf   Fig. 2 with slice panels (median and 90% over draws)
           plots/spin_peak_regions_marginals.pdf   Fig. 2 with 1D marginal panels of both models (median and 90%)
           plots/mass_spin_zoom_talk.pdf   for talks: Fig. 1 with the peak regions boxed, their spin panels (as Fig. 2) in a
                                           2 x 2 grid to the right; _1 ... _4: one region each (10, 20, 35, 60 Msun),
                                           its spin panel filling the right side, joined to its box
           plots/peak_bookkeeping.pdf      Fig. 3: (a) peak location against mean q (joint fits, Gaussian KDE);
                                           (b) mean retained fraction for both pairs; one column

The panels are drawn as in analysis.summary_figure (90% bands and medians per q range, black lines for all q; p(q | m1)
median with the 90% / 99% intervals of <q>), on m1 from M_MIN to 200 Msun. --core: the chi_eff rows use
|chi_eff| < analysis.CHI_CORE. The mean rows use a shared asinh(mu / W) scale (W = 0.03 by default, as summary_mean).
Login node: about 1.5 GB for both runs; pin it (taskset) with the texlive module loaded.
"""
import argparse
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'macros'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_style
import analysis as A

RUNS = {'ppc_gwtc5_k10': plot_style.model_name('Flexible'),          # small caps, as the text (MM)
        'ppc_gwtc5_k100_gauss': plot_style.model_name('Gaussian')}
M_MIN = 5.
ONE_COL, TWO_COL = 3.375, 7.0                   # APS column widths [in]
SMALL_RC = {'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5,
          'lines.linewidth': 1.0, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
          'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 3, 'ytick.major.size': 3,
          'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
          'savefig.dpi': 600,
          'path.simplify': False}       # keep every vertex of the per-bin interval lines (user, 2026-10-30)          # rasterized heatmaps: at 100 dpi their bins resample unevenly (aliasing; user, 2026-10-30)
LEG = dict(handlelength=1.2, handletextpad=0.4, borderaxespad=0.4, labelspacing=0.3, frameon=False)
COLS = [f'C{i}' for i in range(len(A.SUMMARY_Q_RANGES))]
Q_NAMES = [rf'${a:g} < q < {b:g}$' for a, b in A.SUMMARY_Q_RANGES]

m_edges = np.exp(A.lnm_edges)
mx = np.concatenate([[m_edges[0]], A.m_c, [m_edges[-1]]])        # bin centres, extended to the outer edges
ext = lambda y: np.concatenate([y[..., :1], y, y[..., -1:]], -1)
q5 = lambda x: np.nanpercentile(x, [5, 50, 95], axis=0)
vis = A.m_c >= M_MIN


def bands(ax, allq, byq):
    for y, col in zip(byq, COLS):
        lo, med, hi = ext(q5(y))
        ax.fill_between(mx, lo, hi, color=col, alpha=0.3, lw=0)
        ax.plot(mx, med, color=col, lw=1.0)
    lo, _, hi = ext(q5(allq))
    ax.plot(mx, lo, color='k', lw=0.7); ax.plot(mx, hi, color='k', lw=0.7)


def m1_axis(ax, label=True):
    for m in A.SUMMARY_M_GRID:
        ax.axvline(m, color='0.6', lw=0.5, alpha=0.7, zorder=3)
    ax.set_xscale('log'); ax.set_xlim(M_MIN, A.MAX_M)
    ax.set_xticks(A.SUMMARY_M_GRID, [f'${m:g}$' for m in A.SUMMARY_M_GRID])
    if label:
        ax.set_xlabel(r'$m_1\,[M_\odot]$')


def band_legend():
    handles = [Line2D([], [], color='k', lw=0.7)] + [(Patch(color=c, alpha=0.3, lw=0), Line2D([], [], color=c, lw=1.0))
                                                    for c in COLS]
    return handles, [r'all $q$ (90\%)'] + Q_NAMES


def hpd_membership(pq, frac):
    """(draws, Bm, Bq) bool: the q bins in each draw's and m1 column's highest-density set holding ``frac`` of
    p(q | m1) (``pq``: per-bin probabilities summing to 1 over q; the bin that crosses ``frac`` is included)."""
    order = np.argsort(-pq, axis=2)
    c = np.cumsum(np.take_along_axis(pq, order, 2), 2)
    keep = (c - np.take_along_axis(pq, order, 2)) < frac            # cumulative mass before the bin is below frac
    out = np.zeros(pq.shape, bool)
    np.put_along_axis(out, order, keep, 2)
    return out


def mass_figure(r, mode=False, hpd=None, joint=False, only90=False, swap=False):
    """Fig. 1 (see mass_panels), one column. ``swap`` (user, 2026-12-02): the q-range legend inside the top panel
    (lower left) instead of above the figure, and in the bottom panel the line legend lower left, colour bar lower
    right."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ONE_COL, 3.75 if swap else 3.9), sharex=True)
    pc = mass_panels(fig, a1, a2, r, mode, hpd, joint, only90)
    box = dict(LEG, frameon=True, framealpha=0.85, edgecolor='k', linewidth=0.5)
    if swap:
        a1.legend(*band_legend(), loc='lower left', **box)
        a2.get_legend().set_loc('lower left')
    else:
        fig.legend(*band_legend(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0), **LEG)
    # colour bar on a rounded white box: over the excluded m2 < MIN_M corner (lower left), or lower right (swap)
    from matplotlib.patches import FancyBboxPatch
    x0 = 0.565 if swap else 0.035
    a2.add_patch(FancyBboxPatch((x0, 0.035), 0.40, 0.25, boxstyle='round,pad=0.008,rounding_size=0.02',
                                transform=a2.transAxes, facecolor=(1, 1, 1, 0.8), edgecolor='k', lw=0.5, zorder=4.5))
    cb = fig.colorbar(pc, cax=a2.inset_axes([x0 + 0.03, 0.07, 0.34, 0.045]), orientation='horizontal')
    if joint:
        cb.set_ticks([1e-4, 1e-3, 1e-2, 1e-1], labels=['$-4$', '$-3$', '$-2$', '$-1$']); cb.ax.minorticks_off()
    cb.ax.tick_params(which='both', direction='out', labelsize=6, pad=1, length=2)
    cb.ax.xaxis.set_ticks_position('top'); cb.ax.xaxis.set_label_position('top')
    cb.set_label(r'$\log_{10} p(m_1, q)\,[M_\odot^{-1}]$' if joint else r'$p(q \mid m_1)$', fontsize=6.5, labelpad=4)
    # ticks outward everywhere, as the heatmap and colour bar, including the shared edge (MM, 2026-12-09: out ticks
    # back on the bottom of the top panel and the top of the bottom panel; the gap widened so they do not touch)
    a1.tick_params(which='both', direction='out', bottom=True, labelbottom=False)
    a2.tick_params(which='both', direction='out', top=True)
    fig.tight_layout(rect=(0, 0, 1, 1 if swap else 0.955)); fig.subplots_adjust(hspace=0.12)
    return fig


def mass_figure_alt(r, kind='qmean'):
    """Fig. 1 without the p(q | m1) heatmap (user, 2026-12-02: too close to an unreleased collaboration figure); the
    same top panel, and below it a one-dimensional summary of the mass-ratio distribution at each m1:
    'qmean': <q>(m1), 90% band, 99% dotted, median line (the heatmap's white lines, on their own);
    'qfrac': P(q in range | m1) for each of SUMMARY_Q_RANGES (90% bands, medians; the top panel's colours)."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ONE_COL, 3.6), sharex=True, gridspec_kw=dict(height_ratios=(1.15, 1)))
    p_m, p_mq = r.p_lnm / A.m_c[None], [A.p_m1_given_q_range(r, qr) for qr in A.SUMMARY_Q_RANGES]
    bands(a1, p_m, p_mq)
    a1.set_yscale('log')
    lo = np.nanpercentile(np.nanpercentile(p_m, 5, 0)[vis], 2)
    hi = max(np.nanmax(np.nanpercentile(y, 95, 0)[vis]) for y in [p_m] + p_mq)
    a1.set_ylim(lo / 3, hi * 3)
    a1.set_ylabel(r'$p(m_1)\,[M_\odot^{-1}]$')
    pq = r.p_mass / r.p_mass.sum(2, keepdims=True)
    if kind == 'qmean':
        mq = (pq * A.q_c).sum(2)
        p = np.percentile(mq, [0.5, 5, 50, 95, 99.5], 0)
        a2.fill_between(mx, ext(p[1]), ext(p[3]), color='0.45', alpha=0.35, lw=0)
        a2.plot(mx, ext(p[2]), color='k', lw=1.0)
        for f in (p[0], p[4]):
            a2.plot(mx, ext(f), color='k', lw=0.6, ls=':')
        for (a, b), col in zip(A.SUMMARY_Q_RANGES, COLS):          # the top panel's q ranges, shaded across the panel
            a2.axhspan(a, b, color=col, alpha=0.12, lw=0, zorder=0)
        a2.set_ylim(0.2, 1); a2.set_ylabel(r'$\bar{q}$')
        handles = [(Patch(color='0.45', alpha=0.35, lw=0), Line2D([], [], color='k', lw=1.0)),
                   Line2D([], [], color='k', lw=0.6, ls=':')]
        a2.legend(handles, [r'median, 90\%', r'99\%'], loc='lower left',
                  **dict(LEG, frameon=True, framealpha=0.85, edgecolor='k', linewidth=0.5))
    else:
        fr = [pq[:, :, (A.q_c >= a) & (A.q_c <= b)].sum(2) for a, b in A.SUMMARY_Q_RANGES]
        for y, col in zip(fr, COLS):
            lo_, med, hi_ = ext(q5(y))
            a2.fill_between(mx, lo_, hi_, color=col, alpha=0.3, lw=0)
            a2.plot(mx, med, color=col, lw=1.0)
        a2.set_ylim(0, 1); a2.set_ylabel(r'$P(q \in \textrm{range} \mid m_1)$')
    del pq                                              # no heatmap: ticks inward, as the top panel (plot_style)
    for ax in (a1, a2):
        m1_axis(ax, ax is a2)
    a1.tick_params(labelbottom=False)
    fig.legend(*band_legend(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.subplots_adjust(hspace=0.05)
    return fig


def mass_panels(fig, a1, a2, r, mode=False, hpd=None, joint=False, only90=False):
    """Fig. 1: p(m1) for all q and each q range (top) and p(q | m1) (bottom), one column. ``mode`` (user,
    2026-10-30): the intervals over draws of the mode of p(q | m1) instead of <q>; the mode
    ignores the tails that broaden where the data run out, which pull <q> towards the middle of the window.
    ``hpd`` = f: instead, the per-draw highest-density set of p(q | m1) holding f of it at each m1, shown by the
    fraction of draws containing each (m1, q) cell: contours at 0.5 (solid) and 0.05 (dotted). Unlike <q> it
    reaches the q = 1 edge, and splits where p(q | m1) has two peaks.
    ``joint`` (user, 2026-12-02): the heatmap is the median joint p(m1, q) per Msun (log colour scale, four decades
    below the 99.5th percentile) instead of p(q | m1), which is too close to an unreleased collaboration figure.
    The excluded zone m2 < MIN_M is grey below the smooth curve q = MIN_M / m1 (as Fig. 2's chi_p_max): every cell
    with any part above it is coloured (zero density if its centre is below, as the model's window), so no cell left
    blank (NaN) reaches above the curve."""
    ok = A.q_edges[None, 1:] * m_edges[1:, None] >= A.MIN_M                 # any part of the cell has m2 >= MIN_M
    pq = r.p_mass / r.p_mass.sum(2, keepdims=True)
    mq = A.q_c[np.argmax(pq, 2)] if mode else (pq * A.q_c).sum(2)
    img = np.where(ok, np.median(pq, 0) / A.dq, np.nan)
    if joint:
        pj = r.p_mass / (r.p_mass.sum((1, 2), keepdims=True) * A.dlnm * A.dq) / A.m_c[None, :, None]
        img = np.where(ok, np.median(pj, 0), np.nan); del pj
    # cells straddling the m2 = MIN_M curve with their centre excluded have zero density, the darkest colour, which
    # shows through along the grey curve: give them the first valid cell above them in q (user, 2026-12-02)
    cen = A.q_c[None, :] * A.m_c[:, None] >= A.MIN_M
    first = np.argmax(cen, 1)
    for i in np.where(cen.any(1))[0]:
        img[i, ok[i] & ~cen[i]] = img[i, first[i]]
    if hpd:
        P_in = hpd_membership(pq, hpd).mean(0)
    del pq
    p_m, p_mq = r.p_lnm / A.m_c[None], [A.p_m1_given_q_range(r, qr) for qr in A.SUMMARY_Q_RANGES]
    bands(a1, p_m, p_mq)
    a1.set_yscale('log')
    lo = np.nanpercentile(np.nanpercentile(p_m, 5, 0)[vis], 2)
    hi = max(np.nanmax(np.nanpercentile(y, 95, 0)[vis]) for y in [p_m] + p_mq)
    a1.set_ylim(lo / 3, hi * 3)
    a1.set_ylabel(r'$p(m_1)\,[M_\odot^{-1}]$')
    if joint:
        from matplotlib.colors import LogNorm
        top = np.nanpercentile(img[vis], 99.5)
        pc = a2.pcolormesh(m_edges, A.q_edges, np.clip(img, top / 1e4, None).T, cmap='viridis', shading='flat',
                           rasterized=True, norm=LogNorm(top / 1e4, top))
    else:
        pc = a2.pcolormesh(m_edges, A.q_edges, img.T, cmap='viridis', shading='flat', rasterized=True, vmin=0,
                           vmax=np.nanpercentile(img[vis], 99.5))
    m = np.geomspace(m_edges[0], m_edges[-1], 2000)
    a2.fill_between(m, 0., np.minimum(A.MIN_M / m, 1.), color=EXCLUDED_GREY, lw=0, zorder=1.5)
    a2.set_facecolor(EXCLUDED_GREY)
    styles = ('-', ':')[:1 if only90 else 2]             # 90% solid, 99% dotted (user, 2026-10-30); only90: 90% only
    if hpd:
        qq = np.concatenate([[0.], A.q_c, [1.]])                     # to the q = 0, 1 edges: the set can reach them
        P = np.concatenate([P_in[:, :1], P_in, P_in[:, -1:]], 1)
        a2.contour(A.m_c, qq, P.T, levels=[0.05, 0.5], colors='w', linewidths=(0.7, 0.9), linestyles=(':', '-'))
    else:
        for (a, b), ls in zip(((5, 95), (0.5, 99.5)), styles):
            for f in (a, b):
                a2.plot(mx, ext(np.percentile(mq, f, 0)), color='w', lw=0.7, ls=ls)
    a2.set_ylim(0, 1); a2.set_ylabel(r'$q$')
    a2.tick_params(which='both', direction='out')
    dark = lambda ls: Line2D([], [], color='k', lw=0.7, ls=ls)
    if hpd:
        h = rf'{100 * hpd:g}\% HPD of $p(q \mid m_1)$'
        a2.legend([dark('-'), dark(':')], [h + r', in $\geq 50\%$ of draws', h + r', in $\geq 5\%$'], loc='lower right',
                  **dict(LEG, frameon=True, framealpha=0.85, edgecolor='k', linewidth=0.5))
    else:
        stat = r'mode of $q$' if mode else r'$\bar{q}$'
        a2.legend([dark(ls) for ls in styles], [stat + r', 90\%', stat + r', 99\%'][:len(styles)], loc='lower right',
                  **dict(LEG, frameon=True, framealpha=0.85, edgecolor='k', linewidth=0.5))
    for ax in (a1, a2):
        m1_axis(ax, ax is a2)
    a1.tick_params(labelbottom=False)
    return pc


NS = 4                                                          # sub-cells per axis for the m2 transform
lm2_edges = np.linspace(np.log(A.MIN_M), np.log(A.MAX_M), 121)
m2_c = np.exp(0.5 * (lm2_edges[1:] + lm2_edges[:-1]))


def p_m2_given_q_range(r, q_range, m1_range=None):
    """p(m2 | q in q_range[, m1 in m1_range]) per draw, density per Msun on m2_c: each (ln m1, q) cell split into
    NS x NS sub-cells, binned in ln m2 = ln m1 + ln q."""
    du = (np.arange(NS) + 0.5) / NS - 0.5
    lm2 = (A.lnm_c[:, None, None, None] + du[None, :, None, None] * A.dlnm
           + np.log(np.maximum(A.q_c[None, None, :, None] + du[None, None, None, :] * A.dq, 1e-6)))
    idx = np.moveaxis(np.searchsorted(lm2_edges, lm2) - 1, 2, 1).reshape(A.B * A.B, NS * NS)
    keep = ((A.q_c >= q_range[0]) & (A.q_c <= q_range[1]))[None] & np.ones((A.B, 1), bool)
    if m1_range is not None:
        keep = keep & ((A.m_c >= m1_range[0]) & (A.m_c <= m1_range[1]))[:, None]
    keep = keep.ravel()
    W = np.zeros((A.B * A.B, len(m2_c)))
    for k in range(NS * NS):
        good = (idx[:, k] >= 0) & (idx[:, k] < len(m2_c))
        np.add.at(W, (np.where(good)[0], idx[good, k]), keep[good] / NS ** 2)
    out = r.p_mass.reshape(len(r.p_mass), -1).astype(float) @ W
    return out / (out.sum(1, keepdims=True) * np.diff(lm2_edges)[0]) / m2_c[None]


def m2_figure(R):
    """Left: p(m2 | q range) for each of SUMMARY_Q_RANGES (90% bands, medians; colours as in mass_figure) and the
    marginal p(m2) over all q (90%, black lines); right: p(m1) in the same q ranges (as Fig. 1's top panel). One row
    per spin model, shared axes; two columns."""
    fig, axes = plt.subplots(len(R), 2, figsize=(TWO_COL, 1.65 * len(R) + 0.45), sharex=True, sharey=True)
    hi = 0
    for row, (run, r) in zip(axes, R.items()):
        ax, ax1 = row
        for qr, col in zip(A.SUMMARY_Q_RANGES, COLS):
            p2 = p_m2_given_q_range(r, qr)
            lo_, med, hi_ = np.nanpercentile(p2, [5, 50, 95], axis=0)
            ax.fill_between(m2_c, lo_, hi_, color=col, alpha=0.3, lw=0)
            ax.plot(m2_c, med, color=col, lw=1.0)
            hi = max(hi, np.nanmax(hi_[m2_c >= M_MIN]))
            s = (m2_c >= 5) & (m2_c <= 20)
            modes = m2_c[s][np.argmax(p2[:, s], 1)]
            print(f'{RUNS[run]}: mode of p(m2 | {qr[0]} < q < {qr[1]}) in 5-20 Msun: {np.median(modes):.1f} '
                  f'({np.percentile(modes, 5):.1f}-{np.percentile(modes, 95):.1f}) Msun')
        lo_, hi_ = np.nanpercentile(p_m2_given_q_range(r, (0., 1.)), [5, 95], axis=0)
        ax.plot(m2_c, lo_, color='k', lw=0.7); ax.plot(m2_c, hi_, color='k', lw=0.7)
        bands(ax1, r.p_lnm / A.m_c[None], [A.p_m1_given_q_range(r, qr) for qr in A.SUMMARY_Q_RANGES])
        hi = max(hi, max(np.nanmax(np.nanpercentile(A.p_m1_given_q_range(r, qr), 95, 0)[vis])
                         for qr in A.SUMMARY_Q_RANGES))
        for a in row:
            m1_axis(a, False)
            a.text(0.03, 0.07, RUNS[run], transform=a.transAxes, va='bottom', ha='left',
                   bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
        ax.set_ylabel(r'$p(m)\,[M_\odot^{-1}]$')
    axes[-1, 0].set_xlabel(r'$m_2\,[M_\odot]$'); axes[-1, 1].set_xlabel(r'$m_1\,[M_\odot]$')
    axes[0, 0].set_yscale('log'); axes[0, 0].set_ylim(hi * 1e-5, hi * 3)
    fig.legend(*band_legend(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.17 / fig.get_figheight())); fig.subplots_adjust(hspace=0.06, wspace=0.04)
    return fig


# m1 windows around each peak for p(m2 | m1 in window) (user, 2026-10-26: e.g. [15, 25] for the ~20 Msun peak)
M1_WINDOWS = {'10': (8., 12.), '20': (15., 25.), '35': (28., 40.), '60': (45., 75.)}  # unified feature regions (user, 2026-12-11): 8-12, 15-25, 28-40, 45-75 Msun
M1_WINDOW_COLOURS = {'10': 'C0', '20': 'C2', '35': 'C3', '60': 'C1'}


def m2_given_m1_figure(R):
    """p(m2 | m1 in each of M1_WINDOWS), all q (90% bands, medians), one row per spin model, shared axes."""
    fig, axes = plt.subplots(len(R), 1, figsize=(ONE_COL, 1.65 * len(R) + 0.45), sharex=True, sharey=True)
    hi = 0
    for ax, (run, r) in zip(axes, R.items()):
        for name, win in M1_WINDOWS.items():
            p2 = p_m2_given_q_range(r, (0., 1.), win)
            lo_, med, hi_ = np.nanpercentile(p2, [5, 50, 95], axis=0)
            s = m2_c <= win[1]
            col = M1_WINDOW_COLOURS[name]
            ax.fill_between(m2_c[s], lo_[s], hi_[s], color=col, alpha=0.3, lw=0)
            ax.plot(m2_c[s], med[s], color=col, lw=1.0)
            hi = max(hi, np.nanmax(hi_[s & (m2_c >= M_MIN)]))
            modes = m2_c[s][np.argmax(p2[:, s], 1)]
            print(f'{RUNS[run]}: mode of p(m2 | {win[0]:g} < m1 < {win[1]:g}): {np.median(modes):.1f} '
                  f'({np.percentile(modes, 5):.1f}-{np.percentile(modes, 95):.1f}) Msun')
        m1_axis(ax, ax is axes[-1])
        ax.set_ylabel(r'$p(m_2 \mid m_1)\,[M_\odot^{-1}]$')
        ax.text(0.97, 0.93, RUNS[run], transform=ax.transAxes, va='top', ha='right',
                bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    axes[-1].set_xlabel(r'$m_2\,[M_\odot]$')
    axes[0].set_yscale('log'); axes[0].set_ylim(hi * 1e-4, hi * 3)
    handles = [(Patch(color=c, alpha=0.3, lw=0), Line2D([], [], color=c, lw=1.0)) for c in M1_WINDOW_COLOURS.values()]
    labels = [rf'${a:g} < m_1 < {b:g}$' for a, b in M1_WINDOWS.values()]
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight())); fig.subplots_adjust(hspace=0.06)
    return fig


M1_FIXED = (21., 59.)                              # the unequal-mass features (user, 2026-11-10: fixed m1, no window)
M1_FIXED_COLOURS = ('C2', 'C1')                    # as M1_WINDOW_COLOURS['20'], ['60']
Q_HI = A.SUMMARY_Q_RANGES[1]


def p_q_at_m1(r, m1):
    """p(q | m1) per draw at exactly ``m1`` (density in q on A.q_c): each ln m1 column normalized over q, then
    interpolated linearly in ln m1 between the two neighbouring bin centres (no integral over an m1 window)."""
    x = (np.log(m1) - A.lnm_c[0]) / A.dlnm
    i = int(np.floor(x)); w = x - i
    col = lambda j: r.p_mass[:, j].astype(float) / (r.p_mass[:, j].sum(1, keepdims=True) * A.dq)
    return (1 - w) * col(i) + w * col(i + 1)


def m2_fixed_m1_figure(R):
    """Top: p(m2 | m1) at m1 = M1_FIXED, = p(q = m2 / m1 | m1) / m1. Bottom: p(m1 | Q_HI). Flexible: 90% band and
    median; Gaussian: median (dashed). One column."""
    fx = feature_masses()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ONE_COL, 4.2))
    hi = 0
    for m1, col in zip(M1_FIXED, M1_FIXED_COLOURS):
        m2 = A.q_c * m1
        s = m2 >= A.MIN_M
        for run, r in R.items():
            ls, band = ('-', True) if run == 'ppc_gwtc5_k10' else ('--', False)
            p2 = p_q_at_m1(r, m1) / m1
            lo_, med, hi_ = np.percentile(p2, [5, 50, 95], axis=0)
            if band:
                a1.fill_between(m2[s], lo_[s], hi_[s], color=col, alpha=0.3, lw=0)
                hi = max(hi, hi_[s].max())
            a1.plot(m2[s], med[s], color=col, lw=1.0, ls=ls)
            mean = (p2 * m2).sum(1) / p2.sum(1)
            print(f'{RUNS[run]}: <m2 | m1 = {m1:g}> = {np.median(mean):.1f} '
                  f'({np.percentile(mean, 5):.1f}-{np.percentile(mean, 95):.1f}) Msun, '
                  f'mode of the median {m2[s][np.argmax(med[s])]:.1f}')
    a1.set_xscale('log'); a1.set_xlim(A.MIN_M, max(M1_FIXED))
    ticks = [3., 5.] + [float(fx[k]) for k in ('10', '20', '35', '60')]
    a1.set_xticks(ticks, [f'${t:g}$' for t in ticks]); a1.minorticks_off()
    for k in ('10', '20', '35'):
        a1.axvline(float(fx[k]), color='0.6', lw=0.5, alpha=0.7, zorder=3)
    a1.set_yscale('log'); a1.set_ylim(hi * 1e-3, hi * 3)
    a1.set_xlabel(r'$m_2\,[M_\odot]$'); a1.set_ylabel(r'$p(m_2 \mid m_1)\,[M_\odot^{-1}]$')
    h = [(Patch(color=c, alpha=0.3, lw=0), Line2D([], [], color=c, lw=1.0)) for c in M1_FIXED_COLOURS]
    h += [Line2D([], [], color='k', lw=1.0), Line2D([], [], color='k', lw=1.0, ls='--')]
    fig.legend(h, [rf'$m_1 = {m:g}\,M_\odot$' for m in M1_FIXED] + [plot_style.model_name('Flexible') + ' (90\\%)', plot_style.model_name('Gaussian') + ' (median)'],
               loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), **LEG)
    hi = 0
    for run, r in R.items():
        p1 = A.p_m1_given_q_range(r, Q_HI)
        lo_, med, hi_ = ext(q5(p1))
        if run == 'ppc_gwtc5_k10':
            a2.fill_between(mx, lo_, hi_, color='C0', alpha=0.3, lw=0)
            hi = np.nanmax(np.nanpercentile(p1, 95, 0)[vis])
            a2.plot(mx, med, color='C0', lw=1.0)
        else:
            a2.plot(mx, med, color='C0', lw=1.0, ls='--')
    m1_axis(a2)
    a2.set_yscale('log'); a2.set_ylim(hi * 1e-4, hi * 3)
    a2.set_ylabel(rf'$p(m_1 \mid {Q_HI[0]:g} < q < {Q_HI[1]:g})\,[M_\odot^{{-1}}]$')
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight())); fig.subplots_adjust(hspace=0.35)
    return fig


def p_m2_at_q(r, q):
    """p(m2 | q) per draw at exactly ``q`` (density per Msun on m2 = q A.m_c): p(ln m1 | q), interpolated linearly in
    q between the two neighbouring bin centres and normalized over ln m1, is p(ln m2 | q) (ln m2 = ln m1 + ln q)."""
    x = (q - A.q_c[0]) / A.dq
    i = int(np.floor(x)); w = x - i
    col = (1 - w) * r.p_mass[:, :, i].astype(float) + w * r.p_mass[:, :, i + 1].astype(float)
    return col / (col.sum(1, keepdims=True) * A.dlnm) / (q * A.m_c)[None]


def m1_hi_vs_m2_lo_figure(r, label, q_slice=None):
    """p(m1 | q in Q_HI) against p(m2 | q in Q_LO) on one mass axis for one run (user, 2026-11-10; one figure per spin
    model): both normalized conditional densities per Msun, 90% bands and medians; q-range colours as Fig. 1.
    ``q_slice`` = q: p(m2 | q) at exactly that q (p_m2_at_q) instead of the q range, no average over q."""
    q_lo = A.SUMMARY_Q_RANGES[0]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.3))
    hi = 0
    for x, y, col in ((mx, ext(q5(A.p_m1_given_q_range(r, Q_HI))), COLS[1]),
                      ((q_slice * A.m_c, np.percentile(p_m2_at_q(r, q_slice), [5, 50, 95], axis=0), COLS[0])
                       if q_slice else
                       (m2_c, np.nanpercentile(p_m2_given_q_range(r, q_lo), [5, 50, 95], axis=0), COLS[0]))):
        ax.fill_between(x, y[0], y[2], color=col, alpha=0.3, lw=0)
        ax.plot(x, y[1], color=col, lw=1.0)
        hi = max(hi, np.nanmax(y[2][x >= M_MIN]))
    fx = feature_masses()
    feats = [float(fx[k]) for k in ('10', '20', '35', '60')]
    ticks = [3., 5.] + feats + [200.]
    ax.set_xscale('log'); ax.set_xlim(A.MIN_M, A.MAX_M)
    ax.set_xticks(ticks, [f'${t:g}$' for t in ticks]); ax.minorticks_off()
    for t in feats:
        ax.axvline(t, color='0.6', lw=0.5, alpha=0.7, zorder=3)
    ax.set_yscale('log'); ax.set_ylim(hi * 1e-4, hi * 3)
    ax.set_xlabel(r'$m\,[M_\odot]$'); ax.set_ylabel(r'$p(m)\,[M_\odot^{-1}]$')
    ax.text(0.97, 0.93, label, transform=ax.transAxes, va='top', ha='right',
            bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    h = [(Patch(color=c, alpha=0.3, lw=0), Line2D([], [], color=c, lw=1.0)) for c in (COLS[1], COLS[0])]
    lab = [rf'$p(m_1 \mid {Q_HI[0]:g} < q < {Q_HI[1]:g})$',
           rf'$p(m_2 \mid q = {q_slice:g})$' if q_slice else rf'$p(m_2 \mid {q_lo[0]:g} < q < {q_lo[1]:g})$']
    fig.legend(h, lab, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.2 / fig.get_figheight()))
    return fig


def p_lnm2_q(r):
    """Per draw, p(ln m2, q) on (A.lnm_c, A.q_c), density per d ln m2 dq: at fixed q, ln m2 = ln m1 + ln q is a shift
    (unit Jacobian), so each q column of the windowed p(ln m1, q) is interpolated linearly in ln m1 at ln m2 - ln q
    (zero off the m1 grid). float32, (draws, B, B)."""
    P = r.p_mass.astype(np.float32)
    out = np.zeros_like(P)
    for j, q in enumerate(A.q_c):
        x = (A.lnm_c - np.log(q) - A.lnm_c[0]) / A.dlnm
        i = np.floor(x).astype(int); w = (x - i).astype(np.float32)
        ok = (i >= 0) & (i + 1 < A.B)
        out[:, ok, j] = (1 - w[ok]) * P[:, i[ok], j] + w[ok] * P[:, i[ok] + 1, j]
    return out


def m1q_m2q_figure(r, label):
    """Median p(ln m1, q) (left) and p(ln m2, q) (right) for one run (user, 2026-11-10), log colour. Overlays (white):
    solid, constant m1 at the unequal-mass features (21, 59 Msun: vertical on the left, m2 = m1 q on the right);
    dashed, constant m2 at the near-equal-mass features (10, 33 Msun: m1 = m2 / q on the left, vertical on the right).
    A feature at fixed m1 and spread in q runs along the solid lines, one at fixed m2 along the dashed ones."""
    from matplotlib.colors import LogNorm
    fx = feature_masses()
    m1f = [float(fx[k]) for k in ('20', '60')]
    m2f = [float(fx[k]) for k in ('10', '35')]
    img1 = np.median(r.p_mass, 0).astype(float)
    img2 = np.median(p_lnm2_q(r), 0).astype(float)
    vmax = max(img1.max(), img2.max())
    norm = LogNorm(vmin=vmax * 1e-3, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.7), sharey=True)
    m = np.geomspace(A.MIN_M, A.MAX_M, 2000)
    qq = np.linspace(1e-3, 1, 500)
    for ax, img, which in zip(axes, (img1, img2), ('m_1', 'm_2')):
        pc = ax.pcolormesh(m_edges, A.q_edges, np.where(img > 0, img, np.nan).T, norm=norm, cmap='viridis',
                           shading='flat', rasterized=True)
        if which == 'm_1':
            ax.fill_between(m, 0., np.minimum(A.MIN_M / m, 1.), color=EXCLUDED_GREY, lw=0, zorder=1.5)
            for f in m1f:
                ax.axvline(f, color='w', lw=0.8)
            for f in m2f:
                ax.plot(f / qq, qq, color='w', lw=0.8, ls='--')
        else:
            ax.fill_between(m, 0., np.minimum(m / A.MAX_M, 1.), color=EXCLUDED_GREY, lw=0, zorder=1.5)
            for f in m1f:
                ax.plot(f * qq, qq, color='w', lw=0.8)
            for f in m2f:
                ax.axvline(f, color='w', lw=0.8, ls='--')
        ticks = [3., 5.] + sorted(m1f + m2f) + [100.]
        ax.set_xscale('log'); ax.set_xlim(A.MIN_M, 150.); ax.set_ylim(0, 1)
        ax.set_xticks(ticks, [f'${t:g}$' for t in ticks]); ax.minorticks_off()
        ax.tick_params(which='both', direction='out')
        ax.set_xlabel(rf'${which}\,[M_\odot]$')
    axes[0].set_ylabel(r'$q$')
    axes[1].text(0.97, 0.05, label, transform=axes[1].transAxes, va='bottom', ha='right',
                 bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    h = [Line2D([], [], color='k', lw=0.8), Line2D([], [], color='k', lw=0.8, ls='--')]
    lab = [rf'$m_1 = {m1f[0]:g}, {m1f[1]:g}\,M_\odot$', rf'$m_2 = {m2f[0]:g}, {m2f[1]:g}\,M_\odot$']
    fig.legend(h, lab, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 0.92, 1 - 0.2 / fig.get_figheight()))
    cb = fig.colorbar(pc, cax=fig.add_axes([0.93, axes[1].get_position().y0, 0.012, axes[1].get_position().height]))
    cb.set_label(r'median $p(\ln m, q)$')
    return fig


# Fig. 2: the four peak regions (m1 range, q range), in the plan's order (draft/main.tex); the ~20 and ~60 Msun ones
# widened to 15-30 and 45-75 Msun (user, 2026-11-18; were 16-22, 55-65), held in the extra-regions cache
SPIN_PEAK_REGIONS = (((8., 12.), (0.8, 1.0)), ((28., 40.), (0.8, 1.0)), ((15., 25.), (0.3, 0.65)),
                     ((45., 75.), (0.3, 0.65)))
EXTRA_REGIONS = tuple(reg for reg in SPIN_PEAK_REGIONS if reg not in A.REGION_LIST)   # analysis.rebuild_regions


def _region_block(path, regions, n):
    """REGION[:n] of the regions in ``regions`` from the cache file at ``path`` (its attrs['regions'] order)."""
    import h5py
    with h5py.File(path, 'r') as g:
        stored = [((a, b), (c, d)) for a, b, c, d in g.attrs['regions']] if 'regions' in g.attrs else None
        idx = [stored.index(reg) for reg in regions]
        P = g['REGION'][:n, sorted(idx)]
    return P[:, np.argsort(np.argsort(idx))]                                  # back to the order of ``regions``


def region_draws(run, regions):
    """p(chi_eff, chi_p | region) per draw (density, float32, (draws, n_regions, Be, Bp)) for each of ``regions``:
    members of analysis.REGION_LIST from the spin cache, the others from the extra-regions cache
    (analysis.rebuild_regions; notebooks/regions.sbatch), reading only those regions."""
    import glob
    import h5py
    files = sorted(glob.glob(os.path.join(A.REPO, 'results', run, 'chain_*_samples.h5')))
    n = min(len(h5py.File(f, 'r')['log_likelihood']) for f in files)
    main = [reg for reg in regions if reg in A.REGION_LIST]
    extra = [reg for reg in regions if reg not in A.REGION_LIST]
    parts = {}
    for regs, path in ((main, A.post_path), (extra, A.regions_path)):
        if regs:
            P = np.concatenate([_region_block(path(run, f), regs, n) for f in files])
            parts.update({reg: P[:, k] for k, reg in enumerate(regs)})
    P = np.stack([parts[reg] for reg in regions], 1).astype(np.float32)
    P /= P.sum((2, 3), keepdims=True)
    return P / np.float32(A.de * A.dp)


def region_medians(run, regions):
    """Median over draws of region_draws."""
    return np.median(region_draws(run, regions), 0)


def hpd_levels_2d(img, fracs):
    """Density levels of the 2D density ``img`` (on equal cells) enclosing ``fracs`` of its probability."""
    d = np.sort(np.nan_to_num(img).ravel())[::-1]
    c = np.cumsum(d) / d.sum()
    return sorted(d[np.searchsorted(c, f)] for f in fracs)


LABEL_BOX = dict(boxstyle='round,pad=0.25', facecolor='w', alpha=0.85, edgecolor='k', linewidth=0.5)
SLICE_COLOURS = ('C0', 'C3')                     # as analysis.spin_region_figure (blue, red)


def region_label(mr, qr):
    return rf'$m_1 \in [{mr[0]:g}, {mr[1]:g}]\,M_\odot$' '\n' rf'$q \in [{qr[0]:g}, {qr[1]:g}]$'


SPIN_CMAP_MODELS = 'Blues'     # Fig. 2 (both models): the Flexible median in its own colour, so the red Gaussian
                               # contour reads against it (MM, 2026-12-09: red and black had poor contrast on inferno)


def spin_heatmap(ax, med_f, med_g, norm, slices=False, contour=None, cmap='inferno', flex_contour=None):
    """The flexible model's median p(chi_eff, chi_p) (heatmap) and the Gaussian model's 50% / 90% regions; with
    ``slices``, dashed lines at the slice values (analysis.REGION_CHI_P_SLICES, REGION_CHI_EFF_SLICES); with
    ``flex_contour`` a colour, also the flexible median's own 90% region in it (MM, 2026-12-15: blue line contours)."""
    pcm = ax.pcolormesh(A.e_edges, A.p_edges, np.where(med_f > 0, med_f, np.nan).T, norm=norm, cmap=cmap,
                        shading='flat', rasterized=True)
    if flex_contour is not None:
        ax.contour(A.e_c, A.p_c, med_f.T, levels=hpd_levels_2d(med_f, (0.9,)), colors=flex_contour, linewidths=0.9)
    if contour is None:                                    # the Gaussian's 50% / 90% regions
        ax.contour(A.e_c, A.p_c, med_g.T, levels=hpd_levels_2d(med_g, (0.9, 0.5)), colors='c', linewidths=(0.7, 1.0),
                   linestyles=('--', '-'))
    else:                                                  # its 90% region only, in the colour ``contour``
        ax.contour(A.e_c, A.p_c, med_g.T, levels=hpd_levels_2d(med_g, (0.9,)), colors=contour, linewidths=0.9)
    if slices:
        for v, c in zip(A.REGION_CHI_P_SLICES, SLICE_COLOURS):
            ax.axhline(A.p_c[_bin(A.p_edges, v)], color=c, lw=0.8, ls='--')
        for v, c in zip(A.REGION_CHI_EFF_SLICES, SLICE_COLOURS):
            ax.axvline(A.e_c[_bin(A.e_edges, v)], color=c, lw=0.8, ls='--')
    ax.set_xlim(*A.REGION_CHI_EFF_RANGE); ax.set_ylim(0, 1)
    ax.tick_params(which='both', direction='out')
    return pcm


def _bin(edges, v):
    return int(np.clip(np.searchsorted(edges, v, side='right') - 1, 0, len(edges) - 2))


def spin_block(fig, spec, Df, med_g, mr, qr, norm, label=True, ylabel=True, xlabel=True, fontsize=7):
    """A heatmap with slice panels above (along chi_eff at fixed chi_p) and to the right (along chi_p at fixed
    chi_eff): the flexible model's median and 90% band over draws (Df: draws, Be, Bp) in the slice colours."""
    sub = spec.subgridspec(2, 2, width_ratios=(3, 1.1), height_ratios=(1.1, 3), hspace=0.05, wspace=0.05)
    ax_m, ax_t, ax_r = fig.add_subplot(sub[1, 0]), fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 1])
    pcm = spin_heatmap(ax_m, np.median(Df, 0), med_g, norm, slices=True)
    lo_d, hi_d = norm.vmin, norm.vmax * 2
    for v, c in zip(A.REGION_CHI_P_SLICES, SLICE_COLOURS):
        lo, md, hi = np.percentile(Df[:, :, _bin(A.p_edges, v)], [5, 50, 95], axis=0)
        ax_t.fill_between(A.e_c, np.maximum(lo, lo_d), np.maximum(hi, lo_d), color=c, alpha=0.3, lw=0)
        ax_t.plot(A.e_c, np.maximum(md, lo_d), color=c, lw=0.8)
    for v, c in zip(A.REGION_CHI_EFF_SLICES, SLICE_COLOURS):
        lo, md, hi = np.percentile(Df[:, _bin(A.e_edges, v), :], [5, 50, 95], axis=0)
        ax_r.fill_betweenx(A.p_c, np.maximum(lo, lo_d), np.maximum(hi, lo_d), color=c, alpha=0.3, lw=0)
        ax_r.plot(np.maximum(md, lo_d), A.p_c, color=c, lw=0.8)
    ax_t.set_yscale('log'); ax_t.set_ylim(lo_d, hi_d); ax_t.set_xlim(ax_m.get_xlim())
    ax_r.set_xscale('log'); ax_r.set_xlim(lo_d, hi_d); ax_r.set_ylim(0, 1)
    ax_t.tick_params(labelbottom=False, labelleft=False, which='both')
    ax_r.tick_params(labelleft=False, labelbottom=False, which='both')
    if xlabel:
        ax_m.set_xlabel(r'$\chi_\mathrm{eff}$')
    else:
        ax_m.tick_params(labelbottom=False)
    if ylabel:
        ax_m.set_ylabel(r'$\chi_p$')
    else:
        ax_m.tick_params(labelleft=False)
    if label:
        ax_m.text(0.04, 0.96, region_label(mr, qr), transform=ax_m.transAxes, va='top', ha='left', fontsize=fontsize,
                  bbox=LABEL_BOX)
    return ax_m, pcm


EXCLUDED_GREY = '0.65'                           # outside the physical (chi_eff, chi_p) window
GRID = dict(color='0.6', lw=0.5, alpha=0.7, zorder=3)   # Fig. 1's reference lines (mass_figure)
FLEX_COLOUR, GAUSS_COLOUR = (plot_style.MODEL_COLOURS[k] for k in ('Flexible', 'Gaussian'))   # as every figure (MM)
FLEX_NAME, GAUSS_NAME = (plot_style.model_name(k) for k in ('Flexible', 'Gaussian'))


def marginal_block(fig, spec, Df, Dg, mr, qr, norm, ylabel=True, fontsize=6, xlabel=True, prefix=''):
    """The flexible model's median heatmap and the Gaussian model's contours (spin_heatmap), with the 1D marginals
    p(chi_eff | region) above and p(chi_p | region) to the right (Df, Dg: draws, Be, Bp densities): the flexible
    model's median and 90% band, the Gaussian model's 90% interval only (lines; its 90% region on the heatmap). Each
    marginal axis fits its own block's 90% bands (user, 2026-10-30); the region outside the physical (chi_eff, chi_p)
    window is grey, bounded by the smooth curve model.chi_p_max(chi_eff, q) at the region's largest q (the upper edge of
    its last q bin; chi_p_max grows with q), which covers every empty heatmap bin; gridlines on the major ticks in
    Fig. 1's grey."""
    sub = spec.subgridspec(2, 2, width_ratios=(3, 1.1), height_ratios=(1.1, 3), hspace=0.05, wspace=0.05)
    ax_m, ax_t, ax_r = fig.add_subplot(sub[1, 0]), fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 1])
    from matplotlib.ticker import MultipleLocator
    from model import chi_p_max
    pcm = spin_heatmap(ax_m, np.median(Df, 0), np.median(Dg, 0), norm, contour=GAUSS_COLOUR, cmap=SPIN_CMAP_MODELS,
                       flex_contour=FLEX_COLOUR)
    q_top = A.q_edges[1:][(A.q_c >= qr[0]) & (A.q_c <= qr[1])].max()   # bins belong to a region by their centres
    e = np.linspace(-1., 1., 2001)
    ax_m.fill_between(e, chi_p_max(e, q_top), 1.01, color=EXCLUDED_GREY, lw=0, zorder=1.5)
    ex, px = np.repeat(A.e_edges, 2)[1:-1], np.repeat(A.p_edges, 2)[1:-1]
    step = lambda y: np.repeat(y, 2)
    lo, md, hi = np.percentile(Df.sum(2) * A.dp, [5, 50, 95], axis=0)              # p(chi_eff | region)
    e_in = (A.e_c >= A.REGION_CHI_EFF_RANGE[0]) & (A.e_c <= A.REGION_CHI_EFF_RANGE[1])
    g_e, g_p = (np.percentile(Dg.sum(a) * d, [5, 95], axis=0) for a, d in ((2, A.dp), (1, A.de)))
    top_e = 1.08 * max(hi[e_in].max(), g_e[1][e_in].max())
    # both models through the bin centres (MM, 2026-12-09: no mix of steps and lines)
    ax_t.fill_between(A.e_c, lo, hi, color=FLEX_COLOUR, alpha=0.3, lw=0)
    ax_t.plot(A.e_c, md, color=FLEX_COLOUR, lw=0.8)
    lo, md, hi = np.percentile(Df.sum(1) * A.de, [5, 50, 95], axis=0)              # p(chi_p | region)
    ax_r.fill_betweenx(A.p_c, lo, hi, color=FLEX_COLOUR, alpha=0.3, lw=0)
    ax_r.plot(md, A.p_c, color=FLEX_COLOUR, lw=0.8)
    top_p = 1.08 * max(hi.max(), g_p[1].max())
    for y in g_e:                                           # the Gaussian is continuous: through the bin centres
        ax_t.plot(A.e_c, y, color=GAUSS_COLOUR, lw=0.6)
    for y in g_p:
        ax_r.plot(y, A.p_c, color=GAUSS_COLOUR, lw=0.6)
    ax_t.set_xlim(ax_m.get_xlim()); ax_t.set_ylim(0, top_e)
    ax_r.set_ylim(0, 1); ax_r.set_xlim(0, top_p)
    for ax in (ax_m, ax_r):                                 # chi_p ticks every 0.2
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
    for ax, axis in ((ax_m, 'both'), (ax_t, 'x'), (ax_r, 'y')):    # gridlines on the major ticks, as Fig. 1's
        ax.grid(True, which='major', axis=axis, **GRID)
    ax_t.tick_params(labelbottom=False, labelleft=False, which='both', direction='out')
    ax_r.tick_params(labelleft=False, labelbottom=False, which='both', direction='out')
    if xlabel:
        ax_m.set_xlabel(r'$\chi_\mathrm{eff}$')
    else:
        ax_m.tick_params(labelbottom=False)
    if ylabel:
        ax_m.set_ylabel(r'$\chi_p$')
    else:
        ax_m.tick_params(labelleft=False)
    ax_m.text(0.04, 0.96, prefix + region_label(mr, qr), transform=ax_m.transAxes, va='top', ha='left', fontsize=fontsize,
              bbox=LABEL_BOX)
    return ax_m, pcm


def slice_legend_handles():
    return ([Line2D([], [], color=c, lw=0.8, ls='--') for c in SLICE_COLOURS],
            [rf'$\chi_p = {a:g}$, $\chi_\mathrm{{eff}} = {b:g}$' for a, b in zip(A.REGION_CHI_P_SLICES,
                                                                               A.REGION_CHI_EFF_SLICES)])


def spin_peaks_figure(slices=False, marginals=False, grid=False):
    """Fig. 2: one panel per peak region: the flexible model's median p(chi_eff, chi_p | region) (log colour scale,
    shared) and the Gaussian model's 50% / 90% regions (contours). ``slices``: each panel with slice panels (median
    and 90% over draws) above and to the right, as analysis.spin_region_figure. ``marginals``: the side panels show
    the 1D marginals p(chi_eff | region), p(chi_p | region) of both models instead (median and 90% band; user,
    2026-10-30), the legend above the panels. ``grid`` (with ``marginals``; user, 2026-12-01): 2 x 2, m1 increasing left to
    right and q increasing bottom to top (top row the q ~ 1 peaks at ~10 and ~35 Msun, bottom row the q ~ 0.5 features
    at ~20 and ~60 Msun), one column wide."""
    from matplotlib.colors import LogNorm
    Df = region_draws('ppc_gwtc5_k10', SPIN_PEAK_REGIONS)
    if marginals:
        Dg = region_draws('ppc_gwtc5_k100_gauss', SPIN_PEAK_REGIONS)
        Mg = np.median(Dg, 0)
    else:
        Mg = region_medians('ppc_gwtc5_k100_gauss', SPIN_PEAK_REGIONS)
    Mf = np.median(Df, 0)
    norm = LogNorm(vmin=A.REGION_DENSITY_MIN, vmax=np.nanmax(Mf))
    handles = [Line2D([], [], color='c', lw=1.0), Line2D([], [], color='c', lw=0.7, ls='--')]
    names = ['Gaussian, 50\\%', 'Gaussian, 90\\%']
    if marginals and grid:
        fig = plt.figure(figsize=(ONE_COL, 4.05))      # colour bar below the panels (MM), so they take the full width
        gs = fig.add_gridspec(2, 2, left=0.12, right=0.985, bottom=0.165, top=0.935, wspace=0.1, hspace=0.12)
        hi_q = [k for k, (_, qr) in enumerate(SPIN_PEAK_REGIONS) if qr[0] >= 0.8]
        lo_q = [k for k in range(len(SPIN_PEAK_REGIONS)) if k not in hi_q]
        for row, ks in enumerate((hi_q, lo_q)):
            for col, k in enumerate(sorted(ks, key=lambda k: SPIN_PEAK_REGIONS[k][0][0])):
                mr, qr = SPIN_PEAK_REGIONS[k]
                ax, pcm = marginal_block(fig, gs[row, col], Df[:, k], Dg[:, k], mr, qr, norm, ylabel=col == 0,
                                         xlabel=row == 1, fontsize=5.5)
                if row == 1 and col == 0:
                    ref_lo = ax
                if row == 0 and col == 0:
                    ref_hi = ax
        from matplotlib.patches import Patch
        fig.legend([(Patch(color=FLEX_COLOUR, alpha=0.3, lw=0), Line2D([], [], color=FLEX_COLOUR, lw=0.8)),
                    Line2D([], [], color=GAUSS_COLOUR, lw=0.8)],
                   [FLEX_NAME + ', median and 90\\%', GAUSS_NAME + ', 90\\%'], loc='upper center', ncol=2,
                   bbox_to_anchor=(0.5, 1.0), **LEG)
        x0, x1 = ref_lo.get_position().x0, 0.985
        cax = fig.add_axes([x0, 0.045, x1 - x0, 0.016])
        cb = fig.colorbar(pcm, cax=cax, orientation='horizontal')
        cb.set_label(r'$p(\chi_\mathrm{eff}, \chi_p \mid m_1, q)$, ' + FLEX_NAME + ' median', fontsize=7, labelpad=1)
        cb.ax.tick_params(which='both', direction='out', labelsize=6.5)
        return fig
    if marginals:
        fig = plt.figure(figsize=(TWO_COL, 2.45))
        gs = fig.add_gridspec(1, len(SPIN_PEAK_REGIONS), left=0.065, right=0.915, bottom=0.17, top=0.88, wspace=0.12)
        for k, ((mr, qr), f, g) in enumerate(zip(SPIN_PEAK_REGIONS, np.moveaxis(Df, 1, 0), np.moveaxis(Dg, 1, 0))):
            ref, pcm = marginal_block(fig, gs[0, k], f, g, mr, qr, norm, ylabel=k == 0)
        from matplotlib.patches import Patch
        fig.legend([(Patch(color=FLEX_COLOUR, alpha=0.3, lw=0), Line2D([], [], color=FLEX_COLOUR, lw=0.8)),
                    Line2D([], [], color=GAUSS_COLOUR, lw=0.8)],
                   [FLEX_NAME + ', median and 90\\%', GAUSS_NAME + ', 90\\%'], loc='upper center', ncol=2,
                   bbox_to_anchor=(0.5, 1.0), **LEG)
    elif not slices:
        fig, axes = plt.subplots(1, len(SPIN_PEAK_REGIONS), figsize=(TWO_COL, 2.05), sharey=True)
        for ax, (mr, qr), f, g in zip(axes, SPIN_PEAK_REGIONS, Mf, Mg):
            pcm = spin_heatmap(ax, f, g, norm)
            ax.set_xlabel(r'$\chi_\mathrm{eff}$')
            ax.text(0.04, 0.96, region_label(mr, qr), transform=ax.transAxes, va='top', ha='left', fontsize=7,
                    bbox=LABEL_BOX)
        axes[0].set_ylabel(r'$\chi_p$')
        axes[-1].legend(handles, names, loc='lower right', labelcolor='w', **LEG)
        fig.tight_layout(rect=(0, 0, 0.93, 1)); fig.subplots_adjust(wspace=0.06)
        ref = axes[0]
    else:
        fig = plt.figure(figsize=(TWO_COL, 2.45))
        gs = fig.add_gridspec(1, len(SPIN_PEAK_REGIONS), left=0.065, right=0.915, bottom=0.17, top=0.86, wspace=0.12)
        for k, ((mr, qr), D, g) in enumerate(zip(SPIN_PEAK_REGIONS, np.moveaxis(Df, 1, 0), Mg)):
            ref, pcm = spin_block(fig, gs[0, k], D, g, mr, qr, norm, ylabel=k == 0, fontsize=6)
        h2, n2 = slice_legend_handles()
        fig.legend(handles + h2, names + n2, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0), **LEG)
    pos = ref.get_position()
    cax = fig.add_axes([0.935, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(pcm, cax=cax); cb.set_label(r'$p(\chi_\mathrm{eff}, \chi_p \mid m_1, q)$', fontsize=7)
    cb.ax.tick_params(which='both', direction='out')
    return fig


TALK_REGIONS = SPIN_PEAK_REGIONS                 # Fig. 2's regions (user, 2026-11-18)


def talk_figures(r):
    """For talks (user, 2026-11-18): Fig. 1 (p(m1 | q range) above p(q | m1), the flexible run) on the left, the peak
    regions boxed on the p(q | m1) panel and numbered by mass (10, 20, 35, 60 Msun -> 1-4), and on the right their
    spin distributions as Fig. 2 (marginal_block: flexible median heatmap, Gaussian 90% contour, the marginals
    p(chi_eff | region) above and p(chi_p | region) to the right). Returns {suffix: figure}: '_1' ... '_4', one region
    each, its spin block filling the right side, joined to its box by two lines; '' all four in a 2 x 2 grid
    (near-equal-mass features on top, unequal-mass below, as on the q axis). One colour scale for all five."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import ConnectionPatch, Patch, Rectangle
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
                         'legend.fontsize': 10, 'lines.linewidth': 1.4})
    regions = sorted(TALK_REGIONS, key=lambda reg: reg[0][0])                     # numbered by mass
    Df = region_draws('ppc_gwtc5_k10', regions)
    Dg = region_draws('ppc_gwtc5_k100_gauss', regions)
    snorm = LogNorm(vmin=A.REGION_DENSITY_MIN, vmax=np.nanmax(np.median(Df, 0)))
    right = dict(left=0.6, right=0.9, bottom=0.11, top=0.93)

    def base(selected=None):
        fig = plt.figure(figsize=(9.6, 4.75))         # small, so the fonts read large (user, 2026-11-18)
        gl = fig.add_gridspec(2, 1, left=0.075, right=0.43, bottom=0.11, top=0.9, hspace=0.06)
        a1 = fig.add_subplot(gl[0]); a2 = fig.add_subplot(gl[1], sharex=a1)
        pc = mass_panels(fig, a1, a2, r)
        a1.legend(*band_legend(), loc='lower left', ncol=3, bbox_to_anchor=(0., 1.0), **LEG)
        cb = fig.colorbar(pc, cax=a2.inset_axes([1.015, 0, 0.025, 1])); cb.set_label(r'$p(q \mid m_1)$')
        cb.ax.tick_params(which='both', direction='out')
        for k, (mr, qr) in enumerate(regions):
            on = selected is None or k == selected
            a2.add_patch(Rectangle((mr[0], qr[0]), mr[1] - mr[0], qr[1] - qr[0], fill=False, ec='k',
                                   lw=2.2 if selected == k else 1.4, alpha=1. if on else 0.45, zorder=4))
            above = qr[1] < 0.95                                 # number above the box, or below it at q = 1
            a2.text(np.sqrt(mr[0] * mr[1]), qr[1] + 0.015 if above else qr[0] - 0.015, f'{k + 1}', color='k',
                    ha='center', va='bottom' if above else 'top', fontsize=11, zorder=4, alpha=1. if on else 0.45,
                    bbox=dict(boxstyle='round,pad=0.12', fc='w', ec='k', lw=0.5, alpha=0.85 if on else 0.4))
        fig.legend([(Patch(color=FLEX_COLOUR, alpha=0.3, lw=0), Line2D([], [], color=FLEX_COLOUR, lw=0.8)),
                    Line2D([], [], color=GAUSS_COLOUR, lw=0.8)], [FLEX_NAME + ', median and 90\\%', GAUSS_NAME + ', 90\\%'],
                   loc='upper center', ncol=2, bbox_to_anchor=(0.75, 1.0), **LEG)
        return fig, a2

    def colourbar(fig, ax_top, ax_bot, pcs):
        top, bot = ax_top.get_position(), ax_bot.get_position()
        cb2 = fig.colorbar(pcs, cax=fig.add_axes([0.915, bot.y0, 0.012, top.y1 - bot.y0]))
        cb2.set_label(r'$p(\chi_\mathrm{eff}, \chi_p \mid m_1, q)$, flexible median')
        cb2.ax.tick_params(which='both', direction='out')

    figs = {}
    for k, ((mr, qr), f, g) in enumerate(zip(regions, np.moveaxis(Df, 1, 0), np.moveaxis(Dg, 1, 0))):
        fig, a2 = base(k)
        spec = fig.add_gridspec(1, 1, **right)[0, 0]
        ax_m, pcs = marginal_block(fig, spec, f, g, mr, qr, snorm, fontsize=11, prefix=f'{k + 1}: ')
        for (m, q), y in (((mr[1], qr[1]), 1.), ((mr[1], qr[0]), 0.)):   # the box's right corners to the panel's left
            fig.add_artist(ConnectionPatch((m, q), (0., y), coordsA='data', coordsB='axes fraction', axesA=a2,
                                           axesB=ax_m, color='k', lw=1.2, zorder=5))
        colourbar(fig, ax_m, ax_m, pcs)
        figs[f'_{k + 1}'] = fig
    fig, _ = base()
    gr = fig.add_gridspec(2, 2, hspace=0.1, wspace=0.1, **right)
    slots = sorted(range(len(regions)), key=lambda k: (-regions[k][1][0], regions[k][0][0]))   # q ~ 1 on top
    mains = {}
    for slot, k in enumerate(slots):
        (mr, qr), f, g = regions[k], Df[:, k], Dg[:, k]
        mains[slot], pcs = marginal_block(fig, gr[slot // 2, slot % 2], f, g, mr, qr, snorm, ylabel=slot % 2 == 0,
                                          fontsize=7, xlabel=slot // 2 == 1, prefix=f'{k + 1}: ')
    colourbar(fig, mains[1], mains[3], pcs)
    figs[''] = fig
    return figs


def feature_masses():
    """The draft's peak labels, \\featTen etc. in draft/preamble.tex (shared by letter and SM since 2026-12-06), keyed as
    peak_fits.PEAKS ('10', '35', '20', '60')."""
    import re
    tex = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'draft', 'preamble.tex')).read()
    names = {'10': 'Ten', '20': 'Twenty', '35': 'ThirtyFive', '60': 'Sixty'}
    return {k: re.search(r'\\newcommand\{\\feat' + v + r'\}\{(\d+)', tex).group(1) for k, v in names.items()}


def bookkeeping_figure():
    """Fig. 3: (a) each peak's location against the mean q of its peak (joint fits; Gaussian KDE, no reflection, 90% solid
    and 50% dashed; both spin models); (b) the retained fraction mu_hi / <m1 (1 + q)>_lo for both pairs, the lower peak's mean total mass from
    binaries drawn from its fitted Gaussians (peak_pairs.mc_total_mass)."""
    import window_fits_fig as W
    import peak_pairs as PP
    from peak_fits import PEAKS
    post, _ = W.load()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ONE_COL, 4.5), gridspec_kw=dict(height_ratios=(1.3, 1)))
    colours = dict(plot_style.MODEL_COLOURS)
    for name, (_, win, _) in PEAKS.items():
        pad = 0.3                                           # plain (unreflected) KDE: let the contours close
        X, Y = np.meshgrid(np.linspace(np.log(win[0]) - pad, np.log(win[1]) + pad, 150), np.linspace(-pad, 1 + pad, 150))
        grid = np.vstack([X.ravel(), Y.ravel()])
        for run, (label, _) in W.RUNS.items():
            st = post[run][name]
            xy = np.vstack([np.log(st['mu']), st['qmean']])
            dens = gaussian_kde(xy)
            a1.contour(np.exp(X), Y, dens(grid).reshape(X.shape), levels=sorted(W.hpd_levels(dens, xy)),
                       colors=colours[label], linewidths=(1.0, 0.7), linestyles=('-', '--'))
    m1_axis(a1, True); a1.set_xlim(4, 110)
    a1.set_xlabel(r'peak location $\mu\,[M_\odot]$'); a1.set_ylabel(r'mean $q$ of the peak'); a1.set_ylim(0, 1)
    a1.legend([Line2D([], [], color=c, lw=1.0) for c in colours.values()], [plot_style.model_name(k) for k in colours], loc='lower left', **LEG)
    bins = np.linspace(0.6, 1.5, 46)
    pair_col = {('10', '20'): 'C2', ('35', '60'): 'C1'}
    for run, (label, _) in PP.RUN_LABELS.items():
        for pair, col in pair_col.items():
            st = PP.pair_stats(run, *pair)
            a2.hist(st['retained_mean'], bins=bins, density=True, histtype='step', color=col, lw=1.0,
                    ls='-' if label == 'Flexible' else '--')
    a2.axvline(PP.pair_stats(next(iter(PP.RUN_LABELS)), *PP.PAIRS[0])['nr'], color='k', lw=0.8, ls=':')   # NR M_f / M (~0.952)
    a2.axvspan(1., bins[-1], color='0.92', zorder=0, lw=0)
    a2.set_xlim(bins[0], bins[-1]); a2.set_yticks([])
    a2.set_xlabel(r"$\langle m_1 \rangle[\textrm{feature B}] \,/\, \langle M_\mathrm{tot} \rangle[\textrm{feature A}]$"); a2.set_ylabel('density')
    handles = ([Line2D([], [], color=c, lw=1.0) for c in pair_col.values()] +
               [Line2D([], [], color='0.3', lw=1.0), Line2D([], [], color='0.3', lw=1.0, ls='--')])
    f = feature_masses()
    labels = [rf'A $= {f[lo]}$, B $= {f[hi]}\,M_\odot$' for lo, hi in pair_col] + [FLEX_NAME, GAUSS_NAME]
    a2.set_ylim(0, 1.6 * a2.get_ylim()[1])                  # headroom: the legend above the histograms
    a2.legend(handles, labels, loc='upper right', **LEG)
    for ax, t in ((a1, '(a)'), (a2, '(b)')):
        ax.text(0.97 if ax is a1 else 0.03, 0.96, t, transform=ax.transAxes, va='top',
                ha='right' if ax is a1 else 'left')
    fig.tight_layout(); fig.subplots_adjust(hspace=0.38)
    return fig


RETAIN = 0.95          # remnant mass / total mass (~5% radiated)
NS_REM = 4             # sub-cells per (ln m1, q) cell edge when binning m_rem = RETAIN m1 (1 + q)


def remnant_matrix(q_band):
    """(B*B, B) weights taking the windowed p(ln m1, q) cell probabilities to p(ln m_rem, q in q_band) per d ln m on
    A.lnm_edges, m_rem = RETAIN m1 (1 + q): each cell split into NS_REM x NS_REM sub-cells, binned by their centres."""
    du = (np.arange(NS_REM) + 0.5) / NS_REM - 0.5
    lr = (np.log(RETAIN) + A.lnm_c[:, None, None, None] + du[None, :, None, None] * A.dlnm
          + np.log1p(A.q_c[None, None, :, None] + du[None, None, None, :] * A.dq))          # (Bm, NS, Bq, NS)
    idx = np.floor((lr - A.lnm_edges[0]) / A.dlnm).astype(int)
    idx = np.moveaxis(idx, 2, 1).reshape(A.B * A.B, NS_REM ** 2)
    keep = np.broadcast_to(((A.q_c >= q_band[0]) & (A.q_c <= q_band[1]))[None], (A.B, A.B)).ravel()
    W = np.zeros((A.B * A.B, A.B))
    for k in range(NS_REM ** 2):
        ok = keep & (idx[:, k] >= 0) & (idx[:, k] < A.B)
        np.add.at(W, (np.nonzero(ok)[0], idx[ok, k]), 1. / NS_REM ** 2)
    return W * A.dq                                # cell probability = p dlnm dq; per d ln m_rem: / dlnm cancels dlnm


def remnant_densities(r, qa, qb):
    """Per draw, on the ln m1 grid and from the same normalized windowed p(ln m1, q) (so their ratio is a count
    ratio): the remnants of the near-equal-mass band, p(ln m_rem, q in qa), and the primaries of the low-q band,
    p(ln m1, q in qb), both per d ln m."""
    P = r.p_mass.reshape(len(r.p_mass), -1).astype(float)
    rem = P @ remnant_matrix(qa)
    selb = (A.q_c >= qb[0]) & (A.q_c <= qb[1])
    prim = r.p_mass[:, :, selb].astype(float).sum(2) * A.dq
    return rem, prim


def remnant_figure(R, low_frac=0.01):
    """Remnant check (user, 2026-11-08): top, 90% bands (and medians) of p(ln m_rem, 0.8 < q < 1), the remnant mass
    m_rem = 0.95 m1 (1 + q) of the near-equal-mass binaries, and of p(ln m1, 0.3 < q < 0.65), the primaries of the low-q
    binaries; bottom, their ratio per draw (median, 90%) on a log scale, the number of low-q primaries per near-equal-mass
    remnant at that mass (top on a log scale: the narrow ~18 Msun remnant peak would hide the rest). If the low-q primaries are those remnants, the ratio is flat in m (its level, the yield, is
    not a retention fraction). Unstable where the remnant density is small: masses where its median is below low_frac
    of its maximum are greyed. One column per spin model; vertical lines at the draft's peak labels (featTwenty, featSixty)."""
    from peak_fits import PEAKS
    qa, qb = PEAKS['10'][0], PEAKS['20'][0]
    f = feature_masses()
    fig, axes = plt.subplots(2, len(R), figsize=(TWO_COL, 3.6), sharex=True, sharey='row',
                             gridspec_kw=dict(height_ratios=(1, 1), hspace=0.06, wspace=0.06), squeeze=False)
    cols = {'rem': 'C9', 'prim': 'C1'}
    m = A.m_c; sel = (m >= M_MIN) & (m <= 150)
    for j, (run, r) in enumerate(R.items()):
        rem, prim = remnant_densities(r, qa, qb)
        a1, a2 = axes[0, j], axes[1, j]
        for y, c in ((rem, cols['rem']), (prim, cols['prim'])):
            lo, md, hi = np.percentile(y, [5, 50, 95], axis=0)
            a1.fill_between(m[sel], lo[sel], hi[sel], color=c, alpha=0.3, lw=0)
            a1.plot(m[sel], md[sel], color=c, lw=0.9)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = prim / rem
        lo, md, hi = np.nanpercentile(np.where(np.isfinite(ratio), ratio, np.nan), [5, 50, 95], axis=0)
        a2.fill_between(m[sel], lo[sel], hi[sel], color='0.3', alpha=0.3, lw=0)
        a2.plot(m[sel], md[sel], color='k', lw=0.9)
        med_rem = np.median(rem, 0)
        low = med_rem < low_frac * med_rem[sel].max()
        for ax in (a1, a2):
            for k in np.nonzero(low & sel)[0]:
                ax.axvspan(m_edges[k], m_edges[k + 1], color='0.92', lw=0, zorder=0)
            for key in ('20', '60'):
                ax.axvline(float(f[key]), color='0.5', lw=0.6, ls=':')
            ax.grid(True, which='major', axis='y', **GRID)
        a2.set_yscale('log'); a2.set_ylim(1e-2, 1e2)
        m1_axis(a2, True); a2.set_xlim(M_MIN, 150)
        a1.text(0.03, 0.95, RUNS[run], transform=a1.transAxes, va='top', ha='left')
        a1.set_yscale('log'); a1.set_ylim(1e-3, 10)
    axes[0, 0].set_ylabel(r'$p(\ln m)$')
    axes[1, 0].set_ylabel(r'$p_{\rm B}(\ln m_1) / p_{\rm A}(\ln m_{\rm rem})$')
    axes[0, -1].legend([Line2D([], [], color=c, lw=0.9) for c in cols.values()],
                       [rf'A: $m_{{\rm rem}} = {RETAIN:g}\,M_{{\rm tot}}$, ${qa[0]:g} < q < {qa[1]:g}$',
                        rf'B: $m_1$, ${qb[0]:g} < q < {qb[1]:g}$'], loc='upper right', **LEG)
    return fig


def add_chi_p_moments(r):
    """Append the per-cell chi_p mean and sd (MOM[..., 2:4] of the spin cache) to load_light's MOM[..., :2]."""
    import glob
    import h5py
    files = sorted(glob.glob(os.path.join(A.REPO, 'results', r.run, 'chain_*_samples.h5')))
    mp = np.concatenate([h5py.File(A.post_path(r.run, f), 'r')['MOM'][:r.n_draws, ..., 2:4] for f in files])
    r.MOM = np.concatenate([r.MOM, mp.astype(r.MOM.dtype)], -1)


def chi_data(r, core, spin='chi_eff'):
    chi = lambda qr=None: A.q_averaged_moments(r, qr, names=(spin,), core=core)[spin]
    allq, byq = chi(), [chi(qr) for qr in A.SUMMARY_Q_RANGES]
    return {'mean': (allq['mean'], [x['mean'] for x in byq]), 'sd': (allq['sd'], [x['sd'] for x in byq])}


def chi_prior_data(r, core, spin='chi_eff'):
    """As chi_data, for the empirical-Bayes spin prior draws of macros/spin_prior.py (each with its posterior draw's
    mass field, so the same p(q | m1))."""
    from types import SimpleNamespace
    d = np.load(os.path.join(A.REPO, 'results', 'post_processing', f'{r.run}_spin_prior.npz'))
    rp = SimpleNamespace(p_mass=r.p_mass[d['draws']], MOM=d['MOM'], MOM_CORE=d['MOM_CORE'])
    return chi_data(rp, core, spin)


def prior_lines(ax, allq, byq):
    """The prior's 90% interval: dashed lines in each q range's colour, grey dashed for all q."""
    for y, col in zip(byq, COLS):
        for f in (5, 95):
            ax.plot(mx, ext(np.nanpercentile(y, f, 0)), color=col, lw=0.8, ls='--')
    for f in (5, 95):
        ax.plot(mx, ext(np.nanpercentile(allq, f, 0)), color='0.45', lw=0.7, ls='--')


SD_TICKS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def log_sd_axis(ax, lo, hi):
    """Log y axis for a spin sd, from lo to hi (the bands' 5% and 95% extremes), labelled at SD_TICKS."""
    lo, hi = max(lo, 5e-3) / 1.15, hi * 1.15
    ax.set_yscale('log'); ax.set_ylim(lo, hi)
    ticks = [t for t in SD_TICKS if lo <= t <= hi]
    ax.set_yticks(ticks, [f'${t:g}$' for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def chi_figure(D, stats, core, asinh, spin='chi_eff', prior=None):
    """Rows: spin models; columns: ``stats`` ('mean', 'sd') of ``spin`` ('chi_eff': the mean on an asinh scale;
    'chi_p': linear). Shared y per column."""
    cut = rf', $|\chi_\mathrm{{eff}}| < {A.CHI_CORE:g}$' if core else ''
    sym = {'chi_eff': r'\chi_\mathrm{eff}', 'chi_p': r'\chi_p'}[spin]
    labels = {'mean': rf'$\mu_{{{sym}}}(m_1)$' + cut, 'sd': rf'$\sigma_{{{sym}}}(m_1)$' + cut}
    width = ONE_COL if len(stats) == 1 else TWO_COL
    fig, axes = plt.subplots(len(D), len(stats), figsize=(width, 1.65 * len(D) + 0.45), sharex=True, squeeze=False)
    for j, st in enumerate(stats):
        ys = [y for d in D.values() for y in [d[st][0]] + d[st][1]]
        if prior is not None:                                        # the prior's 90% fits too
            ys += [y for d in prior.values() for y in [d[st][0]] + d[st][1]]
        lo = min(np.nanmin(np.nanpercentile(y, 5, 0)[vis]) for y in ys)
        hi = max(np.nanmax(np.nanpercentile(y, 95, 0)[vis]) for y in ys)
        for i, (name, d) in enumerate(D.items()):
            ax = axes[i, j]
            bands(ax, *d[st])
            if prior is not None:
                prior_lines(ax, *prior[name][st])
            m1_axis(ax, i == len(D) - 1)
            if st == 'mean' and spin == 'chi_p':
                ax.set_ylim(0, 1.05 * hi)
            elif st == 'mean':
                ax.axhline(0, color='0.5', lw=0.6, ls=':')
                ax.set_yscale('asinh', linear_width=asinh)
                ticks = [t for t in (-0.5, -0.1, -0.03, 0, 0.03, 0.1, 0.5)
                         if lo * 1.1 <= t <= hi * 1.1 or t == 0]
                ax.set_yticks(ticks, [f'${t:g}$' for t in ticks])
                ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.set_ylim(lo * 1.1, hi * 1.1)
            elif st == 'sd':
                log_sd_axis(ax, lo, hi)
            else:
                ax.set_ylim(0, 1.05 * hi)
            ax.set_ylabel(labels[st])
            ax.text(0.03, 0.93, name, transform=ax.transAxes, va='top', ha='left',
                    bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    handles, names = band_legend()
    if prior is not None:
        handles = handles + [Line2D([], [], color='0.45', lw=0.8, ls='--')]
        names = names + [r'prior (90\%, dashed)']
    fig.legend(handles, names, loc='upper center', ncol=len(names), bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.17 / fig.get_figheight())); fig.subplots_adjust(hspace=0.06)
    return fig


def q_ratio_data(r, core=True):
    """Per draw and m1 bin: the explicit mass-ratio dependence of the chi_eff width at fixed m1 (user, 2026-12-01),
    sigma_within(0.3 < q < 0.65) / sigma_within(0.8 < q < 1), sigma_within = sqrt(E_q[sd(m1, q)^2]) over p(q | m1) in
    each band (analysis.q_averaged_moments 'within': the width at fixed (m1, q), not the spread of per-q means)."""
    lo, hi = (A.q_averaged_moments(r, qr, names=('chi_eff',), core=core)['chi_eff']['within']
              for qr in A.SUMMARY_Q_RANGES)
    return lo / hi


def q_ratio_figure(R, core=True, prior=True):
    """The chi_eff width at low q over that at q ~ 1, at fixed m1 (q_ratio_data), against m1: one panel per spin model,
    median and 90% band; dashed, the empirical-Bayes spin prior's 90% (macros/spin_prior.py, each draw with its
    posterior draw's mass field). Ratio 1: no explicit q dependence."""
    from types import SimpleNamespace
    fig, axes = plt.subplots(len(R), 1, figsize=(ONE_COL, 1.55 * len(R) + 0.45), sharex=True, squeeze=False)
    for ax, (run, r) in zip(axes[:, 0], R.items()):
        x = q_ratio_data(r, core)
        lo, md, hi = ext(q5(x))
        ax.fill_between(mx, lo, hi, color='C2', alpha=0.3, lw=0)
        ax.plot(mx, md, color='C2', lw=1.0)
        if prior:
            d = np.load(os.path.join(A.REPO, 'results', 'post_processing', f'{run}_spin_prior.npz'))
            rp = SimpleNamespace(p_mass=r.p_mass[d['draws']], MOM=d['MOM'], MOM_CORE=d['MOM_CORE'])
            xp = q_ratio_data(rp, core)
            for f in (5, 95):
                ax.plot(mx, ext(np.nanpercentile(xp, f, 0)), color='0.45', lw=0.7, ls='--')
        ax.axhline(1., color='k', lw=0.6, ls=':')
        for i, mm in enumerate((12, 20, 30, 40, 60)):
            k = int(np.argmin(abs(A.m_c - mm)))
            print(f'{RUNS[run]} m1 {mm}: ratio {np.median(x[:, k]):.2f} [{np.nanpercentile(x[:, k], 5):.2f}, '
                  f'{np.nanpercentile(x[:, k], 95):.2f}], P(> 1) {np.mean(x[:, k] > 1):.3f}'
                  + (f', prior P(> 1) {np.mean(xp[:, k] > 1):.2f}' if prior else ''))
        ax.set_yscale('log'); ax.set_ylim(0.2, 12)
        ticks = (0.25, 0.5, 1, 2, 4, 8)
        ax.set_yticks(ticks, [f'${t:g}$' for t in ticks]); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        m1_axis(ax, ax is axes[-1, 0])
        ax.set_ylabel(r'$\sigma_{\chi_\mathrm{eff}}(q_\mathrm{lo}) / \sigma_{\chi_\mathrm{eff}}(q_\mathrm{hi})$')
        ax.text(0.03, 0.93, RUNS[run], transform=ax.transAxes, va='top', ha='left',
                bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    (a, b), (c, d) = A.SUMMARY_Q_RANGES
    handles = [(Patch(color='C2', alpha=0.3, lw=0), Line2D([], [], color='C2', lw=1.0))]
    names = [rf'${a:g} < q_\mathrm{{lo}} < {b:g}$ vs ${c:g} < q_\mathrm{{hi}} < {d:g}$ (90\%)']
    if prior:
        handles.append(Line2D([], [], color='0.45', lw=0.7, ls='--')); names.append(r'prior (90\%)')
    fig.legend(handles, names, loc='upper center', ncol=len(names), bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.17 / fig.get_figheight())); fig.subplots_adjust(hspace=0.06)
    return fig


def sd_map_figure(R, core=True):
    """The chi_eff width as a 2D function of (m1, q) (user, 2026-12-01): per-cell median over draws of sd(chi_eff |
    m1, q) (core |chi_eff| < CHI_CORE: MOM_CORE), one panel per spin model, with <q> | m1 as in Fig. 1 (90% white
    lines; away from them, e.g. low q at m1 < 10 Msun, the width is the field's extrapolation, not data).
    Grey: m2 < MIN_M."""
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(len(R), 1, figsize=(ONE_COL, 1.75 * len(R) + 0.35), sharex=True, squeeze=False)
    ok = A.q_edges[None, 1:] * m_edges[1:, None] >= A.MIN_M
    norm = LogNorm(0.03, 0.5)
    m = np.geomspace(m_edges[0], m_edges[-1], 2000)
    for ax, (run, r) in zip(axes[:, 0], R.items()):
        S = r.MOM_CORE[..., 1] if core else r.MOM[..., 1]
        img = np.where(ok, np.median(S, 0), np.nan)
        pc = ax.pcolormesh(m_edges, A.q_edges, img.T, cmap='magma', norm=norm, shading='flat', rasterized=True)
        ax.fill_between(m, 0., np.minimum(A.MIN_M / m, 1.), color=EXCLUDED_GREY, lw=0, zorder=1.5)
        pq = r.p_mass / r.p_mass.sum(2, keepdims=True)
        mq = (pq * A.q_c).sum(2); del pq
        for f in (5, 95):
            ax.plot(mx, ext(np.percentile(mq, f, 0)), color='w', lw=0.8)
        ax.set_ylim(0, 1); ax.set_ylabel(r'$q$')
        ax.tick_params(which='both', direction='out')
        m1_axis(ax, ax is axes[-1, 0])
        ax.text(0.03, 0.93, RUNS[run], transform=ax.transAxes, va='top', ha='left',
                bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    for ax in axes[:-1, 0]:
        ax.tick_params(labelbottom=False)
    cut = rf', $|\chi_\mathrm{{eff}}| < {A.CHI_CORE:g}$' if core else ''
    cb = fig.colorbar(pc, ax=axes[:, 0], pad=0.02, fraction=0.05)
    cb.set_label(r'median $\sigma_{\chi_\mathrm{eff}}(m_1, q)$' + cut)
    ticks = (0.03, 0.05, 0.1, 0.2, 0.5)
    cb.set_ticks(ticks, labels=[f'${t:g}$' for t in ticks]); cb.ax.minorticks_off(); cb.ax.tick_params(which='both', direction='out')
    dark = lambda ls, c='k': Line2D([], [], color=c, lw=0.8, ls=ls)
    fig.legend([dark('-')], [r'$\bar{q} \mid m_1$, 90\%'], loc='upper center', ncol=1,
               bbox_to_anchor=(0.45, 1.0), **LEG)
    fig.subplots_adjust(left=0.15, right=0.83, top=1 - 0.3 / fig.get_figheight(), bottom=0.12, hspace=0.06)
    return fig


SD_M1_WINDOWS = (((12., 25.), 'C2'), ((25., 60.), 'C4'))   # the right panels' m1 slices (colours apart from Fig. 1's q ranges)


def sd_corner_figure(R, core=True, lvk=None, m1_slices=True):
    """The chi_eff width map in (m1, q) with its 1D views (user, 2026-12-01), one block per spin model, side by side:
    centre (small), the per-cell median sd(chi_eff | m1, q) with the mode of q | m1 (90%, white, as Fig. 1) and
    the colour bar inset in the excluded m2 < MIN_M corner; top, sd against m1, marginal over q (grey 90% band, black
    median: p(chi_eff | m1)) and conditional on each q range of Fig. 1 (unfilled 90%, Fig. 1's colours); right, sd
    against q, marginal over m1 (p(chi_eff | q)) and conditional on the m1 windows SD_M1_WINDOWS (unfilled 90%).
    Core |chi_eff| < CHI_CORE. ``lvk`` (lvk_chi_q; user, 2026-12-01): the GWTC-5 chi_eff | q models' 90% bounds on
    the right panels, in their colours and styles (as the SM's chi_q_figure)."""
    from matplotlib.colors import LogNorm
    fig = plt.figure(figsize=(TWO_COL, 3.9))
    outer = fig.add_gridspec(1, len(R), wspace=0.14, left=0.065, right=0.985, top=0.885, bottom=0.11)
    ok = A.q_edges[None, 1:] * m_edges[1:, None] >= A.MIN_M
    norm = LogNorm(0.03, 0.5)
    sd_lim = (0.03, 0.6)
    ticks = (0.03, 0.05, 0.1, 0.2, 0.5)
    tl = [f'${t:g}$' for t in ticks]
    mm = np.geomspace(m_edges[0], m_edges[-1], 2000)
    qx = np.repeat(A.q_edges, 2)[1:-1]
    st = lambda y: np.repeat(y, 2, -1)
    styles = ('-', ':')
    for j, (run, r) in enumerate(R.items()):
        sub = outer[j].subgridspec(2, 2, width_ratios=(2.1, 1.25), height_ratios=(1.3, 2.0), hspace=0.06, wspace=0.06)
        ax_m, ax_t, ax_r = fig.add_subplot(sub[1, 0]), fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 1])
        S = r.MOM_CORE[..., 1] if core else r.MOM[..., 1]
        pc = ax_m.pcolormesh(m_edges, A.q_edges, np.where(ok, np.median(S, 0), np.nan).T, cmap='magma', norm=norm,
                             shading='flat', rasterized=True)
        ax_m.fill_between(mm, 0., np.minimum(A.MIN_M / mm, 1.), color=EXCLUDED_GREY, lw=0, zorder=1.5)
        # the mode of q at each m1, 90% (user, 2026-12-02: as Fig. 1, replacing <q> at 90% / 99%)
        mq = A.q_c[np.argmax(r.p_mass, 2)]
        for f in (5, 95):
            ax_m.plot(mx, ext(np.percentile(mq, f, 0)), color='w', lw=0.7)
        ax_m.set_ylim(0, 1)
        # top: sd against m1, marginal (filled) and per q range (unfilled 90%)
        sdm = lambda qr=None: A.q_averaged_moments(r, qr, names=('chi_eff',), core=core)['chi_eff']['sd']
        lo, md, hi = ext(q5(sdm()))
        ax_t.fill_between(mx, lo, hi, color='0.5', alpha=0.3, lw=0); ax_t.plot(mx, md, color='k', lw=1.0)
        for qr, col in zip(A.SUMMARY_Q_RANGES, COLS):
            lo, _, hi = ext(q5(sdm(qr)))
            ax_t.plot(mx, lo, color=col, lw=0.8); ax_t.plot(mx, hi, color=col, lw=0.8)
        # right: sd against q, marginal (filled) and per m1 window (unfilled 90%)
        sdq = lambda w=None: m1_averaged_moments(r, core, m1_range=w)['sd']
        # through the q-bin centres, extended flat to the edges, as the m1 curves above (MM, 2026-12-09: not steps)
        qcx = np.concatenate([[A.q_edges[0]], A.q_c, [A.q_edges[-1]]])
        cx = lambda y: np.concatenate([[y[0]], y, [y[-1]]])
        lo, md, hi = q5(sdq())
        ax_r.fill_betweenx(qcx, cx(lo), cx(hi), color='0.5', alpha=0.3, lw=0); ax_r.plot(cx(md), qcx, color='k', lw=1.0)
        for w, col in SD_M1_WINDOWS if m1_slices else ():
            has = np.any(ok[(A.m_c >= w[0]) & (A.m_c <= w[1])], 0)
            for y in q5(sdq(w))[::2]:
                ax_r.plot(cx(np.where(has, y, np.nan)), qcx, color=col, lw=0.8)
        for qg, L, col, ls in (lvk or {}).values():
            for y in np.percentile(L['sd'], [5, 95], 0):
                ax_r.plot(y, qg, color=col, lw=0.9, ls=ls)
        for ax in (ax_m, ax_t):
            m1_axis(ax, ax is ax_m)
        ax_t.set_yscale('log'); ax_t.set_ylim(*sd_lim); ax_t.set_yticks(ticks[1:], tl[1:])
        ax_t.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax_r.set_xscale('log'); ax_r.set_xlim(*sd_lim); ax_r.set_xticks((0.05, 0.1, 0.2, 0.5), ['$0.05$', '$0.1$', '$0.2$', '$0.5$'])
        ax_r.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax_r.set_ylim(0, 1)
        ax_t.tick_params(labelbottom=False, which='both', direction='out')
        ax_r.tick_params(labelleft=False, which='both', direction='out')
        ax_m.tick_params(which='both', direction='out')
        for ax in (ax_t, ax_r):
            ax.grid(True, which='major', axis='y' if ax is ax_t else 'x', **GRID)
        ax_m.set_ylabel(r'$q$')
        ax_t.set_ylabel(r'$\sigma_{\chi_\mathrm{eff}}$')
        ax_r.set_xlabel(r'$\sigma_{\chi_\mathrm{eff}}$')
        ax_t.text(0.03, 0.93, RUNS[run], transform=ax_t.transAxes, va='top', ha='left',
                  bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
        # colour bar over the excluded m2 < MIN_M corner (lower left), ticks and label above it
        # on a rounded, 80% opaque box as Fig. 1 (user, 2026-12-02); bar shifted in so the 0.03 label clears the box edge
        from matplotlib.patches import FancyBboxPatch
        ax_m.add_patch(FancyBboxPatch((0.035, 0.035), 0.45, 0.235, boxstyle='round,pad=0.008,rounding_size=0.02',
                                      transform=ax_m.transAxes, facecolor=(1, 1, 1, 0.8), edgecolor='k', lw=0.5,
                                      zorder=4.5))
        cax = ax_m.inset_axes([0.115, 0.07, 0.29, 0.045])
        cb = fig.colorbar(pc, cax=cax, orientation='horizontal')
        cb.set_ticks((0.03, 0.1, 0.5), labels=['$0.03$', '$0.1$', '$0.5$']); cb.ax.minorticks_off()
        cb.ax.tick_params(which='both', direction='out', labelsize=6, pad=1, length=2)
        cb.ax.xaxis.set_ticks_position('top'); cb.ax.xaxis.set_label_position('top')
        cb.set_label(r'$\sigma_{\chi_\mathrm{eff}}(m_1, q)$', fontsize=6.5, labelpad=4)
    line = lambda c, ls='-', lw=0.8: Line2D([], [], color=c, lw=lw, ls=ls)
    handles = ([(Patch(color='0.5', alpha=0.3, lw=0), line('k', lw=1.0))] + [line(c) for c in COLS]
               + [line(c) for _, c in (SD_M1_WINDOWS if m1_slices else ())])
    handles += [line(col, ls, 0.9) for _, _, col, ls in (lvk or {}).values()]
    handles.insert(1, line('0.6'))                                                       # mode of q: white on white
    names = ([r'marginal: $\sigma_{\chi_\mathrm{eff}}(m_1)$ (top), $\sigma_{\chi_\mathrm{eff}}(q)$ (right)',
              r'mode of $q \mid m_1$, 90\%']
             + [n + ' (top)' for n in Q_NAMES]
             + [rf'${a:g} < m_1 / M_\odot < {b:g}$ (right)' for (a, b), _ in (SD_M1_WINDOWS if m1_slices else ())]
             + [rf'GWTC-5 {k} $\chi_\mathrm{{eff}} \mid q$ (right)' for k in (lvk or {})])
    fig.legend(handles, names, loc='upper center', ncol=4 if lvk and m1_slices else 3, bbox_to_anchor=(0.5, 1.0), **LEG)
    return fig


Q_MIN = 0.1                                      # the q axis of the moments-against-q figures


def m1_averaged_moments(r, core, spin='chi_eff', m1_range=None):
    """Spin moments given q alone: the conditional averaged over the windowed p(m1 | q) (as A.q_averaged_moments, with
    the axes swapped): 'mean' and 'sd' (draws, Bq). With ``m1_range`` = (lo, hi) [Msun], only the m1 bins with centres
    in it (NaN where the window leaves none)."""
    w = r.p_mass.astype(np.float32)
    if core:
        w = w * (1 - r.MOM_CORE[..., 2])
    if m1_range is not None:
        w = w * ((A.m_c >= m1_range[0]) & (A.m_c <= m1_range[1]))[None, :, None]
    tot = w.sum(1, keepdims=True)
    w = w / np.maximum(tot, 1e-30)
    i_mu, i_sd = {'chi_eff': (0, 1), 'chi_p': (2, 3)}[spin]
    mu, sd = (r.MOM_CORE[..., 0], r.MOM_CORE[..., 1]) if core else (r.MOM[..., i_mu], r.MOM[..., i_sd])
    mean = (w * mu).sum(1)
    var = (w * (sd ** 2 + (mu - mean[:, None]) ** 2)).sum(1)
    empty = tot[:, 0] <= 0
    return {'mean': np.where(empty, np.nan, mean), 'sd': np.where(empty, np.nan, np.sqrt(var))}


def m1_averaged_prior(r, core, spin='chi_eff'):
    """As m1_averaged_moments, for the empirical-Bayes spin prior draws (chi_prior_data)."""
    from types import SimpleNamespace
    d = np.load(os.path.join(A.REPO, 'results', 'post_processing', f'{r.run}_spin_prior.npz'))
    rp = SimpleNamespace(p_mass=r.p_mass[d['draws']], MOM=d['MOM'], MOM_CORE=d['MOM_CORE'])
    return m1_averaged_moments(rp, core, spin)


# GWTC-5 population release (zenodo.org/records/20292639; popsummary files): the chi_eff | q models
LVK_DIR = '/mnt/ceph/users/jheinzel/gwtc5_pop_release/popsummary/popsummary_files'
LVK_MODELS = {'Linear': ('linear_mass_ratio_popsummary.h5', '#CD5C5C', '-.'),
              'Spline': ('spline_mass_ratio_k4_popsummary.h5', '#2E8B57', '--')}    # not blue: ours is C0


def lvk_chi_q():
    """{label: (q, {'mean': draws, 'sd': draws}, colour, line style)} for the GWTC-5 chi_eff | q models (their
    Gaussian's mean and width against q) whose popsummary files exist under LVK_DIR."""
    import h5py
    out = {}
    for label, (fname, col, ls) in LVK_MODELS.items():
        path = os.path.join(LVK_DIR, fname)
        if not os.path.exists(path):
            print('missing', path)
            continue
        with h5py.File(path, 'r') as h:
            g = h['posterior/rates_on_grids']
            out[label] = (g['mu_chieff/positions'][0], {'mean': g['mu_chieff/rates'][:],
                                                        'sd': g['sigma_chieff/rates'][:]}, col, ls)
    return out


def chi_q_figure(D, stats, core, spin='chi_eff', prior=None, lvk=None):
    """Rows: spin models; columns: ``stats`` of ``spin`` against q, averaged over p(m1 | q): the posterior's median and
    90% band, the prior's 90% (dashed), and ``lvk`` (lvk_chi_q: the GWTC-5 chi_eff | q models' 90% bounds, as lines in
    each model's colour and style over a faint fill)."""
    cut = rf', $|\chi_\mathrm{{eff}}| < {A.CHI_CORE:g}$' if core else ''
    sym = {'chi_eff': r'\chi_\mathrm{eff}', 'chi_p': r'\chi_p'}[spin]
    labels = {'mean': rf'$\mu_{{{sym}}}(q)$' + cut, 'sd': rf'$\sigma_{{{sym}}}(q)$' + cut}
    qx = np.concatenate([[0.], A.q_c, [1.]])
    show = A.q_c >= Q_MIN
    width = ONE_COL if len(stats) == 1 else TWO_COL
    fig, axes = plt.subplots(len(D), len(stats), figsize=(width, 1.65 * len(D) + 0.45), sharex=True, squeeze=False)
    for j, st in enumerate(stats):
        ys = [d[st] for d in D.values()] + ([p[st] for p in prior.values()] if prior is not None else [])
        lo = min(np.nanmin(np.nanpercentile(y, 5, 0)[show]) for y in ys)
        hi = max(np.nanmax(np.nanpercentile(y, 95, 0)[show]) for y in ys)
        for i, (name, d) in enumerate(D.items()):
            ax = axes[i, j]
            l, m, h = ext(q5(d[st]))
            ax.fill_between(qx, l, h, color='C0', alpha=0.3, lw=0); ax.plot(qx, m, color='C0')
            if prior is not None:
                for f in (5, 95):
                    ax.plot(qx, ext(np.nanpercentile(prior[name][st], f, 0)), color='0.45', lw=0.8, ls='--')
            for qg, L, col, ls in (lvk or {}).values():
                l5, h5 = np.percentile(L[st], [5, 95], 0)
                ax.fill_between(qg, l5, h5, color=col, alpha=0.06, lw=0)
                ax.plot(qg, l5, color=col, lw=0.9, ls=ls); ax.plot(qg, h5, color=col, lw=0.9, ls=ls)
            if st == 'mean' and spin == 'chi_eff':
                ax.axhline(0, color='0.5', lw=0.6, ls=':')
                ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
            elif st == 'sd':
                log_sd_axis(ax, lo, hi)
            else:
                ax.set_ylim(0, 1.05 * hi)
            ax.set_xlim(Q_MIN, 1)
            if i == len(D) - 1:
                ax.set_xlabel('$q$')
            ax.set_ylabel(labels[st])
            ax.text(0.03, 0.93, name, transform=ax.transAxes, va='top', ha='left',
                    bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    handles = [(Patch(color='C0', alpha=0.3, lw=0), Line2D([], [], color='C0'))]
    names = [r'posterior (median, 90\%)']
    if prior is not None:
        handles.append(Line2D([], [], color='0.45', lw=0.8, ls='--')); names.append(r'prior (90\%)')
    for label, (_, _, col, ls) in (lvk or {}).items():
        handles.append(Line2D([], [], color=col, lw=0.9, ls=ls))
        names.append(rf'GWTC-5 {label} (90\%)')
    fig.legend(handles, names, loc='upper center', ncol=len(names), bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.17 / fig.get_figheight())); fig.subplots_adjust(hspace=0.06)
    return fig


M1_BANDS = ((8., 12.), (18., 24.), (30., 40.), (55., 65.))     # the four peaks (internal figure)
M1_BAND_COLS = ('C2', 'C0', 'C1', 'C3')


def chi_q_bands_figure(R, core, spin='chi_eff', bands=M1_BANDS):
    """As chi_q_figure, for p(chi | q, m1 in each of ``bands``) (90% bands and medians, M1_BAND_COLS) and over all m1
    (black lines, 90%): rows the runs of R, columns mean and sd. Internal figure."""
    cut = rf', $|\chi_\mathrm{{eff}}| < {A.CHI_CORE:g}$' if core else ''
    sym = {'chi_eff': r'\chi_\mathrm{eff}', 'chi_p': r'\chi_p'}[spin]
    labels = {'mean': rf'$\mu_{{{sym}}}(q)$' + cut, 'sd': rf'$\sigma_{{{sym}}}(q)$' + cut}
    qx = np.concatenate([[0.], A.q_c, [1.]])
    D = {RUNS[run]: [m1_averaged_moments(r, core, spin)] + [m1_averaged_moments(r, core, spin, b) for b in bands]
         for run, r in R.items()}
    fig, axes = plt.subplots(len(D), 2, figsize=(TWO_COL, 1.65 * len(D) + 0.45), sharex=True, squeeze=False)
    show = A.q_c >= Q_MIN
    for j, st in enumerate(('mean', 'sd')):
        ys = [x[st] for d in D.values() for x in d]
        with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore')
            lo = min(np.nanmin(np.nanpercentile(y, 5, 0)[show]) for y in ys)
            hi = max(np.nanmax(np.nanpercentile(y, 95, 0)[show]) for y in ys)
        for i, (name, d) in enumerate(D.items()):
            ax = axes[i, j]
            for x, col in zip(d[1:], M1_BAND_COLS):
                with __import__('warnings').catch_warnings():
                    __import__('warnings').simplefilter('ignore')
                    l, m, h = ext(q5(x[st]))
                ax.fill_between(qx, l, h, color=col, alpha=0.25, lw=0); ax.plot(qx, m, color=col, lw=1.0)
            l, _, h = ext(q5(d[0][st]))
            ax.plot(qx, l, color='k', lw=0.7); ax.plot(qx, h, color='k', lw=0.7)
            if st == 'mean' and spin == 'chi_eff':
                ax.axhline(0, color='0.5', lw=0.6, ls=':')
                ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
            elif st == 'sd':
                log_sd_axis(ax, lo, hi)
            else:
                ax.set_ylim(0, 1.05 * hi)
            ax.set_xlim(Q_MIN, 1)
            if i == len(D) - 1:
                ax.set_xlabel('$q$')
            ax.set_ylabel(labels[st])
            ax.text(0.03, 0.93, name, transform=ax.transAxes, va='top', ha='left',
                    bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
    handles = [Line2D([], [], color='k', lw=0.7)] + [(Patch(color=c, alpha=0.25, lw=0), Line2D([], [], color=c, lw=1.0))
                                                    for c in M1_BAND_COLS]
    names = [r'all $m_1$ (90\%)'] + [rf'${a:g} < m_1 < {b:g}\,M_\odot$' for a, b in bands]
    fig.legend(handles, names, loc='upper center', ncol=len(names), bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.17 / fig.get_figheight())); fig.subplots_adjust(hspace=0.06)
    return fig


Q_CURVE_COL = 'C4'                               # the given-q curve (C0, C1 are the q ranges of the m1 column)


def corr_label(core, of):
    cut = rf', $|\chi_\mathrm{{eff}}| < {A.CHI_CORE:g}$' if core else ''
    return rf'$\rho_{{\chi_\mathrm{{eff}}\chi_p}}({of})$' + cut


def corr_curves_figure(R, core):
    """Rows: spin models; columns: the chi_eff-chi_p correlation coefficient given m1 alone (over p(q | m1); all q as
    black 90% lines, each SUMMARY_Q_RANGES as bands) and given q alone (over p(m1 | q)), A.chi_correlations."""
    D = {RUNS[run]: (A.chi_correlations(r, 'm1', core=core),
                     [A.chi_correlations(r, 'm1', qr, core=core) for qr in A.SUMMARY_Q_RANGES],
                     A.chi_correlations(r, 'q', core=core)) for run, r in R.items()}
    qx, show = np.concatenate([[0.], A.q_c, [1.]]), A.q_c >= Q_MIN
    with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore')
        ys = [(y, vis) for d in D.values() for y in [d[0]] + d[1]] + [(d[2], show) for d in D.values()]
        lo = min(np.nanmin(np.nanpercentile(y, 5, 0)[v]) for y, v in ys)
        hi = max(np.nanmax(np.nanpercentile(y, 95, 0)[v]) for y, v in ys)
    pad = 0.05 * (hi - lo)
    fig, axes = plt.subplots(len(D), 2, figsize=(TWO_COL, 1.65 * len(D) + 0.45), squeeze=False)
    for i, (name, (allq, byq, rq)) in enumerate(D.items()):
        a, b = axes[i]
        with __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore')
            bands(a, allq, byq)
            l, m, h = ext(q5(rq))
        m1_axis(a, i == len(D) - 1)
        b.fill_between(qx, l, h, color=Q_CURVE_COL, alpha=0.3, lw=0); b.plot(qx, m, color=Q_CURVE_COL)
        b.set_xlim(Q_MIN, 1)
        if i == len(D) - 1:
            b.set_xlabel('$q$')
        for ax, of in ((a, 'm_1'), (b, 'q')):
            ax.axhline(0, color='0.5', lw=0.6, ls=':')
            ax.set_ylim(lo - pad, hi + pad); ax.set_ylabel(corr_label(core, of))
            ax.text(0.03, 0.93, name, transform=ax.transAxes, va='top', ha='left',
                    bbox=dict(facecolor='w', alpha=0.8, edgecolor='k', linewidth=0.5, pad=1.5))
        if i < len(D) - 1:
            a.tick_params(labelbottom=False); b.tick_params(labelbottom=False)
    handles, names = band_legend()
    handles = handles + [(Patch(color=Q_CURVE_COL, alpha=0.3, lw=0), Line2D([], [], color=Q_CURVE_COL))]
    names = names + [r'given $q$ (median, 90\%)']
    fig.legend(handles, names, loc='upper center', ncol=len(names), bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.17 / fig.get_figheight())); fig.subplots_adjust(hspace=0.06)
    return fig


def corr_map_figure(R, core):
    """Per spin model: the median chi_eff-chi_p correlation coefficient in each (m1, q) cell (cells with m2 < 3 Msun
    blank), with the 50% and 90% highest-probability contours of the median windowed p(m1, q)."""
    M = {}
    for run, r in R.items():
        with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore')
            M[RUNS[run]] = (np.nanmedian(A.chi_correlations(r, None, core=core), 0), np.median(r.p_mass, 0))
    ok = (A.q_c[None, :] * A.m_c[:, None] >= A.MIN_M) & vis[:, None]
    lim = max(np.nanmax(np.abs(np.where(ok, m, np.nan))) for m, _ in M.values())
    fig, axes = plt.subplots(1, len(M), figsize=(TWO_COL, 2.6), sharey=True, squeeze=False)
    for ax, (name, (rho, pm)) in zip(axes[0], M.items()):
        pc = ax.pcolormesh(m_edges, A.q_edges, np.where(ok, rho, np.nan).T, cmap='RdBu_r', vmin=-lim, vmax=lim,
                           shading='flat', rasterized=True)
        ax.contour(A.m_c, A.q_c, np.where(ok, pm, 0.).T, levels=hpd_levels_2d(np.where(ok, pm, 0.), (0.9, 0.5)),
                   colors='k', linewidths=(0.6, 0.9), linestyles=('--', '-'))
        m1_axis(ax); ax.set_ylim(0, 1)
        ax.tick_params(which='both', direction='out')
        ax.text(0.03, 0.06, name, transform=ax.transAxes, va='bottom', ha='left', bbox=LABEL_BOX)
    axes[0, 0].set_ylabel('$q$')
    cb = fig.colorbar(pc, cax=axes[0, -1].inset_axes([1.03, 0, 0.03, 1]))
    cb.set_label(corr_label(core, 'm_1, q')); cb.ax.tick_params(which='both', direction='out')
    dark = lambda ls, lw: Line2D([], [], color='k', lw=lw, ls=ls)
    axes[0, 0].legend([dark('-', 0.9), dark('--', 0.6)], [r'$p(m_1, q)$: 50\%', r'90\%'], loc='upper right',
                      **dict(LEG, frameon=True, framealpha=0.85, edgecolor='k', linewidth=0.5))
    fig.tight_layout(); fig.subplots_adjust(wspace=0.06, right=0.9)
    return fig


def m1_cdf(r, q_range):
    """(draws, Bm + 1) CDF of p(m1 | q in q_range) at the ln m1 bin edges (windowed mass field)."""
    t = (A.q_c >= q_range[0]) & (A.q_c <= q_range[1])
    p = r.p_mass[:, :, t].astype(float).sum(2)
    c = np.concatenate([np.zeros((len(p), 1)), np.cumsum(p, 1)], 1)
    return c / c[:, -1:]


def m1_cdf_figure(R):
    """CDFs of the primary mass over all q and in the two mass ratio ranges, on a probit axis (Phi^-1 of the CDF;
    user, 2026-12-03): the first run's median and 90% (bands; all q its 90% only, as lines)."""
    from matplotlib.scale import FuncScale
    from scipy.special import ndtr, ndtri
    runs = list(R)
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.6))
    m = np.exp(A.lnm_edges)
    eps = 1e-6
    fwd = lambda y: ndtri(np.clip(y, eps, 1 - eps))
    ax.set_yscale(FuncScale(ax, (fwd, ndtr)))
    curves = [((0., 1.), 'k', r'all $q$')] + [(qr, c, n) for qr, c, n in zip(A.SUMMARY_Q_RANGES, COLS, Q_NAMES)]
    handles, names = [], []
    for qr, c, name in curves:
        lo, md, hi = np.percentile(m1_cdf(R[runs[0]], qr), [5, 50, 95], axis=0)
        if c == 'k':                                   # all q: its 90% only (user, 2026-12-03)
            for y in (lo, hi):
                ax.plot(m, y, color=c, lw=0.7)
        else:
            ax.fill_between(m, lo, hi, color=c, alpha=0.3, lw=0)
            ax.plot(m, md, color=c, lw=1.0)
        handles.append((Patch(color=c, alpha=0.3, lw=0), Line2D([], [], color=c, lw=1.0)) if c != 'k'
                       else Line2D([], [], color='k', lw=0.7))
        names.append(name if c != 'k' else name + r' (90\%)')
    ticks = [0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
    ax.set_yticks(ticks, [f'${t:g}$' for t in ticks]); ax.minorticks_off()
    ax.set_ylim(0.01, 0.9999)
    ax.set_xscale('log'); ax.set_xlim(M_MIN, 200.)
    ax.set_xticks([5, 10, 20, 50, 100, 200], ['$5$', '$10$', '$20$', '$50$', '$100$', '$200$'])
    ax.grid(True, which='major', **{k: v for k, v in GRID.items() if k != 'zorder'})
    ax.set_xlabel(r'$m_1\,[M_\odot]$')
    ax.set_ylabel(r'$P(< m_1 \mid q)$')
    ax.legend(handles, names, loc='lower right', **LEG)
    fig.tight_layout()
    return fig


def m1_quantiles(cdf, levels):
    """(draws, len(levels)) m1 at the CDF levels (from m1_cdf; linear in ln m1 within a bin)."""
    return np.exp(np.stack([np.interp(levels, c, A.lnm_edges) for c in cdf]))


def m1_percentile_figure(R, levels=(0.99, 0.999, 0.9999)):
    """Posteriors of the upper percentiles of p(m1 | q) (user, 2026-12-03): one panel per level, the first run's
    posterior (filled) and the second run's (step) for all q and the two q ranges, with the first run's
    empirical-Bayes prior (grey, all q; the q ranges' priors are alike)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'macros'))
    from prior_fits import load_hyper, prior_p_mass
    runs = list(R)
    curves = [((0., 1.), 'k', r'all $q$')] + [(qr, c, n) for qr, c, n in zip(A.SUMMARY_Q_RANGES, COLS, Q_NAMES)]
    post = {run: {qr: m1_quantiles(m1_cdf(R[run], qr), levels) for qr, _, _ in curves} for run in runs}

    class _P:                                   # m1_cdf needs only .p_mass
        p_mass = prior_p_mass(load_hyper(runs[0]))
    prior = m1_quantiles(m1_cdf(_P, (0., 1.)), levels)
    bins = np.linspace(np.log(20.), np.log(200.), 61)              # every percentile here is above 20 Msun
    fig, axes = plt.subplots(1, len(levels), figsize=(TWO_COL, 2.0), sharey=False)
    for k, (ax, lev) in enumerate(zip(axes, levels)):
        ax.hist(np.log(prior[:, k]), bins, density=True, color='0.85', lw=0, zorder=0)
        for qr, c, _ in curves:
            x = np.log(post[runs[0]][qr][:, k])
            if c == 'k':
                ax.hist(x, bins, density=True, histtype='step', color='k', lw=1.0, zorder=3)
            else:
                ax.hist(x, bins, density=True, color=c, alpha=0.45, lw=0, zorder=2)
            if len(runs) > 1:
                ax.hist(np.log(post[runs[1]][qr][:, k]), bins, density=True, histtype='step', color=c, lw=0.8,
                        ls='--', zorder=4)
        t = [20, 30, 50, 100, 200]
        ax.set_xticks(np.log(t), [f'${v:g}$' for v in t]); ax.set_xlim(bins[0], bins[-1])
        ax.set_yticks([])
        ax.set_xlabel(rf'$m_{{1,\,{100 * lev:g}\%}}\,[M_\odot]$')
    h = ([Patch(color='0.85', lw=0), Line2D([], [], color='k', lw=1.0)]
         + [Patch(color=c, alpha=0.45, lw=0) for c in COLS] + [Line2D([], [], color='0.4', lw=0.8, ls='--')])
    n = (['prior (all $q$)', r'all $q$'] + Q_NAMES + [f'{RUNS[runs[1]]}' if len(runs) > 1 else ''])
    fig.legend(h[:len(n)], n, loc='upper center', ncol=len(n), bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    return fig


def m1_cdf_combined_figure(R, levels=(0.99, 0.999, 0.9999)):
    """m1_cdf_figure above the posteriors of the upper percentiles of p(m1 | q) (as m1_percentile_figure), one small
    row per level, on the same m1 axis (user, 2026-12-03)."""
    import sys
    from matplotlib.scale import FuncScale
    from scipy.special import ndtr, ndtri
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'macros'))
    from prior_fits import load_hyper, prior_p_mass
    runs = list(R)
    curves = [((0., 1.), 'k', r'all $q$')] + [(qr, c, n) for qr, c, n in zip(A.SUMMARY_Q_RANGES, COLS, Q_NAMES)]
    cdfs = {run: {qr: m1_cdf(R[run], qr) for qr, _, _ in curves} for run in runs}

    class _P:                                   # m1_cdf needs only .p_mass
        p_mass = prior_p_mass(load_hyper(runs[0]))
    prior = m1_quantiles(m1_cdf(_P, (0., 1.)), levels)
    fig = plt.figure(figsize=(ONE_COL, 1.45 + 0.5 * len(levels) + 0.55))   # shorter CDF panel (user, 2026-12-03)
    gs = fig.add_gridspec(1 + len(levels), 1, height_ratios=[2.6] + [1] * len(levels), hspace=0.08,
                          left=0.15, right=0.97, bottom=0.11, top=0.97)
    ax = fig.add_subplot(gs[0])
    m = np.exp(A.lnm_edges)
    eps = 1e-6
    ax.set_yscale('logit', nonpositive='clip')      # inverse sigmoid, ln[P / (1 - P)] (user, 2026-12-03; was probit)
    handles, names = [], []
    for qr, c, name in curves:
        lo, md, hi = np.percentile(cdfs[runs[0]][qr], [5, 50, 95], axis=0)
        if c == 'k':                                   # all q: its 90% only (user, 2026-12-03)
            for y in (lo, hi):
                ax.plot(m, y, color=c, lw=0.7)
        else:
            ax.fill_between(m, lo, hi, color=c, alpha=0.3, lw=0)
            ax.plot(m, md, color=c, lw=1.0)
        handles.append((Patch(color=c, alpha=0.3, lw=0), Line2D([], [], color=c, lw=1.0)) if c != 'k'
                       else Line2D([], [], color='k', lw=0.7))
        names.append(name if c != 'k' else name + r' (90\%)')
    handles.append(Patch(color='0.85', lw=0)); names.append(r'prior (all $q$)')
    ticks = [0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
    ax.set_yticks(ticks, [f'${t:g}$' for t in ticks]); ax.minorticks_off()
    ax.set_ylim(0.01, 0.9999)
    ax.set_ylabel(r'$P(< m_1 \mid q)$')
    ax.legend(handles, names, loc='lower right', **LEG)
    bins = np.linspace(np.log(M_MIN), np.log(200.), 81)
    axes = [ax]
    for k, lev in enumerate(levels):
        a = fig.add_subplot(gs[1 + k], sharex=ax)
        a.hist(np.log(prior[:, k]), bins, density=True, color='0.85', lw=0, zorder=0)
        top = 0.
        for qr, c, _ in curves:
            x = np.log(m1_quantiles(cdfs[runs[0]][qr], [lev])[:, 0])
            if c == 'k':
                h = a.hist(x, bins, density=True, histtype='step', color='k', lw=0.9, zorder=3)[0]
            else:
                h = a.hist(x, bins, density=True, color=c, alpha=0.45, lw=0, zorder=2)[0]
            top = max(top, h.max())
        a.set_ylim(0, 1.1 * top)                       # the prior's pile-up at the grid edge is clipped
        a.set_yticks([])
        a.set_ylabel(rf'${100 * lev:g}\%$', rotation=0, ha='right', va='center', fontsize=7)
        axes.append(a)
    # shared ln m1 axis: the CDF is drawn against m1, the histograms against ln m1, so use ln m1 throughout
    for line in ax.get_lines():
        line.set_xdata(np.log(line.get_xdata()))
    for coll in ax.collections:
        for path in coll.get_paths():
            v = path.vertices; v[:, 0] = np.log(np.clip(v[:, 0], 1e-300, None))
    t = [5, 10, 20, 50, 100, 200]
    ax.set_xlim(np.log(M_MIN), np.log(200.))
    for a in axes:
        a.set_xticks(np.log(t), [f'${v:g}$' for v in t])
        a.grid(True, axis='x', **{k: v for k, v in GRID.items() if k != 'zorder'})
        if a is not axes[-1]:
            a.tick_params(labelbottom=False)
    ax.grid(True, axis='y', **{k: v for k, v in GRID.items() if k != 'zorder'})
    axes[-1].set_xlabel(r'$m_1\,[M_\odot]$')
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='?', default='all', choices=('mass', 'massalt', 'chi', 'chip', 'chiq', 'chiqm', 'corr', 'm2', 'm2fix', 'm1m2', 'm2q', 'spin', 'book', 'remnant', 'talk', 'qratio', 'cdf', 'all'))
    ap.add_argument('--core', action='store_true')
    ap.add_argument('--prior', action='store_true', help='chi / chip: overlay the spin prior (macros/spin_prior.py)')
    ap.add_argument('--lvk', action='store_true', help='chiq: overlay the GWTC-5 chi_eff | q models (lvk_chi_q)')
    ap.add_argument('--mean-asinh', type=float, default=0.03)
    args = ap.parse_args()
    need = {'mass': list(RUNS), 'massalt': list(RUNS)[:1], 'chi': list(RUNS), 'chip': list(RUNS), 'chiq': list(RUNS), 'chiqm': list(RUNS), 'corr': list(RUNS), 'm2': list(RUNS), 'm2fix': list(RUNS), 'm1m2': list(RUNS), 'm2q': list(RUNS), 'remnant': list(RUNS), 'qratio': list(RUNS), 'cdf': list(RUNS), 'talk': list(RUNS)[:1],
            'all': list(RUNS)}.get(args.what, [])
    R = {run: A.load_light(run) for run in need}
    import pixelpop  # noqa: F401  (its import resets matplotlib's rcParams; import it before the style)
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    core = '_core' if args.core else ''
    if args.what in ('mass', 'all'):
        plot_style.save(mass_figure(R['ppc_gwtc5_k10']), 'mass_ratio_m1')
        plot_style.save(mass_figure(R['ppc_gwtc5_k10'], mode=True), 'mass_ratio_m1_mode')
        plot_style.save(mass_figure(R['ppc_gwtc5_k10'], hpd=0.5), 'mass_ratio_m1_hpd50')
        plot_style.save(mass_figure(R['ppc_gwtc5_k100_gauss'], mode=True), 'mass_ratio_m1_mode_gaussian')
    if args.what in ('massalt', 'all'):
        plot_style.save(mass_figure(R['ppc_gwtc5_k10'], joint=True), 'mass_ratio_m1_joint')
        plot_style.save(mass_figure(R['ppc_gwtc5_k10'], joint=True, mode=True, only90=True, swap=True),
                        'mass_ratio_m1_joint_mode')
        for kind in ('qmean', 'qfrac'):
            plot_style.save(mass_figure_alt(R['ppc_gwtc5_k10'], kind), f'mass_ratio_m1_{kind}')
    if args.what in ('spin', 'all'):
        plot_style.save(spin_peaks_figure(), 'spin_peak_regions')
        plot_style.save(spin_peaks_figure(slices=True), 'spin_peak_regions_slices')
        plot_style.save(spin_peaks_figure(marginals=True), 'spin_peak_regions_marginals')
        plot_style.save(spin_peaks_figure(marginals=True, grid=True), 'spin_peak_regions_marginals_grid')
    if args.what in ('talk', 'all'):
        for sfx, fig in talk_figures(R['ppc_gwtc5_k10']).items():
            plot_style.save(fig, f'mass_spin_zoom_talk{sfx}')
        plt.rcParams.update(SMALL_RC)
    if args.what in ('book', 'all'):
        plot_style.save(bookkeeping_figure(), 'peak_bookkeeping')
    if args.what == 'cdf':
        plot_style.save(m1_cdf_figure(R), 'mass_m1_cdf_probit')
        plot_style.save(m1_percentile_figure(R), 'mass_m1_percentiles')
        plot_style.save(m1_cdf_combined_figure(R), 'mass_m1_cdf_percentiles')
    if args.what in ('qratio', 'all'):
        plot_style.save(q_ratio_figure(R), 'chi_eff_sd_q_ratio_m1_core')
        plot_style.save(sd_map_figure(R), 'chi_eff_sd_map_m1_q_core')
        plot_style.save(sd_corner_figure(R), 'chi_eff_sd_map_corner_core')   # no LVK lines: one concept per figure (user, 2026-12-01; LVK in the SM's chi_q_figure)
    if args.what in ('remnant', 'all'):
        plot_style.save(remnant_figure(R), 'remnant_vs_low_q_primaries')
    if args.what in ('chip', 'all'):
        for r in R.values():
            if r.MOM.shape[-1] == 2:
                add_chi_p_moments(r)
        D = {RUNS[run]: chi_data(r, False, 'chi_p') for run, r in R.items()}
        Pr = {RUNS[run]: chi_prior_data(r, False, 'chi_p') for run, r in R.items()} if args.prior else None
        tag = '_prior' if args.prior else ''
        for stats, name in ((('mean',), 'mean'), (('sd',), 'sd'), (('mean', 'sd'), 'mean_sd')):
            plot_style.save(chi_figure(D, stats, False, args.mean_asinh, 'chi_p', prior=Pr), f'chi_p_{name}_m1{tag}')
    if args.what in ('chiq', 'all'):
        for r in R.values():
            if r.MOM.shape[-1] == 2:
                add_chi_p_moments(r)
        tag = ('_prior' if args.prior else '') + ('_lvk' if args.lvk else '')
        lvk = lvk_chi_q() if args.lvk else None
        for spin, core_ in (('chi_eff', args.core),) + ((('chi_p', False),) if not args.core and not args.lvk else ()):
            D = {RUNS[run]: m1_averaged_moments(r, core_, spin) for run, r in R.items()}
            Pr = {RUNS[run]: m1_averaged_prior(r, core_, spin) for run, r in R.items()} if args.prior else None
            c = '_core' if core_ else ''
            for stats, name in ((('mean',), 'mean'), (('sd',), 'sd'), (('mean', 'sd'), 'mean_sd')):
                plot_style.save(chi_q_figure(D, stats, core_, spin, prior=Pr, lvk=lvk if spin == 'chi_eff' else None),
                                f'{spin}_{name}_q{c}{tag}')
    if args.what == 'corr':                     # chi_eff-chi_p correlation (needs the CROSS caches, post_cross.sbatch)
        for r in R.values():
            A.load_cross(r)
        plot_style.save(corr_curves_figure(R, args.core), f'chi_corr_m1_q{core}')
        plot_style.save(corr_map_figure(R, args.core), f'chi_corr_map{core}')
    if args.what == 'chiqm':                                          # internal: by m1 band
        plot_style.save(chi_q_bands_figure(R, args.core), f'chi_eff_mean_sd_q_m1bands{core}')
    if args.what in ('m2', 'all'):
        plot_style.save(m2_figure(R), 'm2_q_ranges')
        plot_style.save(m2_given_m1_figure(R), 'm2_m1_windows')
    if args.what in ('m2fix', 'all'):
        plot_style.save(m2_fixed_m1_figure(R), 'm2_fixed_m1_and_m1_q_hi')
    if args.what in ('m2q', 'all'):
        for run, r in R.items():
            plot_style.save(m1q_m2q_figure(r, RUNS[run]), 'm1_q_and_m2_q' + ('' if run == 'ppc_gwtc5_k10' else '_gaussian'))
    if args.what in ('m1m2', 'all'):
        for run, r in R.items():
            sfx = '' if run == 'ppc_gwtc5_k10' else '_gaussian'
            plot_style.save(m1_hi_vs_m2_lo_figure(r, RUNS[run]), f'm1_q_hi_vs_m2_q_lo{sfx}')
            plot_style.save(m1_hi_vs_m2_lo_figure(r, RUNS[run], q_slice=0.5), f'm1_q_hi_vs_m2_q0p5{sfx}')
    if args.what in ('chi', 'all'):
        D = {RUNS[run]: chi_data(r, args.core) for run, r in R.items()}
        Pr = {RUNS[run]: chi_prior_data(r, args.core) for run, r in R.items()} if args.prior else None
        tag = core + ('_prior' if args.prior else '')
        for stats, name in ((('mean',), 'mean'), (('sd',), 'sd'), (('mean', 'sd'), 'mean_sd')):
            plot_style.save(chi_figure(D, stats, args.core, args.mean_asinh, prior=Pr), f'chi_eff_{name}_m1{tag}')


if __name__ == '__main__':
    main()
