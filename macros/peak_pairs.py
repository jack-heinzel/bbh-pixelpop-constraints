"""Mass bookkeeping between the near-equal-mass peaks and the q ~ 0.5 peaks, per posterior draw, from the joint fits.

    python macros/peak_pairs.py [--modes]
    python macros/peak_pairs.py --hier   (only the 2G+1G hierarchy figures of the peaks' means: plots/<NAME>_hierarchy{,_m2}{,_gaussian}.pdf)
        -> macros/peak_pairs.tex, plots/compare_gwtc5_field_vs_gauss_k100_peak_pairs.pdf,
           plots/compare_gwtc5_field_vs_gauss_k100_peak_pairs_q{,_ratio}.pdf (the mass-ratio test, mc_mass_ratio)
           (--modes: first recompute the fit-free modes, results/post_processing/<run>_peak_modes.npz; a few minutes)

For each pair (lo, hi) = (10, 20), (35, 60) (user, 2026-10-26): the total mass of a binary at the lower peak,
M_lo = mu_lo (1 + q_lo), against the location of the higher peak, mu_hi, as the retained fraction mu_hi / M_lo (0.95
for ~5% radiated; > 1 violates mass conservation for a remnant of the lower peak) and its inverse
R = mu_lo (1 + q_lo) / mu_hi. q_lo is the lower peak's mean q (joint_fits.q_moments; the main macros) or its mu_q
('MuQ' macros). Both peaks come from the same posterior draw (the joint fits' rows are aligned), so correlations carry
through; draws without a peak in either window are dropped. Also: the location ratio mu_hi / mu_lo and the posterior
quantile of a retained fraction of 0.95.

Fit-free version ('Mode' macros; user, 2026-10-26): the lower peak's total mass is the mode of p(M | q in its band),
M = m1 (1 + q) (each (ln m1, q) cell split into NS x NS sub-cells, binned in ln M), and the higher peak's location is
the mode of p(m1 | q in its band) (PEAKS' q bands), each the maximum of ln p refined by a parabola, within MODE_WINDOWS.
Draws whose maximum is at a search-window edge are dropped.
"""
import os
import sys

import numpy as np

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from peak_fits import MASS_DEC, PEAKS, RUN_NAMES, fmt, pct
from joint_fits import npz_path, q_moments

PAIRS = (('10', '20'), ('35', '60'))
RETAINED = 0.95             # the old fixed retained fraction; the tests now use the NR fit per draw (retained_nr)
RUN_LABELS = {'ppc_gwtc5_k10': ('Flexible', 'C0'), 'ppc_gwtc5_k100_gauss': ('Gaussian', 'C3')}
NAME = 'compare_gwtc5_field_vs_gauss_k100_peak_pairs'
# mode search windows [Msun]: the lower peak's total mass, the higher peak's m1
MODE_WINDOWS = {('10', '20'): ((12., 30.), (15., 30.)), ('35', '60'): ((45., 85.), (40., 100.))}
NS = 4
M_GRID = np.exp(np.linspace(np.log(6.), np.log(400.), 301))


def modes_path(run):
    return os.path.join(REPO, 'results', 'post_processing', f'{run}_peak_modes.npz')


def p_total_mass(p_mass, qband):
    """p(ln M | q in qband) per draw on M_GRID, M = m1 (1 + q); p_mass (draws, Bm, Bq) as analysis.load_light's."""
    import analysis as A
    du = (np.arange(NS) + 0.5) / NS - 0.5
    lM = (A.lnm_c[:, None, None, None] + du[None, :, None, None] * A.dlnm
          + np.log1p(A.q_c[None, None, :, None] + du[None, None, None, :] * A.dq))           # (Bm, NS, Bq, NS)
    lg = np.log(M_GRID)
    idx = np.clip(np.round((lM - lg[0]) / (lg[1] - lg[0])).astype(int), 0, len(lg) - 1)
    idx = np.moveaxis(idx, 2, 1).reshape(A.B * A.B, NS * NS)
    keep = np.broadcast_to(((A.q_c >= qband[0]) & (A.q_c <= qband[1]))[None], (A.B, A.B)).ravel()
    W = np.zeros((A.B * A.B, len(lg)))
    for k in range(NS * NS):
        np.add.at(W, (np.arange(A.B * A.B), idx[:, k]), keep / NS ** 2)
    out = p_mass.reshape(len(p_mass), -1).astype(float) @ W
    return out / (out.sum(1, keepdims=True) * (lg[1] - lg[0]))


def mode(x, y, win):
    """Per-draw mode of densities y (draws, len(x)) within win: the maximum of ln y, refined by a parabola in
    (ln x, ln y); NaN where the maximum is at an edge of win."""
    s = (x >= win[0]) & (x <= win[1])
    lx, ys = np.log(x[s]), np.maximum(y[:, s], 1e-300)
    j = ys.argmax(1); k = np.clip(j, 1, s.sum() - 2); r = np.arange(len(ys))
    y0, y1, y2 = (np.log(ys[r, k + o]) for o in (-1, 0, 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        off = np.clip(0.5 * (y0 - y2) / (y0 - 2 * y1 + y2), -1, 1)
    return np.where((j == 0) | (j == s.sum() - 1), np.nan, np.exp(lx[k] + off * (lx[1] - lx[0])))


def compute_modes(run):
    """The fit-free modes for every pair, per posterior draw (load_light's order), saved to modes_path(run)."""
    sys.path.insert(0, os.path.join(REPO, 'notebooks'))
    import analysis as A
    P = A.load_light(run).p_mass
    out = {}
    for lo, hi in PAIRS:
        (wM, wm), q_lo, q_hi = MODE_WINDOWS[(lo, hi)], PEAKS[lo][0], PEAKS[hi][0]
        out[f'Mtot_{lo}'] = mode(M_GRID, p_total_mass(P, q_lo), wM)
        p_hi = A.p_m1_given_q_range(type('R', (), {'p_mass': P})(), q_hi)
        out[f'm1_{hi}'] = mode(A.m_c, np.nan_to_num(p_hi), wm)
    np.savez(modes_path(run), **out)
    print('saved', modes_path(run))


def mc_total_mass(F, n=20000, seed=0, window=None, remnant=False):
    """Mean total mass M = m1 (1 + q) of each draw's fitted peak (joint_fits rows F), from n binaries drawn
    explicitly: m1 ~ N(mu, sigma) (kept > 3 Msun, or inside ``window``), then q ~ N(mu_q, sigma_q) truncated to
    [3 Msun / m1, 1] at that m1, by the inverse CDF. Unlike mu (1 + mean q), this carries the widths: the m1
    truncation and the m1 dependence of q's lower bound. ``remnant``: also the mean remnant mass of the same binaries
    (remnant_mass, the non-spinning NR fit; user, 2026-12-01), returned as (M_tot, M_rem)."""
    from scipy.special import ndtr, ndtri
    rng = np.random.default_rng(seed)
    out = np.empty(len(F)); rem = np.empty(len(F))
    lo_m, hi_m = window if window is not None else (3., np.inf)
    for i, (_, mu, sig, mq, sq, *_) in enumerate(F):
        a, b = ndtr((lo_m - mu) / sig), ndtr((hi_m - mu) / sig)          # m1: truncated Gaussian
        m1 = mu + sig * ndtri(a + (b - a) * rng.random(n))
        qa, qb = ndtr((3. / m1 - mq) / sq), ndtr((1. - mq) / sq)
        q = mq + sq * ndtri(qa + (qb - qa) * rng.random(n))
        out[i] = np.mean(m1 * (1 + q))
        if remnant:
            rem[i] = np.mean(remnant_mass(m1, m1 * q))
    return (out, rem) if remnant else out


def mc_mass_ratio(A, B, n=20000, seed=1):
    """<m_lo / m_hi> per draw (user, 2026-11-24): the mass ratio a binary would have if its primary came from the
    higher peak and its secondary from the lower one, m_lo ~ N(mu_lo, sigma_lo), m_hi ~ N(mu_hi, sigma_hi), each
    kept > 3 Msun (inverse CDF), drawn independently; joint_fits rows A (lower peak), B (higher peak) of the same
    posterior draws. Compared with the higher peak's measured mean q (q_moments), it tests whether the q ~ 0.5 peaks'
    secondaries sit where the near-equal-mass peaks are, without plotting p(m2 | m1) (which is p(q | m1) rescaled)."""
    from scipy.special import ndtr, ndtri
    rng = np.random.default_rng(seed)

    def tn(mu, sig):
        a = ndtr((3. - mu) / sig)
        return mu + sig * ndtri(a + (1 - a) * rng.random(n))
    return np.array([np.mean(tn(a[1], a[2]) / tn(b[1], b[2])) for a, b in zip(A, B)])


def pair_stats(run, lo, hi):
    """Per-draw retained fraction (mean q and mu_q; mean: mu_hi over the mean total mass of binaries drawn from the
    fitted lower peak, mc_total_mass), R and location ratio, for draws with both peaks."""
    d = np.load(npz_path(run))
    A, B = d[lo], d[hi]
    ok = np.all(np.isfinite(A), 1) & np.all(np.isfinite(B), 1)
    A, B = A[ok], B[ok]
    qmean = q_moments(A)[0]
    M, M_muq = A[:, 1] * (1 + qmean), A[:, 1] * (1 + A[:, 3])
    out = {'retained': B[:, 1] / M, 'retained_muq': B[:, 1] / M_muq, 'R': M / B[:, 1], 'loc': B[:, 1] / A[:, 1]}
    Mt, Mr = mc_total_mass(A, remnant=True)                # <M_lo>, <M_rem> from binaries drawn from the fitted peak
    out.update(Mtot_mean=Mt, retained_mean=B[:, 1] / Mt, Mrem_mean=Mr, retained_nr=Mr / Mt)
    q_pred, q_hi = mc_mass_ratio(A, B), q_moments(B)[0]                 # predicted against measured q of the hi peak
    out.update(q_pred=q_pred, q_hi=q_hi, q_ratio=q_hi / q_pred)
    if os.path.exists(modes_path(run)):
        m = np.load(modes_path(run))
        Mt, mh = m[f'Mtot_{lo}'], m[f'm1_{hi}']
        good = np.isfinite(Mt) & np.isfinite(mh)
        out.update(Mtot_mode=Mt[good], hi_mode=mh[good], retained_mode=mh[good] / Mt[good])
    out['nr'] = float(np.median(out['retained_nr']))      # the NR retained fraction, for tests without aligned draws
    return out


def write_tex(S):
    lines = ['% Mass bookkeeping between peak pairs, per posterior draw of the joint (m1, q) fits; median and 90%'
             ' (macros/peak_pairs.py). Retained = mu_hi / [mu_lo (1 + q_lo)], q_lo the lower peak\'s mean q (MuQ: its'
             ' mu_q); Ratio = its inverse; LocRatio = mu_hi / mu_lo; QuantileRetained = P(retained < the NR retained fraction ~0.952 per draw; was 0.95); Mode: the'
             ' fit-free version from the modes of p(M | q band) and p(m1 | q band)']
    for run, suffix in RUN_NAMES.items():
        lines.append(f'% {run}')
        for lo, hi in PAIRS:
            s, tex = S[run][(lo, hi)], PEAKS[lo][2] + PEAKS[hi][2]
            lines.append(f'% {lo} -> {hi}: {len(s["R"])} draws with both peaks')
            for par, key in (('Retained', 'retained'), ('RetainedMuQ', 'retained_muq'), ('Ratio', 'R'),
                             ('LocRatio', 'loc')):
                lines.append(rf'\newcommand{{\pair{tex}{par}{suffix}}}{{{fmt(s[key])}}}')
            lines.append(rf'\newcommand{{\pair{tex}QuantileRetained{suffix}}}{{{pct(np.mean(s["retained"] < s["retained_nr"]))}}}')
            lines.append(f'% mean version (Fig. 3b): mu_hi / <m1 (1 + q)>_lo, binaries drawn from the fitted lower peak')
            lines.append(rf'\newcommand{{\pair{tex}MTotMean{suffix}}}{{{fmt(s["Mtot_mean"], MASS_DEC)}}}')
            lines.append(rf'\newcommand{{\pair{tex}RetainedMean{suffix}}}{{{fmt(s["retained_mean"])}}}')
            lines.append(rf'\newcommand{{\pair{tex}QuantileRetainedMean{suffix}}}'
                         rf'{{{pct(np.mean(s["retained_mean"] < s["retained_nr"]))}}}')
            lines.append(f'% NR remnant (user, 2026-12-01): MRemMean = <M_f> of the lower peak\'s binaries (non-spinning NR fit),'
                         f' RetainedNR = <M_f> / <M_tot>, HiAboveRemnant = P(mu_hi > <M_f>_lo) [%]')
            lines.append(rf'\newcommand{{\pair{tex}MRemMean{suffix}}}{{{fmt(s["Mrem_mean"], MASS_DEC)}}}')
            lines.append(rf'\newcommand{{\pair{tex}RetainedNR{suffix}}}{{{fmt(s["retained_nr"], 3)}}}')
            lines.append(rf'\newcommand{{\pair{tex}HiAboveRemnant{suffix}}}'
                         rf'{{{pct(np.mean(s["retained_mean"] > s["retained_nr"]))}}}')
            lines.append(f'% mass ratio (user, 2026-11-24): QPred = <m_lo / m_hi> from the two fitted peaks (Monte Carlo),'
                         f' QHi = the higher peak\'s measured mean q, QRatio = QHi / QPred, QRatioAbove = P(QRatio > 1) [%]')
            for par, key in (('QPred', 'q_pred'), ('QHi', 'q_hi'), ('QRatio', 'q_ratio')):
                lines.append(rf'\newcommand{{\pair{tex}{par}{suffix}}}{{{fmt(s[key])}}}')
            lines.append(rf'\newcommand{{\pair{tex}QRatioAbove{suffix}}}{{{pct(np.mean(s["q_ratio"] > 1))}}}')
            if 'retained_mode' in s:
                lines.append(f'% fit-free: modes of p(M | q band) and p(m1 | q band); {len(s["retained_mode"])} draws')
                for par, key in (('MTotMode', 'Mtot_mode'), ('HiMode', 'hi_mode'), ('RetainedMode', 'retained_mode')):
                    dec = MASS_DEC if par in ('MTotMode', 'HiMode') else None     # masses to 0.1 Msun
                    lines.append(rf'\newcommand{{\pair{tex}{par}{suffix}}}{{{fmt(s[key], dec)}}}')
                lines.append(rf'\newcommand{{\pair{tex}QuantileRetainedMode{suffix}}}'
                             rf'{{{pct(np.mean(s["retained_mode"] < s["nr"]))}}}')
    path = os.path.join(HERE, 'peak_pairs.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', path)


def figure(S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style
    plot_style.apply()
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(5.5 * len(PAIRS), 4.2), sharey=False)
    bins = np.linspace(0.6, 1.5, 46)
    for ax, (lo, hi) in zip(axes, PAIRS):
        for run, (label, col) in RUN_LABELS.items():
            s = S[run][(lo, hi)]
            ax.hist(s['retained'], bins=bins, density=True, histtype='step', color=col, lw=1.5)
            ax.hist(s['retained_muq'], bins=bins, density=True, histtype='step', color=col, lw=1, ls='--')
            if 'retained_mode' in s:
                ax.hist(s['retained_mode'], bins=bins, density=True, histtype='step', color=col, lw=1, ls=':')
        ax.axvline(S[next(iter(RUN_NAMES))][(lo, hi)]['nr'], color='k', lw=1, ls='-.')
        ax.axvspan(1., bins[-1], color='0.92', zorder=0, lw=0)          # > 1: more mass than the progenitor binary
        ax.set_xlim(bins[0], bins[-1]); ax.set_yticks([])
        ax.set_xlabel(rf'$\mu_{{{hi}}} / [\mu_{{{lo}}}(1 + q_{{{lo}}})]$')
        ax.text(0.03, 0.95, rf'$\sim {lo} \to \sim {hi}\,M_\odot$', transform=ax.transAxes, va='top')
    axes[0].set_ylabel('density')
    handles = ([Line2D([], [], color=c, lw=1.5) for _, c in RUN_LABELS.values()] +
               [Line2D([], [], color='0.3', lw=1.5), Line2D([], [], color='0.3', lw=1, ls='--'),
                Line2D([], [], color='0.3', lw=1, ls=':'), Line2D([], [], color='k', lw=1, ls='-.')])
    labels = ([l for l, _ in RUN_LABELS.values()] + [r'mean $q$', r'$\mu_q$', 'modes (fit-free)',
                                                    'NR retained fraction'])
    axes[-1].legend(handles, labels, loc='upper right', **plot_style.LEG_KW)
    fig.tight_layout()
    plot_style.save(fig, NAME)


def q_figures(S):
    """The mass-ratio test (user, 2026-11-24), one column per pair, both spin models: (1) per draw, the higher
    peak's measured mean q (x) against <m_lo / m_hi> from the fitted peaks (y), with y = x dashed; (2) the
    histogram of their ratio, measured / predicted, against 1."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style
    from paper_figs import LEG, SMALL_RC, TWO_COL, feature_masses
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    fx = feature_masses()
    handles = [Line2D([], [], color=c, marker='o', ls='', ms=3) for _, c in RUN_LABELS.values()]
    labels = [l for l, _ in RUN_LABELS.values()]
    pair_lab = lambda lo, hi: rf'${fx[lo]} \to {fx[hi]}\,M_\odot$'
    # scatter
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(0.75 * TWO_COL, 0.36 * TWO_COL + 0.15))
    for ax, (lo, hi) in zip(axes, PAIRS):
        for run, (label, col) in RUN_LABELS.items():
            s = S[run][(lo, hi)]
            ax.scatter(s['q_hi'], s['q_pred'], s=2, color=col, alpha=0.25, lw=0, rasterized=True)
            ax.plot(np.median(s['q_hi']), np.median(s['q_pred']), 'P', color=col, mec='k', mew=0.5, ms=7, zorder=5)
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
        ax.set_xlim(0.25, 0.85); ax.set_ylim(0.25, 0.85); ax.set_aspect('equal')
        ax.set_xlabel(rf'measured $\langle q \rangle_{{{fx[hi]}}}$')
        ax.set_ylabel(rf'$\langle m_{{{fx[lo]}}} / m_{{{fx[hi]}}} \rangle$, fitted peaks')
        ax.text(0.04, 0.95, pair_lab(lo, hi), transform=ax.transAxes, va='top')
    fig.legend(handles + [Line2D([], [], color='k', ls='--', lw=0.8)], labels + ['$y = x$'], loc='upper center',
               ncol=3, bbox_to_anchor=(0.5, 1.0), **LEG)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plot_style.save(fig, NAME + '_q')
    # ratio
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(0.75 * TWO_COL, 0.25 * TWO_COL + 0.3), sharey=True)
    bins = np.linspace(0.4, 1.8, 57)
    for ax, (lo, hi) in zip(axes, PAIRS):
        for run, (label, col) in RUN_LABELS.items():
            ax.hist(S[run][(lo, hi)]['q_ratio'], bins=bins, density=True, histtype='step', color=col, lw=1.3)
        ax.axvline(1., color='k', ls='--', lw=0.8)
        ax.set_xlim(bins[0], bins[-1]); ax.set_yticks([])
        ax.set_xlabel(r'measured $\langle q \rangle$ / $\langle m_{\rm lo} / m_{\rm hi} \rangle$')
        ax.text(0.04, 0.95, pair_lab(lo, hi), transform=ax.transAxes, va='top',
                bbox=dict(fc='w', ec='none', alpha=0.85, pad=1))
    axes[0].set_ylabel('density')
    fig.legend([Line2D([], [], color=c) for _, c in RUN_LABELS.values()], labels, loc='upper center', ncol=2, **LEG)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plot_style.save(fig, NAME + '_q_ratio')


def sample_peak(row, n, rng):
    """n binaries (m1, m2) from one draw's fitted peak (joint_fits row): m1 ~ N(mu, sigma) kept > 3 Msun, then
    q ~ N(mu_q, sigma_q) truncated to [3 Msun / m1, 1] (as mc_total_mass)."""
    from scipy.special import ndtr, ndtri
    _, mu, sig, mq, sq = row[:5]
    a = ndtr((3. - mu) / sig)
    m1 = mu + sig * ndtri(a + (1 - a) * rng.random(n))
    qa, qb = ndtr((3. / m1 - mq) / sq), ndtr((1. - mq) / sq)
    return m1, m1 * (mq + sq * ndtri(qa + (qb - qa) * rng.random(n)))


def remnant_mass(m1, m2):
    """Remnant mass of non-spinning binaries (user, 2026-12-01): the UIB2016 NR fit (Jimenez-Forteza+ 2017,
    lalinference.imrtgr.nrutils), M_f / M = 0.952 at q = 1, 0.961 at q = 0.5. Zero spins: the 1G members' small
    aligned spins (|chi_eff| <~ 0.1) change M_f / M by <~ 0.002; in-plane spins barely change the radiated energy."""
    from lalinference.imrtgr.nrutils import bbh_final_mass_non_precessing_UIB2016
    z = np.zeros_like(m1)
    return bbh_final_mass_non_precessing_UIB2016(m1, m2, z, z)


def hierarchy_means(run, lo, hi, n=2000, seed=3):
    """Per posterior draw with both peaks (user, 2026-11-30), the means over n binaries of: the lower peak's fit,
    (<m1>, <m2>, <q>); the 2G+1G prediction for the higher peak, primary the remnant mass (remnant_mass) of one lower-peak binary
    and secondary a component of another, drawn from (p(m1) + p(m2)) / 2 of the lower peak (labels swapped where the
    secondary is the heavier); and the higher peak's fit. Returns {key: (draws, 3)} and the number of draws."""
    d = np.load(npz_path(run))
    A, B = d[lo], d[hi]
    ok = np.all(np.isfinite(A), 1) & np.all(np.isfinite(B), 1)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ('lo', 'pred', 'hi')}
    stat = lambda m1, m2: (m1.mean(), m2.mean(), np.mean(m2 / m1))
    for a, b in zip(A[ok], B[ok]):
        m1, m2 = sample_peak(a, n, rng)
        out['lo'].append(stat(m1, m2))
        n1, n2 = sample_peak(a, n, rng)
        sec = np.where(rng.random(n) < 0.5, n1, n2)
        rem = remnant_mass(m1, m2)
        out['pred'].append(stat(np.maximum(rem, sec), np.minimum(rem, sec)))
        out['hi'].append(stat(*sample_peak(b, n, rng)))
    return {k: np.array(v) for k, v in out.items()}, int(ok.sum())


def hpd_contour(ax, x, y, ex, ey, levels=(0.5, 0.9), smooth=1.5, filled=False, alpha=0.3, **kw):
    """HPD contours of the points (x, y) on the bins (ex, ey), smoothed by ``smooth`` bins; ``filled`` shades the
    90% region at alpha / 2 and the 50% at alpha."""
    from scipy.ndimage import gaussian_filter
    H = gaussian_filter(np.histogram2d(x, y, [ex, ey])[0], smooth)
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    lv = sorted(h[min(np.searchsorted(c, l), len(h) - 1)] for l in levels)
    xc, yc = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])
    if filled:
        ax.contourf(xc, yc, H.T, levels=[lv[0], lv[1], H.max() * 1.01], colors=kw['colors'] * 2,
                    alpha=alpha, antialiased=True)
        ax.contourf(xc, yc, H.T, levels=[lv[1], H.max() * 1.01], colors=kw['colors'], alpha=alpha)
    ax.contour(xc, yc, H.T, levels=lv, **{k: v for k, v in kw.items() if k != 'filled'})


def hpd_extent(x, y, ex, ey, level=0.9, smooth=9.):
    """Bounding box ((x0, x1), (y0, y1)) of the smoothed-histogram HPD region at ``level`` (as hpd_contour)."""
    from scipy.ndimage import gaussian_filter
    H = gaussian_filter(np.histogram2d(x, y, [ex, ey])[0], smooth)
    h = np.sort(H.ravel())[::-1]
    lv = h[min(np.searchsorted(np.cumsum(h) / h.sum(), level), len(h) - 1)]
    ix, iy = np.nonzero(H >= lv)
    return (ex[ix.min()], ex[ix.max() + 1]), (ey[iy.min()], ey[iy.max() + 1])


def hierarchy_figures():
    """2 x 2 per spin model (user, 2026-11-30): the peaks' means, not their spreads. Rows the pairs (10 -> 21,
    33 -> 59 Msun); left, the lower peak's (<m1>, <q>) (or <m2>); right, the 2G+1G prediction from it (dashed, lower
    peak's colour) against the higher peak's (solid, its colour); 50% and 90% credible regions over posterior draws
    (hierarchy_means). plots/<NAME>_hierarchy{,_m2}{,_gaussian}.pdf."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style
    from matplotlib.ticker import MaxNLocator
    from paper_figs import EXCLUDED_GREY, LEG, ONE_COL, SMALL_RC, feature_masses
    from reweight import FEATURE_COLOURS
    plot_style.apply(); plt.rcParams.update(SMALL_RC)
    fx = feature_masses()
    for run in RUN_NAMES:
        sfx = '' if run == 'ppc_gwtc5_k10' else '_gaussian'
        S = {p: hierarchy_means(run, *p) for p in PAIRS}
        for space in ('q', 'm2'):
            j = 2 if space == 'q' else 1
            fig, axes = plt.subplots(2, 2, figsize=(ONE_COL, 3.2))       # one column (Fig. 3): paper-size text
            box = dict(facecolor='w', alpha=0.85, edgecolor='none', pad=1.5)   # labels over the grey m2 > m1
            for row, (lo, hi) in zip(axes, PAIRS):
                M, _ = S[(lo, hi)]
                cl, ch = FEATURE_COLOURS[lo], FEATURE_COLOURS[hi]
                for ax, sets in ((row[0], (('lo', cl, '-'),)), (row[1], (('pred', cl, '--'), ('hi', ch, '-')))):
                    pts = np.concatenate([M[k] for k, _, _ in sets])
                    # contours on a wide grid (0.1-99.9 percentiles), the view fitted to the union of the 90% regions
                    # with 20% padding (MM, 2026-12-09: limits set by the 1-99 percentiles left the 33 Msun panel
                    # mostly empty and clipped the 10 Msun one)
                    wide = lambda v: (lambda l, h: (l - 0.3 * (h - l), h + 0.3 * (h - l)))(*np.percentile(v, [0.1, 99.9]))
                    ex, ey = np.linspace(*wide(pts[:, 0]), 241), np.linspace(*wide(pts[:, j]), 241)
                    if space == 'q':
                        ey = np.linspace(ey[0], min(ey[-1], 1.), 241)
                    # the smoothing kept at its earlier scale in data units: 3 bins of 80 over the 1-99 percentiles
                    # padded by 15% (per axis)
                    old_bw = lambda v: 1.3 * np.subtract(*np.percentile(v, [99., 1.])) / 80
                    sm = (3. * old_bw(pts[:, 0]) / (ex[1] - ex[0]), 3. * old_bw(pts[:, j]) / (ey[1] - ey[0]))
                    xs, ys = [], []
                    for key, _, _ in sets:
                        bx, by = hpd_extent(M[key][:, 0], M[key][:, j], ex, ey, smooth=sm)
                        xs.append(bx); ys.append(by)
                    padl = lambda a, b: (a - 0.2 * (b - a), b + 0.2 * (b - a))
                    xl = padl(min(x[0] for x in xs), max(x[1] for x in xs))
                    yl = padl(min(y[0] for y in ys), max(y[1] for y in ys))
                    if space == 'q':
                        yl = (yl[0], min(yl[1], 1.))
                    for key, c, ls in sets:
                        hpd_contour(ax, M[key][:, 0], M[key][:, j], ex, ey, smooth=sm, filled=True, colors=[c], linestyles=ls,
                                    linewidths=(0.7, 1.1))
                        ax.plot(np.median(M[key][:, 0]), np.median(M[key][:, j]), 'o', color=c, ms=2.5)
                    ax.set_xlim(xl); ax.set_ylim(yl)
                    ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
                    if space == 'm2':                         # m2 > m1: unphysical, grey as Fig. 1's m2 < 3 Msun
                        ax.fill_between(xl, xl, max(yl[1], xl[1]), color=EXCLUDED_GREY, lw=0, zorder=0)
                    ax.set_xlabel(r'$\langle m_1 \rangle\,[M_\odot]$')
                    ax.set_ylabel(r'$\langle q \rangle$' if space == 'q' else r'$\langle m_2 \rangle\,[M_\odot]$')
                row[0].text(0.04, 0.95, rf'${fx[lo]}\,M_\odot$ peak', transform=row[0].transAxes,
                            va='top', color=cl, bbox=box)
                row[1].text(0.04, 0.95, rf'${fx[lo]} \to {fx[hi]}\,M_\odot$',
                            transform=row[1].transAxes, va='top', bbox=box)
            fig.legend([Line2D([], [], color='0.3'), Line2D([], [], color='0.3', ls='--')],
                       ['fitted feature', '2G+1G prediction']
                       , loc='upper center', ncol=2, **LEG)
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.18 / fig.get_figheight()), pad=0.3, h_pad=0.4, w_pad=0.3)
            plot_style.save(fig, f'{NAME}_hierarchy{"_m2" if space == "m2" else ""}{sfx}')


def main(modes=False):
    if modes:
        for run in RUN_NAMES:
            compute_modes(run)
    S = {run: {p: pair_stats(run, *p) for p in PAIRS} for run in RUN_NAMES}
    for run in RUN_NAMES:
        for p in PAIRS:
            s = S[run][p]
            print(f'{run} {p[0]} -> {p[1]}: retained {fmt(s["retained"])} (mu_q: {fmt(s["retained_muq"])}), '
                  f'R {fmt(s["R"])}, mu_hi / mu_lo {fmt(s["loc"])}, P(retained < NR {s["nr"]:.3f}) '
                  f'{np.mean(s["retained"] < s["retained_nr"]):.2f}, P(mu_hi > <M_rem>) '
                  f'{np.mean(s["retained_mean"] > s["retained_nr"]):.3f}')
            if 'retained_mode' in s:
                print(f'    fit-free: M_tot mode {fmt(s["Mtot_mode"])}, m1 mode {fmt(s["hi_mode"])}, retained '
                      f'{fmt(s["retained_mode"])}, P(< NR) {np.mean(s["retained_mode"] < s["nr"]):.2f}')
            print(f'    mass ratio: <m_lo / m_hi> {fmt(s["q_pred"])}, measured <q>_hi {fmt(s["q_hi"])}, ratio '
                  f'{fmt(s["q_ratio"])}, P(ratio > 1) {np.mean(s["q_ratio"] > 1):.2f}')
    write_tex(S)
    figure(S)
    q_figures(S)


if __name__ == '__main__':
    if '--hier' in sys.argv[1:]:
        hierarchy_figures()
    else:
        main('--modes' in sys.argv[1:])
