"""Watershed segmentation of the mass density p(ln m1, q) (windowed, m2 > 3 Msun) into the four mass features
(user, 2026-12-04).

1. Merge tree by volume (Vachier & Meyer). Pixels of the support mask are flooded from the highest density down
   (8-connected). Where two basins meet, the one with the smaller volume dies; a basin's volume is the probability it
   holds above the meeting level, sum_pixels (p - p_saddle) / sum p, i.e. the fraction of mergers in the bump above
   the continuum it meets. In probability, so it does not depend on p versus ln p.
2. Marker-controlled flooding (Meyer): from all markers at once, highest density first, each pixel joins the basin that
   reaches it first, i.e. across the lowest barrier. Pixels outside the support mask (m2 < 3 Msun) stay unlabelled.

Support mask: every bin with p > 0, i.e. m2 > 3 Msun (user, 2026-12-04; SUPPORT < 1 instead keeps the bins holding
that fraction of the posterior median's probability, highest first; was 0.999).

The four features are defined on the posterior median: its four largest-volume maxima (volumes 0.14, 0.036, 0.0019
after the global maximum's, then < 1e-4), flooded into four reference basins. Per draw, the markers are the draw's
highest bin within each reference basin, flooded the same way; so the boundaries and each feature's peak, probability
and m1 range get posteriors.

Why not exactly four per draw: single draws are rough (the 5th-largest volume is ~0.005 and the 5th-largest Delta ln p
~1.4, comparable to the 59 Msun feature's ~0.006 and ~1.7), so the top four by volume are the four features in only
~15-20% of draws (~30% by Delta ln p), the 59 Msun one dropping out. That fraction is printed as a diagnostic. A
comparison with empirical-Bayes prior draws was dropped: their largest bump anywhere (median volume ~0.06) is a
look-elsewhere comparison, not one at the feature's location.

Outputs (prints and plots/watershed_mass.pdf): the pixel-wise probability of each label, each feature's peak and
probability (fraction of mergers), and its m1 range holding 90% of its rate in the two summary q ranges (median and 90%
over draws).
"""
import heapq
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'notebooks'))
sys.path.insert(0, ROOT)

FEATURES = ('10', '21', '33', '59')
SUPPORT = 1.0                          # all bins with p > 0, i.e. m2 > 3 Msun (user, 2026-12-04; was 0.999)


def _neighbours(nx, ny):
    nb = []
    for i in range(nx * ny):
        y, x = divmod(i, nx)
        nb.append([yy * nx + xx for yy in range(max(y - 1, 0), min(y + 2, ny))
                   for xx in range(max(x - 1, 0), min(x + 2, nx)) if (yy, xx) != (y, x)])
    return nb


def volumes(p, mask, nb, levels=None):
    """Merge tree by volume: {peak pixel: volume at death, as a fraction of the total probability} (global maximum:
    inf)."""
    pf = p.ravel() / p.sum()
    idx = np.flatnonzero(mask.ravel())
    order = idx[np.argsort(-pf[idx], kind='stable')]
    parent = np.full(pf.size, -1)
    peak, n, s, vol = {}, {}, {}, {}

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r

    for i in order:
        lev = pf[i]
        roots = {find(j) for j in nb[i] if parent[j] >= 0}
        parent[i] = i
        if not roots:
            peak[i], n[i], s[i] = i, 1, lev
            continue
        # volumes above this level; the largest survives
        roots = sorted(roots, key=lambda r: -(s[r] - n[r] * lev))
        keep = roots[0]
        for r in roots[1:]:
            vol[peak[r]] = s[r] - n[r] * lev
            if levels is not None:
                levels[peak[r]] = lev * p.sum()                  # saddle level, in p's units
            parent[r] = keep
            n[keep] += n[r]; s[keep] += s[r]
        parent[i] = keep
        n[keep] += 1; s[keep] += lev
    vol[peak[find(order[0])]] = np.inf
    return vol


def flood(p, mask, markers, nb):
    """Marker-controlled watershed: label (pixel -> marker pixel, -1 outside the mask)."""
    pf = p.ravel()
    m = mask.ravel()
    lab = np.full(pf.size, -1)
    heap = []
    for k in markers:
        lab[k] = k
        heapq.heappush(heap, (-pf[k], k))
    while heap:
        _, i = heapq.heappop(heap)
        for j in nb[i]:
            if m[j] and lab[j] < 0:
                lab[j] = lab[i]
                heapq.heappush(heap, (-pf[j], j))
    return lab


def support_mask(p, frac=SUPPORT):
    if frac >= 1:
        return p > 0
    o = np.argsort(-p, axis=None)
    c = np.cumsum(p.ravel()[o]) / p.sum()
    mask = np.zeros(p.size, bool)
    mask[o[:np.searchsorted(c, frac) + 1]] = True
    return mask.reshape(p.shape) & (p > 0)


def analyse(run):
    import analysis as A
    r = A.load_light(run)
    P = r.p_mass.astype(float)                                  # (draws, Bm, Bq)
    nd, nm, nq = P.shape
    nb = _neighbours(nq, nm)
    med = np.median(P, 0)
    mask = support_mask(med)

    # reference: the median field's four largest-volume maxima and their basins
    sad = {}
    v = volumes(med, mask, nb, sad)
    vs = sorted(v.values(), reverse=True)
    ref_markers = sorted(sorted(v, key=lambda k: -v[k])[:4], key=lambda k: k // nq)
    ref = flood(med, mask, ref_markers, nb)
    feat_of_ref = {k: j for j, k in enumerate(ref_markers)}
    print(f'{run}: median-field volumes {", ".join(f"{x:.3g}" for x in vs[:7])}; '
          f'support {SUPPORT} = {mask.sum()} of {mask.size} bins')
    print('  median-field peaks: ' + ', '.join(f'{A.m_c[k // nq]:.1f} Msun, q {A.q_c[k % nq]:.2f}' for k in ref_markers))

    labp = np.zeros((4, nm * nq))                              # P(pixel in feature j)
    labs = np.full((nd, nm * nq), -1, np.int8)                  # each draw's feature label per pixel
    top4 = np.zeros(nd, bool)                                    # diagnostic: top four by volume = the four features
    frac = np.full((nd, 4), np.nan)
    peaks = np.full((nd, 4, 2), np.nan)
    bands = {'q in [0.8, 1]': (0.8, 1.0), 'q in [0.3, 0.65]': (0.3, 0.65)}
    rng = {b: np.full((nd, 4, 2), np.nan) for b in bands}
    # seed regions: each median basin above the median's saddle level for that feature (its bump; the global
    # maximum's whole basin), so a prior-driven tail bump inside a basin cannot take the seed (user, 2026-12-04)
    mf = med.ravel()
    refb = [np.flatnonzero((ref == k) & (mf > sad.get(k, -np.inf))) for k in ref_markers]
    print('  seed regions (bins): ' + ', '.join(str(len(b)) for b in refb))
    for d in range(nd):
        p = P[d]
        pr = p.ravel()
        v = volumes(p, mask, nb)
        top4[d] = len({feat_of_ref[ref[k]] for k in sorted(v, key=lambda k: -v[k])[:4]}) == 4
        mk = [b[np.argmax(pr[b])] for b in refb]
        lab = flood(p, mask, mk, nb)
        for j, k in enumerate(mk):
            sel = lab == k
            labp[j] += sel
            labs[d, sel] = j
            frac[d, j] = pr[sel].sum() / pr.sum()
            peaks[d, j] = A.m_c[k // nq], A.q_c[k % nq]
            S = sel.reshape(nm, nq)
            for b, (a, c) in bands.items():
                t = (A.q_c >= a) & (A.q_c <= c)
                pm = (p[:, t] * S[:, t]).sum(1)
                if pm.sum() <= 0:
                    continue
                cc = np.cumsum(pm) / pm.sum()
                rng[b][d, j] = A.m_c[np.searchsorted(cc, 0.05)], A.m_c[np.searchsorted(cc, 0.95)]
    labp /= nd

    def ci(x):
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return '-'
        lo, md, hi = np.percentile(x, [5, 50, 95])
        return f'{md:.3g} [{lo:.3g}, {hi:.3g}]'

    print(f'  diagnostic: P(top four by volume = the four features) {top4.mean():.3f}')
    for j, f in enumerate(FEATURES):
        s = f'  {f:>2} Msun: peak m1 {ci(peaks[:, j, 0])}, q {ci(peaks[:, j, 1])}; fraction {ci(frac[:, j])}'
        for b in bands:
            s += f'; {b}: 90% m1 from {ci(rng[b][:, j, 0])} to {ci(rng[b][:, j, 1])}'
        print(s)
    return dict(labs=labs.reshape(nd, nm, nq), labp=labp.reshape(4, nm, nq), mask=mask, med=med, frac=frac, rng=rng, peaks=peaks)


def panel(ax, res, label):
    import analysis as A
    from matplotlib.colors import to_rgb
    cols = [to_rgb(c) for c in ('C0', 'C1', 'C2', 'C3')]
    L = res['labp']
    j = L.argmax(0)
    pj = L.max(0)
    img = np.ones(j.shape + (3,))
    for k in range(4):
        sel = j == k
        img[sel] = 1 - pj[sel, None] * (1 - np.array(cols[k])) * 0.6
    img[~res['mask']] = 1.
    ax.imshow(np.transpose(img, (1, 0, 2)), origin='lower', aspect='auto', interpolation='nearest',
              extent=(A.lnm_edges[0], A.lnm_edges[-1], 0, 1))
    for k in range(4):
        ax.contour(A.lnm_c, A.q_c, L[k].T, levels=[0.5], colors=[cols[k]], linewidths=0.8)
    lp = np.log(np.where(res['med'] > 0, res['med'], np.nan))
    ax.contour(A.lnm_c, A.q_c, lp.T, levels=np.nanmax(lp) - np.arange(0.5, 8, 0.75)[::-1], colors='k',
               linewidths=0.3, alpha=0.6)
    t = [5, 10, 20, 50, 100, 200]
    ax.set_xticks(np.log(t), [f'${v:g}$' for v in t])
    ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    ax.set_ylabel('$q$')
    ax.text(0.03, 0.04, label, transform=ax.transAxes, fontsize=7)


def draws_panel(ax, res, label, alpha=0.05, lw=0.3):
    """Every draw's four basin outlines (the 0.5 contour of each feature's indicator, not along the support mask's
    edge), thin and faint (user, 2026-12-04), over the median density. The staircase texture is the pixel grid."""
    import analysis as A
    import contourpy
    from matplotlib.collections import LineCollection
    labs = res['labs']
    for j, c in enumerate(('C0', 'C1', 'C2', 'C3')):
        segs = []
        for lab in labs:
            z = np.ma.masked_array((lab == j).T.astype(float), ~res['mask'].T)   # no outline along the mask edge
            gen = contourpy.contour_generator(A.lnm_c, A.q_c, z)
            segs += [l for l in gen.lines(0.5) if len(l) > 1]
        ax.add_collection(LineCollection(segs, colors=c, linewidths=lw, alpha=alpha, rasterized=True))
    lp = np.log(np.where(res['med'] > 0, res['med'], np.nan))
    ax.contour(A.lnm_c, A.q_c, lp.T, levels=np.nanmax(lp) - np.arange(0.5, 8, 0.75)[::-1], colors='k',
               linewidths=0.3, alpha=0.6)
    t = [5, 10, 20, 50, 100, 200]
    ax.set_xlim(A.lnm_edges[0], A.lnm_edges[-1]); ax.set_ylim(0, 1)
    ax.set_xticks(np.log(t), [f'${v:g}$' for v in t])
    ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    ax.set_ylabel('$q$')
    ax.text(0.03, 0.04, label, transform=ax.transAxes, fontsize=7)


def edges_panel(ax, res, label, alpha=0.05, lw=0.3):
    """Every draw's boundaries between features, along pixel edges, in black with alpha per draw (user,
    2026-12-04). Each draw would add its own faint line on the same pixel edge, so each edge is drawn once with the
    composite opacity 1 - (1 - alpha)^n, n the number of draws with a boundary there (identical rendering, small PDF).
    Feature peaks of the median in colour."""
    import analysis as A
    from matplotlib.collections import LineCollection
    labs = res['labs']
    ok = labs >= 0
    nv = ((labs[:, 1:] != labs[:, :-1]) & ok[:, 1:] & ok[:, :-1]).sum(0)     # edge between m1 bins i, i+1
    nh = ((labs[:, :, 1:] != labs[:, :, :-1]) & ok[:, :, 1:] & ok[:, :, :-1]).sum(0)
    xe, ye = A.lnm_edges, A.q_edges
    segs, a = [], []
    for i, j in zip(*np.nonzero(nv)):
        segs.append([(xe[i + 1], ye[j]), (xe[i + 1], ye[j + 1])]); a.append(nv[i, j])
    for i, j in zip(*np.nonzero(nh)):
        segs.append([(xe[i], ye[j + 1]), (xe[i + 1], ye[j + 1])]); a.append(nh[i, j])
    a = 1 - (1 - alpha) ** np.array(a)
    ax.add_collection(LineCollection(segs, colors=[(0, 0, 0, x) for x in a], linewidths=lw))
    lp = np.log(np.where(res['med'] > 0, res['med'], np.nan))
    ax.contour(A.lnm_c, A.q_c, lp.T, levels=np.nanmax(lp) - np.arange(0.5, 8, 0.75)[::-1], colors='0.6',
               linewidths=0.3)
    m = np.ma.masked_array(np.ones(res['mask'].shape), res['mask'])
    ax.pcolormesh(xe, ye, m.T, cmap='Greys', vmin=0, vmax=4, lw=0, rasterized=True)   # outside the support
    for j, c in enumerate(('C0', 'C1', 'C2', 'C3')):
        pk = np.nanmedian(res['peaks'][:, j], 0)
        ax.plot(np.log(pk[0]), pk[1], 'o', color=c, ms=3.5, mec='k', mew=0.3)
    t = [5, 10, 20, 50, 100, 200]
    ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(0, 1)
    ax.set_xticks(np.log(t), [f'${v:g}$' for v in t])
    ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    ax.set_ylabel('$q$')
    ax.text(0.03, 0.04, label, transform=ax.transAxes, fontsize=7)


def chaikin(xy, n=2):
    """Chaikin corner cutting (n passes): replaces each corner by two points 1/4 and 3/4 along its edges, turning
    pixel staircases into smooth lines. Closed loops (first point = last) stay closed."""
    closed = len(xy) > 2 and np.allclose(xy[0], xy[-1])
    for _ in range(n):
        if len(xy) < 3:
            break
        a, b = xy[:-1], xy[1:]
        new = np.empty((2 * len(a), 2))
        new[0::2] = 0.75 * a + 0.25 * b
        new[1::2] = 0.25 * a + 0.75 * b
        xy = np.vstack([new, new[:1]]) if closed else np.vstack([xy[:1], new, xy[-1:]])
    return xy


def boundary_lines(lab, mask, x, y, n_smooth=2):
    """Smoothed boundaries between features in one label map: for feature j, the marching-squares 0.5 contour of its
    indicator with quads touching a lower label or the support edge masked, so each boundary is traced once
    (by its higher-labelled side) and the support edge not at all; then Chaikin smoothing."""
    import contourpy
    out = []
    for j in range(1, int(lab.max()) + 1):
        bad = (lab < j) & mask                                   # lower labels: their side draws nothing
        z = np.ma.masked_array((lab == j).astype(float), ~mask)
        # keep the j / lower boundary: treat lower labels as 0 (unmasked); drop boundaries of j with higher labels
        # (they are traced by the higher label)
        z = np.ma.masked_array(np.where(bad, 0., (lab == j).astype(float)), ~mask | ((lab > j) & mask))
        gen = contourpy.contour_generator(x, y, z.T)
        out += [chaikin(l, n_smooth) for l in gen.lines(0.5) if len(l) > 1]
    return out


def soft_boundary_lines(lab, mask, x, y, sigma=1.5):
    """Boundaries of one label map after smoothing the regions: each feature's indicator is Gaussian-blurred (sigma in
    bins; normalized by the blurred support, so the support edge does not pull it down), and the j / k boundary is the
    zero contour of S_j - S_k, kept only in quads where j and k are the two largest S (each boundary traced once)."""
    import contourpy
    from scipy.ndimage import gaussian_filter
    nl = int(lab.max()) + 1
    w = gaussian_filter(mask.astype(float), sigma)
    S = np.stack([gaussian_filter(((lab == j) & mask).astype(float), sigma) / np.maximum(w, 1e-12)
                  for j in range(nl)])
    top2 = np.argsort(-S, 0)[:2]
    out = []
    for j in range(nl):
        for k in range(j + 1, nl):
            pair = ((top2[0] == j) & (top2[1] == k)) | ((top2[0] == k) & (top2[1] == j))
            z = np.ma.masked_array(S[j] - S[k], ~(pair & mask))
            gen = contourpy.contour_generator(x, y, z.T)
            out += [l for l in gen.lines(0.) if len(l) > 1]
    return out


def smooth_panel(ax, res, label, alpha=0.05, lw=0.3, n_smooth=2, sigma=None):
    """Every draw's boundaries between features, smoothed (marching squares + Chaikin; user, 2026-12-04: the pixel
    staircases looked wonky), black, alpha per draw, over the median density; median peaks in colour."""
    import analysis as A
    from matplotlib.collections import LineCollection
    segs = []
    for lab in res['labs']:
        segs += (boundary_lines(lab, res['mask'], A.lnm_c, A.q_c, n_smooth) if sigma is None
                 else soft_boundary_lines(lab, res['mask'], A.lnm_c, A.q_c, sigma))
    ax.add_collection(LineCollection(segs, colors='k', linewidths=lw, alpha=alpha, rasterized=True))
    lp = np.log(np.where(res['med'] > 0, res['med'], np.nan))
    ax.contour(A.lnm_c, A.q_c, lp.T, levels=np.nanmax(lp) - np.arange(0.5, 8, 0.75)[::-1], colors='0.6',
               linewidths=0.3)
    xe, ye = A.lnm_edges, A.q_edges
    m = np.ma.masked_array(np.ones(res['mask'].shape), res['mask'])
    ax.pcolormesh(xe, ye, m.T, cmap='Greys', vmin=0, vmax=4, lw=0, rasterized=True)   # outside the support
    for j, c in enumerate(('C0', 'C1', 'C2', 'C3')):
        pk = np.nanmedian(res['peaks'][:, j], 0)
        ax.plot(np.log(pk[0]), pk[1], 'o', color=c, ms=3.5, mec='k', mew=0.3, zorder=5)
    t = [5, 10, 20, 50, 100, 200]
    ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(0, 1)
    ax.set_xticks(np.log(t), [f'${v:g}$' for v in t])
    ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    ax.set_ylabel('$q$')
    ax.text(0.03, 0.04, label, transform=ax.transAxes, fontsize=7)


def boundary_probability(labs):
    """P(a feature boundary runs along the bin): the fraction of draws in which the bin's label differs from one of
    its four neighbours' (both inside the support)."""
    ok = labs >= 0
    b = np.zeros(labs.shape, bool)
    dv = (labs[:, 1:] != labs[:, :-1]) & ok[:, 1:] & ok[:, :-1]
    dh = (labs[:, :, 1:] != labs[:, :, :-1]) & ok[:, :, 1:] & ok[:, :, :-1]
    b[:, 1:] |= dv; b[:, :-1] |= dv
    b[:, :, 1:] |= dh; b[:, :, :-1] |= dh
    return b.mean(0)


def boundary_heatmap_panel(ax, res, label, vmax=None):
    """Heat map of boundary_probability over the support, median density contours, median peaks (user, 2026-12-04)."""
    import analysis as A
    pb = np.where(res['mask'], boundary_probability(res['labs']), np.nan)
    xe, ye = A.lnm_edges, A.q_edges
    import matplotlib as mpl
    cmap = mpl.colormaps['Blues'].copy()
    cmap.set_under('white')                                      # P < 1e-3: white (user, 2026-12-04)
    im = ax.pcolormesh(xe, ye, pb.T, cmap=cmap, norm=mpl.colors.LogNorm(vmin=1e-3, vmax=vmax or np.nanmax(pb)),
                       lw=0, rasterized=True)
    lp = np.log(np.where(res['med'] > 0, res['med'], np.nan))
    ax.contour(A.lnm_c, A.q_c, lp.T, levels=np.nanmax(lp) - np.arange(0.5, 8, 0.75)[::-1], colors='0.5',
               linewidths=0.3)
    m = np.ma.masked_array(np.ones(res['mask'].shape), res['mask'])
    ax.pcolormesh(xe, ye, m.T, cmap='Greys', vmin=0, vmax=4, lw=0, rasterized=True)
    for j, c in enumerate(('C0', 'C1', 'C2', 'C3')):
        pk = np.nanmedian(res['peaks'][:, j], 0)
        ax.plot(np.log(pk[0]), pk[1], 'o', color=c, ms=3.5, mec='k', mew=0.3, zorder=5)
    t = [5, 10, 20, 50, 100, 200]
    ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(0, 1)
    ax.set_xticks(np.log(t), [f'${v:g}$' for v in t])
    ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$')
    ax.set_ylabel('$q$')
    ax.text(0.03, 0.04, label, transform=ax.transAxes, fontsize=7)
    return im


def boundary_heatmap_figure(res, plt, plot_style):
    runs = list(res)
    vmax = max(np.nanmax(boundary_probability(res[rn]['labs'])[res[rn]['mask']]) for rn in runs)
    fig, axes = plt.subplots(1, len(runs), figsize=(7, 2.8), squeeze=False, sharey=True,
                             gridspec_kw=dict(right=0.88))
    for a, rn in zip(axes[0], runs):
        im = boundary_heatmap_panel(a, res[rn], 'Gaussian' if 'gauss' in rn else 'Flexible', vmax=vmax)
    for a in axes[0][1:]:
        a.set_ylabel('')
    cax = fig.add_axes([0.9, axes[0][0].get_position().y0, 0.015, axes[0][0].get_position().height])
    fig.colorbar(im, cax=cax, label='P(boundary)', extend='min')
    plot_style.save(fig, 'watershed_mass_boundary_prob')


if __name__ == '__main__':
    runs = sys.argv[1:] or ['ppc_gwtc5_k10', 'ppc_gwtc5_k100_gauss']
    res = {rn: analyse(rn) for rn in runs}
    import plot_style                     # after analysis: importing the model resets usetex
    plot_style.apply()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(runs), figsize=(7, 2.8), squeeze=False, sharey=True)
    for a, rn in zip(axes[0], runs):
        panel(a, res[rn], 'Gaussian' if 'gauss' in rn else 'Flexible')
    for a in axes[0][1:]:
        a.set_ylabel('')
    plot_style.save(fig, 'watershed_mass')
    fig, axes = plt.subplots(1, len(runs), figsize=(7, 2.8), squeeze=False, sharey=True)
    for a, rn in zip(axes[0], runs):
        draws_panel(a, res[rn], 'Gaussian' if 'gauss' in rn else 'Flexible')
    for a in axes[0][1:]:
        a.set_ylabel('')
    plot_style.save(fig, 'watershed_mass_draws')
    fig, axes = plt.subplots(1, len(runs), figsize=(7, 2.8), squeeze=False, sharey=True)
    for a, rn in zip(axes[0], runs):
        edges_panel(a, res[rn], 'Gaussian' if 'gauss' in rn else 'Flexible')
    for a in axes[0][1:]:
        a.set_ylabel('')
    plot_style.save(fig, 'watershed_mass_draws_edges')
    fig, axes = plt.subplots(1, len(runs), figsize=(7, 2.8), squeeze=False, sharey=True)
    for a, rn in zip(axes[0], runs):
        smooth_panel(a, res[rn], 'Gaussian' if 'gauss' in rn else 'Flexible')
    for a in axes[0][1:]:
        a.set_ylabel('')
    plot_style.save(fig, 'watershed_mass_draws_smooth')
    fig, axes = plt.subplots(1, len(runs), figsize=(7, 2.8), squeeze=False, sharey=True)
    for a, rn in zip(axes[0], runs):
        smooth_panel(a, res[rn], 'Gaussian' if 'gauss' in rn else 'Flexible', sigma=1.5)
    for a in axes[0][1:]:
        a.set_ylabel('')
    plot_style.save(fig, 'watershed_mass_draws_soft')
    boundary_heatmap_figure(res, plt, plot_style)
