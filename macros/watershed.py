"""Watershed segmentation of the posterior median mass density p(ln m1, q) (windowed, m2 > 3 Msun) into features,
with the merge threshold Delta p chosen so that exactly four basins survive (user, 2026-12-04).

Persistence watershed: pixels of the physical region (m2 > 3 Msun) are added from the highest density down
(8-connected). Where a pixel joins two basins, the one with the lower peak dies there, with persistence
(its peak - this level), and merges into the other. Basins with persistence <= Delta p are merged into their
survivor; Delta p is set midway between the 4th and 5th largest persistence (the global maximum's is infinite), so
four basins remain. Each pixel goes to the maximum its steepest ascent reaches, and through the merges to a
surviving one (catchment basins, not the flooding order). Run on p and on ln p. Prints the persistences, each basin's peak, its probability and its m1
extent in the two summary q ranges; saves a label map figure to plots/watershed_<run>.pdf.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'notebooks'))
sys.path.insert(0, ROOT)


def merge_tree(f, valid):
    """Flood f (2D) from the top over valid pixels. Returns (birth: pixel -> peak of its basin when added,
    deaths: dead peak -> (survivor peak, persistence))."""
    ny, nx = f.shape
    idx = np.flatnonzero(valid.ravel())
    order = idx[np.argsort(-f.ravel()[idx], kind='stable')]
    parent = -np.ones(f.size, int)
    peak, birth, deaths = {}, -np.ones(f.size, int), {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in order:
        y, x = divmod(i, nx)
        roots = {find(yy * nx + xx) for yy in range(max(y - 1, 0), min(y + 2, ny))
                 for xx in range(max(x - 1, 0), min(x + 2, nx)) if parent[yy * nx + xx] >= 0}
        parent[i] = i
        if not roots:
            peak[i] = i; birth[i] = i
            continue
        roots = sorted(roots, key=lambda r: -f.flat[peak[r]])
        keep = roots[0]
        for r in roots[1:]:
            deaths[peak[r]] = (peak[keep], f.flat[peak[r]] - f.flat[i])
            parent[r] = keep
        parent[i] = keep
        birth[i] = peak[keep]
    return birth, deaths


def ascent(f, valid):
    """Catchment of each valid pixel: the local maximum reached by steepest ascent (8-connected)."""
    ny, nx = f.shape
    g = np.where(valid, f, -np.inf)
    nxt = np.arange(f.size)
    for i in np.flatnonzero(valid.ravel()):
        y, x = divmod(i, nx)
        best, bv = i, g.flat[i]
        for yy in range(max(y - 1, 0), min(y + 2, ny)):
            for xx in range(max(x - 1, 0), min(x + 2, nx)):
                if g[yy, xx] > bv:
                    best, bv = yy * nx + xx, g[yy, xx]
        nxt[i] = best
    for _ in range(f.size):
        n2 = nxt[nxt]
        if np.array_equal(n2, nxt):
            break
        nxt = n2
    return nxt


def labels(catch, valid, deaths, thresh):
    """Catchment basins, with each insignificant maximum's basin merged into its survivor's."""
    def up(k):
        while k in deaths and deaths[k][1] <= thresh:
            k = deaths[k][0]
        return k
    return np.array([up(c) if v else -1 for c, v in zip(catch, valid.ravel())])


def run(run='ppc_gwtc5_k10', take_log=False, n_basins=4, ax=None):
    import analysis as A
    r = A.load_light(run)
    p = np.median(r.p_mass.astype(float), 0)          # (Bm, Bq), windowed probability per bin
    valid = p > 0
    f = np.log(np.where(valid, p, 1.)) if take_log else p
    birth, deaths = merge_tree(f, valid)
    ps = sorted((d[1] for d in deaths.values()), reverse=True)
    th = 0.5 * (ps[n_basins - 2] + ps[n_basins - 1])
    name = 'ln p' if take_log else 'p'
    print(f'{run}  field = {name}; largest persistences (after the global max): '
          + ', '.join(f'{v:.3g}' for v in ps[:7]))
    print(f'  four basins for Delta {name} in ({ps[n_basins - 1]:.3g}, {ps[n_basins - 2]:.3g}); using {th:.3g}')
    lab = labels(ascent(f, valid), valid, deaths, th).reshape(f.shape)
    nq = f.shape[1]
    m1e, qe = np.exp(A.lnm_edges), A.q_edges
    bands = {'q in [0.8, 1]': (0.8, 1.0), 'q in [0.3, 0.65]': (0.3, 0.65), 'all q': (0., 1.)}
    for k in sorted(set(lab[valid]), key=lambda k: k // nq):
        sel = lab == k
        s = f'  peak m1 = {A.m_c[k // nq]:5.1f}, q = {A.q_c[k % nq]:.2f}; prob {p[sel].sum() / p.sum():.3f};'
        for bn, (a, b) in bands.items():
            t = (A.q_c >= a) & (A.q_c <= b)
            w = p[:, t] * sel[:, t]
            pm = w.sum(1)                                     # this basin's p(m1) within the band
            im = np.flatnonzero(pm > 0)
            if len(im) == 0:
                s += f' {bn}: -;'; continue
            c = np.cumsum(pm) / pm.sum()
            lo, hi = np.searchsorted(c, 0.05), np.searchsorted(c, 0.95)
            s += f' {bn}: m1 [{m1e[im.min()]:.1f}, {m1e[im.max() + 1]:.1f}] (90%: {A.m_c[lo]:.1f}-{A.m_c[hi]:.1f});'
        print(s)
    if ax is not None:
        import matplotlib.pyplot as plt
        ls = sorted(set(lab[valid]), key=lambda k: k // nq)
        img = np.full(lab.shape, np.nan)
        for j, k in enumerate(ls):
            img[lab == k] = j
        ax.pcolormesh(A.lnm_edges, qe, img.T, cmap=plt.matplotlib.colors.ListedColormap(['C0', 'C1', 'C2', 'C3', 'C4'][:len(ls)]),
                      vmin=-0.5, vmax=len(ls) - 0.5, alpha=0.35, lw=0, rasterized=True)
        lp = np.log(np.where(valid, p, np.nan))
        ax.contour(A.lnm_c, A.q_c, lp.T, levels=np.nanmax(lp) - np.arange(0.5, 8, 0.75)[::-1], colors='k', linewidths=0.4)
        for k in ls:
            ax.plot(A.lnm_c[k // nq], A.q_c[k % nq], 'k+', ms=5)
        t = [5, 10, 20, 50, 100, 200]
        ax.set_xticks(np.log(t), [f'${v:g}$' for v in t])
        ax.set_xlabel(r'$m_1\,[\textrm{M}_\odot]$'); ax.set_ylabel('$q$')
        ax.text(0.03, 0.04, f'{"Flexible" if "gauss" not in run else "Gaussian"}, $\\Delta {"\\ln p" if take_log else "p"}$',
                transform=ax.transAxes, fontsize=7)
    return lab


if __name__ == '__main__':
    import plot_style
    plot_style.apply()
    import matplotlib.pyplot as plt
    runs = sys.argv[1:] or ['ppc_gwtc5_k10', 'ppc_gwtc5_k100_gauss']
    fig, axes = plt.subplots(len(runs), 2, figsize=(7, 2.6 * len(runs)), squeeze=False, sharex=True, sharey=True)
    for i, rn in enumerate(runs):
        for j, tl in enumerate((False, True)):
            run(rn, tl, ax=axes[i, j])
    plot_style.save(fig, 'watershed_mass')
