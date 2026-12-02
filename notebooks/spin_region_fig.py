"""Draw analysis.spin_region_figure for one run: p(chi_eff, chi_p | m1 region, q region), median 2D density with
1D slices, columns over m1 regions and rows over q regions.

    python notebooks/spin_region_fig.py <run> [--high 50-75] [--transpose] [--marginals]
        -> plots/<run>_spin_regions[_high50-75][_marg][_T].pdf

--marginals: side panels with the 1D marginals p(chi_eff | region), p(chi_p | region) instead of slices.

Needs REGION in the spin cache (post.sbatch since 2026-10-23). Reads only REGION (~0.8 GB per long run), so it runs on
a login node (taskset, texlive module).
"""
import argparse
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')
import plot_style
import analysis as A

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('--high', default='55-65', choices=['55-65', '50-75'], help='the highest m1 region (Msun)')
ap.add_argument('--marginals', action='store_true', help='1D marginals in the side panels instead of slices')
ap.add_argument('--paper', action='store_true', help='the SM version at printed size (spin_region_figure_paper)')
ap.add_argument('--fontscale', type=float, default=1., help='scale every font size (paper: ~2, user 2026-12-01)')
ap.add_argument('--transpose', action='store_true', help='rows over m1, columns over q (portrait)')
args = ap.parse_args()
R = A.load_regions(args.run)
plot_style.apply()
import matplotlib.pyplot as plt
base = plt.rcParams['font.size']
for k in ('axes.labelsize', 'axes.titlesize', 'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize', 'figure.titlesize'):
    v = plt.rcParams[k]
    plt.rcParams[k] = args.fontscale * (v if isinstance(v, (int, float)) else matplotlib.font_manager.font_scalings[v] * base)
plt.rcParams['font.size'] = args.fontscale * base
high = tuple(float(x) for x in args.high.split('-'))
m_regions = A.REGION_M[:3] + (high,)
if args.paper:
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    plot_style.save(A.spin_region_figure_paper(R, m_regions), f'{args.run}_spin_regions_paper')
    sys.exit()
fig = A.spin_region_figure(R, m_regions, transpose=args.transpose, marginals=args.marginals, fs=args.fontscale, title=A.SPIN_MODEL_TITLES[R.spin_model] + (f' ($k = {R.k}$)' if R.k != 10 else ''))
plot_style.save(fig, f'{args.run}_spin_regions' + ('' if args.high == '55-65' else f'_high{args.high}')
                + ('_marg' if args.marginals else '') + ('_T' if args.transpose else '')
                + (f'_fs{args.fontscale:g}' if args.fontscale != 1 else ''))
