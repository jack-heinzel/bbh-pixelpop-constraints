"""The gwtc5 catalog with the chi_p information beyond chi_eff erased for every PE sample with 12 < m1 < 25 Msun
(user, 2026-12-01: does the low mean chi_p at ~21 Msun survive when the events there tell us nothing about chi_p beyond
chi_eff?). Each such sample keeps (m1, q, z, chi_eff) and redraws chi_p from the PE prior conditioned on (chi_eff, q)
(isotropic spins, uniform magnitudes on [0, 1], as the collected prior), the stored prior multiplied by
pi(chi_eff, chi_p' | q) / pi(chi_eff, chi_p | q) (chip_erase.erase_row: spin library + the analytic prior), so
p_pop / prior estimates the likelihood with chi_p marginalised over the PE prior. Samples outside 12 < m1 < 25 (also of
the same event) are unchanged; injections unchanged (their draw prior is not isotropic with uniform magnitudes, user).

    python macros/erase_catalog.py      -> data/gwtc5_erase1225_ifar1_chieffchip/data/{posteriors.pkl, erase_info.npz}
                                           (injections.pkl, event_data.json: symlinks to the gwtc5 originals)
Then run.py gwtc5_erase1225 ... (data.CATALOGS); run names ppc_gwtc5_erase1225_k...
"""
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'notebooks')); sys.path.insert(0, HERE)

M_LO, M_HI = 12., 25.
SRC = os.path.join(REPO, 'data', 'gwtc5_ifar1_chieffchip', 'data')
DST = os.path.join(REPO, 'data', 'gwtc5_erase1225_ifar1_chieffchip', 'data')


def main():
    from chip_erase import erase_row, LIB_Q_EDGES, LIB_N
    from reweight import chip_library
    t0 = time.time()
    with open(os.path.join(SRC, 'posteriors.pkl'), 'rb') as f:
        L = pickle.load(f)
    post, counts = L['posteriors'], np.asarray(L['event_counts'])
    post = {k: np.array(v, float) for k, v in post.items()}
    real = np.arange(post['mass_1'].shape[1])[None] < counts[:, None]
    sel = real & (post['mass_1'] > M_LO) & (post['mass_1'] < M_HI)
    print(f'{sel.sum()} samples of {real.sum()} in {M_LO:g} < m1 < {M_HI:g}, {np.sum(sel.any(1))} events', flush=True)
    lib = chip_library(amax=1., q_edges=LIB_Q_EDGES, n=LIB_N)
    ce, cp, q = (post[k][sel] for k in ('chi_eff', 'chi_p', 'mass_ratio'))
    new, fac = erase_row(ce, cp, q, np.random.default_rng(20261201), lib)
    print(f'erased in {time.time() - t0:.0f} s: chi_p mean {cp.mean():.3f} -> {new.mean():.3f}, '
          f'{np.mean(~np.isfinite(fac)):.2e} dropped, prior factor 1/50/99%: '
          f'{np.nanpercentile(fac, [1, 50, 99]).round(3)}', flush=True)
    post['chi_p'][sel] = new
    post['prior'][sel] = np.where(np.isfinite(fac), post['prior'][sel] * fac, np.inf)
    L['posteriors'] = post
    os.makedirs(DST, exist_ok=True)
    with open(os.path.join(DST, 'posteriors.pkl'), 'wb') as f:
        pickle.dump(L, f)
    for name in ('injections.pkl', 'event_data.json', 'posteriors_posterior_files.txt'):
        if not os.path.lexists(os.path.join(DST, name)):
            os.symlink(os.path.join(SRC, name), os.path.join(DST, name))
    frac = sel.sum(1) / counts
    dropped = np.array([np.sum(~np.isfinite(post['prior'][i, :n])) for i, n in enumerate(counts)])
    np.savez(os.path.join(DST, 'erase_info.npz'), event_names=np.asarray(L['event_names']).astype(str),
             frac_erased=frac, n_dropped=dropped, m_lo=M_LO, m_hi=M_HI)
    for i in np.argsort(-frac)[:15]:
        print(f'  {os.path.basename(str(L["event_names"][i]))}: {frac[i]:.1%} erased, {dropped[i]} dropped')
    print('->', DST, f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
