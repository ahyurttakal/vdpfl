"""Monte Carlo of the ternary projection test (Section 6.1): Table 5 and the data of Figure 2.

    python -m analysis.projection_mc                 # both parts, about 4 minutes on one core
    python -m analysis.projection_mc --part completeness
    python -m analysis.projection_mc --part soundness

Pure statistics of the predicate E = sum_j <s_j, x>^2 <= floor(k C_fp^2 lambda / 2) on fixed-point
integer vectors (d = 1970, S = 1024, C = 1); the cryptographic path computes the same predicate.
Each part starts its own generator from SEED and draws in a fixed order, so the published records
(results/paper/mc_*_ternary.json) are reproduced exactly.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

from . import common as cm
from . import paper_values as pv
from .report import DATA_DIR, Checker, finish, write_table

D, S, C = cm.D_MODEL, cm.S_FP, cm.C_CLIP
CFP = S * C
SEED = 20261124
LAM = 2.09
KINDS = ['dense-sign', 'gaussian', 'power-law', 'sparse-10', 'sparse-1']
LABELS = {'dense-sign': 'Dense $\\pm 1$', 'gaussian': 'Gaussian', 'power-law': 'Power-law',
          'sparse-10': '10-sparse', 'sparse-1': '1-sparse'}
NUS = [1.0, 1.2, 1.4, 1.45, 1.5, 1.75, 2.0, 2.5, 3.0]
COMPLETENESS = dict(k=16, trials=100000)
SOUNDNESS = dict(ks=(16, 64), trials=4000)


def direction(rng, kind, d=D):
    """Unit vector of the given type."""
    if kind == 'dense-sign':
        v = rng.choice([-1.0, 1.0], size=d)
    elif kind == 'gaussian':
        v = rng.standard_normal(d)
    elif kind == 'power-law':
        v = rng.standard_normal(d) / np.arange(1, d + 1) ** 1.0
    elif kind.startswith('sparse'):
        s = int(kind.split('-')[1])
        v = np.zeros(d)
        v[rng.choice(d, s, replace=False)] = rng.standard_normal(s)
    else:
        raise ValueError(kind)
    return v / np.linalg.norm(v)


def encode(v, nu):
    """Integer vector with ||x||_2 / C_fp as close to nu as rounding allows, never above nu."""
    x = np.rint(v * nu * CFP).astype(np.int64)
    while np.linalg.norm(x) / CFP > nu + 1e-12:
        v = v * (1 - 1e-4)
        x = np.rint(v * nu * CFP).astype(np.int64)
    return x


def accept_rate(rng, x, k, lam, trials, batch=1000):
    """Fraction of `trials` independent ternary challenge sets under which x passes the energy test.

    P(s = -1) = P(s = +1) = 1/4, P(s = 0) = 1/2, so E[y_j^2] = ||x||^2 / 2 and T_E = floor(k C_fp^2 lam / 2).
    The products are computed in float32, which is exact here: every partial sum is an integer of
    absolute value at most ||x||_1 <= sqrt(d) * 3 C_fp < 2^24.
    """
    thr = math.floor(k * CFP ** 2 * lam / 2)
    assert np.abs(x).sum() < 2 ** 24
    xf = x.astype(np.float64)
    acc = 0
    done = 0
    while done < trials:
        b = min(batch, trials - done)
        r = rng.integers(0, 4, size=(b, k, x.size), dtype=np.int8)
        s = (r == 0).astype(np.int8) - (r == 1).astype(np.int8)
        y = s.astype(np.float32) @ xf.astype(np.float32)
        E = (y.astype(np.float64) ** 2).sum(axis=1)
        acc += int((E <= thr).sum())
        done += b
    return acc / trials


def run_completeness(log=print):
    rng = np.random.default_rng(SEED)
    k, trials = COMPLETENESS['k'], COMPLETENESS['trials']
    nh = cm.nu_honest()
    out = {}
    t0 = time.time()
    for kind in KINDS:
        v = direction(rng, kind)
        x = encode(v, nh)
        nu = float(np.linalg.norm(x) / CFP)
        rej = 1 - accept_rate(rng, x, k, LAM, trials)
        out[kind] = dict(nu=nu, reject=rej, trials=trials, chi2=cm.chi2_rejection(k, LAM, nu),
                         bound=cm.completeness_bound(k, LAM, nu))
        log('%-10s nu=%.5f reject=%.5f  %.0fs' % (kind, nu, rej, time.time() - t0))
    out['_pred_at_nu_h'] = dict(nu_h=nh, chi2=cm.chi2_rejection(k, LAM, nh), bound=cm.completeness_bound(k, LAM, nh),
                                moment=math.exp(cm.log_moment_bound(k, LAM / nh ** 2)),
                                chernoff=math.exp(cm.log_chernoff_bound(k, LAM / nh ** 2)))
    out['_settings'] = dict(d=D, S=S, C=C, k=k, lam=LAM, trials=trials, seed=SEED)
    return out


def run_soundness(log=print):
    rng = np.random.default_rng(SEED)
    trials = SOUNDNESS['trials']
    out = {}
    t0 = time.time()
    for k in SOUNDNESS['ks']:
        for kind in KINDS:
            v = direction(rng, kind)
            rows = []
            for nu in NUS:
                x = encode(v, nu)
                rows.append(dict(nu=nu, accept=accept_rate(rng, x, k, LAM, trials)))
            out['%d:%s' % (k, kind)] = rows
            log('k=%-3d %-10s %s  %.0fs' % (k, kind, [round(r['accept'], 3) for r in rows], time.time() - t0))
    bound = {}
    for k in SOUNDNESS['ks']:
        b = [cm.soundness_bound(k, LAM, nu) for nu in NUS]
        bound[str(k)] = [1.0 if v is None else v for v in b]   # vacuous for nu^2 <= lambda: plotted as 1
    out['_bound'] = bound
    out['_chi2'] = {str(k): [cm.chi2_acceptance(k, LAM, nu) for nu in NUS] for k in SOUNDNESS['ks']}
    out['_nus'] = NUS
    out['_settings'] = dict(d=D, S=S, C=C, ks=list(SOUNDNESS['ks']), lam=LAM, trials=trials, seed=SEED)
    return out


def load_records(directory):
    """Published Monte Carlo records; the analytical columns are recomputed from the realized nu."""
    with open(os.path.join(directory, 'mc_completeness_ternary.json')) as f:
        comp = json.load(f)
    with open(os.path.join(directory, 'mc_soundness_ternary.json')) as f:
        snd = json.load(f)
    k = COMPLETENESS['k']
    for kind in KINDS:
        r = comp[kind]
        r['chi2'] = cm.chi2_rejection(k, LAM, r['nu'])
        r['bound'] = cm.completeness_bound(k, LAM, r['nu'])
    return comp, snd


def table5(comp, ck):
    out = []
    for kind, ref in zip(KINDS, pv.COMPLETENESS):
        r = comp[kind]
        out.append([ck.cell(LABELS[kind], ref[0], kind), ck.cell(r['nu'], ref[1], kind + ' nu'),
                    ck.cell(r['reject'], ref[2], kind + ' measured'), ck.cell(r['chi2'], ref[3], kind + ' chi2'),
                    ck.cell(r['bound'], ref[4], kind + ' bound')])
        ck.condition(r['reject'] <= r['bound'], kind + ' measured <= bound')
    # "A dense +-1 vector cannot be encoded above nu = 0.997"
    ck.value(comp['dense-sign']['nu'], '0.997', 'text: dense nu')
    return out


def soundness_text(snd, ck):
    """Statements of Section 6.1 about Figure 2."""
    i14, i145 = NUS.index(1.4), NUS.index(1.45)
    sp = snd['16:sparse-1']
    ck.value(sp[i14]['accept'], '0.60', 'text: 1-sparse acceptance at nu=1.4')
    ck.value(sp[i145]['accept'], '0.41', 'text: 1-sparse acceptance just above sqrt(lambda)')
    ck.value(math.sqrt(LAM), '1.446', 'text: sqrt(lambda)')
    # "All directions stay below the bound of Theorem 2(b)" (the bound applies for nu^2 > lambda)
    worst = 0.0
    for k in SOUNDNESS['ks']:
        for kind in KINDS:
            for j, nu in enumerate(NUS):
                if nu ** 2 > LAM:
                    worst = max(worst, snd['%d:%s' % (k, kind)][j]['accept'] - snd['_bound'][str(k)][j])
    ck.condition(worst <= 0, 'all measured acceptances below the Theorem 2(b) bound')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--part', choices=['completeness', 'soundness', 'both'], default='both')
    ap.add_argument('--from-records', metavar='DIR', default=None,
                    help='do not simulate; use mc_completeness_ternary.json and mc_soundness_ternary.json in DIR '
                         '(e.g. results/paper)')
    ap.add_argument('--no-check', action='store_true')
    args = ap.parse_args(argv)
    os.makedirs(DATA_DIR, exist_ok=True)
    ck = Checker('Table 5 and Section 6.1')
    if args.from_records:
        comp, snd = load_records(args.from_records)
        rows = table5(comp, ck)
        print(write_table('table5_completeness', ['Direction', 'nu', 'Measured rejection', 'chi2 tail',
                                                  'Upper bound, Thm. 2(a)'], rows, None,
                          'Table 5. Rejection rate of honest boundary vectors (k = 16, lambda = 2.09)'))
        soundness_text(snd, ck)
        return finish(ck, not args.no_check)
    if args.part in ('completeness', 'both'):
        comp = run_completeness()
        with open(os.path.join(DATA_DIR, 'mc_completeness.json'), 'w') as f:
            json.dump(comp, f, indent=1)
        rows = table5(comp, ck)
        print(write_table('table5_completeness', ['Direction', 'nu', 'Measured rejection', 'chi2 tail',
                                                  'Upper bound, Thm. 2(a)'], rows, None,
                          'Table 5. Rejection rate of honest boundary vectors (k = 16, lambda = 2.09)'))
    if args.part in ('soundness', 'both'):
        snd = run_soundness()
        with open(os.path.join(DATA_DIR, 'mc_soundness.json'), 'w') as f:
            json.dump(snd, f, indent=1)
        soundness_text(snd, ck)
        print('wrote', os.path.join(DATA_DIR, 'mc_soundness.json'), '(data of Figure 2)')
    return finish(ck, not args.no_check)


if __name__ == '__main__':
    sys.exit(main())
