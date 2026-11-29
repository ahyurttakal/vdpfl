"""Table 6: realized noise deficit under cancellation strategies (Section 6.2).

    python -m analysis.table6_audit_sim       (about one minute)

Pure probability model of the audit with exclusion, n = 100, 1e5 executions per configuration.
Non-sharing strategy: deviating clients take turns; one client at a time commits a cancelling
candidate in every round until it is excluded (deficit 1 / (n_t - 1) per undetected retention).
Sharing strategy: one designated member per round cancels the whole coalition's noise and the next
member takes over after each exclusion (deficit f_t / (n_t - f_t) per undetected retention).
The generator is seeded once and the configurations are simulated in a fixed order, including the
two that the paper does not list, so the published records (results/paper/audit_sim.json) are
reproduced exactly.
"""
import argparse
import sys
import time

import numpy as np

from . import common as cm
from . import paper_values as pv
from .report import Checker, finish, write_json, write_table

SEED = 2026
T = 100000
CONFIGS = [((M, A), (n, f), R) for (M, A) in [(8, 4), (8, 7)] for (n, f) in [(100, 10), (100, 50)] for R in (50, 500)]
PAPER_ROWS = [((8, 4), 10, 50), ((8, 4), 50, 500), ((8, 7), 10, 50), ((8, 7), 10, 500), ((8, 7), 50, 50),
              ((8, 7), 50, 500)]
HEADER = ['(M,A)', 'f', 'R', 'Non-sharing mean / max', 'D_max', 'Sharing mean / max', 'D_max', 'No audit']


def simulate(log=print):
    rng = np.random.default_rng(SEED)
    res = {}
    W = {}
    t0 = time.time()
    for (M, A), (n, f), R in CONFIGS:
        p = cm.p_pass(M, A)
        # (i) non-sharing, staggered
        cur = np.zeros(T, int)
        D = np.zeros(T)
        excl = np.zeros(T, int)
        for _ in range(R):
            act = cur < f
            ok = rng.random(T) < p
            nt = n - excl
            D += np.where(act & ok, 1.0 / (nt - 1), 0.0)
            fail = act & ~ok
            cur += fail
            excl += fail
        Di = D.copy()
        # (ii) sharing: one designated member per round cancels the whole coalition
        alive = np.full(T, f)
        D = np.zeros(T)
        excl = np.zeros(T, int)
        for _ in range(R):
            act = alive > 0
            ok = rng.random(T) < p
            nt = n - excl
            D += np.where(act & ok, alive / (nt - alive), 0.0)
            fail = act & ~ok
            alive -= fail
            excl += fail
        Dii = D
        if (f, M, A) not in W:
            W[(f, M, A)] = cm.w_max(f, p)[0]
        r = dict(M=M, A=A, n=n, f=f, R=R, i_mean=float(Di.mean()), i_max=float(Di.max()),
                 ii_mean=float(Dii.mean()), ii_max=float(Dii.max()),
                 Dmax_nonsharing=cm.d_max_nonsharing(n, f, M, A),
                 Dmax_sharing=cm.d_max_sharing(n, f, M, A, R, W=W[(f, M, A)]),
                 no_audit=cm.d_no_audit(n, f, R))
        res['M%dA%d_n%d_f%d_R%d' % (M, A, n, f, R)] = r
        log('M=%d A=%d f=%d R=%d: non-sharing %.3f / %.3f <= %.3f | sharing %.2f / %.2f <= %.2f | no audit %.1f'
            '  %.0fs' % (M, A, f, R, r['i_mean'], r['i_max'], r['Dmax_nonsharing'], r['ii_mean'], r['ii_max'],
                         r['Dmax_sharing'], r['no_audit'], time.time() - t0))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-check', action='store_true')
    args = ap.parse_args(argv)
    res = simulate()
    write_json('table6_audit_sim', dict(seed=SEED, executions=T, results=res))
    ck = Checker('Table 6 and Section 6.2')
    out = []
    for ((M, A), f, R), ref in zip(PAPER_ROWS, pv.SIMAUDIT):
        r = res['M%dA%d_n100_f%d_R%d' % (M, A, f, R)]
        w = '(%d,%d) f=%d R=%d' % (M, A, f, R)
        out.append([ck.cell('(%d, %d)' % (M, A), ref[0], w), ck.cell(str(f), ref[1], w), ck.cell(str(R), ref[2], w),
                    ck.cell((r['i_mean'], r['i_max']), ref[3], w + ' non-sharing'),
                    ck.cell(r['Dmax_nonsharing'], ref[4], w + ' D_max non-sharing'),
                    ck.cell((r['ii_mean'], r['ii_max']), ref[5], w + ' sharing'),
                    ck.cell(r['Dmax_sharing'], ref[6], w + ' D_max sharing'),
                    ck.cell(r['no_audit'], ref[7], w + ' no audit')])
    print(write_table('table6_audit_sim', HEADER, out, None, 'Table 6. Realized noise deficit (n = 100, 1e5 executions)'))
    # "The largest deficit observed in any execution stays below D_max in every configuration."
    for key, r in res.items():
        ck.condition(r['i_max'] < r['Dmax_nonsharing'] and r['ii_max'] < r['Dmax_sharing'], key + ': max < D_max')
    # "Retaining one candidate instead of four reduces the mean deficit by a factor of about seven"
    a, b = res['M8A4_n100_f10_R50'], res['M8A7_n100_f10_R50']
    ck.value(a['i_mean'] / b['i_mean'], '7', 'text: factor of about seven (non-sharing)')
    ck.value(a['ii_mean'] / b['ii_mean'], '7', 'text: factor of about seven (sharing)')
    return finish(ck, not args.no_check)


if __name__ == '__main__':
    sys.exit(main())
