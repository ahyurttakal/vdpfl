"""Table 4: worked example of Theorem 6 and Corollary 7, and the text of Section 5.5.

    python -m analysis.table4_example

n = 100, delta_G = 4e-6, beta = 1e-8, delta_a = 1e-10, k = 128, lambda = 2.036, M = 8, A = 7.
epsilon is minimised over alpha in closed form (common.eps_from_rho).
"""
import argparse
import math
import sys

from . import common as cm
from . import paper_values as pv
from .report import Checker, finish, write_table

N_CLIENTS, M, A = 100, 8, 7
HEADER = ['R', 'Nominal eps', 'z', 'f', 'eps non-sharing', 'eps sharing', 'eps no audit',
          'eps strategic (Cor. 7)', 'delta']


def compute():
    p = cm.p_pass(M, A)
    W = {f: cm.w_max(f, p)[0] for f in (10, 50)}
    rows = []
    for R in (50, 500):
        for eps_nom in (2.0, 4.0, 8.0):
            z = cm.z_for_eps(eps_nom, R)
            for f in (10, 50):
                n, hm = N_CLIENTS, cm.h_min(N_CLIENTS, f)
                d_ns = cm.d_max_nonsharing(n, f, M, A)
                d_sh = cm.d_max_sharing(n, f, M, A, R, W=W[f])
                e_ns = cm.eps_rounds(R + d_ns, z)
                e_sh = cm.eps_rounds(R + d_sh, z)
                e_no = cm.eps_rounds(R * n / (n - f), z)          # every deviating client drops its noise
                e_c7 = cm.eps_rounds(R + R * f / hm, z)           # Corollary 7: honest noise only
                dh = cm.delta_h(n, f, R)
                delta = cm.DELTA_G + (1 + math.exp(max(e_ns, e_sh))) * (cm.DELTA_A + dh) + R * cm.BETA
                delta_c7 = cm.DELTA_G + (1 + math.exp(e_c7)) * dh + R * cm.BETA
                rows.append(dict(R=R, eps_nominal=eps_nom, z=z, f=f, h_min=hm, W_max=W[f], D_nonsharing=d_ns,
                                 D_sharing=d_sh, eps_nonsharing=e_ns, eps_sharing=e_sh, eps_no_audit=e_no,
                                 eps_corollary7=e_c7, delta_h=dh, delta=delta, delta_corollary7=delta_c7))
    return dict(n=N_CLIENTS, M=M, A=A, delta_G=cm.DELTA_G, beta=cm.BETA, delta_a=cm.DELTA_A, rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-check', action='store_true')
    args = ap.parse_args(argv)
    res = compute()
    ck = Checker('Table 4 and Section 5.5')
    out = []
    for r, ref in zip(res['rows'], pv.EXAMPLE):
        w = 'R=%d eps=%g f=%d' % (r['R'], r['eps_nominal'], r['f'])
        out.append([ck.cell(str(r['R']), ref[0], w), ck.cell('%d' % r['eps_nominal'], ref[1], w),
                    ck.cell(r['z'], ref[2], w + ' z'), ck.cell(str(r['f']), ref[3], w),
                    ck.cell(r['eps_nonsharing'], ref[4], w + ' non-sharing'),
                    ck.cell(r['eps_sharing'], ref[5], w + ' sharing'),
                    ck.cell(r['eps_no_audit'], ref[6], w + ' no audit'),
                    ck.cell(r['eps_corollary7'], ref[7], w + ' Cor. 7'),
                    ck.cell(r['delta'], ref[8], w + ' delta')])
        ck.condition(r['delta_corollary7'] <= r['delta'], w + ' Cor. 7 delta <= listed delta')
    print(write_table('table4_example', HEADER, out, res, 'Table 4. Worked example of Theorem 6'))
    rows = res['rows']
    # "Against non-sharing coalitions, epsilon stays within 0.07 of its nominal value in every case."
    gap = max(r['eps_nonsharing'] - r['eps_nominal'] for r in rows)
    print('largest increase over the nominal epsilon for non-sharing coalitions: %.4f' % gap)
    ck.condition(gap <= 0.07, 'non-sharing within 0.07 of nominal')
    # "a coalition of half the clients raises eps = 8 to 10.0 at R = 50, compared with 11.9 without the audit,
    #  and only to 8.21 at R = 500"
    r50 = [r for r in rows if r['R'] == 50 and r['eps_nominal'] == 8 and r['f'] == 50][0]
    r500 = [r for r in rows if r['R'] == 500 and r['eps_nominal'] == 8 and r['f'] == 50][0]
    ck.value(r50['eps_sharing'], '10.0', 'text: sharing, R=50')
    ck.value(r50['eps_no_audit'], '11.9', 'text: no audit, R=50')
    ck.value(r500['eps_sharing'], '8.21', 'text: sharing, R=500')
    # "All totals satisfy delta <= 1e-5."
    ck.condition(max(r['delta'] for r in rows) <= 1e-5, 'all delta <= 1e-5')
    # Section 7.1: "z = 5.03 (eps = 8, R = 50)"
    ck.value(cm.z_for_eps(8.0, 50), '5.03', 'Sec. 7.1: z for eps=8, R=50')
    # Lemma 5 text: "With R = 500 rounds and a target delta = 1e-5, the term R beta alone requires beta <= 2e-8"
    ck.value(1e-5 / 500 / 1e-8, '2', 'Lemma 5 text: beta <= 2e-8')
    return finish(ck, not args.no_check)


if __name__ == '__main__':
    sys.exit(main())
