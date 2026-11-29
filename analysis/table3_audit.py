"""Table 3: bounds N_max and D_max of Theorem 4 at delta_a = 1e-10, and the text of Section 5.3.

    python -m analysis.table3_audit        (about one minute; W_max for f = 500 dominates)
"""
import argparse
import sys

from . import common as cm
from . import paper_values as pv
from .report import Checker, finish, write_table

ROWS = [(100, 1, 8, 4), (100, 1, 8, 7), (100, 10, 8, 4), (100, 10, 8, 7), (100, 10, 16, 15),
        (100, 50, 8, 7), (100, 50, 16, 15), (1000, 100, 8, 7), (1000, 100, 16, 15), (1000, 500, 8, 7)]
HEADER = ['n', 'f', '(M, A)', 'N_max', 'D_max non-sharing', 'D_max sharing R=50', 'D_max sharing R=500',
          'No audit R=50', 'No audit R=500']


def compute():
    rows = []
    for n, f, M, A in ROWS:
        p = cm.p_pass(M, A)
        N = cm.n_max(f, p)
        W, theta, w_raw = cm.w_max(f, p)
        hm = cm.h_min(n, f)
        rows.append(dict(n=n, f=f, M=M, A=A, p=p, h_min=hm, N_max=N, W_max=W, W_unrounded=w_raw, theta=theta,
                         D_nonsharing=N / hm,
                         D_sharing_R50=cm.d_max_sharing(n, f, M, A, 50, W=W),
                         D_sharing_R500=cm.d_max_sharing(n, f, M, A, 500, W=W),
                         no_audit_R50=cm.d_no_audit(n, f, 50), no_audit_R500=cm.d_no_audit(n, f, 500),
                         W_reduction=1 - W / (N * f),
                         delta_h_R500=cm.delta_h(n, f, 500)))
    return dict(delta_a=cm.DELTA_A, h_min='n - f - 3', rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-check', action='store_true')
    args = ap.parse_args(argv)
    res = compute()
    ck = Checker('Table 3 and Section 5.3')
    out = []
    for r, ref in zip(res['rows'], pv.AUDIT):
        w = 'n=%d f=%d (%d,%d)' % (r['n'], r['f'], r['M'], r['A'])
        out.append([ck.cell(str(r['n']), ref[0], w), ck.cell(str(r['f']), ref[1], w),
                    ck.cell('(%d, %d)' % (r['M'], r['A']), ref[2], w), ck.cell(str(r['N_max']), ref[3], w + ' N_max'),
                    ck.cell(r['D_nonsharing'], ref[4], w + ' D non-sharing'),
                    ck.cell(r['D_sharing_R50'], ref[5], w + ' D sharing R=50'),
                    ck.cell(r['D_sharing_R500'], ref[6], w + ' D sharing R=500'),
                    ck.cell(r['no_audit_R50'], ref[7], w + ' no audit R=50'),
                    ck.cell(r['no_audit_R500'], ref[8], w + ' no audit R=500')])
    print(write_table('table3_audit', HEADER, out, res, 'Table 3. Bounds of Theorem 4 (delta_a = 1e-10)'))
    # Section 5.3: "W_max is 18-43% smaller than N_max f in the multi-client rows"
    red = [r['W_reduction'] for r in res['rows'] if r['f'] > 1]
    print('W_max / (N_max f): reduction between %.1f%% and %.1f%% in the rows with f > 1' % (100 * min(red),
                                                                                         100 * max(red)))
    ck.value(100 * min(red), '18', 'W reduction, smallest (%)')
    ck.value(100 * max(red), '43', 'W reduction, largest (%)')
    # Section 5.3: "delta_h ... below 2e-11 for every setting in Table 3 with R <= 500 and beta = 1e-8"
    dh = max(r['delta_h_R500'] for r in res['rows'])
    print('largest delta_h over the rows of Table 3 at R = 500: %.3g' % dh)
    ck.condition(dh < 2e-11, 'delta_h < 2e-11')
    # Section 5.3: "for n = 100, f = 10: 0.21 (non-sharing), 1.69 (sharing), 5.6 at R = 50 and 56 at R = 500"
    r = res['rows'][3]
    ck.value(r['D_nonsharing'], '0.21', 'text: f=10 non-sharing')
    ck.value(r['D_sharing_R50'], '1.69', 'text: f=10 sharing')
    ck.value(r['no_audit_R50'], '5.6', 'text: f=10 no audit R=50')
    ck.value(r['no_audit_R500'], '56', 'text: f=10 no audit R=500')
    # abstract: "0.21 rounds for independent clients and 1.7 for clients that share candidates"
    ck.value(r['D_sharing_R50'], '1.7', 'abstract: f=10 sharing')
    # "For a sharing coalition of half the clients the bound is 24.1 rounds, about half of the 50 rounds ...
    #  and about one twentieth of the 500 rounds"
    r = res['rows'][5]
    ck.value(r['D_sharing_R50'], '24.1', 'text: f=50 sharing')
    ck.value(r['D_sharing_R50'] / r['no_audit_R50'], '0.5', 'text: about half (R=50)')
    ck.value(r['D_sharing_R500'] / r['no_audit_R500'], '0.05', 'text: about one twentieth (R=500)')
    return finish(ck, not args.no_check)


if __name__ == '__main__':
    sys.exit(main())
