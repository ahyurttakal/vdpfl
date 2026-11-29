"""Table 2: slack lambda for a guaranteed false-rejection probability beta (Theorem 2).

    python -m analysis.table2_slack
"""
import argparse
import math
import sys

from . import common as cm
from . import paper_values as pv
from .report import Checker, finish, write_table

SETTINGS = [(1e-2, 16), (1e-2, 64), (1e-2, 128), (1e-8, 16), (1e-8, 64), (1e-8, 128), (1e-8, 256)]
BETA_LABEL = {1e-2: '$10^{-2}$', 1e-8: '$10^{-8}$'}
HEADER = ['beta', 'k', 'lambda (Thm. 2)', 'lambda (chi2)', 'sqrt(lambda)', 'Detect. nu=2 (Thm. 2)',
          'Detect. nu=3 (Thm. 2)', 'Detect. nu=1.5 (chi2)', 'Proofs']


def compute():
    nh = cm.nu_honest()
    rows = []
    for beta, k in SETTINGS:
        lam = cm.lam_for_beta(k, beta, nh)
        lam_chi2 = cm.lam_for_beta_chi2(k, beta, nh)
        acc2, acc3 = cm.soundness_bound(k, lam, 2.0), cm.soundness_bound(k, lam, 3.0)
        rows.append(dict(beta=beta, k=k, lam=lam, lam_chi2=lam_chi2, sqrt_lam=math.sqrt(lam),
                         detect_nu2=None if acc2 is None else 1 - acc2,
                         detect_nu3=None if acc3 is None else 1 - acc3,
                         detect_nu15_chi2=1 - cm.chi2_acceptance(k, lam, 1.5), proofs=2 * k + 1,
                         completeness_at_lam=cm.completeness_bound(k, lam, nh)))
    return dict(nu_h=nh, d=cm.D_MODEL, S=cm.S_FP, C=cm.C_CLIP, rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-check', action='store_true')
    args = ap.parse_args(argv)
    res = compute()
    ck = Checker('Table 2')
    out = []
    for r, ref in zip(res['rows'], pv.SLACK):
        w = 'beta=%g k=%d' % (r['beta'], r['k'])
        out.append([ck.cell(BETA_LABEL[r['beta']], ref[0], w), ck.cell(str(r['k']), ref[1], w),
                    ck.cell(r['lam'], ref[2], w + ' lambda'), ck.cell(r['lam_chi2'], ref[3], w + ' lambda chi2'),
                    ck.cell(r['sqrt_lam'], ref[4], w + ' sqrt'), ck.cell(r['detect_nu2'], ref[5], w + ' nu=2'),
                    ck.cell(r['detect_nu3'], ref[6], w + ' nu=3'),
                    ck.cell(r['detect_nu15_chi2'], ref[7], w + ' nu=1.5 chi2'),
                    ck.cell(str(r['proofs']), ref[8], w + ' proofs')])
    print('nu_h = %.6f' % res['nu_h'])
    print(write_table('table2_slack', HEADER, out, res, 'Table 2. Slack for false-rejection probability beta'))
    return finish(ck, not args.no_check)


if __name__ == '__main__':
    sys.exit(main())
