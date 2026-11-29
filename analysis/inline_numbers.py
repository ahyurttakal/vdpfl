"""Numbers quoted in the text of Sections 3-5 that are not in a table.

    python -m analysis.inline_numbers
"""
import argparse
import math
import sys

from scipy import stats

from . import common as cm
from .report import Checker, finish, write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-check', action='store_true')
    args = ap.parse_args(argv)
    ck = Checker('Text of Sections 3-5')
    nh = cm.nu_honest()
    vals = {}

    # Section 3: "We choose S so that nu_h - 1 <= 0.01, for example S = 2^16 for d <= 10^6 and C = 1."
    vals['nu_h_minus_1_S2^16_d1e6'] = cm.nu_honest(10 ** 6, 2 ** 16, 1.0) - 1
    ck.condition(vals['nu_h_minus_1_S2^16_d1e6'] <= 0.01, 'Sec. 3: nu_h - 1 <= 0.01')

    # Section 4.3: "For sigma_c >= 10, tau is below 1e-400"; "With S = 2^16, sigma_c exceeds 10^3 in every
    # setting considered here."  Settings: Table 4 (n = 100), Tables 7-10 (n = 100, z = 5.028) and
    # Table 11 (n = 1000), all with C_fp = 2^16 and L = 1.
    vals['tau_log10_sigma10_n1000'] = cm.tau_log10_bound(10.0, 1000)
    ck.condition(vals['tau_log10_sigma10_n1000'] < -400, 'Sec. 4.3: tau < 1e-400 at sigma_c = 10')
    sig = []
    for R in (50, 500):
        for eps in (2.0, 4.0, 8.0):
            z = cm.z_for_eps(eps, R)
            for n, d in ((100, 1970), (1000, 46826), (1000, 122890)):
                sig.append(z * cm.nu_honest(d, 2 ** 16, 1.0) * 2 ** 16 / math.sqrt(n))
    vals['sigma_c_min'] = min(sig)
    ck.condition(vals['sigma_c_min'] > 1e3, 'Sec. 4.3: sigma_c > 1e3 in every setting')

    # Section 4.4: beta_xi = 1e-20 "for k = 128 and every d >= 2e4 ... with gamma = 0.1 and lambda_xi = 2.73"
    # (the bound decreases in d, so d = 2e4 is the worst case); Table 10 footnote: 0.0099 at d = 1970.
    vals['beta_xi_d2e4'] = cm.noise_check_bound(128, 20000, 0.1, 2.73)
    ck.condition(vals['beta_xi_d2e4'] <= 1e-20, 'Sec. 4.4: beta_xi <= 1e-20 at d = 2e4')
    ck.condition(cm.noise_check_bound(128, 10 ** 6, 0.1, 2.73) <= vals['beta_xi_d2e4'], 'Sec. 4.4: decreasing in d')
    vals['noise_check_d1970'] = cm.noise_check_bound(128, 1970, 0.1, 2.73)
    ck.value(vals['noise_check_d1970'], '0.0099', 'Table 10 footnote: noise-share check at d = 1970')

    # Section 5.1: "For d <= 1e6, S = 2^16 and ristretto255, 2 d B_y < 2^47, far below q/2 ~ 2^251."
    d = 10 ** 6
    By = (math.isqrt(d) + 1) * 2 ** 16
    vals['log2_2dBy'] = math.log2(2 * d * By)
    ck.condition(vals['log2_2dBy'] < 47, 'Sec. 5.1: 2 d B_y < 2^47')
    vals['log2_q_half'] = math.log2((2 ** 252 + 27742317777372353535851937790883648493) / 2)
    ck.value(vals['log2_q_half'], '251', 'Sec. 5.1: q/2 ~ 2^251')

    # Section 5.1: "The commonly used setting k = 16, lambda = 2.09 ... has a rigorous upper bound of 5.98%
    # (Chernoff: 8.51%) over all directions and a rigorous acceptance bound of 0.544 at nu = 2. With Rademacher
    # projections it accepts a one-coordinate update of norm 1.446 C_fp with certainty"
    u = 2.09 / nh ** 2
    vals['k16_bound'] = cm.completeness_bound(16, 2.09, nh)
    vals['k16_chernoff'] = math.exp(cm.log_chernoff_bound(16, u))
    vals['k16_accept_nu2'] = cm.soundness_bound(16, 2.09, 2.0)
    ck.value(100 * vals['k16_bound'], '5.98', 'Sec. 5.1: k=16 rigorous bound (%)')
    ck.value(100 * vals['k16_chernoff'], '8.51', 'Sec. 5.1: k=16 Chernoff bound (%)')
    ck.value(vals['k16_accept_nu2'], '0.544', 'Sec. 5.1: k=16 acceptance at nu=2')
    ck.value(math.sqrt(2.09), '1.446', 'Sec. 5.1: sqrt(2.09)')
    ck.value(nh, '1.0217', 'Sec. 5.1: nu_h')

    # Section 5.1: "The rigorous slack is 3-20% larger than the slack obtained from the chi-square tail."
    ratios = []
    for beta, k in [(1e-2, 16), (1e-2, 64), (1e-2, 128), (1e-8, 16), (1e-8, 64), (1e-8, 128), (1e-8, 256)]:
        ratios.append(cm.lam_for_beta(k, beta, nh) / cm.lam_for_beta_chi2(k, beta, nh) - 1)
    vals['slack_excess_min'], vals['slack_excess_max'] = min(ratios), max(ratios)
    ck.value(100 * min(ratios), '3', 'Sec. 5.1: rigorous slack excess, smallest (%)')
    ck.value(100 * max(ratios), '20', 'Sec. 5.1: rigorous slack excess, largest (%)')

    # Section 5.1: "With beta = 1e-8, k = 128 projections give lambda = 2.036. No norm bound below 1.43 C_fp ...
    # an update of twice the bound is rejected with probability at least 0.994 ... At nu = 1.5, Theorem 2(b)
    # bounds the acceptance probability by 0.82 for every direction, and the chi-square estimate ... is 0.23."
    lam = cm.lam_for_beta(128, 1e-8, nh)
    ck.value(lam, '2.036', 'Sec. 5.1: lambda for k=128, beta=1e-8')
    ck.value(math.sqrt(lam), '1.43', 'Sec. 5.1: sqrt(lambda)')
    ck.value(1 - cm.soundness_bound(128, lam, 2.0), '0.994', 'Sec. 5.1: rejection at nu=2')
    ck.value(cm.soundness_bound(128, lam, 1.5), '0.82', 'Sec. 5.1: acceptance bound at nu=1.5')
    ck.value(cm.chi2_acceptance(128, lam, 1.5), '0.23', 'Sec. 5.1: chi-square acceptance at nu=1.5')

    # Section 5.1: "k = 16, lambda = 2.09, which the chi-square tail places at 1% false rejection" (at nu_h),
    # "... with ternary projections it does so [accepts a one-coordinate update of norm sqrt(lambda) C_fp] with
    # probability at least one half": E = lambda C_fp^2 * #{j: s_j != 0} <= k C_fp^2 lambda / 2 iff at most k/2 of
    # the k ternary entries are nonzero, and #nonzero ~ Bin(k, 1/2).
    vals['k16_chi2_at_nu_h'] = cm.chi2_rejection(16, 2.09, nh)
    ck.value(100 * vals['k16_chi2_at_nu_h'], '1', 'Sec. 5.1: chi-square tail at nu_h (%)')
    vals['k16_sparse_accept_at_sqrt_lam'] = float(stats.binom.cdf(8, 16, 0.5))
    ck.condition(vals['k16_sparse_accept_at_sqrt_lam'] >= 0.5, 'Sec. 5.1: 1-sparse at sqrt(lambda) accepted w.p. >= 1/2')

    # Section 5.3: "With M = 8 and A = 7 ... p drops from 1/2 to 1/8"; L = 1 minimises p = L / M.
    ck.condition(cm.p_pass(8, 4) == 0.5 and cm.p_pass(8, 7) == 0.125, 'Sec. 5.3: p = 1/2 and 1/8')
    ck.condition(all(cm.pass_prob(8, 7, b) <= cm.p_pass(8, 7) for b in range(1, 9)), 'eq. (pass): pi(b) <= p')
    ck.condition(all(cm.pass_prob(8, 4, b) <= cm.p_pass(8, 4) for b in range(1, 9)), 'eq. (pass): pi(b) <= p')
    write_json('inline_numbers', vals)
    for k, v in vals.items():
        print('%-28s %.6g' % (k, v))
    return finish(ck, not args.no_check)


if __name__ == '__main__':
    sys.exit(main())
