"""Proposition 8 (cross-round cancellation): the example of Section 5.6.

    python -m analysis.prop8_cross_round

Along a fixed unit direction u the released values are r_t = c + H_t + D_t - D_{t-1} (t > 1), where
H_t ~ N(0, h s^2) is the honest noise, D_t ~ N(0, f s^2) the deviating clients' noise, s = sigma_c
(L = 1), and c the honest client's contribution, Delta_2 in every round.  The Renyi divergence of the
Gaussian view of all R releases is alpha mu^T Sigma^{-1} mu / 2 with mu = (Delta_2, ..., Delta_2).
The cancellation always succeeds in this idealisation; the probability that the cancelling update
fits the clipping bound is reported separately.
"""
import argparse
import math
import sys

import numpy as np
from scipy import stats

from . import common as cm
from .report import Checker, finish, write_json

EXAMPLES = [(50, 8.0, 100, 10)]   # (R, nominal epsilon, n, f) of the text


def attack_rho(n, f, R, z):
    """Renyi slope of the exact Gaussian view under cross-round cancellation (units Delta_2 = 1)."""
    s2 = z * z / n                       # sigma_c^2 = (z Delta_2)^2 / n with L = 1
    h = n - f
    B = 2 * np.eye(R) - np.eye(R, k=1) - np.eye(R, k=-1)
    B[0, 0] = 1                          # D_1 enters round 1 only; D_t - D_{t-1} afterwards
    Sigma = h * s2 * np.eye(R) + f * s2 * B
    mu = np.ones(R)
    return float(mu @ np.linalg.solve(Sigma, mu)) / 2


def lower_bound_rho(n, f, R, z):
    """Slope of eq. (cross): R / (2 z^2) * n / (h + f / R), from the sum over all rounds."""
    return R / (2 * z * z) * n / (n - f + f / R)


def compute():
    rows = []
    for R, eps_nom, n, f in EXAMPLES:
        z = cm.z_for_eps(eps_nom, R)
        rho_att = attack_rho(n, f, R, z)
        rows.append(dict(R=R, eps_nominal=eps_nom, n=n, f=f, z=z,
                         eps_attack_exact=cm.eps_from_rho(rho_att, cm.DELTA_G),
                         eps_attack_lower_bound=cm.eps_from_rho(lower_bound_rho(n, f, R, z), cm.DELTA_G),
                         eps_honest_only=cm.eps_rounds(R * n / (n - f), z),
                         eps_theorem6_nonsharing=cm.eps_rounds(R + cm.d_max_nonsharing(n, f, 8, 7), z),
                         per_client_sd_over_delta=z / math.sqrt(n),
                         p_update_fits=2 * stats.norm.cdf(math.sqrt(n) / z) - 1))
    return dict(rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no-check', action='store_true')
    args = ap.parse_args(argv)
    res = compute()
    write_json('prop8_cross_round', res)
    r = res['rows'][0]
    for k, v in r.items():
        print('%-26s %s' % (k, ('%.4f' % v) if isinstance(v, float) else v))
    ck = Checker('Proposition 8 example (Section 5.6)')
    ck.value(r['z'], '5.03', 'z')
    ck.value(r['p_update_fits'], '0.95', 'P(|<xi,u>| <= C_fp) per client and round')
    ck.value(r['eps_attack_exact'], '8.479', 'eps under the attack (exact Gaussian)')
    ck.value(r['eps_honest_only'], '8.489', 'eps of the 90 honest clients alone')
    ck.value(r['eps_theorem6_nonsharing'], '8.019', 'eps of Theorem 6, noise-oblivious')
    ck.condition(r['eps_attack_lower_bound'] <= r['eps_attack_exact'] + 1e-9, 'eq. (cross) is a lower bound')
    ck.condition(r['eps_attack_exact'] <= r['eps_honest_only'], 'attack eps <= honest-only eps')
    return finish(ck, not args.no_check)


if __name__ == '__main__':
    sys.exit(main())
