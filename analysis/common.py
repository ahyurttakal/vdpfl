"""Bounds of Section 5 of the paper, in closed form or computed exactly.

Every function here is deterministic; no random numbers are used.

Theorem 2   projection test: completeness bound beta_k(u) (moment and Chernoff forms),
            range term, soundness bound exp(-k eta^2 / 6), slack inversion.
Theorem 4   noise audit with exclusion: N_max (negative binomial), W_max (dynamic
            programme over the coalition size), D_max for both coalition classes.
Theorem 6   end-to-end privacy: Renyi DP to (eps, delta) conversion, exact in alpha.
Corollary 7 honest-only guarantee (D_max = R f / h_min, delta_a = 0).
"""
import math

import numpy as np
from scipy import optimize, special, stats

# ----------------------------------------------------------------------------
# Parameters used throughout Sections 5 and 6
# ----------------------------------------------------------------------------
D_MODEL = 1970          # model dimension d of Tables 2 and 5
S_FP = 1024             # fixed-point scale S of Tables 2 and 5
C_CLIP = 1.0            # clipping bound C
DELTA_A = 1e-10         # audit failure probability delta_a (Tables 3, 4, 6)
DELTA_G = 4e-6          # delta_G of the Renyi conversion (Table 4)
BETA = 1e-8             # false-rejection bound beta of the update check (Table 4)
BETA_XI = 1e-20         # false-rejection bound of the noise-share check (Section 4.4)
HONEST_MARGIN = 3       # h_min = n - f - 3 (Section 5.3)
MOMENT_ORDERS = 20000   # m = 1..MOMENT_ORDERS in the moment bound (the optimum is far below)


def nu_honest(d=D_MODEL, S=S_FP, C=C_CLIP):
    """Encoding margin nu_h = 1 + sqrt(d) / (2 S C) of Section 3."""
    return 1.0 + math.sqrt(d) / (2.0 * S * C)


# ----------------------------------------------------------------------------
# Theorem 2: projection test
# ----------------------------------------------------------------------------

def log_moment_bound(k, u, orders=MOMENT_ORDERS):
    """log of min_m 2^m Gamma(k/2+m) / (Gamma(k/2) (k u)^m), capped at 0."""
    if u <= 1:
        return 0.0
    m = np.arange(1, orders + 1, dtype=float)
    logb = m * math.log(2.0) + special.gammaln(k / 2.0 + m) - special.gammaln(k / 2.0) - m * math.log(k * u)
    return float(min(0.0, logb.min()))


def log_chernoff_bound(k, u):
    """log of exp(-(k/2)(u - 1 - ln u)), capped at 0."""
    if u <= 1:
        return 0.0
    return -0.5 * k * (u - 1.0 - math.log(u))


def log_beta_k(k, u):
    """log beta_k(u) of Theorem 2(a): the smaller of the moment and Chernoff bounds."""
    return min(log_moment_bound(k, u), log_chernoff_bound(k, u))


def log_range_term(k, d, nu):
    """log of 2k exp(-(floor(sqrt d) + 1)^2 / (2 nu^2)), the range term of Theorem 2(a)."""
    return math.log(2.0 * k) - (math.isqrt(int(d)) + 1) ** 2 / (2.0 * nu ** 2)


def completeness_bound(k, lam, nu, d=D_MODEL):
    """Theorem 2(a): false-rejection bound for an honest vector of norm ratio <= nu."""
    u = lam / nu ** 2
    return math.exp(np.logaddexp(log_beta_k(k, u), log_range_term(k, d, nu)))


def chi2_rejection(k, lam, nu):
    """Chi-square approximation of the false-rejection probability (dense directions)."""
    return float(stats.chi2.sf(k * lam / nu ** 2, k))


def soundness_bound(k, lam, nu, mu4=3.0):
    """Theorem 2(b): acceptance bound exp(-k eta^2 / (2 mu4)), eta = 1 - lam / nu^2.

    Returns None when nu^2 <= lam, where the bound does not apply ("vacuous").
    """
    if nu ** 2 <= lam:
        return None
    eta = 1.0 - lam / nu ** 2
    return math.exp(-k * eta ** 2 / (2.0 * mu4))


def chi2_acceptance(k, lam, nu):
    """Chi-square approximation of the acceptance probability (dense directions)."""
    return float(stats.chi2.cdf(k * lam / nu ** 2, k))


def lam_for_beta(k, beta, nu_h=None, d=D_MODEL):
    """Smallest slack lambda with completeness_bound(k, lambda, nu_h, d) <= beta (Table 2)."""
    nu_h = nu_honest() if nu_h is None else nu_h
    target = math.log(beta)

    def g(u):
        return float(np.logaddexp(log_beta_k(k, u), log_range_term(k, d, nu_h))) - target

    u = optimize.brentq(g, 1.0 + 1e-12, 60.0, xtol=1e-14, rtol=1e-14, maxiter=500)
    return u * nu_h ** 2


def lam_for_beta_chi2(k, beta, nu_h=None):
    """Slack at which the chi-square tail equals beta (the usual, non-rigorous choice)."""
    nu_h = nu_honest() if nu_h is None else nu_h
    u = optimize.brentq(lambda u: stats.chi2.logsf(k * u, k) - math.log(beta), 1.0 + 1e-12, 60.0,
                        xtol=1e-14, rtol=1e-14, maxiter=500)
    return u * nu_h ** 2


def noise_check_bound(k, d, gamma, lam_xi):
    """False-rejection bound of the noise-share check (Section 4.4).

    An honest share exceeds C_xi = sigma_c sqrt(d L (1 + gamma)) with probability at most
    exp(-(d/2)(gamma - ln(1 + gamma))) (subgaussian tail); a share within C_xi has norm ratio
    at most 1 and is rejected by the projection test with probability at most
    completeness_bound(k, lam_xi, 1, d).
    """
    tail = math.exp(-(d / 2.0) * (gamma - math.log1p(gamma)))
    return tail + completeness_bound(k, lam_xi, 1.0, d)


# ----------------------------------------------------------------------------
# Theorem 4: noise audit with exclusion
# ----------------------------------------------------------------------------

def p_pass(M, A):
    """p = L / M = (M - A) / M, the largest pass probability of an inconsistent retention."""
    return (M - A) / M


def pass_prob(M, A, b):
    """pi(b) = C(M - b, A) / C(M, A) of eq. (pass)."""
    if b > M - A:
        return 0.0
    return math.comb(M - b, A) / math.comb(M, A)


def n_max(f, p, delta_a=DELTA_A):
    """Smallest y with P[Bin(y + f - 1, p) >= y] <= delta_a."""
    y = 1
    while stats.binom.sf(y - 1, y + f - 1, p) > delta_a:
        y += 1
    return y


def log_V(theta, f, p):
    """log V_theta(c) for c = 0..f (recursion of Theorem 4), or None if V is infinite.

    V_theta(0) = 1 and, for c >= 1,
        V_theta(c) = max{1, max_{1<=q<=c} sum_{s<q} C(q,s) p^s (1-p)^(q-s) e^{theta c [s>=1]} V_theta(c-q+s)
                                             / (1 - p^q e^{theta c})}.
    The inner sums are evaluated in log space, vectorised over (q, s).
    """
    lp, l1p = math.log(p), math.log1p(-p)
    if lp + theta * f >= 0:          # q = 1 at c = f is the binding denominator
        return None
    lgam = special.gammaln(np.arange(f + 2) + 1.0)   # lgam[i] = log i!
    lv = np.zeros(f + 1)
    for c in range(1, f + 1):
        q = np.arange(1, c + 1)[:, None]
        s = np.arange(c)[None, :]
        valid = s < q
        qs = np.where(valid, q - s, 1)
        idx = np.where(valid, c - q + s, 0)
        terms = (lgam[q] - lgam[s] - lgam[qs] + s * lp + qs * l1p
                 + np.where(s >= 1, theta * c, 0.0) + lv[idx])
        terms = np.where(valid, terms, -np.inf)
        num = special.logsumexp(terms, axis=1)
        a = q[:, 0] * lp + theta * c
        den = np.log(-np.expm1(a))
        lv[c] = max(0.0, float((num - den).max()))
    return lv


def w_bound(theta, f, p, delta_a=DELTA_A):
    """(log V_theta(f) - log delta_a) / theta: a valid upper bound on W at level delta_a for any theta."""
    lv = log_V(theta, f, p)
    if lv is None:
        return math.inf
    return (lv[f] - math.log(delta_a)) / theta


def w_max(f, p, delta_a=DELTA_A, grid=41, xatol=1e-10):
    """W_max of Theorem 4: smallest integer w with min_theta V_theta(f) e^{-theta w} <= delta_a.

    theta ranges over (0, ln(1/p)/f).  The objective is unimodal in theta (log V is convex), so a grid
    search followed by bounded Brent refinement finds the minimum.  Every theta gives a valid bound,
    so the result can only err upwards.  Returns (W_max, minimising theta, unrounded minimum).
    """
    hi = -math.log(p) / f
    xs = np.linspace(0.01, 0.99, grid)
    vals = [w_bound(hi * x, f, p, delta_a) for x in xs]
    i = int(np.argmin(vals))
    lo_x, up_x = xs[max(i - 1, 0)], xs[min(i + 1, grid - 1)]
    r = optimize.minimize_scalar(lambda x: w_bound(hi * x, f, p, delta_a), bounds=(lo_x, up_x),
                                 method='bounded', options={'xatol': xatol})
    best, bx = (r.fun, r.x) if r.fun < vals[i] else (vals[i], xs[i])
    return math.ceil(best - 1e-9), hi * bx, best


def h_min(n, f):
    """Minimum number of non-deviating clients in any cohort, n - f - 3 (Section 5.3)."""
    return n - f - HONEST_MARGIN


def d_max_nonsharing(n, f, M, A, delta_a=DELTA_A):
    """D_max = N_max / h_min for non-sharing coalitions (eq. dmax)."""
    return n_max(f, p_pass(M, A), delta_a) / h_min(n, f)


def d_max_sharing(n, f, M, A, R, delta_a=DELTA_A, W=None):
    """D_max = min(W_max, N_max f, R f) / h_min for sharing coalitions (eq. dmax)."""
    p = p_pass(M, A)
    if W is None:
        W = w_max(f, p, delta_a)[0]
    return min(W, n_max(f, p, delta_a) * f, R * f) / h_min(n, f)


def d_no_audit(n, f, R):
    """Deficit without audit when f deviating clients drop their noise in every round: R f / (n - f)."""
    return R * f / (n - f)


def delta_h(n, f, R, beta=BETA, beta_xi=BETA_XI):
    """delta_h = ((n - f) R beta')^4 / 24 + (n - f) R beta_xi with beta' = beta + beta_xi (Section 5.3)."""
    h = n - f
    return (h * R * (beta + beta_xi)) ** 4 / 24.0 + h * R * beta_xi


# ----------------------------------------------------------------------------
# Theorem 6 and Corollary 7: end-to-end privacy
# ----------------------------------------------------------------------------

def eps_from_rho(rho, delta):
    """min_{alpha > 1} [alpha rho + ln(1/delta) / (alpha - 1)] = rho + 2 sqrt(rho ln(1/delta)).

    rho is the Renyi slope, i.e. D_alpha <= alpha * rho.  The minimiser is alpha = 1 + sqrt(ln(1/delta)/rho).
    The term R tau d of eq. (eps) is below 1e-400 for sigma_c >= 10 (Section 4.3) and is omitted.
    """
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def rho_for_eps(eps, delta):
    """Inverse of eps_from_rho: rho = (sqrt(ln(1/delta) + eps) - sqrt(ln(1/delta)))^2."""
    ld = math.log(1.0 / delta)
    return (math.sqrt(ld + eps) - math.sqrt(ld)) ** 2


def z_for_eps(eps, R, delta=DELTA_G):
    """Noise multiplier z for which R compliant rounds give (eps, delta): R / (2 z^2) = rho_for_eps."""
    return math.sqrt(R / (2.0 * rho_for_eps(eps, delta)))


def eps_rounds(rounds, z, delta=DELTA_G):
    """Epsilon of `rounds` fully noised rounds (possibly fractional) at noise multiplier z."""
    return eps_from_rho(rounds / (2.0 * z * z), delta)


def tau_log10_bound(sigma_c, cohort_size):
    """log10 of an upper bound on tau = 10 sum_{l=1}^{nL-1} exp(-2 pi^2 sigma_c^2 l/(l+1)) (eq. rdp).

    Uses l/(l+1) >= 1/2, so tau <= 10 (nL - 1) exp(-pi^2 sigma_c^2).
    """
    return math.log10(10.0 * max(cohort_size - 1, 1)) - math.pi ** 2 * sigma_c ** 2 / math.log(10.0)
