"""Closed forms and published numbers of Sections 3-6."""
import json
import math
import os

import numpy as np
import pytest
from scipy import optimize, special, stats

from analysis import common as cm
from analysis import (inline_numbers, projection_mc, prop8_cross_round, table2_slack, table3_audit,
                      table4_example, table6_audit_sim, tables_experiments)
from analysis.report import fmt_like

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, 'results', 'paper')


def log_V_reference(theta, f, p):
    """Plain double loop of the recursion of Theorem 4."""
    lp, l1p = math.log(p), math.log1p(-p)
    lv = [0.0] * (f + 1)
    for c in range(1, f + 1):
        best = 0.0
        for q in range(1, c + 1):
            a = q * lp + theta * c
            if a >= 0:
                return None
            terms = [special.gammaln(q + 1) - special.gammaln(s + 1) - special.gammaln(q - s + 1) + s * lp
                     + (q - s) * l1p + (theta * c if s >= 1 else 0.0) + lv[c - q + s] for s in range(q)]
            best = max(best, special.logsumexp(terms) - math.log(-math.expm1(a)))
        lv[c] = best
    return lv


@pytest.mark.parametrize('f,p', [(1, 0.125), (5, 0.125), (12, 0.5), (20, 1 / 16)])
def test_log_V_vectorised_equals_loop(f, p):
    for x in (0.1, 0.5, 0.9):
        th = -math.log(p) / f * x
        assert np.allclose(cm.log_V(th, f, p), log_V_reference(th, f, p), rtol=1e-12, atol=1e-12)


def test_n_max_definition():
    for f, p in [(1, 0.125), (10, 0.125), (10, 0.5), (50, 1 / 16)]:
        N = cm.n_max(f, p)
        assert stats.binom.sf(N - 1, N + f - 1, p) <= cm.DELTA_A < stats.binom.sf(N - 2, N + f - 2, p)


def test_w_max_is_valid_for_a_single_client():
    """f = 1: the number of undetected retentions is geometric, P[W >= w] = p^w, so a valid W_max
    (a Chernoff-type bound, not the exact quantile) must satisfy p^W_max <= delta_a."""
    for p in (0.125, 0.5, 1 / 16):
        assert cm.w_max(1, p)[0] >= math.ceil(math.log(cm.DELTA_A) / math.log(p))


def test_eps_closed_form_is_exact_minimum():
    for rho in (0.01, 0.0746, 0.5, 2.0):
        num = optimize.minimize_scalar(lambda a: a * rho + math.log(1 / cm.DELTA_G) / (a - 1), bounds=(1 + 1e-9, 1e4),
                                       method='bounded', options={'xatol': 1e-12}).fun
        assert abs(cm.eps_from_rho(rho, cm.DELTA_G) - num) < 1e-9
        assert abs(cm.rho_for_eps(cm.eps_from_rho(rho, cm.DELTA_G), cm.DELTA_G) - rho) < 1e-12


def test_completeness_bound_dominates_chi2():
    for k in (16, 64, 128):
        for lam in (1.5, 2.036, 3.0):
            assert cm.completeness_bound(k, lam, 1.0) >= cm.chi2_rejection(k, lam, 1.0)


def test_fmt_like():
    assert fmt_like(0.35051, '0.35') == '0.35'
    assert fmt_like(46826, '46,826') == '46,826'
    assert fmt_like(0.99979, '$>0.999$') == '$>0.999$'
    assert fmt_like(None, 'vacuous$^\\dagger$') == 'vacuous$^\\dagger$'
    assert fmt_like(4.5e-6, '$4.5\\times10^{-6}$') == '$4.5\\times10^{-6}$'
    assert fmt_like((70.93, 0.97), '70.9 $\\pm$ 1.0') == '70.9 $\\pm$ 1.0'


@pytest.mark.parametrize('mod', [table2_slack, table4_example, inline_numbers, prop8_cross_round])
def test_fast_scripts_reproduce_paper(mod):
    assert mod.main([]) == 0


def test_table5_from_published_records():
    assert projection_mc.main(['--from-records', PAPER]) == 0


def test_table6_simulation_bit_exact():
    assert table6_audit_sim.main([]) == 0
    with open(os.path.join(ROOT, 'output', 'data', 'table6_audit_sim.json')) as f:
        new = json.load(f)['results']
    with open(os.path.join(PAPER, 'audit_sim.json')) as f:
        old = json.load(f)
    for k in old:
        for q in ('i_max', 'ii_max'):                  # same random draws: identical extremes
            assert new[k][q] == old[k][q], (k, q)
        for q in ('i_mean', 'ii_mean'):                # means: summation order may differ between NumPy builds
            assert new[k][q] == pytest.approx(old[k][q], rel=1e-12, abs=0), (k, q)


def test_experiment_tables_from_published_records():
    assert tables_experiments.main([]) == 0


@pytest.mark.slow
def test_table3_reproduces_paper():
    assert table3_audit.main([]) == 0


@pytest.mark.slow
def test_projection_monte_carlo_bit_exact():
    comp = projection_mc.run_completeness(log=lambda *a: None)
    snd = projection_mc.run_soundness(log=lambda *a: None)
    with open(os.path.join(PAPER, 'mc_completeness_ternary.json')) as f:
        c0 = json.load(f)
    with open(os.path.join(PAPER, 'mc_soundness_ternary.json')) as f:
        s0 = json.load(f)
    for kind in projection_mc.KINDS:
        assert comp[kind]['nu'] == c0[kind]['nu'] and comp[kind]['reject'] == c0[kind]['reject']
    for key in s0:
        if not key.startswith('_'):
            assert snd[key] == s0[key]
