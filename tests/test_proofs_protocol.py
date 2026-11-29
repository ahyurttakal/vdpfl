"""Norm proofs and complete protocol rounds with honest and deviating clients."""
import copy
import hashlib

import numpy as np
import pytest
from scipy import stats

from vdpfl import group as gr
from vdpfl import proofs as pf
from vdpfl import protocol as pr


def key(i):
    return hashlib.sha256(b'vdpfl-proof-test-%d' % i).digest()


@pytest.fixture(scope='module')
def setup():
    p = pr.Params(d=300, n=3)
    xs = pr.encode_update(np.random.default_rng(1).standard_normal(300) * 0.05, p)
    r = gr.random_scalars(300)
    S = pf.ternary_matrix(key(0), p.k, 300)
    Y = gr.proj(gr.commit_small(xs, r), S)
    prf = pf.prove_norm(b'u', b'sid', xs, r, S, p.By, p.TE)
    return p, xs, r, S, Y, prf


def test_honest_norm_proof_accepted(setup):
    p, xs, r, S, Y, prf = setup
    assert pf.verify_norm(b'u', b'sid', Y, prf, p.By, p.TE)


def test_norm_proof_bound_to_session(setup):
    p, xs, r, S, Y, prf = setup
    assert not pf.verify_norm(b'u', b'other-sid', Y, prf, p.By, p.TE)


def test_tampered_norm_proofs_rejected(setup):
    p, xs, r, S, Y, prf = setup
    rng = np.random.default_rng(2)
    for fld in ['Q', 'bitC', 'a0', 'a1', 'c0', 'z0', 'z1', 'sq_a1', 'sq_a2', 'sq_z']:
        for _ in range(3):
            q = copy.deepcopy(prf)
            arr = getattr(q, fld).copy()
            flat = arr.reshape(-1, 32)
            flat[rng.integers(len(flat)), rng.integers(31)] ^= 1 << int(rng.integers(8))
            setattr(q, fld, arr)
            try:
                res = pf.verify_norm(b'u', b'sid', Y, q, p.By, p.TE)
            except Exception:
                res = False
            assert not res, fld


def test_oversized_update_rejected(setup):
    p, xs, r, S, Y, prf = setup
    big = (xs * 3).astype(np.int64)
    prf2 = pf.prove_norm(b'u', b'sid', big, r, S, p.By, p.TE)
    assert not pf.verify_norm(b'u', b'sid', gr.proj(gr.commit_small(big, r), S), prf2, p.By, p.TE)


def test_lemma1_field_element_acceptance():
    """Lemma 1: a non-integer field element passes k range conditions with probability <= 2^-k (k = 3)."""
    p = pr.Params(d=300, n=3)
    half = pow(2, -1, gr.L)
    k, T = 3, 1200
    xf = np.zeros((300, 32), dtype=np.uint8)
    xf[0] = gr.int_to_sc(half)
    xf[1] = gr.int_to_sc(half)
    rf = gr.random_scalars(300)
    Cf = gr.commit_scalar(xf, rf)
    TE = int(k * p.Cfp ** 2 * p.lam // 2)
    acc = 0
    for t in range(T):
        Sk = pf.ternary_matrix(key(1000 + t), k, 300)
        pk = pf.prove_norm(b'u', b'sid', xf, rf, Sk, p.By, TE, x_is_scalar=True)
        acc += pf.verify_norm(b'u', b'sid', gr.proj(Cf, Sk), pk, p.By, TE)
    lo, hi = stats.binomtest(acc, T).proportion_ci(0.999)
    assert lo <= 1 / 8


def _round(deviation, d=1970, n=3, seed=0):
    p = pr.Params(d=d, n=n)
    rng = np.random.default_rng(seed)
    clients = [pr.Client(i, p, deviation=(deviation if i == 0 else 'honest'),
                         rng=np.random.default_rng(int(rng.integers(2 ** 63)))) for i in range(n)]
    ups = {i: pr.encode_update(rng.standard_normal(d) * (0.8 / np.sqrt(d)), p) for i in range(n)}
    Y, verdict = pr.Coordinator(p).run_round(0, clients, ups, sigma_cohort=100)
    return Y, verdict, clients, ups


def test_honest_round_releases_exact_noisy_sum():
    Y, verdict, clients, ups = _round('honest')
    assert verdict['released']
    exp = sum(ups[i].astype(object) + clients[i].xi.astype(object) for i in range(len(clients)))
    assert np.array_equal(np.array(Y, dtype=object), exp)


# deviations whose rejection probability is 1 (or 1 - 2^-128) and must be attributed to client 0
CERTAIN = ['field', 'two_incons', 'scaled_cand', 'seed_swap2', 'subst_v', 'wrong_selfmask', 'double_reg',
           'cancel_cand', 'dense_nu2']


@pytest.mark.parametrize('deviation', CERTAIN)
def test_deviation_rejected_and_attributed(deviation):
    assert deviation in pr.DEVIATIONS
    Y, verdict, _, _ = _round(deviation, seed=11)
    assert not verdict['released']
    assert verdict['failed'] == 0


def test_malformed_norm_proof_rejected_without_exception(setup):
    p, xs, r, S, Y, prf = setup
    for fld in ['c0', 'z1', 'sq_z', 'a0']:
        q = copy.deepcopy(prf)
        setattr(q, fld, getattr(q, fld)[:-1])          # one element missing
        assert pf.verify_norm(b'u', b'sid', Y, q, p.By, p.TE) is False


def test_invalid_encoding_is_attributed_to_the_client():
    p = pr.Params(d=200, n=3)
    clients = [pr.Client(i, p) for i in range(3)]
    ups = {i: pr.encode_update(np.random.default_rng(i).standard_normal(200) * 0.05, p) for i in range(3)}
    orig = clients[1].register

    def bad_register(x):
        C, dig = orig(x)
        C = C.copy()
        C[0] = 0xff                                     # not a valid ristretto255 encoding
        return C, dig
    clients[1].register = bad_register
    Y, verdict = pr.Coordinator(p).run_round(0, clients, ups)
    assert not verdict['released'] and verdict['failed'] == 1 and verdict['check'] == 'encoding'


def test_runtime_info_never_raises():
    from vdpfl import fl_utility as fu
    info = fu.runtime_info('numpy')
    assert {'python', 'numpy', 'platform'} <= set(info)
    torch = pytest.importorskip('torch')
    info = fu.runtime_info('batched', 'cpu')
    assert info['torch'] == torch.__version__ and 'runtime_info_error' not in info
