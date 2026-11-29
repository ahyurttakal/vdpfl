"""Group, PRG and sampler: standard test vectors and exact distributions."""
import hashlib
import math

import numpy as np
import pytest
from scipy import stats

from vdpfl import group as gr
from vdpfl import proofs as pf


def key(i):
    return hashlib.sha256(b'vdpfl-test-%d' % i).digest()


def test_chacha20_rfc8439_vector():
    """RFC 8439, Section 2.4.2: key 00..1f, nonce 000000000000004a00000000, counter 1."""
    k = bytes(range(32))
    nonce = bytes.fromhex('000000000000004a00000000')
    pt = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, "
          b"sunscreen would be it.")
    ks = bytes(gr.chacha20(k, 64 + len(pt), nonce=nonce))[64:]      # skip block 0, i.e. start at counter 1
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    assert ct.hex().startswith('6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0b')
    assert ct.hex().endswith('5af90bbf74a35be6b40b8eedf2785e42874d')


def test_chacha20_matches_reference_implementation():
    crypto = pytest.importorskip('cryptography.hazmat.primitives.ciphers')
    for i in range(5):
        k, nonce = key(i), key(100 + i)[:12]
        ours = bytes(gr.chacha20(k, 1000, nonce=nonce))
        enc = crypto.Cipher(crypto.algorithms.ChaCha20(k, (0).to_bytes(4, 'little') + nonce), mode=None).encryptor()
        assert ours == enc.update(b'\0' * 1000)


def test_ristretto255_generator_multiples_rfc9496():
    vec = ['0000000000000000000000000000000000000000000000000000000000000000',
           'e2f2ae0a6abc4e71a884a961c500515f58e30b6aa582dd8db6a65945e08d2d76',
           '6a493210f7499cd17fecb510ae0cea23a110e8d5b901f8acadd3095c73a3b919',
           '94741f5d5d52755ece4f23f044ee27d5d1ea1e2bd196b462166b16152a9d0259']
    enc = gr.base_mult(gr.ints_to_sc([0, 1, 2, 3])).encode()
    assert [bytes(enc[i]).hex() for i in range(4)] == vec


def test_ristretto255_hash_to_group_rfc9496():
    h = hashlib.sha512(b'Ristretto is traditionally a short shot of espresso coffee').digest()
    out = gr.from_hash(h)
    out = bytes(out.reshape(-1)[:32]) if isinstance(out, np.ndarray) else bytes(out)
    assert out.hex() == '3066f82a1a747d45120d1740f14358531a8f04bbffe6a819f86dfe50f44a0a46'


def test_group_order():
    assert gr.L == 2 ** 252 + 27742317777372353535851937790883648493


def test_commitments_and_msm():
    rng = np.random.default_rng(0)
    s = gr.random_scalars(64)
    v = rng.integers(-2 ** 40, 2 ** 40, 64)
    a = gr.commit_small(v, s).encode()
    assert (a == gr.commit_scalar(gr.sc_from_i64(v), s).encode()).all()
    P = gr.Points.decode(a)
    sc = gr.random_scalars(64)
    assert (gr.msm(P, sc).encode() == gr.psum(gr.scalarmult(P, sc)).encode()).all()
    sc128 = np.zeros((64, 32), dtype=np.uint8)
    sc128[:, :16] = rng.integers(0, 256, (64, 16), dtype=np.uint8)
    assert (gr.msm(P, sc128, nbits=128).encode() == gr.psum(gr.scalarmult(P, sc128)).encode()).all()


def test_scalar_arithmetic():
    rng = np.random.default_rng(1)
    xs = [int(x) for x in rng.integers(0, 2 ** 62, 20)] + [gr.L - 1, 0, 1]
    ys = [int(x) for x in rng.integers(0, 2 ** 62, 20)] + [gr.L - 1, 5, gr.L - 1]
    a, b = gr.ints_to_sc(xs), gr.ints_to_sc(ys)
    assert gr.sc_to_ints(gr.sc_add(a, b)) == [(x + y) % gr.L for x, y in zip(xs, ys)]
    assert gr.sc_to_ints(gr.sc_add(a, b, -1)) == [(x - y) % gr.L for x, y in zip(xs, ys)]


@pytest.mark.parametrize('s2', [2, 10, 1000])
def test_discrete_gaussian_exact_pmf(s2):
    x = gr.dgauss(key(s2), s2, 400000)
    s = math.sqrt(s2)
    K = int(8 * s) + 2
    zs = np.arange(-K, K + 1)
    w = np.exp(-zs.astype(float) ** 2 / (2 * s2))
    w /= w.sum()
    lo, hi = -int(3 * s) - 1, int(3 * s) + 1
    obs = np.array([np.sum(x < lo)] + [np.sum(x == z) for z in range(lo, hi + 1)] + [np.sum(x > hi)])
    exp = np.array([w[zs < lo].sum()] + [w[zs == z].sum() for z in range(lo, hi + 1)] + [w[zs > hi].sum()]) * len(x)
    chi = ((obs - exp) ** 2 / exp).sum()
    assert stats.chi2.sf(chi, len(obs) - 1) > 1e-4


def test_discrete_gaussian_large_sigma_moments():
    s2 = 1086536896
    x = gr.dgauss(key(7), s2, 2000000).astype(float)
    assert abs(x.var() / s2 - 1) < 0.005
    assert abs(stats.kurtosis(x)) < 0.02
    assert abs(x.mean()) < 5 * math.sqrt(s2 / len(x))


def test_sampler_deterministic_given_key():
    assert np.array_equal(gr.dgauss(key(3), 12345, 1000), gr.dgauss(key(3), 12345, 1000))
    assert not np.array_equal(gr.dgauss(key(3), 12345, 1000), gr.dgauss(key(4), 12345, 1000))


def test_ternary_challenge_frequencies():
    S = pf.ternary_matrix(key(9), 64, 20000)
    fr = [(S == v).mean() for v in (-1, 0, 1)]
    assert abs(fr[0] - 0.25) < 0.005 and abs(fr[1] - 0.5) < 0.005 and abs(fr[2] - 0.25) < 0.005


def test_input_validation_raises():
    with pytest.raises(ValueError):
        gr.dgauss(b'short', 10, 5)
    with pytest.raises(ValueError):
        gr.chacha20(key(0), 10, nonce=b'bad')
    with pytest.raises(ValueError):
        gr.proj(gr.base_mult(gr.random_scalars(3)), np.ones((2, 4), dtype=np.int8))
