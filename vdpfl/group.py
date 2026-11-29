"""ristretto255 group and scalar operations backed by the vdnative C library.

Points are kept in arrays (``Points``) of libsodium's extended "p3" form so that
bulk operations avoid re-encoding; ``encode``/``decode`` convert to the 32-byte
ristretto255 wire format.  Scalars are ``uint8`` arrays of shape (n, 32),
little-endian, reduced modulo ``L``.

Com(v; r) = g^v h^r, where h is the ristretto255 base point and g is derived by
hashing a fixed label to the group, so that log_g h is unknown.
"""
import ctypes
import hashlib
import os

import numpy as np

from .native import build as _build

L = 2 ** 252 + 27742317777372353535851937790883648493

_libpath = _build.LIB
if not os.path.exists(_libpath) or os.path.getmtime(_libpath) < os.path.getmtime(
        os.path.join(os.path.dirname(_libpath), 'vdnative.c')):
    _build.build(verbose=False)
_lib = ctypes.CDLL(_libpath)
_lib.vd_p3_size.restype = ctypes.c_size_t
P3 = int(_lib.vd_p3_size())
_c = ctypes.c_void_p
_sz = ctypes.c_size_t
for name, args, res in [
    ('vd_set_g', [_c], ctypes.c_int),
    ('vd_decode', [_c, _sz, _c], ctypes.c_int),
    ('vd_encode', [_c, _sz, _c], None),
    ('vd_from_hash', [_c, _c], None),
    ('vd_commit_small', [_c, _c, _sz, _c], None),
    ('vd_commit_scalar', [_c, _c, _sz, _c], None),
    ('vd_base_mult', [_c, _sz, _c], None),
    ('vd_g_mult', [_c, _sz, _c], None),
    ('vd_double_mult', [_c, _c, _c, _sz, _c], None),
    ('vd_scalarmult', [_c, _c, _sz, _c], None),
    ('vd_add', [_c, _c, _sz, ctypes.c_int, _c], None),
    ('vd_sum', [_c, _sz, _c], None),
    ('vd_proj', [_c, _sz, _c, _sz, _c], None),
    ('vd_msm', [_c, _c, _sz, ctypes.c_int, _c], None),
    ('vd_sc_reduce64', [_c, _sz, _c], None),
    ('vd_sc_add', [_c, _c, _sz, ctypes.c_int, _c], None),
    ('vd_sc_inner', [_c, _c, _sz, _c], None),
    ('vd_sc_from_i64', [_c, _sz, _c], None),
    ('vd_sc_proj', [_c, _sz, _c, _sz, _c], None),
    ('vd_i64_proj', [_c, _sz, _c, _sz, _c, _c], None),
    ('vd_chacha20', [_c, _c, _c, _sz], None),
    ('vd_prg_scalars', [_c, _c, _sz, _c], None),
    ('vd_dgauss', [_c, _c, ctypes.c_uint64, _sz, _c], None),
    ('vd_dgauss_sum', [_c, _c, ctypes.c_uint64, _sz, _sz, _c], None),
    ('vd_num_threads', [], ctypes.c_int),
]:
    f = getattr(_lib, name)
    f.argtypes = args
    f.restype = res


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _buf(b):
    """bytes -> contiguous uint8 array"""
    return np.frombuffer(bytes(b), dtype=np.uint8).copy()


def num_threads():
    return int(_lib.vd_num_threads())


# ---------------------------------------------------------------- points

class Points:
    """An array of n group elements in extended coordinates."""
    __slots__ = ('buf',)

    def __init__(self, n=0, buf=None):
        self.buf = np.empty((n, P3), dtype=np.uint8) if buf is None else buf

    def __len__(self):
        return self.buf.shape[0]

    @classmethod
    def decode(cls, enc):
        enc = np.ascontiguousarray(enc, dtype=np.uint8).reshape(-1, 32)
        p = cls(len(enc))
        bad = _lib.vd_decode(_p(enc), len(enc), _p(p.buf))
        if bad:
            raise ValueError('%d invalid point encodings' % bad)
        return p

    def encode(self):
        out = np.empty((len(self), 32), dtype=np.uint8)
        _lib.vd_encode(_p(self.buf), len(self), _p(out))
        return out

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            idx = slice(int(idx), int(idx) + 1)
        return Points(buf=np.ascontiguousarray(self.buf[idx]))

    @staticmethod
    def concat(parts):
        return Points(buf=np.ascontiguousarray(np.concatenate([q.buf for q in parts], axis=0)))

    def __add__(self, other):
        return add(self, other, +1)

    def __sub__(self, other):
        return add(self, other, -1)

    def is_identity(self):
        return np.all(self.encode() == 0, axis=1)

    def eq(self, other):
        return np.all(self.encode() == other.encode(), axis=1)


def from_hash(h64):
    out = np.empty(32, dtype=np.uint8)
    _lib.vd_from_hash(_p(_buf(h64)), _p(out))
    return out


def hash_to_point(label):
    return Points.decode(from_hash(hashlib.sha512(label).digest()))


G_ENC = from_hash(hashlib.sha512(b'vdpfl/ristretto255/value-generator-g').digest())
if _lib.vd_set_g(_p(G_ENC)) != 0:      # explicit check: an assert would be skipped under python -O
    raise RuntimeError('cannot set the value generator g')
G = Points.decode(G_ENC)


def _scalars(s, n=None):
    s = np.ascontiguousarray(s, dtype=np.uint8).reshape(-1, 32)
    if n is not None and len(s) != n:
        raise ValueError('expected %d scalars, got %d' % (n, len(s)))
    return s


def commit_small(v, r):
    """g^{v_i} h^{r_i} for signed 64-bit integers v."""
    v = np.ascontiguousarray(v, dtype=np.int64)
    r = _scalars(r, len(v))
    out = Points(len(v))
    _lib.vd_commit_small(_p(v), _p(r), len(v), _p(out.buf))
    return out


def commit_scalar(a, r):
    """g^{a_i} h^{r_i} for scalars a."""
    a = _scalars(a)
    r = _scalars(r, len(a))
    out = Points(len(a))
    _lib.vd_commit_scalar(_p(a), _p(r), len(a), _p(out.buf))
    return out


def base_mult(s):
    s = _scalars(s)
    out = Points(len(s))
    _lib.vd_base_mult(_p(s), len(s), _p(out.buf))
    return out


def g_mult(s):
    s = _scalars(s)
    out = Points(len(s))
    _lib.vd_g_mult(_p(s), len(s), _p(out.buf))
    return out


def double_mult(a, P, b):
    """a_i P_i + b_i h (variable time)."""
    a = _scalars(a, len(P))
    b = _scalars(b, len(P))
    out = Points(len(P))
    _lib.vd_double_mult(_p(a), _p(P.buf), _p(b), len(P), _p(out.buf))
    return out


def scalarmult(P, s):
    s = _scalars(s, len(P))
    out = Points(len(P))
    _lib.vd_scalarmult(_p(P.buf), _p(s), len(P), _p(out.buf))
    return out


def add(P, Q, sign=1):
    if len(Q) == 1 and len(P) > 1:
        Q = Points(buf=np.repeat(Q.buf, len(P), axis=0))
    if len(P) != len(Q):
        raise ValueError('length mismatch')
    out = Points(len(P))
    _lib.vd_add(_p(P.buf), _p(Q.buf), len(P), int(sign), _p(out.buf))
    return out


def psum(P):
    out = Points(1)
    _lib.vd_sum(_p(P.buf), len(P), _p(out.buf))
    return out


def proj(P, S):
    """Rows of the ternary matrix S (k x n, int8) applied to the points: k sums."""
    S = np.ascontiguousarray(S, dtype=np.int8)
    k, n = S.shape
    if n != len(P):
        raise ValueError('matrix has %d columns for %d points' % (n, len(P)))
    out = Points(k)
    _lib.vd_proj(_p(P.buf), n, _p(S), k, _p(out.buf))
    return out


def msm(P, s, nbits=256):
    s = _scalars(s, len(P))
    out = Points(1)
    _lib.vd_msm(_p(P.buf), _p(s), len(P), int(nbits), _p(out.buf))
    return out


# ---------------------------------------------------------------- scalars

def int_to_sc(x):
    return np.frombuffer(int(x % L).to_bytes(32, 'little'), dtype=np.uint8).copy()


def ints_to_sc(xs):
    return np.frombuffer(b''.join(int(x % L).to_bytes(32, 'little') for x in xs),
                         dtype=np.uint8).reshape(-1, 32).copy()


def sc_to_int(s):
    return int.from_bytes(np.ascontiguousarray(s, dtype=np.uint8).tobytes(), 'little')


def sc_to_ints(s):
    s = _scalars(s)
    return [int.from_bytes(row.tobytes(), 'little') for row in s]


def random_scalars(n):
    """Uniform below 2^252 (statistically 2^-127 close to uniform mod L)."""
    s = np.frombuffer(os.urandom(32 * n), dtype=np.uint8).reshape(n, 32).copy()
    s[:, 31] &= 0x0F
    return s


def sc_add(a, b, sign=1):
    a = _scalars(a)
    b = _scalars(b, len(a))
    out = np.empty_like(a)
    _lib.vd_sc_add(_p(a), _p(b), len(a), int(sign), _p(out))
    return out


def sc_inner(a, b):
    a = _scalars(a)
    b = _scalars(b, len(a))
    out = np.empty(32, dtype=np.uint8)
    _lib.vd_sc_inner(_p(a), _p(b), len(a), _p(out))
    return sc_to_int(out)


def sc_from_i64(v):
    v = np.ascontiguousarray(v, dtype=np.int64)
    out = np.empty((len(v), 32), dtype=np.uint8)
    _lib.vd_sc_from_i64(_p(v), len(v), _p(out))
    return out


def sc_proj(r, S):
    S = np.ascontiguousarray(S, dtype=np.int8)
    k, n = S.shape
    r = _scalars(r, n)
    out = np.empty((k, 32), dtype=np.uint8)
    _lib.vd_sc_proj(_p(r), n, _p(S), k, _p(out))
    return out


def i64_proj(v, S):
    """Exact integer projections sum_i S[j,i] v_i (Python ints)."""
    S = np.ascontiguousarray(S, dtype=np.int8)
    k, n = S.shape
    v = np.ascontiguousarray(v, dtype=np.int64)
    lo = np.empty(k, dtype=np.int64)
    hi = np.empty(k, dtype=np.int64)
    _lib.vd_i64_proj(_p(v), n, _p(S), k, _p(lo), _p(hi))
    return [int(h) * 2 ** 64 + (int(l_) & (2 ** 64 - 1)) for l_, h in zip(lo, hi)]


def sc_reduce64(b):
    b = np.ascontiguousarray(b, dtype=np.uint8).reshape(-1, 64)
    out = np.empty((len(b), 32), dtype=np.uint8)
    _lib.vd_sc_reduce64(_p(b), len(b), _p(out))
    return out


def hash_to_scalar(*parts):
    h = hashlib.sha512()
    for p in parts:
        p = p if isinstance(p, (bytes, bytearray)) else bytes(np.ascontiguousarray(p))
        h.update(len(p).to_bytes(8, 'little'))
        h.update(p)
    return int.from_bytes(h.digest(), 'little') % L


# ---------------------------------------------------------------- PRG and sampler

def _key(key):
    k = _buf(key)
    if k.size != 32:
        raise ValueError('key must be 32 bytes')
    return k


def _nonce(nonce):
    n = _buf(nonce if nonce is not None else bytes(12))
    if n.size != 12:
        raise ValueError('nonce must be 12 bytes')
    return n


def chacha20(key, nbytes, nonce=None):
    out = np.empty(nbytes, dtype=np.uint8)
    _lib.vd_chacha20(_p(_key(key)), _p(_nonce(nonce)), _p(out), nbytes)
    return out


def prg_scalars(key, n, nonce=None):
    out = np.empty((n, 32), dtype=np.uint8)
    _lib.vd_prg_scalars(_p(_key(key)), _p(_nonce(nonce)), n, _p(out))
    return out


def dgauss(key, sigma2, n, nonce=None):
    """n exact discrete Gaussian samples with integer variance parameter sigma2."""
    out = np.empty(n, dtype=np.int64)
    _lib.vd_dgauss(_p(_key(key)), _p(_nonce(nonce)), ctypes.c_uint64(int(sigma2)), n, _p(out))
    return out


def dgauss_sum(keys, sigma2, n, nonce=None):
    """Sum over clients of n exact discrete Gaussians each; client i uses keys[i] (32 bytes).

    Equal to sum(dgauss(keys[i], sigma2, n, nonce)), computed in parallel without the per-client vectors.
    """
    keys = np.ascontiguousarray(keys, dtype=np.uint8).reshape(-1, 32)
    out = np.empty(n, dtype=np.int64)
    _lib.vd_dgauss_sum(_p(keys), _p(_nonce(nonce)), ctypes.c_uint64(int(sigma2)), len(keys), n, _p(out))
    return out
