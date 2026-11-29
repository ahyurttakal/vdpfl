"""Zero-knowledge proofs used by the protocol (Section 4.4 and 4.5).

* Range proofs for committed integers in [0, R] by bit decomposition with an
  exact top weight (w_{n-1} = R - (2^{n-1} - 1)) and Cramer-Damgard-Schoenmakers
  OR-proofs for each bit.
* Square proofs: Q commits to the square of the value committed in Y.
* The ternary projection norm check of Section 4.4: k range proofs for |y_j| <= B,
  k square proofs and one range proof for E <= T.
* A Schnorr proof of knowledge of log_h T (binding check of Section 4.5).

All sub-proofs are made non-interactive with one Fiat-Shamir hash per proof
batch.  The verifier checks every equation of a batch with one multi-scalar
multiplication and independent random 128-bit weights.
"""
import hashlib
import os
from dataclasses import dataclass, field

import numpy as np

from . import group as gr

L = gr.L


def _rand128(n):
    return [int.from_bytes(os.urandom(16), 'little') for _ in range(n)]


def ternary_matrix(seed, k, d):
    """k x d matrix with P(+1) = P(-1) = 1/4, P(0) = 1/2, expanded from a 32-byte seed."""
    nb = (k * d + 3) // 4
    raw = gr.chacha20(hashlib.sha256(b'vdpfl/ternary' + seed).digest(), nb)
    codes = np.empty(nb * 4, dtype=np.uint8)
    for q in range(4):
        codes[q::4] = (raw >> (2 * q)) & 3
    lut = np.array([-1, 1, 0, 0], dtype=np.int8)
    return lut[codes[:k * d]].reshape(k, d)


def _weights(R):
    """Bit weights covering exactly [0, R]."""
    n = max(1, int(R).bit_length())
    w = [1 << i for i in range(n - 1)]
    w.append(int(R) - ((1 << (n - 1)) - 1))
    return w


def _decompose(v, R):
    """Bits of v in the exact-range basis; returns None if v is not in [0, R]."""
    w = _weights(R)
    n = len(w)
    if not (0 <= v <= R):
        return None
    top = 0 if v <= (1 << (n - 1)) - 1 else 1
    low = v - top * w[-1]
    bits = [(low >> i) & 1 for i in range(n - 1)] + [top]
    return bits


@dataclass
class NormProof:
    Q: np.ndarray            # k x 32  commitments to y_j^2
    bitC: np.ndarray         # nbits x 32
    a0: np.ndarray           # nbits x 32
    a1: np.ndarray
    c0: np.ndarray           # nbits x 32 scalars
    z0: np.ndarray
    z1: np.ndarray
    sq_a1: np.ndarray        # k x 32
    sq_a2: np.ndarray
    sq_z: np.ndarray         # k x 3 x 32
    c: int = 0
    meta: dict = field(default_factory=dict)

    def nbytes(self):
        return 32 * (len(self.Q) + 6 * len(self.bitC) + 2 * len(self.sq_a1) + 3 * len(self.sq_a1)) + 32


def _fs(label, sid, *arrays):
    h = hashlib.sha512()
    h.update(b'vdpfl/fs/' + label)
    h.update(sid)
    for a in arrays:
        b = np.ascontiguousarray(a).tobytes()
        h.update(len(b).to_bytes(8, 'little'))
        h.update(b)
    return int.from_bytes(h.digest(), 'little') % L


def _centered(v):
    v %= L
    return v - L if v > L // 2 else v


def prove_norm(label, sid, x, r, S, B, T, x_is_scalar=False):
    """Prove |<s_j, x>| <= B for all j and sum_j <s_j, x>^2 <= T.

    x: int64 vector (or scalars mod L if x_is_scalar, used to model malicious inputs),
    r: blindings of the coordinate commitments, S: k x d ternary challenges.
    A prover whose witness violates the predicate still produces a proof object
    (from truncated bit decompositions); it fails verification.
    """
    k = S.shape[0]
    if x_is_scalar:
        y = [_centered(v) for v in gr.sc_to_ints(gr.sc_proj(x, S))]
    else:
        y = gr.i64_proj(x, S)
    rho = gr.sc_to_ints(gr.sc_proj(r, S))
    tau = gr.sc_to_ints(gr.random_scalars(k))
    Q = gr.commit_scalar(gr.ints_to_sc([v * v for v in y]), gr.ints_to_sc(tau))
    Y = gr.commit_scalar(gr.ints_to_sc(y), gr.ints_to_sc(rho))
    E = sum(v * v for v in y)
    # statements: (value, blinding, range) -- y_j + B in [0, 2B]; T - E in [0, T]
    stmts = [(v + B, rh, 2 * B) for v, rh in zip(y, rho)]
    stmts.append((T - E, (-sum(tau)) % L, T))
    bits, blinds, weights = [], [], []
    for val, bl, R in stmts:
        w = _weights(R)
        bb = _decompose(val, R)
        if bb is None:  # dishonest witness: truncate, the linking equation will fail
            bb = [((val % (1 << len(w))) >> i) & 1 for i in range(len(w))]
        rr = [int.from_bytes(os.urandom(32), 'little') % L for _ in range(len(w) - 1)]
        last = (bl - sum(wi * ri for wi, ri in zip(w, rr))) * pow(w[-1], -1, L) % L
        rr.append(last)
        bits += bb
        blinds += rr
        weights.append(w)
    nb = len(bits)
    bitv = np.array(bits, dtype=np.int64)
    bitC = gr.commit_small(bitv, gr.ints_to_sc(blinds))
    # OR proofs: real branch b, simulated branch 1-b
    kr = gr.random_scalars(nb)
    csim = gr.random_scalars(nb)
    zsim = gr.random_scalars(nb)
    X0 = bitC
    X1 = bitC - gr.G
    Xsim = gr.Points(buf=np.where((bitv == 0)[:, None], X1.buf, X0.buf))
    neg_csim = gr.ints_to_sc([(-c) % L for c in gr.sc_to_ints(csim)])
    a_real = gr.base_mult(kr).encode()
    a_sim = gr.double_mult(neg_csim, Xsim, zsim).encode()
    a0 = np.where((bitv == 0)[:, None], a_real, a_sim)
    a1 = np.where((bitv == 1)[:, None], a_real, a_sim)
    # square proofs
    r1, r2, r3 = gr.random_scalars(k), gr.random_scalars(k), gr.random_scalars(k)
    sq_a1 = gr.commit_scalar(r1, r2).encode()
    sq_a2 = gr.double_mult(r1, Y, r3).encode()
    Yenc, Qenc, Cenc = Y.encode(), Q.encode(), bitC.encode()
    c = _fs(label, sid, Yenc, Qenc, Cenc, a0, a1, sq_a1, sq_a2)
    csim_i, zsim_i, kr_i = gr.sc_to_ints(csim), gr.sc_to_ints(zsim), gr.sc_to_ints(kr)
    c0, z0, z1 = [], [], []
    for b, cs, zs, kk, rb in zip(bits, csim_i, zsim_i, kr_i, blinds):
        creal = (c - cs) % L
        zreal = (kk + creal * rb) % L
        if b == 0:
            c0.append(creal); z0.append(zreal); z1.append(zs)
        else:
            c0.append(cs); z0.append(zs); z1.append(zreal)
    r1i, r2i, r3i = gr.sc_to_ints(r1), gr.sc_to_ints(r2), gr.sc_to_ints(r3)
    sq_z = []
    for j in range(k):
        taup = (tau[j] - y[j] * rho[j]) % L
        sq_z.append([(r1i[j] + c * y[j]) % L, (r2i[j] + c * rho[j]) % L, (r3i[j] + c * taup) % L])
    return NormProof(Q=Qenc, bitC=Cenc, a0=a0, a1=a1, c0=gr.ints_to_sc(c0), z0=gr.ints_to_sc(z0),
                     z1=gr.ints_to_sc(z1), sq_a1=sq_a1, sq_a2=sq_a2,
                     sq_z=gr.ints_to_sc([v for row in sq_z for v in row]).reshape(k, 3, 32), c=c,
                     meta=dict(nbits=nb))


def verify_norm(label, sid, Y, proof, B, T):
    """Y: Points with the k projection commitments computed by the verifier."""
    k = len(Y)
    try:
        Q = gr.Points.decode(proof.Q)
        bitC = gr.Points.decode(proof.bitC)
        A0 = gr.Points.decode(proof.a0)
        A1 = gr.Points.decode(proof.a1)
        SA1 = gr.Points.decode(proof.sq_a1)
        SA2 = gr.Points.decode(proof.sq_a2)
    except ValueError:
        return False
    if len(Q) != k:
        return False
    widths = [len(_weights(2 * B))] * k + [len(_weights(T))]
    if len(bitC) != sum(widths):
        return False
    nb = len(bitC)
    shapes = [(proof.a0, (nb, 32)), (proof.a1, (nb, 32)), (proof.c0, (nb, 32)), (proof.z0, (nb, 32)),
              (proof.z1, (nb, 32)), (proof.sq_a1, (k, 32)), (proof.sq_a2, (k, 32)), (proof.sq_z, (k, 3, 32))]
    if any(np.shape(a) != sh for a, sh in shapes):     # malformed proof: reject instead of raising
        return False
    c = _fs(label, sid, Y.encode(), proof.Q, proof.bitC, proof.a0, proof.a1, proof.sq_a1, proof.sq_a2)
    c0 = gr.sc_to_ints(proof.c0)
    z0 = gr.sc_to_ints(proof.z0)
    z1 = gr.sc_to_ints(proof.z1)
    rho0, rho1, rlink = _rand128(nb), _rand128(nb), _rand128(k + 1)
    s1, s2 = _rand128(k), _rand128(k)
    coef_h = 0
    coef_g = 0
    coef_bit = [0] * nb
    coef_a0 = []
    coef_a1 = []
    for i in range(nb):
        c1 = (c - c0[i]) % L
        coef_h += rho0[i] * z0[i] + rho1[i] * z1[i]
        coef_bit[i] -= rho0[i] * c0[i] + rho1[i] * c1
        coef_g += rho1[i] * c1
        coef_a0.append(-rho0[i])
        coef_a1.append(-rho1[i])
    # linking: sum_l w_l bitC_l - P = 0
    coef_Y = [0] * k
    coef_Q = [0] * k
    pos = 0
    for st in range(k + 1):
        R = 2 * B if st < k else T
        w = _weights(R)
        for wl in w:
            coef_bit[pos] += rlink[st] * wl
            pos += 1
        if st < k:      # P = Y_j + B g
            coef_Y[st] -= rlink[st]
            coef_g -= rlink[st] * B
        else:           # P = T g - sum_j Q_j
            coef_g -= rlink[st] * T
            for j in range(k):
                coef_Q[j] += rlink[st]
    # square proofs
    zz = proof.sq_z.reshape(k, 3, 32)
    coef_sa1, coef_sa2 = [], []
    for j in range(k):
        z1j, z2j, z3j = (gr.sc_to_int(zz[j, q]) for q in range(3))
        coef_g += s1[j] * z1j
        coef_h += s1[j] * z2j + s2[j] * z3j
        coef_Y[j] += -s1[j] * c + s2[j] * z1j
        coef_Q[j] += -s2[j] * c
        coef_sa1.append(-s1[j])
        coef_sa2.append(-s2[j])
    H = gr.base_mult(gr.int_to_sc(1))
    pts = gr.Points.concat([H, gr.G, bitC, A0, A1, Y, Q, SA1, SA2])
    sc = gr.ints_to_sc([coef_h, coef_g] + coef_bit + coef_a0 + coef_a1 + coef_Y + coef_Q + coef_sa1 + coef_sa2)
    return bool(gr.msm(pts, sc).is_identity()[0])


def schnorr_prove(sid, T_enc, secret):
    w = int.from_bytes(os.urandom(32), 'little') % L
    a = gr.base_mult(gr.int_to_sc(w)).encode()[0]
    c = _fs(b'bind', sid, T_enc, a)
    return a, (w + c * secret) % L


def schnorr_verify(sid, T, a, z):
    c = _fs(b'bind', sid, T.encode()[0], a)
    lhs = gr.base_mult(gr.int_to_sc(z))
    rhs = gr.Points.decode(a) + gr.scalarmult(T, gr.int_to_sc(c))
    return bool(lhs.eq(rhs)[0])
