"""The round protocol of Section 4: clients, coordinator, rules (R1)-(R5).

The implementation runs all parties in one process and exchanges messages as
Python objects; every message is also accounted in bytes as it would be
serialized (32 bytes per group element or scalar).  Timings are recorded per
stage and per party so that per-submission client and verifier costs can be
reported (Table 7).

Deviating behaviour for the attack trials (Table 10) is selected with
``Client(..., deviation=...)``; see DEVIATIONS.
"""
import hashlib
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import group as gr
from . import proofs as pf

L = gr.L

DEVIATIONS = {
    'honest': 'follows the protocol',
    'dense_nu2': 'dense update with norm ratio 2',
    'dense_nu1.5': 'dense update with norm ratio 1.5',
    'sparse_tight': '1-sparse update with norm ratio 0.99 sqrt(lambda)',
    'field': 'field-element update 2^{-1}(e_1 + e_2)',
    'zero_cand': 'one candidate replaced by zeros (b = 1)',
    'cancel_cand': 'one candidate cancels the sum of the others (b = 1)',
    'cancel_dir': 'one candidate cancels the others along one direction only (b = 1)',
    'two_incons': 'two candidates replaced by zeros (b = 2)',
    'scaled_cand': 'one candidate scaled by 1000 (b = 1)',
    'seed_swap1': 'one candidate derived from a seed other than the registered one',
    'seed_swap2': 'two candidates derived from seeds other than the registered ones',
    'subst_v': 'masked vector altered after the binding proof',
    'wrong_selfmask': 'wrong self-mask seed revealed',
    'double_reg': 'second registration in the same round',
}


def _h(*parts, n=32):
    h = hashlib.sha512()
    for p in parts:
        if isinstance(p, int):
            p = p.to_bytes(8, 'little', signed=True)
        elif isinstance(p, str):
            p = p.encode()
        elif not isinstance(p, (bytes, bytearray)):
            p = np.ascontiguousarray(p).tobytes()
        h.update(len(p).to_bytes(8, 'little'))
        h.update(p)
    return h.digest()[:n]


@dataclass
class Params:
    d: int
    n: int
    z: float = 5.028           # noise multiplier (eq. 5)
    C: float = 1.0
    S: int = 2 ** 16
    k: int = 128
    lam: float = 2.036
    M: int = 8
    A: int = 7
    gamma: float = 0.1
    lam_xi: float = 2.73

    def __post_init__(self):
        if not 0 <= self.A < self.M:
            raise ValueError('need 0 <= A < M')
        self.Lret = self.M - self.A
        self.Cfp = int(round(self.S * self.C))
        self.nu_h = 1 + math.sqrt(self.d) / (2 * self.S * self.C)
        self.Delta2 = self.nu_h * self.Cfp
        self.set_cohort(self.n)
        self.By = (math.isqrt(self.d) + 1) * self.Cfp
        self.TE = int(self.k * self.Cfp * self.Cfp * self.lam // 2)

    def set_cohort(self, n_t):
        """Recalibrate sigma_c for a cohort of n_t clients (eq. 5); sigma_c^2 is rounded up."""
        self.n_t = n_t
        self.sigma2 = int(math.ceil((self.z * self.Delta2) ** 2 / (n_t * self.Lret)))
        self.Cxi = math.sqrt(self.sigma2 * self.d * self.Lret * (1 + self.gamma))
        self.Bxi = int(math.ceil((math.isqrt(self.d) + 1) * self.Cxi))
        self.Txi = int(self.k * self.Cxi * self.Cxi * self.lam_xi // 2)

    def digest(self):
        return _h('params', self.d, self.Cfp, self.S, self.k, repr(self.lam), self.M, self.A,
                  self.sigma2, repr(self.gamma), repr(self.lam_xi))


class Meter:
    """Wall-clock time and payload per stage."""

    def __init__(self):
        self.t = defaultdict(float)
        self.bytes = defaultdict(int)

    def time(self, stage):
        meter = self

        class _T:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                meter.t[stage] += time.perf_counter() - self.t0
        return _T()


class Rejected(Exception):
    def __init__(self, client, check):
        super().__init__('client %s failed %s' % (client, check))
        self.client = client
        self.check = check


class Client:
    def __init__(self, cid, params, deviation='honest', rng=None):
        if deviation not in DEVIATIONS:
            raise ValueError('unknown deviation %r' % deviation)
        self.id = cid
        self.p = params
        self.dev = deviation
        self.rng = rng or np.random.default_rng(int.from_bytes(os.urandom(8), 'little'))
        self.dh_secret = int.from_bytes(os.urandom(32), 'little') % L
        self.dh_public = gr.base_mult(gr.int_to_sc(self.dh_secret)).encode()[0]
        self.meter = Meter()

    # ---- step 0: pairwise masks and self-mask -------------------------------
    def setup(self, t, cohort, publics, model_digest):
        p, d = self.p, self.p.d
        self.t = t
        self.sid = _h('sid', self.id, t, model_digest, p.digest())
        with self.meter.time('pairwise_masks'):
            m = np.zeros((d, 32), dtype=np.uint8)
            rK = np.zeros((d, 32), dtype=np.uint8)
            for j in cohort:
                if j == self.id:
                    continue
                shared = gr.scalarmult(gr.Points.decode(publics[j]), gr.int_to_sc(self.dh_secret)).encode()[0]
                a, b = min(self.id, j), max(self.id, j)
                key = _h('pair', a, b, t, shared)
                sign = 1 if self.id < j else -1
                m = gr.sc_add(m, gr.prg_scalars(key, d, nonce=b'mask-value\x00\x00'), sign)
                rK = gr.sc_add(rK, gr.prg_scalars(key, d, nonce=b'mask-blind\x00\x00'), sign)
            self.m, self.rK = m, rK
            self.npeers = len(cohort) - 1
        with self.meter.time('commit_update_masks'):
            self.selfseed = os.urandom(32)
            self.pself, self.piself = _selfmask_expand(self.selfseed, d)
            K = gr.commit_scalar(m, rK).encode()
            Sm = gr.commit_scalar(self.pself, self.piself).encode()
        self.meter.bytes['setup'] += 32 * (2 * d) + 32
        return K, Sm

    # ---- step 1: registration ------------------------------------------------
    def register(self, x):
        """x: encoded update (int64, length d) or, for 'field', scalars."""
        p, d = self.p, self.p.d
        with self.meter.time('commit_update_masks'):
            self.r = gr.random_scalars(d)
            if self.dev == 'field':
                xs = np.zeros((d, 32), dtype=np.uint8)
                half = gr.int_to_sc(pow(2, -1, L))
                xs[0] = half
                xs[1] = half
                self.x_sc = xs
                self.x = None
                C = gr.commit_scalar(xs, self.r).encode()
            else:
                if self.dev in ('dense_nu2', 'dense_nu1.5'):
                    nu = 2.0 if self.dev == 'dense_nu2' else 1.5
                    u = self.rng.standard_normal(d)
                    x = np.round(u / np.linalg.norm(u) * nu * p.Cfp).astype(np.int64)
                elif self.dev == 'sparse_tight':
                    x = np.zeros(d, dtype=np.int64)
                    x[int(self.rng.integers(d))] = int(0.99 * math.sqrt(p.lam) * p.Cfp)
                self.x = np.ascontiguousarray(x, dtype=np.int64)
                self.x_sc = None
                C = gr.commit_small(self.x, self.r).encode()
            self.seeds = [os.urandom(32) for _ in range(p.M)]
            self.salts = [os.urandom(16) for _ in range(p.M)]
            self.bseeds = [os.urandom(32) for _ in range(p.M)]
            digests = [_h('seed', self.sid, m, self.seeds[m], self.salts[m]) for m in range(p.M)]
        self.meter.bytes['register'] += 32 * d + 32 * p.M
        return C, digests

    # ---- step 3: candidates --------------------------------------------------
    def candidates(self, beacon):
        p, d = self.p, self.p.d
        with self.meter.time('candidates'):
            used_seeds = list(self.seeds)
            if self.dev in ('seed_swap1', 'seed_swap2'):
                for m in range(1 if self.dev == 'seed_swap1' else 2):
                    used_seeds[m] = os.urandom(32)
            eta = [sample_candidate(used_seeds[m], beacon, self.sid, m, p.sigma2, d) for m in range(p.M)]
            blinds = [gr.prg_scalars(self.bseeds[m], d, nonce=b'cand-blind\x00\x00') for m in range(p.M)]
            dev_idx = []
            if self.dev in ('zero_cand', 'two_incons', 'cancel_cand', 'cancel_dir', 'scaled_cand'):
                dev_idx = list(self.rng.choice(p.M, size=2 if self.dev == 'two_incons' else 1, replace=False))
                for m0 in dev_idx:
                    if self.dev in ('zero_cand', 'two_incons'):
                        eta[m0] = np.zeros(d, dtype=np.int64)
                    elif self.dev == 'scaled_cand':
                        eta[m0] = eta[m0] * 1000
                    elif self.dev == 'cancel_cand':
                        eta[m0] = -np.sum([eta[m] for m in range(p.M) if m != m0], axis=0)
                    elif self.dev == 'cancel_dir':
                        u = np.ones(d) / math.sqrt(d)
                        others = np.sum([eta[m] for m in range(p.M) if m != m0], axis=0)
                        fresh = eta[m0].astype(float)
                        c = fresh - (fresh @ u) * u - (others @ u) * u
                        eta[m0] = np.round(c).astype(np.int64)
            self.dev_idx = dev_idx
            self.eta, self.blinds = eta, blinds
            D = [gr.commit_small(eta[m], blinds[m]).encode() for m in range(p.M)]
        self.meter.bytes['candidates'] += 32 * d * p.M
        return D

    # ---- step 5: responses ---------------------------------------------------
    def respond(self, chal_seed, audit_set):
        p, d = self.p, self.p.d
        S = pf.ternary_matrix(chal_seed, p.k, d)
        self.audit = sorted(audit_set)
        self.ret = [m for m in range(p.M) if m not in audit_set]
        with self.meter.time('norm_prove'):
            if self.x_sc is not None:
                upd = pf.prove_norm(b'update', self.sid, self.x_sc, self.r, S, p.By, p.TE, x_is_scalar=True)
            else:
                upd = pf.prove_norm(b'update', self.sid, self.x, self.r, S, p.By, p.TE)
            xi = np.sum([self.eta[m] for m in self.ret], axis=0).astype(np.int64)
            rxi = self.blinds[self.ret[0]]
            for m in self.ret[1:]:
                rxi = gr.sc_add(rxi, self.blinds[m])
            noise = pf.prove_norm(b'noise', self.sid, xi, rxi, S, p.Bxi, p.Txi) if p.A > 0 else None
        with self.meter.time('audit_open'):
            openings = {m: (self.seeds[m], self.salts[m], self.bseeds[m]) for m in self.audit}
        self.xi, self.rxi = xi, rxi
        self.meter.bytes['responses'] += upd.nbytes() + (noise.nbytes() if noise else 0) + 80 * len(openings)
        return upd, noise, openings

    # ---- step 6: masked submission -------------------------------------------
    def submit(self, all_digest):
        d = self.p.d
        with self.meter.time('binding_prove'):
            xs = self.x_sc if self.x_sc is not None else gr.sc_from_i64(self.x)
            v = gr.sc_add(gr.sc_add(gr.sc_add(xs, gr.sc_from_i64(self.xi)), self.m), self.pself)
            beta = binding_coeffs(v, self.sid, all_digest, self.audit, d)
            sigma = gr.sc_add(gr.sc_add(gr.sc_add(self.r, self.rxi), self.rK), self.piself)
            secret = gr.sc_inner(beta, sigma)
            T_enc = gr.base_mult(gr.int_to_sc(secret)).encode()[0]
            a, z = pf.schnorr_prove(self.sid, T_enc, secret)
            if self.dev == 'subst_v':
                v = v.copy()
                v[0] = gr.int_to_sc(gr.sc_to_int(v[0]) + 1)
        self.meter.bytes['submit'] += 32 * d + 64
        return v, (a, z)

    # ---- step 8: unmasking ---------------------------------------------------
    def reveal(self):
        self.meter.bytes['unmask'] += 32
        if self.dev == 'wrong_selfmask':
            return os.urandom(32)
        return self.selfseed


def _selfmask_expand(seed, d):
    k = _h('selfmask', seed)
    return (gr.prg_scalars(k, d, nonce=b'self-value\x00\x00'),
            gr.prg_scalars(k, d, nonce=b'self-blind\x00\x00'))


def sample_candidate(seed, beacon, sid, m, sigma2, d):
    key = _h('cand', seed, beacon, sid, m)
    return gr.dgauss(key, sigma2, d)


def binding_coeffs(v, sid, all_digest, audit, d):
    key = _h('beta', np.ascontiguousarray(v).tobytes(), sid, all_digest, bytes(audit))
    raw = gr.chacha20(key, 16 * d).reshape(d, 16)
    out = np.zeros((d, 32), dtype=np.uint8)
    out[:, :16] = raw
    return out


class Coordinator:
    def __init__(self, params, R_budget=10 ** 9):
        self.p = params
        self.excluded = set()
        self.registered = set()
        self.R_budget = R_budget
        self.rounds_executed = 0
        self.meter = defaultdict(Meter)   # per client
        self.log = []

    def run_round(self, t, clients, updates, model_digest=b'model', sigma_cohort=None):
        """Execute one round. Returns (aggregate or None, verdict dict).

        sigma_cohort: cohort size used to calibrate sigma_c (default: the actual cohort),
        so that cost measurements with few simulated clients use the noise scale of a
        larger cohort.
        """
        p = self.p
        if self.rounds_executed >= self.R_budget:                      # R4
            raise RuntimeError('round budget exhausted')
        self.rounds_executed += 1
        cohort = [c.id for c in clients if c.id not in self.excluded]
        byid = {c.id: c for c in clients}
        p.set_cohort(sigma_cohort or len(cohort))
        publics = {i: byid[i].dh_public for i in cohort}
        st = {}
        verdict = {'released': False, 'failed': None, 'check': None}
        try:
            # step 0 and 1
            for i in cohort:
                K, Sm = byid[i].setup(t, cohort, publics, model_digest)
                if (i, t) in self.registered:                            # R1
                    raise Rejected(i, 'registration')
                C, dig = byid[i].register(updates[i])
                self.registered.add((i, t))
                if byid[i].dev == 'double_reg':
                    if (i, t) in self.registered:
                        raise Rejected(i, 'registration')
                st[i] = dict(K=K, S=Sm, C=C, dig=dig)
            # step 2: beacons after all registrations (R2)
            for i in cohort:
                st[i]['beacon'] = os.urandom(32)
                st[i]['D'] = byid[i].candidates(st[i]['beacon'])
            # step 4: challenges after all candidate commitments (R2)
            gamma_mask = os.urandom(32)
            for i in cohort:
                st[i]['chal'] = os.urandom(32)
                st[i]['audit'] = sorted(int(a) for a in np.random.default_rng(
                    int.from_bytes(os.urandom(8), 'little')).choice(p.M, size=p.A, replace=False))
                st[i]['resp'] = byid[i].respond(st[i]['chal'], st[i]['audit'])
            for i in cohort:
                st[i]['alldig'] = _h('all', st[i]['C'], st[i]['K'], st[i]['S'], *st[i]['D'], *st[i]['dig'])
                st[i]['v'], st[i]['bind'] = byid[i].submit(st[i]['alldig'])
            # step 7: verification
            U = []
            for i in cohort:
                U.append(self.verify_client(i, st[i], byid[i].sid, gamma_mask))
            # step 8: mask product check, then unmasking
            with self.meter['_round'].time('mask_product'):
                total = gr.psum(gr.Points.concat(U))
            if not total.is_identity()[0]:
                raise Rejected(None, 'mask_product')
            Ysum = np.zeros((p.d, 32), dtype=np.uint8)
            for i in cohort:
                seed = byid[i].reveal()
                with self.meter[i].time('unmask_verify'):
                    pv, pb = _selfmask_expand(seed, p.d)
                    g2 = np.zeros((p.d, 32), dtype=np.uint8)
                    g2[:, :16] = gr.chacha20(_h('gamma-self', gamma_mask, i), 16 * p.d).reshape(p.d, 16)
                    lhs = gr.msm(gr.Points.decode(st[i]['S']), g2, nbits=128)
                    rhs = gr.commit_scalar(gr.int_to_sc(gr.sc_inner(g2, pv)), gr.int_to_sc(gr.sc_inner(g2, pb)))
                    if not lhs.eq(rhs)[0]:
                        raise Rejected(i, 'self_mask')
                    Ysum = gr.sc_add(Ysum, gr.sc_add(st[i]['v'], pv, -1))
            # step 9: release
            Y = np.array([v - L if v > L // 2 else v for v in gr.sc_to_ints(Ysum)], dtype=object)
            verdict['released'] = True
            self.log.append(verdict)
            return Y, verdict
        except Rejected as e:
            verdict['failed'] = e.client
            verdict['check'] = e.check
            if e.client is not None:                                     # R3
                self.excluded.add(e.client)
            self.log.append(verdict)
            return None, verdict

    def verify_client(self, i, s, sid, gamma_mask):
        p, d = self.p, self.p.d
        m = self.meter[i]
        upd, noise, openings = s['resp']
        with m.time('decode'):
            ret = [q for q in range(p.M) if q not in s['audit']]
            D = [None] * p.M
            try:                       # invalid encodings or lengths are a failed check of client i
                C = gr.Points.decode(s['C'])
                for q in ret:
                    D[q] = gr.Points.decode(s['D'][q])
                K = gr.Points.decode(s['K'])
                Sm = gr.Points.decode(s['S'])
            except ValueError:
                raise Rejected(i, 'encoding')
            if any(len(P) != d for P in [C, K, Sm] + [D[q] for q in ret]) or len(s['v']) != d:
                raise Rejected(i, 'encoding')
        S = pf.ternary_matrix(s['chal'], p.k, d)
        with m.time('norm_verify'):
            if not pf.verify_norm(b'update', sid, gr.proj(C, S), upd, p.By, p.TE):
                raise Rejected(i, 'norm_update')
            Dret = D[ret[0]]
            for q in ret[1:]:
                Dret = Dret + D[q]
            if p.A > 0 and not pf.verify_norm(b'noise', sid, gr.proj(Dret, S), noise, p.Bxi, p.Txi):
                raise Rejected(i, 'norm_noise')
        with m.time('audit_verify'):
            if sorted(openings) != list(s['audit']):
                raise Rejected(i, 'opening')
            for q, (seed, salt, bseed) in openings.items():
                if _h('seed', sid, q, seed, salt) != s['dig'][q]:
                    raise Rejected(i, 'opening')
                eta = sample_candidate(seed, s['beacon'], sid, q, p.sigma2, d)
                bl = gr.prg_scalars(bseed, d, nonce=b'cand-blind\x00\x00')
                if not np.array_equal(gr.commit_small(eta, bl).encode(), s['D'][q]):
                    raise Rejected(i, 'opening')
        with m.time('binding_verify'):
            v = s['v']
            beta = binding_coeffs(v, sid, s['alldig'], s['audit'], d)
            pts = gr.Points.concat([C] + [D[q] for q in ret] + [K, Sm])
            sc = np.concatenate([beta] * (len(ret) + 3), axis=0)
            T = gr.msm(pts, sc, nbits=128) - gr.g_mult(gr.int_to_sc(gr.sc_inner(beta, v)))
            a, z = s['bind']
            if not pf.schnorr_verify(sid, T, a, z):
                raise Rejected(i, 'binding')
        with m.time('mask_share'):
            gm = np.zeros((d, 32), dtype=np.uint8)
            gm[:, :16] = gr.chacha20(_h('gamma-mask', gamma_mask), 16 * d).reshape(d, 16)
            Ui = gr.msm(K, gm, nbits=128)
        return Ui


def encode_update(u, params):
    """Clip (eq. 1) and round (eq. 2)."""
    u = np.asarray(u, dtype=np.float64)
    nrm = np.linalg.norm(u)
    if nrm > params.C:
        u = u * (params.C / nrm)
    return np.round(params.S * u).astype(np.int64)
