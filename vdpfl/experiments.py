"""Experiments E1, E2 and E4 of Section 7 (Tables 7, 8 and 10 of the paper).

Labels follow Section 7: E1 = 7.2, E2 = 7.3, E3 = 7.4, E4 = 7.5, E5 = 7.6.  E3 (Table 9, comparison
with related systems) needs no run of its own: its "This work" row is the d = 10^6 client time of E1.

    python -m vdpfl.experiments sysinfo
    python -m vdpfl.experiments selftest
    python -m vdpfl.experiments e1 --d 1970 46826 122890 1000000 --reps 3
    python -m vdpfl.experiments e2 --d 46826 --reps 3
    python -m vdpfl.experiments e4 --d 1970 --trials 1000 --workers 15

Results are written as JSON to --out (default: results/rerun).  Utility (E5,
Table 11) is in vdpfl.fl_utility.  `python -m analysis.tables_experiments --results DIR`
turns the JSON records into the tables of the paper.

Timing procedure (paper, Section 7.1): the first round of each run includes
one-time initialisation (library loading, OpenMP thread start-up) and is
discarded by analysis.tables_experiments, so the first configuration of a run is
averaged over reps - 1 rounds.  With --warmup an untimed warm-up round is run
first and no round is discarded.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time

import numpy as np

STAGES_CLIENT = ['pairwise_masks', 'commit_update_masks', 'candidates', 'norm_prove', 'audit_open', 'binding_prove']
STAGES_VERIFIER = ['decode', 'norm_verify', 'audit_verify', 'binding_verify', 'mask_share', 'unmask_verify']

PREDICTED = {
    'honest': '$\\le 10^{-8} + 0.0099^\\ast$',
    'dense_nu2': '$\\ge 0.994$',
    'dense_nu1.5': '0.771 ($\\chi^2$, dense)',
    'sparse_tight': '$\\le 1/2$ (Thm. 2(c))',
    'field': '$\\ge 1 - 2^{-128}$',
    'zero_cand': '0.875',
    'cancel_cand': '$\\ge 0.9998$ (audit, then noise check)',
    'cancel_dir': '0.875',
    'two_incons': '1',
    'scaled_cand': '1 (audit or noise check)',
    'seed_swap1': '0.875',
    'seed_swap2': '1',
    'subst_v': '$\\ge 1 - Q\\,2^{-128}$',
    'wrong_selfmask': '1',
    'double_reg': '1',
}


def sysinfo():
    from . import group as gr
    info = dict(platform=platform.platform(), python=sys.version.split()[0], numpy=np.__version__,
                machine=platform.machine(), logical_cpus=os.cpu_count(), omp_threads=gr.num_threads())
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    info['cpu'] = line.split(':', 1)[1].strip()
                    break
        with open('/proc/meminfo') as f:
            info['ram_gib'] = round(int(f.readline().split()[1]) / 2 ** 20, 1)
    except OSError:
        info['cpu'] = platform.processor()
        try:
            import subprocess
            info['cpu'] = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                         capture_output=True, text=True).stdout.strip() or info['cpu']
            info['ram_gib'] = round(int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True,
                                                       text=True).stdout) / 2 ** 30, 1)
        except Exception:
            pass
    return info


def _round(d, M=8, A=7, n_sim=3, sigma_cohort=100, deviation='honest', seed=None, z=5.028):
    from . import protocol as pr
    p = pr.Params(d=d, n=n_sim, M=M, A=A, z=z)
    rng = np.random.default_rng(seed)
    clients = [pr.Client(i, p, deviation=(deviation if i == 0 else 'honest'), rng=np.random.default_rng(
        rng.integers(2 ** 63))) for i in range(n_sim)]
    co = pr.Coordinator(p)
    ups = {i: pr.encode_update(rng.standard_normal(d) * (0.8 / math.sqrt(d)), p) for i in range(n_sim)}
    t0 = time.perf_counter()
    Y, verdict = co.run_round(0, clients, ups, sigma_cohort=sigma_cohort)
    wall = time.perf_counter() - t0
    c0 = clients[0]
    return dict(released=verdict['released'], check=verdict['check'], failed=verdict['failed'], wall=wall,
                client={s: c0.meter.t.get(s, 0.0) for s in STAGES_CLIENT},
                verifier={s: co.meter[0].t.get(s, 0.0) for s in STAGES_VERIFIER},
                mask_product=co.meter['_round'].t.get('mask_product', 0.0),
                bytes=dict(c0.meter.bytes), npeers=getattr(c0, 'npeers', n_sim - 1),
                sigma2=p.sigma2, nbits_update=None)


def warmup():
    """One untimed round so that library loading and thread start-up do not enter the timings."""
    _round(500, n_sim=3, sigma_cohort=100)


def e1(args):
    if args.warmup:
        warmup()
    rows = []
    for d in args.d:
        for rep in range(args.reps):
            r = _round(d, n_sim=args.n_sim, sigma_cohort=args.n)
            r.update(d=d, rep=rep, n=args.n)
            rows.append(r)
            ct = sum(r['client'].values())
            vt = sum(r['verifier'].values())
            print(f"d={d} rep={rep}: client {ct:.2f}s verifier {vt:.2f}s payload "
                  f"{sum(r['bytes'].values()) / 2 ** 20:.2f} MiB released={r['released']}", flush=True)
    return rows


def e2(args):
    if args.warmup:
        warmup()
    rows = []
    for (M, A) in [(1, 0), (8, 4), (8, 7), (16, 15)]:
        for rep in range(args.reps):
            r = _round(args.d[0], M=M, A=A, n_sim=args.n_sim, sigma_cohort=args.n)
            r.update(d=args.d[0], M=M, A=A, rep=rep, n=args.n)
            rows.append(r)
            print(f"M={M} A={A} rep={rep}: client {sum(r['client'].values()):.2f}s verifier "
                  f"{sum(r['verifier'].values()):.2f}s", flush=True)
    return rows


def _trial(job):
    dev, d, seed = job
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    r = _round(d, deviation=dev, seed=seed, n_sim=3, sigma_cohort=100)
    return dev, (not r['released']), r['check'], r['failed']


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 3
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return ph, max(0.0, c - h), min(1.0, c + h)


def e4(args):
    from .protocol import DEVIATIONS
    devs = args.deviations or list(DEVIATIONS)
    jobs = [(dv, args.d[0], int.from_bytes(os.urandom(8), 'little')) for dv in devs for _ in range(args.trials)]
    res = {dv: dict(trials=0, rejected=0, checks={}, wrong_client=0) for dv in devs}
    ctx = mp.get_context('spawn')
    t0 = time.time()
    os.environ['OMP_NUM_THREADS'] = '1'   # inherited by the spawned workers
    with ctx.Pool(args.workers) as pool:
        for i, (dv, rej, chk, failed) in enumerate(pool.imap_unordered(_trial, jobs, chunksize=4)):
            r = res[dv]
            r['trials'] += 1
            r['rejected'] += int(rej)
            r['checks'][str(chk)] = r['checks'].get(str(chk), 0) + 1
            if rej and failed not in (0, None):
                r['wrong_client'] += 1
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} trials, {time.time() - t0:.0f}s", flush=True)
    for dv, r in res.items():
        r['rate'], r['lo'], r['hi'] = wilson(r['rejected'], r['trials'])
        r['predicted'] = PREDICTED[dv]
        print(f"{dv:15s} {r['rejected']}/{r['trials']} rate={r['rate']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] "
              f"checks={r['checks']} wrongly blamed={r['wrong_client']}")
    return dict(d=args.d[0], n_sim=3, results=res)


def selftest():
    """Correctness checks: group arithmetic, sampler, proofs, one honest and one cheating round."""
    from . import group as gr
    from . import proofs as pf
    from . import protocol as pr
    ok = True
    s = gr.random_scalars(64)
    v = np.random.default_rng(0).integers(-2 ** 40, 2 ** 40, 64)
    a = gr.commit_small(v, s).encode()
    b = gr.commit_scalar(gr.sc_from_i64(v), s).encode()
    ok &= bool((a == b).all())
    P = gr.Points.decode(a)
    sc = gr.random_scalars(64)
    m1 = gr.msm(P, sc).encode()
    m2 = gr.psum(gr.scalarmult(P, sc)).encode()
    ok &= bool((m1 == m2).all())
    print('group arithmetic      ', 'ok' if ok else 'FAILED')
    x = gr.dgauss(os.urandom(32), 10 ** 6, 100000)
    okg = abs(x.var() / 1e6 - 1) < 0.03 and abs(x.mean()) < 20
    print('discrete Gaussian     ', 'ok' if okg else 'FAILED', f'(var/sigma^2 = {x.var() / 1e6:.3f})')
    p = pr.Params(d=500, n=3)
    xs = pr.encode_update(np.random.default_rng(1).standard_normal(500) * 0.04, p)
    r = gr.random_scalars(500)
    S = pf.ternary_matrix(os.urandom(32), p.k, 500)
    okp = pf.verify_norm(b'u', b's', gr.proj(gr.commit_small(xs, r), S), pf.prove_norm(b'u', b's', xs, r, S, p.By, p.TE),
                         p.By, p.TE)
    print('norm proof (honest)   ', 'ok' if okp else 'FAILED')
    clients = [pr.Client(i, p) for i in range(3)]
    ups = {i: pr.encode_update(np.random.default_rng(i).standard_normal(500) * 0.04, p) for i in range(3)}
    Y, vd = pr.Coordinator(p).run_round(0, clients, ups)
    exp = sum(ups[i].astype(object) + clients[i].xi.astype(object) for i in range(3))
    okr = vd['released'] and np.array_equal(np.array(Y, dtype=object), exp)
    print('honest round          ', 'ok' if okr else 'FAILED')
    clients = [pr.Client(i, p, deviation='two_incons' if i == 0 else 'honest') for i in range(3)]
    Y, vd = pr.Coordinator(p).run_round(0, clients, ups)
    okc = (not vd['released']) and vd['failed'] == 0
    print('cheating client caught', 'ok' if okc else 'FAILED')
    allok = ok and okg and okp and okr and okc
    print('SELFTEST', 'PASSED' if allok else 'FAILED')
    return allok


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m vdpfl.experiments')
    ap.add_argument('exp', choices=['sysinfo', 'selftest', 'e1', 'e2', 'e4'])
    ap.add_argument('--d', type=int, nargs='+', default=None)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--n', type=int, default=100, help='cohort size for noise calibration')
    ap.add_argument('--n-sim', type=int, default=3, help='clients simulated in the measured round')
    ap.add_argument('--trials', type=int, default=200)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--deviations', nargs='*', default=None)
    ap.add_argument('--warmup', action='store_true',
                    help='E1/E2: run one untimed warm-up round first instead of discarding the first timed round')
    ap.add_argument('--out', default=os.path.join('results', 'rerun'))
    args = ap.parse_args(argv)
    if args.exp == 'selftest':
        sys.exit(0 if selftest() else 1)
    os.makedirs(args.out, exist_ok=True)
    info = sysinfo()
    if args.exp == 'sysinfo':
        print(json.dumps(info, indent=1))
        with open(os.path.join(args.out, 'sysinfo.json'), 'w') as f:
            json.dump(info, f, indent=1)
        return
    # 46,826 and 122,890 are the parameter counts of the Fashion-MNIST and CIFAR-10 CNNs of fl_utility
    defaults = dict(e1=[1970, 46826, 122890, 1000000], e2=[46826], e4=[1970])
    args.d = args.d or defaults[args.exp]
    t0 = time.time()
    res = dict(e1=e1, e2=e2, e4=e4)[args.exp](args)
    out = dict(sysinfo=info, args={k: v for k, v in vars(args).items()}, seconds=time.time() - t0, results=res)
    fn = os.path.join(args.out, args.exp + '.json')
    with open(fn, 'w') as f:
        json.dump(out, f, indent=1, default=str)
    print('wrote', fn)


if __name__ == '__main__':
    main()
