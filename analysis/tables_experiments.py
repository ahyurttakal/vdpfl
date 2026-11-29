"""Tables 7-11 and the numbers of Section 7 from the raw experiment records.

    python -m analysis.tables_experiments                          # published records, checked against the paper
    python -m analysis.tables_experiments --results results/rerun  # your own run, written to output/rerun/ (no check)

Reads e1.json, e2.json, e4.json, e5_fmnist.json, e5_cifar10.json, e5_noise_check.json written by
vdpfl.experiments and vdpfl.fl_utility; missing records are skipped.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from . import common as cm
from . import paper_values as pv
from .report import OUT, ROOT, Checker, finish, write_json, write_table

PAPER_RESULTS = os.path.join(ROOT, 'results', 'paper')

DEV_ROWS = [
    ('honest', 'Honest client', '$\\le 10^{-8} + 0.0099^\\ast$', 'le', 1e-8 + 0.0099),
    ('dense_nu2', 'Dense update, $\\nu = 2$', '$\\ge 0.994$', 'ge', 0.994),
    ('dense_nu1.5', 'Dense update, $\\nu = 1.5$', '0.771 ($\\chi^2$, dense)', 'eq', 0.771),
    ('sparse_tight', '1-sparse update, $\\nu = 0.99\\sqrt{\\lambda}$', '$\\le 1/2$ (\\cref{thm:proj}(c))', 'le', 0.5),
    ('field', 'Field-element update $2^{-1}(e_1+e_2)$', '$\\ge 1 - 2^{-128}$', 'ge', 1.0),
    ('zero_cand', 'One zeroed candidate ($b=1$)', '0.875', 'eq', 0.875),
    ('cancel_cand', 'Cancelling candidate ($b=1$)', '$\\ge 0.9998$ (audit, then noise check)', 'ge', 0.9998),
    ('cancel_dir', 'Candidate cancelling along one direction ($b=1$)', '0.875', 'eq', 0.875),
    ('two_incons', 'Two inconsistent candidates ($b=2$)', '1', 'eq', 1.0),
    ('scaled_cand', 'One candidate scaled by $10^3$', '1 (audit or noise check)', 'eq', 1.0),
    ('seed_swap1', 'Seed changed after beacon ($b = 1$)', '0.875', 'eq', 0.875),
    ('seed_swap2', 'Seeds changed after beacon ($b = 2$)', '1', 'eq', 1.0),
    ('subst_v', 'Substituted masked vector', '$\\ge 1 - Q\\,2^{-128}$', 'ge', 1.0),
    ('wrong_selfmask', 'Wrong self-mask seed revealed', '1', 'eq', 1.0),
    ('double_reg', 'Second registration in a round', '1', 'eq', 1.0),
]
OVERHEAD_ROWS = [((1, 0), 'No audit ($M=1$, $A=0$)'), ((8, 4), '$M=8$, $A=4$'), ((8, 7), '$M=8$, $A=7$'),
                 ((16, 15), '$M=16$, $A=15$')]
UTILITY_COLS = ['nonprivate', 'clip', 'ldp', 'ddg', 'ours', 'drop_half']
DATASETS = [('fmnist', 'Fashion-MNIST'), ('cifar10', 'CIFAR-10')]
OTHER_SYSTEMS = pv.COMPARE[:4]   # values reported in the papers of RiseFL, RoFL, ACORN and VeriDP


def _pct(x):
    return None if x is None else 100 * x


def load(results, name):
    fn = os.path.join(results, name)
    if not os.path.exists(fn):
        print('(skipped: %s not found)' % fn)
        return None
    with open(fn) as f:
        return json.load(f)


def timed(rec):
    """Rounds that enter the timings: the first round of a run includes one-time initialisation
    (library loading, OpenMP thread start-up) and is dropped unless the run did an untimed warm-up."""
    res = rec['results']
    return res if rec.get('args', {}).get('warmup') else res[1:]


def stage_costs(r):
    """Per-submission client and verifier cost of one measured round (Section 7.1)."""
    n = r.get('n', 100)
    c, v = r['client'], r['verifier']
    peers = max(1, r.get('npeers', 2))
    pw = c['pairwise_masks'] * (n - 1) / peers          # pairwise-mask expansion scaled to n - 1 peers
    row = dict(pw=pw, commit=c['commit_update_masks'] + pw, cand=c['candidates'], np=c['norm_prove'],
               nv=v['norm_verify'], ao=c['audit_open'], av=v['audit_verify'], bp=c['binding_prove'],
               bv=v['binding_verify'], um=v['unmask_verify'] + v['mask_share'], dec=v['decode'],
               cand_mib=r['bytes'].get('candidates', 0) / 2 ** 20)
    row['ct'] = row['commit'] + row['cand'] + row['np'] + row['ao'] + row['bp']
    row['vt'] = row['dec'] + row['nv'] + row['av'] + row['bv'] + row['um']
    row['mib'] = (sum(r['bytes'].values()) + 32 * (n - 1)) / 2 ** 20   # + one public key per peer
    return row


def mean_rows(rows):
    agg = {k: float(np.mean([q[k] for q in rows])) for k in rows[0]}
    agg['rounds'] = len(rows)
    return agg


def table7(e1, ck, check):
    by_d = {}
    for r in timed(e1):
        by_d.setdefault(r['d'], []).append(stage_costs(r))
    agg = {d: mean_rows(rows) for d, rows in sorted(by_d.items())}
    refs = {int(row[0].replace(',', '')): row for row in pv.COST}
    out = []
    for d, a in agg.items():
        ref = refs.get(d, ['1,970', '0.00', '0.00', '0.00 / 0.00', '0.000 / 0.00', '0.00 / 0.00', '0.00', '0.00',
                           '0.00', '0.00'])
        w = 'd=%d' % d
        cells = [(d, ref[0]), (a['commit'], ref[1]), (a['cand'], ref[2]), ((a['np'], a['nv']), ref[3]),
                 ((a['ao'], a['av']), ref[4]), ((a['bp'], a['bv']), ref[5]), (a['um'], ref[6]), (a['ct'], ref[7]),
                 (a['vt'], ref[8]), (a['mib'], ref[9])]
        out.append([ck.cell(x, rf, w + ' col %d' % i) if check else Checker('').cell(x, rf)
                    for i, (x, rf) in enumerate(cells)])
    text = {}
    ds = sorted(agg)
    if len(ds) >= 2:
        text['exp_client'] = float(np.polyfit(np.log(ds), np.log([agg[d]['ct'] for d in ds]), 1)[0])
        text['exp_verifier'] = float(np.polyfit(np.log(ds), np.log([agg[d]['vt'] for d in ds]), 1)[0])
    dmax = ds[-1]
    a = agg[dmax]
    text.update(d_max=dmax, pw_share=a['pw'] / a['ct'], cand_share=a['cand'] / a['ct'], av_share=a['av'] / a['vt'],
                cand_payload_share=a['cand_mib'] / a['mib'], np_share=a['np'] / a['ct'], client=a['ct'],
                # Sec. 8: hashes of the candidate commitment vectors plus the retained vector only
                elements_per_coord_hashed=((a['mib'] - a['cand_mib']) * 2 ** 20 + 32 * dmax) / (32 * dmax),
                verifier=a['vt'], payload=a['mib'], rounds={str(d): agg[d]['rounds'] for d in ds})
    if 46826 in agg and dmax != 46826:
        lr = math.log(dmax / 46826)
        text['slope_cand_46826'] = math.log(a['cand'] / agg[46826]['cand']) / lr
        text['slope_av_46826'] = math.log(a['av'] / agg[46826]['av']) / lr
    if check:
        ck.value(text.get('exp_client'), '0.75', 'Sec. 7.2: client exponent')
        ck.value(text.get('exp_verifier'), '0.71', 'Sec. 7.2: verifier exponent')
        ck.value(_pct(text.get('pw_share')), '42', 'Sec. 7.2: pairwise masks, % of client time')
        ck.value(_pct(text.get('cand_share')), '42', 'Sec. 7.2: candidates, % of client time')
        ck.value(_pct(text.get('av_share')), '73', 'Sec. 7.2: regenerating candidates, % of verifier time')
        ck.value(_pct(text.get('cand_payload_share')), '66', 'Sec. 7.2: candidate commitments, % of payload')
        ck.value(_pct(text.get('np_share')), '1', 'Sec. 7.2: norm proofs, % of client time')
        ck.value(text.get('elements_per_coord_hashed'), '5', 'Sec. 8: about five group elements per coordinate')
        ck.condition(abs(text.get('cand_payload_share', 0) - 2 / 3) < 0.01, 'Sec. 8: candidate commitments, two thirds of payload')
        ck.condition(0.9 <= text.get('slope_cand_46826', 0) <= 1.1 and 0.9 <= text.get('slope_av_46826', 0) <= 1.1,
                     'Sec. 7.2: candidates and audit verification grow almost linearly above d = 46,826')
        ck.value(text.get('client'), '42.6', 'abstract: client time at d = 1e6')
        ck.value(text.get('verifier'), '21.4', 'abstract: verifier time at d = 1e6')
        ck.value(text.get('payload'), '368', 'Sec. 1: MiB of communication at d = 1e6')
        ck.condition(text.get('rounds') == {'1970': 2, '46826': 3, '122890': 3, '1000000': 3},
                     'Sec. 7.1: three rounds per configuration, two for the first')
    return out, agg, text


def table8(e2, agg7, ck, check):
    cfg = {}
    for r in timed(e2):
        cfg.setdefault((r['M'], r['A']), []).append(stage_costs(r))
    d2 = e2['results'][0]['d']
    n, f, R = 100, 10, 500
    out, means = [], {}
    for ((M, A), label), ref in zip(OVERHEAD_ROWS, pv.OVERHEAD):
        if (M, A) == (1, 0):
            dm = (cm.d_no_audit(n, f, R), cm.d_no_audit(n, f, R))
        else:
            dm = (cm.d_max_nonsharing(n, f, M, A), cm.d_max_sharing(n, f, M, A, R))
        if (M, A) not in cfg:
            out.append([label, 'n/a', 'n/a', 'n/a', Checker('').cell(dm, ref[4])])
            continue
        a = mean_rows(cfg[(M, A)])
        means[(M, A)] = a
        w = '(M,A)=(%d,%d)' % (M, A)
        c = ck if check else Checker('')
        out.append([c.cell(label, ref[0], w), c.cell(a['ct'], ref[1], w + ' client'),
                    c.cell(a['vt'], ref[2], w + ' verifier'), c.cell(a['mib'], ref[3], w + ' payload'),
                    c.cell(dm, ref[4], w + ' D_max')])
    text = dict(d=d2, rounds={'%d,%d' % k: v['rounds'] for k, v in means.items()})
    if (1, 0) in means and (8, 7) in means:
        b0, b1 = means[(1, 0)], means[(8, 7)]
        text.update(client_ratio=b1['ct'] / b0['ct'], verifier_ratio=b1['vt'] / b0['vt'],
                    payload_ratio=b1['mib'] / b0['mib'])
        if d2 in agg7:
            a7 = agg7[d2]
            text['max_rel_diff_to_table7'] = max(abs(b1[k] - a7[k]) / a7[k] for k in ('ct', 'vt', 'mib'))
    if check:
        ck.condition(d2 == 46826, 'Sec. 7.3: d = 46,826')
        ck.value(text.get('client_ratio'), '1.4', 'Sec. 7.3: client time ratio')
        ck.value(text.get('verifier_ratio'), '3.0', 'Sec. 7.3: verifier time ratio')
        ck.value(text.get('payload_ratio'), '2.4', 'Sec. 7.3: payload ratio')
        ck.value(_pct(text.get('max_rel_diff_to_table7')), '15', 'Sec. 7.3: differs from Table 7 by up to 15%')
        ck.value(cm.d_max_nonsharing(n, f, 8, 7), '0.21', 'Sec. 7.3: 0.21 rounds')
        ck.value(cm.d_no_audit(n, f, R), '55.6', 'Sec. 7.3: instead of 55.6')
        ck.condition(text['rounds'] == {'1,0': 2, '8,4': 3, '8,7': 3, '16,15': 3},
                     'Sec. 7.1: three rounds per configuration, two for the first')
    return out, text


def table9(text7, threads, ck, check):
    ref = pv.COMPARE[4]
    cell = '%s\\,s (%d threads)' % (Checker('').cell(text7['client'], '42.6'), threads)
    e = round(math.log10(text7['d_max']))
    dcell = ('$10^%d$' % e if e < 10 else '$10^{%d}$' % e) if 10 ** e == text7['d_max'] else '{:,}'.format(text7['d_max'])
    row = ['This work', 'Update norm ($L_2$, probabilistic) and noise', dcell, cell, 'Measured']
    if check:
        row = [ck.cell(c, rf, 'Table 9 this work') for c, rf in zip(row, ref)]
    return [list(r) for r in OTHER_SYSTEMS] + [row]


def table10(e4, ck, check):
    res = e4['results']['results']
    out, bad = [], []
    for (key, label, pred, kind, val), ref in zip(DEV_ROWS, pv.ATTACKS):
        if key not in res:
            continue
        r = res[key]
        c = ck if check else Checker('')
        out.append([c.cell(label, ref[0], key), c.cell(str(r['trials']), ref[1], key + ' trials'),
                    c.cell(str(r['rejected']), ref[2], key + ' rejected'),
                    c.cell((r['rate'], r['lo'], r['hi']), ref[3], key + ' rate'), c.cell(pred, ref[4], key)])
        consistent = {'le': r['lo'] <= val, 'ge': r['hi'] >= val, 'eq': r['lo'] <= val <= r['hi']}[kind]
        if not consistent:
            bad.append(key + ' (rate inconsistent with prediction)')
        if r.get('wrong_client'):
            bad.append(key + ' (an honest client was blamed)')
    honest_ok = res.get('honest', {}).get('rejected', 1) == 0
    if check:
        ck.condition(e4['results']['d'] == 1970, 'Table 10: d = 1,970')
        ck.condition(not bad, 'Sec. 7.5: every rate consistent at 95%%, every rejection attributed: %s' % bad)
        ck.condition(honest_ok, 'Sec. 7.5: no honest client rejected')
    return out, dict(d=e4['results']['d'], inconsistent=bad, honest_rejected=not honest_ok)


def table11(e5, nc, ck, check):
    out, text = [], {}
    known = dict(zip([d for d, _ in DATASETS], (pv.UTILITY[:3], pv.UTILITY[3:])))
    names = dict(DATASETS)
    for ds, rec in e5.items():
        if not rec:
            continue
        name = names.get(ds, ds)
        ref_rows = known.get(ds, [[name] + r[1:] for r in pv.UTILITY[:3]])
        tab = {}
        for r in rec['rows']:
            tab.setdefault((r['method'], r['eps']), []).append(100 * r['acc'])

        def ms(m, e):
            xs = tab.get((m, e))
            if not xs:
                return None
            return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)
        eps_list = sorted({e for (_, e) in tab if e is not None})
        for eps in eps_list:
            ref = ref_rows[[2.0, 4.0, 8.0].index(eps)] if eps in (2.0, 4.0, 8.0) else ref_rows[0]
            vals = [ms('nonprivate', None), ms('clip', None)] + [ms(m, eps) for m in UTILITY_COLS[2:]]
            c = ck if check else Checker('')
            out.append([c.cell(name, ref[0], ds), c.cell('%g' % eps, ref[1], ds)] +
                       [c.cell(v, rf, '%s eps=%g %s' % (ds, eps, m)) if v else 'n/a'
                        for v, rf, m in zip(vals, ref[2:], UTILITY_COLS)])

        def mean(m, e):
            xs = tab.get((m, e))
            return float(np.mean(xs)) if xs else None

        def diff(a, b):
            return None if a is None or b is None else a - b
        gaps = [abs(g) for g in (diff(mean('ours', e), mean('ddg', e)) for e in eps_list) if g is not None]
        t = dict(d=rec['d'], n=rec['args']['n'], rounds=rec['args']['rounds'], seeds=rec['args']['seeds'],
                 gap_ours_ddg=max(gaps) if gaps else None,
                 gain_drop_half_eps2=diff(mean('drop_half', 2.0), mean('ours', 2.0)),
                 ours_eps4=mean('ours', 4.0), nonprivate=mean('nonprivate', None),
                 hyper={k: rec['args'][k] for k in ('client_lr', 'clip', 'server_lr', 'momentum', 'alpha',
                                                    'local_epochs', 'delta')},
                 provenance=rec.get('provenance'))
        text[ds] = t
    if nc:
        text['noise_check'] = dict(n=nc[0]['n'], d=nc[0]['d'], samples=nc[0]['samples'],
                                   min_ks_p=min(r['ks_p'] for r in nc),
                                   max_var_diff=max(abs(r['var_ratio_exact'] - r['var_ratio_gauss']) for r in nc))
    if check and not ('fmnist' in text and 'cifar10' in text and 'noise_check' in text):
        ck.condition(False, 'Table 11: e5_fmnist.json, e5_cifar10.json and e5_noise_check.json are required')
    elif check:
        fm, cf = text['fmnist'], text['cifar10']
        ck.condition(fm['d'] == 46826 and cf['d'] == 122890, 'Sec. 7.6: 46,826 and 122,890 parameters')
        ck.condition(fm['n'] == cf['n'] == 1000 and fm['rounds'] == cf['rounds'] == 50 and fm['seeds'] == 3,
                     'Sec. 7.6: 1,000 clients, R = 50, 3 seeds')
        ck.condition(fm['hyper'] == cf['hyper'] == dict(client_lr=0.05, clip=0.5, server_lr=1.0, momentum=0.9,
                                                        alpha=1.0, local_epochs=1, delta=4e-6),
                     'Sec. 7.6: hyperparameters')
        ck.value(fm['gap_ours_ddg'], '0.4', 'Sec. 7.6: Fashion-MNIST within 0.4 points')
        ck.value(fm['gain_drop_half_eps2'], '3.8', 'Sec. 7.6: Fashion-MNIST gain 3.8')
        ck.value(cf['gap_ours_ddg'], '0.8', 'Sec. 7.6: CIFAR-10 within 0.8 points')
        ck.value(cf['gain_drop_half_eps2'], '7.9', 'Sec. 7.6: CIFAR-10 gain 7.9')
        ck.condition(max(fm['gap_ours_ddg'], cf['gap_ours_ddg']) < 0.85, 'abstract: within 0.8 points')
        ck.value(fm['ours_eps4'], '78.4', 'Sec. 1: Fashion-MNIST at eps=4')
        ck.value(fm['nonprivate'], '85.1', 'Sec. 1: Fashion-MNIST non-private')
        ck.value(cf['ours_eps4'], '36.2', 'Sec. 1: CIFAR-10 at eps=4')
        ck.value(cf['nonprivate'], '55.6', 'Sec. 1: CIFAR-10 non-private')
        q = text['noise_check']
        ck.condition(q['n'] == 1000 and q['d'] == 46826 and q['samples'] == 234130,
                     'Sec. 7.6: 1,000 shares, d = 46,826, 234,130 coordinates')
        ck.condition(q['min_ks_p'] >= 0.14, 'Sec. 7.6: KS p >= 0.14')
        ck.value(100 * q['max_var_diff'], '0.6', 'Sec. 7.6: variances within 0.6%')
    return out, text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', default=PAPER_RESULTS, help='directory with the JSON records')
    ap.add_argument('--out', default=None, help='output directory (default: output/ for the published '
                                                'records, output/rerun/ otherwise)')
    ap.add_argument('--check', dest='check', action='store_true', default=None,
                    help='compare with the paper (default only for results/paper)')
    ap.add_argument('--no-check', dest='check', action='store_false')
    args = ap.parse_args(argv)
    paper = os.path.abspath(args.results) == os.path.abspath(PAPER_RESULTS)
    check = paper if args.check is None else args.check
    from . import report
    base = args.out or (OUT if paper else os.path.join(OUT, 'rerun'))
    report.TABLE_DIR, report.DATA_DIR = os.path.join(base, 'tables'), os.path.join(base, 'data')
    ck = Checker('Tables 7-11 and Section 7')
    e1, e2, e4 = load(args.results, 'e1.json'), load(args.results, 'e2.json'), load(args.results, 'e4.json')
    e5 = {ds: load(args.results, 'e5_%s.json' % ds) for ds, _ in DATASETS}
    for fn in sorted(os.listdir(args.results)):      # further datasets of a rerun (e.g. e5_synthetic.json)
        ds = fn[3:-5]
        if fn.startswith('e5_') and fn.endswith('.json') and ds not in e5 and ds != 'noise_check':
            e5[ds] = load(args.results, fn)
    nc = load(args.results, 'e5_noise_check.json')
    summary = {}
    agg7, text7 = {}, None
    if e1:
        info = e1.get('sysinfo', {})
        summary['hardware'] = info
        print('Hardware: %s, %s threads, %s GiB RAM, %s' % (info.get('cpu'), info.get('omp_threads'),
                                                           info.get('ram_gib'), info.get('platform')))
        if check:
            ck.condition('7955WX' in info.get('cpu', '') and info.get('omp_threads') == 16 and
                         round(info.get('ram_gib', 0)) == 125 and 'Linux-6.8' in info.get('platform', ''),
                         'Sec. 7.1: Threadripper PRO 7955WX, 16 threads, 125 GiB, Linux 6.8')
        rows, agg7, text7 = table7(e1, ck, check)
        summary['table7'] = dict(text=text7, mean={str(d): a for d, a in agg7.items()})
        print(write_table('table7_cost', ['d', 'Update and mask commit.', 'Candidate gen. + commit.',
                                          'Norm proofs (prove / verify)', 'Audit (open / verify)',
                                          'Binding (prove / verify)', 'Unmask (verify)', 'Client total',
                                          'Verifier total', 'Payload (MiB)'], rows, None,
                          'Table 7. Per-submission cost (s, MiB)'))
        print(json.dumps({k: v for k, v in text7.items() if k != 'rounds'}, indent=None))
        rows9 = table9(text7, info.get('omp_threads', 1), ck, check)
        print(write_table('table9_compare', ['System', 'Verifies', 'd', 'Client time', 'Source'], rows9, None,
                          'Table 9. Client cost reported by related systems and measured for this work'))
    if e2:
        rows, text8 = table8(e2, agg7, ck, check)
        summary['table8'] = text8
        print(write_table('table8_overhead', ['Configuration', 'Client time', 'Verifier time', 'Payload',
                                              'D_max non-sharing / sharing'], rows, None,
                          'Table 8. Overhead of the noise audit at d = %d' % text8['d']))
        print(json.dumps({k: v for k, v in text8.items() if k != 'rounds'}))
    if e4:
        rows, text10 = table10(e4, ck, check)
        summary['table10'] = text10
        print(write_table('table10_attacks', ['Deviation', 'Trials', 'Rejected', 'Measured rate (95% CI)',
                                              'Predicted rejection'], rows, None,
                          'Table 10. End-to-end attack trials (d = %d)' % text10['d']))
        print('inconsistent with prediction or wrongly attributed:', text10['inconsistent'] or 'none')
    if any(e5.values()):
        rows, text11 = table11(e5, nc, ck, check)
        summary['table11'] = text11
        print(write_table('table11_utility', ['Dataset', 'eps', 'Non-private', 'Clipping only', 'Local DP',
                                              'DDG, unverified', 'This work', 'Unverified, f=n/2 drop noise'],
                          rows, None, 'Table 11. Test accuracy (%%) after R = %s rounds, mean ± SD over seeds'
                          % '/'.join(sorted({str(v['rounds']) for k, v in text11.items() if k != 'noise_check'}))))
        for k, v in text11.items():
            print(k, json.dumps(v))
    write_json('section7_numbers', summary)
    if not check:
        print('(no comparison with the paper; pass --check to compare)')
        return 0
    return finish(ck, True)


if __name__ == '__main__':
    sys.exit(main())
