"""Run every analysis script and print one summary.

    python -m analysis            # everything, about 6 minutes on one core
    python -m analysis --fast     # Table 5 and Figure 2 from the published Monte Carlo records (about 1 minute)
"""
import argparse
import os
import sys
import time

from . import (figures, inline_numbers, projection_mc, prop8_cross_round, table2_slack, table3_audit,
               table4_example, table6_audit_sim, tables_experiments)
from .report import ROOT

PAPER = os.path.join(ROOT, 'results', 'paper')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fast', action='store_true', help='skip the projection Monte Carlo (about 4 minutes)')
    args = ap.parse_args(argv)
    steps = [('Table 2', table2_slack.main, []), ('Table 3', table3_audit.main, []),
             ('Table 4', table4_example.main, []), ('Sections 3-5 text', inline_numbers.main, []),
             ('Proposition 8', prop8_cross_round.main, []), ('Table 6', table6_audit_sim.main, []),
             ('Table 5, Figure 2 data', projection_mc.main, ['--from-records', PAPER] if args.fast else []),
             ('Figures 1-3', figures.main,
              ['--soundness', os.path.join(PAPER, 'mc_soundness_ternary.json')] if args.fast else []),
             ('Tables 7-11', tables_experiments.main, [])]
    status = []
    for name, fn, a in steps:
        t0 = time.time()
        print('\n' + '=' * 78 + '\n' + name + '\n' + '=' * 78)
        rc = fn(a)
        status.append((name, rc, time.time() - t0))
    print('\n' + '=' * 78)
    for name, rc, dt in status:
        print('%-26s %-6s %6.1fs' % (name, 'OK' if rc == 0 else 'FAILED', dt))
    bad = [s for s in status if s[1] != 0]
    print('ALL RESULTS REPRODUCED' if not bad else '%d STEP(S) FAILED' % len(bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
