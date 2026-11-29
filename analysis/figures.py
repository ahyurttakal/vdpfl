"""Figures 1-3 of the paper.

    python -m analysis.figures            (needs output/data/mc_soundness.json from analysis.projection_mc)

Writes figures/fig1_protocol.pdf, fig2_projection.pdf, fig3_audit.pdf and PNG copies.
"""
import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from . import common as cm  # noqa: E402
from .report import DATA_DIR, FIG_DIR  # noqa: E402

INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
plt.rcParams.update({'mathtext.fontset': 'dejavusans', 'font.family': 'sans-serif',
                     'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 1.6, 'legend.frameon': False, 'pdf.fonttype': 42})


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name + '.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(os.path.join(FIG_DIR, name + '.png'), dpi=200)
    plt.close(fig)
    print('wrote', os.path.join(FIG_DIR, name + '.pdf'))


def fig1():
    """Message flow of one round (Figure 1)."""
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    xc, xv = 2.0, 8.0
    for x, name in ((xc, r'Client $i$'), (xv, 'Coordinator / verifier')):
        ax.add_patch(FancyBboxPatch((x - 1.3, 9.2), 2.6, 0.6, boxstyle='round,pad=0.02,rounding_size=0.1',
                                    fc='#eef3fb', ec=SER[0], lw=1.0))
        ax.text(x, 9.5, name, ha='center', va='center', fontsize=9, color=INK)
        ax.plot([x, x], [0.3, 9.2], color=GRID, lw=1.0, zorder=0)
    steps = [
        (8.6, 'L', r'0  Setup: cohort and pairwise masks, client commits $K_i$ (pairwise masks) and $S_i$ (self-mask)'),
        (7.75, 'R', r'1  Register: $\mathrm{Com}(x_i)$ and seed digests $H(\mathrm{seed}_1),\dots,H(\mathrm{seed}_M)$'
                    r'  [one session per round]'),
        (6.9, 'L', r'2  Beacon $b$ (unpredictable, issued after all registrations)'),
        (6.05, 'R', r'3  Candidates $\eta_m = \mathrm{DG}(G(\mathrm{seed}_m \Vert b \Vert \mathrm{sid} \Vert m))$'
                    r' and commitments $D_m$'),
        (5.2, 'L', r'4  Challenges: $k$ ternary vectors $s_j$ and an audit set of $A$ indices (one retained)'),
        (4.35, 'R', r'5  Norm proofs for $x_i$ and the noise share, openings of audited candidates'),
        (3.5, 'R', r'6  Masked vector $v_i = x_i + \eta_{\mathrm{ret}} + m_i + p_i$ and binding proof'),
        (2.65, 'L', r'7  Verify. A failed check aborts the round and excludes the client'),
        (1.8, 'R', r'8  If all pass and the product of all $K_i$ is 1: clients reveal self-mask seeds $\omega_i$'),
        (0.95, 'L', r'9  Check $S_i$, remove self-masks, release the noisy aggregate'),
    ]
    for y, dirn, txt in steps:
        a, b = ((xv, y), (xc, y)) if dirn == 'R' else ((xc, y), (xv, y))
        ax.annotate('', xy=a, xytext=b, arrowprops=dict(arrowstyle='->', color=INK2, lw=1.0))
        ax.text(5.0, y + 0.18, txt, ha='center', va='bottom', fontsize=7.6, color=INK)
    fig.tight_layout()
    _save(fig, 'fig1_protocol')


def fig2(data_file):
    """Acceptance probability of the projection test for oversized vectors (Figure 2)."""
    with open(data_file) as f:
        d = json.load(f)
    nus = d['_nus']
    lam = d.get('_settings', {}).get('lam', 2.09)
    kinds = [('dense-sign', 'dense (±1)', 'o'), ('gaussian', 'Gaussian', 's'), ('power-law', 'power-law', '^'),
             ('sparse-10', '10-sparse', 'D'), ('sparse-1', '1-sparse', 'v')]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, k in zip(axs, (16, 64)):
        for (key, lab, mk), c in zip(kinds, SER):
            ax.plot(nus, [r['accept'] for r in d['%d:%s' % (k, key)]], '-', color=c, marker=mk, markersize=4.5,
                    label=lab, zorder=3)
        ax.plot(nus, d['_bound'][str(k)], color=INK, ls='--', lw=1.4, label='Theorem 2(b) bound', zorder=4)
        ax.plot(nus, d['_chi2'][str(k)], color=INK2, ls=':', lw=1.6, label='χ² approximation', zorder=4)
        ax.axvline(math.sqrt(lam), color=GRID, lw=1.0, zorder=1)
        ax.text(math.sqrt(lam) + 0.03, 0.04, '√λ', color=INK2, fontsize=8)
        ax.set_title('k = %d projections, λ = %g' % (k, lam), fontsize=9, color=INK)
        ax.set_xlabel(r'norm ratio $\nu = \|x\|_2 / C_{\mathrm{fp}}$')
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_ylim(-0.02, 1.05)
    axs[0].set_ylabel('acceptance probability')
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    _save(fig, 'fig2_projection')


def fig3_data(n=100, fs=(1, 2, 5, 10, 20, 30, 40, 50)):
    """D_max of Theorem 4 against the fraction of deviating clients (no R cap for sharing coalitions)."""
    out = {'f': list(fs), 'n': n}
    for M, A in ((8, 7), (16, 15)):
        p = cm.p_pass(M, A)
        ns, sh = [], []
        for f in fs:
            N = cm.n_max(f, p)
            ns.append(N / cm.h_min(n, f))
            sh.append(min(cm.w_max(f, p)[0], N * f) / cm.h_min(n, f))
        out['nonsharing_%d_%d' % (M, A)] = ns
        out['sharing_%d_%d' % (M, A)] = sh
    for R in (50, 500):
        out['no_audit_R%d' % R] = [cm.d_no_audit(n, f, R) for f in fs]
    return out


def fig3():
    """Bound D_max on the noise deficit for n = 100 (Figure 3)."""
    d = fig3_data()
    xs = [f / d['n'] for f in d['f']]
    series = [('No audit, R = 500', d['no_audit_R500'], INK2, None, '--'),
              ('No audit, R = 50', d['no_audit_R50'], INK2, None, ':'),
              ('Sharing, M=8, A=7', d['sharing_8_7'], SER[1], 's', '-'),
              ('Sharing, M=16, A=15', d['sharing_16_15'], SER[3], 'D', '-'),
              ('Non-sharing, M=8, A=7', d['nonsharing_8_7'], SER[0], 'o', '-')]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for lab, ys, c, mk, ls in series:
        ax.plot(xs, ys, ls, color=c, marker=mk, markersize=4.5, label=lab, lw=1.6)
    ax.set_yscale('log')
    ax.set_xlabel('fraction of noise-deviating clients f / n')
    ax.set_ylabel(r'extra effective rounds $D_{\max}$')
    ax.grid(axis='y', color=GRID, lw=0.6, which='major')
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=2, columnspacing=0.8)
    ax.set_title(r'$n = 100,\ \delta_a = 10^{-10}$', fontsize=9, color=INK)
    fig.tight_layout()
    _save(fig, 'fig3_audit')
    with open(os.path.join(DATA_DIR, 'fig3_audit.json'), 'w') as f:
        json.dump(d, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--soundness', default=os.path.join(DATA_DIR, 'mc_soundness.json'),
                    help='Monte Carlo data of Figure 2 (default: output/data/mc_soundness.json)')
    args = ap.parse_args(argv)
    os.makedirs(DATA_DIR, exist_ok=True)
    fig1()
    if not os.path.exists(args.soundness):
        print('missing %s: run "python -m analysis.projection_mc" first, or pass '
              '--soundness results/paper/mc_soundness_ternary.json' % args.soundness)
        return 1
    fig2(args.soundness)
    fig3()
    return 0


if __name__ == '__main__':
    sys.exit(main())
