# Raw records of the published results

| File | Produced by | Used for |
|---|---|---|
| `sysinfo.json` | `python -m vdpfl.experiments sysinfo` | hardware of Section 7.1 |
| `e1.json` | `python -m vdpfl.experiments e1 --d 1970 46826 122890 1000000 --reps 3` | Table 7, Table 9 (this work), Section 7.2 |
| `e2.json` | `python -m vdpfl.experiments e2 --d 46826 --reps 3` | Table 8, Section 7.3 |
| `e4.json` | `python -m vdpfl.experiments e4 --d 1970 --trials 1000 --workers 15` | Table 10, Section 7.5 |
| `e5_fmnist.json`, `e5_cifar10.json` | `python -m vdpfl.fl_utility --dataset {fmnist,cifar10} --device cuda` | Table 11, Section 7.6 (see the `provenance` field) |
| `e5_noise_check.json` | `python -m vdpfl.fl_utility --validate-noise` | Section 7.6 (KS test, variances) |
| `mc_completeness_ternary.json`, `mc_soundness_ternary.json` | `python -m analysis.projection_mc` | Table 5, Figure 2 (reproduced bit for bit) |
| `audit_sim.json` | `python -m analysis.table6_audit_sim` | Table 6 (reproduced bit for bit) |

E1 and E2 were run without `--warmup`: the first round of each run is discarded (Section 7.1).
Every record carries the command-line arguments it was produced with (`args`).
These files are the inputs of `python -m analysis.tables_experiments`; do not edit them.
