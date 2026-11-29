**Table 10. End-to-end attack trials (d = 1970)**

| Deviation | Trials | Rejected | Measured rate (95% CI) | Predicted rejection |
|---|---|---|---|---|
| Honest client | 1000 | 0 | 0.000 [0.000, 0.004] | ≤ 10^{-8} + 0.0099^ast |
| Dense update, nu = 2 | 1000 | 1000 | 1.000 [0.996, 1.000] | ≥ 0.994 |
| Dense update, nu = 1.5 | 1000 | 770 | 0.770 [0.743, 0.795] | 0.771 (chi^2, dense) |
| 1-sparse update, nu = 0.99sqrt{lambda} | 1000 | 362 | 0.362 [0.333, 0.392] | ≤ 1/2 (Thm. 2(c)) |
| Field-element update 2^{-1}(e_1+e_2) | 1000 | 1000 | 1.000 [0.996, 1.000] | ≥ 1 - 2^{-128} |
| One zeroed candidate (b=1) | 1000 | 875 | 0.875 [0.853, 0.894] | 0.875 |
| Cancelling candidate (b=1) | 1000 | 1000 | 1.000 [0.996, 1.000] | ≥ 0.9998 (audit, then noise check) |
| Candidate cancelling along one direction (b=1) | 1000 | 874 | 0.874 [0.852, 0.893] | 0.875 |
| Two inconsistent candidates (b=2) | 1000 | 1000 | 1.000 [0.996, 1.000] | 1 |
| One candidate scaled by 10^3 | 1000 | 1000 | 1.000 [0.996, 1.000] | 1 (audit or noise check) |
| Seed changed after beacon (b = 1) | 1000 | 871 | 0.871 [0.849, 0.890] | 0.875 |
| Seeds changed after beacon (b = 2) | 1000 | 1000 | 1.000 [0.996, 1.000] | 1 |
| Substituted masked vector | 1000 | 1000 | 1.000 [0.996, 1.000] | ≥ 1 - Q 2^{-128} |
| Wrong self-mask seed revealed | 1000 | 1000 | 1.000 [0.996, 1.000] | 1 |
| Second registration in a round | 1000 | 1000 | 1.000 [0.996, 1.000] | 1 |
