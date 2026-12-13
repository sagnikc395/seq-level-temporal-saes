# #15 context correction on pile-10k: result

Descriptive throughout (the frozen amendment, [AMENDMENT_FROZEN.md](AMENDMENT_FROZEN.md), sha256
14024c9785d9c455e39ae1bb1c964f982b8a8e04468c68676530a341168ce9ad): values and 95% intervals, no presence or absence call at any lag, and it
decides none of H1 to H4. Values are the percent of the SAE's error removed. COOK jobs 10590 (non-deduped, 2 h 00) and 10591 (deduped, 2 h 17).

## Known-answer gate (defined on the non-deduped model): PASS

| | non-deduped | deduped, beside it |
|---|---|---|
| diagonal, lag 1 (below 1%, interval above 0) | +0.683 [+0.551, +0.803] | +0.630 [+0.496, +0.749] |
| diagonal, shuffled past, lag 1 | -0.233 [-0.295, -0.184] | -0.189 [-0.225, -0.158] |
| diagonal - shuffled past, lag 1 (above 0) | +0.916 [+0.773, +1.048] | +0.819 [+0.682, +0.942] |
| diagonal, lag 32 (below lag 1) | +0.072 [-0.004, +0.144] | +0.072 [+0.004, +0.139] |

The shuffled past is further than 0.1% from zero, so the amendment compares `diagonal - shuffled past` with the paper's 0.89%: 0.916% (non-deduped)
and 0.819% (deduped, the model the paper uses).

## Main comparison and secondaries

### Non-deduped

| lag | weights each | pairs - diagonal_top (main) | diagonal+pairs - diagonal+symmetric | pairs - random_pairs | pairs | diagonal_top |
|---|---|---|---|---|---|---|
| 1 | 5849 | -0.728 [-0.802, -0.655] | +0.109 [+0.066, +0.161] | +0.185 [+0.165, +0.206] | +0.115 [+0.097, +0.134] | +0.844 [+0.764, +0.921] |
| 2 | 5208 | -0.536 [-0.603, -0.463] | +0.064 [+0.039, +0.091] | +0.151 [+0.132, +0.169] | +0.099 [+0.080, +0.117] | +0.635 [+0.552, +0.710] |
| 4 | 680 | -0.269 [-0.316, -0.224] | +0.027 [+0.019, +0.035] | +0.049 [+0.040, +0.058] | +0.041 [+0.033, +0.050] | +0.311 [+0.262, +0.360] |
| 8 | 78 | -0.050 [-0.064, -0.036] | +0.004 [+0.001, +0.008] | +0.010 [+0.007, +0.014] | +0.010 [+0.007, +0.013] | +0.060 [+0.046, +0.075] |

### Deduped

| lag | weights each | pairs - diagonal_top (main) | diagonal+pairs - diagonal+symmetric | pairs - random_pairs | pairs | diagonal_top |
|---|---|---|---|---|---|---|
| 1 | 6005 | -0.697 [-0.770, -0.622] | +0.083 [+0.048, +0.120] | +0.146 [+0.128, +0.164] | +0.085 [+0.065, +0.104] | +0.781 [+0.701, +0.861] |
| 2 | 5906 | -0.558 [-0.626, -0.491] | +0.031 [+0.004, +0.056] | +0.137 [+0.113, +0.160] | +0.072 [+0.045, +0.098] | +0.631 [+0.558, +0.704] |
| 4 | 861 | -0.308 [-0.361, -0.258] | +0.035 [+0.027, +0.043] | +0.059 [+0.051, +0.067] | +0.051 [+0.043, +0.059] | +0.359 [+0.306, +0.414] |
| 8 | 128 | -0.117 [-0.141, -0.089] | +0.016 [+0.011, +0.020] | +0.020 [+0.015, +0.024] | +0.018 [+0.013, +0.022] | +0.135 [+0.108, +0.159] |

## Same-feature correction by lag (`diagonal - shuffled past`)

| lag | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| nd | 0.916 | 0.702 | 0.488 | 0.418 | 0.377 | 0.274 |
| dd | 0.819 | 0.649 | 0.478 | 0.406 | 0.285 | 0.253 |

## Read with these

- The number of selected pairs, and so of weights in each arm, falls with lag (about 5,900 at lag 1, about 100 at lag 8).
- **Drift from the training data.** The SAE's unexplained variance on these documents is 0.126 (non-deduped) and 0.112 (deduped), against 0.115 and 0.105
  from the stored FVE. These are document starts with no packing. Not a fault.
- **One unstable control row.** Deduped, lag 2, `pairs, shuffled past` is -0.718 [-1.136, -0.358], so `pairs - shuffled past` there is +0.790 [+0.426, +1.215]
  while `pairs` is +0.072; the same row in the non-deduped run is +0.206. It is in no reported comparison and not in the gate. Not rerun.
- The CSVs record git_sha b9d67c5, but that copy also carried the `X_NORM_TOL` hunk of `cook_baseline.patch` in `data/activations.py`. The two frozen
  measure files are untouched.
- One linear fit per lag on 200 documents, evaluated on 100, on one SAE per model. A small number for the pairs is not evidence that no model could use order.

CSV sha256: non-deduped ce1334dba02a69b073eeb1f89f29ad52a871e575ca32c768e876225b69133dfa, deduped 41fddc55844d657eaef25a90ac2cda3bc4772fa564bc6087778dea2319bddd46.

Rows are in `results/stage1/context_correction.csv`. Launcher and input script: `ctx15.sbatch`, `extract_pile10k.py`; dated log: `RUNLOG.md`.
The first version of the input script loaded pile-10k with `datasets`, which cannot do so offline; jobs 10588 and 10589 failed there, before any value.
