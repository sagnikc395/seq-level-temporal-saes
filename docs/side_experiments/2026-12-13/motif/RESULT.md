# Positive control, planted 4-step motifs: result (job 10784, 2026-12-13). Rule: RULE.md (frozen before the run).

**Verdict: Conv does NOT learn the motifs** (mean best |cos| >= 0.90 missed in every seed, both arms). Seeds 0, 1, 2:

| check | causal Conv | non-causal Conv | BatchTopK | reading |
|---|---|---|---|---|
| motif |cos| | .31 .30 .40 | .70 .22 .61 | - | fail |
| motifs matched exactly (>= .99), of 10 | 2 3 4 | 7 2 6 | - | |
| FVE, motif data, 0.5 codes | .71 .78 .75 | .88 .75 .85 | .34 .34 .34 | "uses them" passes (+.36 to +.53) |
| FVE, loose data, 0.5 codes | .25 .25 .25 | .25 .25 .25 | .34 .34 .33 | Conv below (-.08 to -.09) |
| FVE at 2 codes (same writes), motif data | | | .98 .98 .95 | Conv below |

Gate passed (BatchTopK at 2 codes .951-.976 on both data sets). Measured codes on target, except BatchTopK-2 on loose data seed 2 (2.34).
The prediction of a same-writes tie was wrong.

**Reading (descriptive).** Scores split: a motif is matched almost exactly or not at all (~.003), except causal seed 0 (.82, .30) and
non-causal seed 1 (.20). So the implementation can learn full 4-step kernels, but training leaves half to two-thirds of them uncovered, with
every atom live. Consequences: the Pythia slot collapse (~1.4 slots) is not shown to be an implementation limit; Conv's Pythia numbers may be
held down by this coverage problem and not only by what layer 8 contains. A caveat on every Conv result.

**Structural note (read from conv_sae.py, not tested).** Causal arm: the code at u is computed from u-3..u but its kernel writes u..u+3, so
the two windows overlap only at u and slots 1-3 are forecasts. Non-causal reads and writes the same window (t-1..t+2).
This is a deliberate design choice stated in the project notes (forward writing keeps dynamic clamping coherent); its likely cost to
reconstruction is what is new here.

## Diagnostic (job 10791, DIAG_RULE.md; descriptive, verdict unchanged)

M=10 reruns reproduce job 10784 exactly (same per-motif |cos|). Kernel classes, seeds 0, 1, 2:

| arm | exact | shifted copy | partial / single / mixed / weak | exact motifs of 10 | FVE |
|---|---|---|---|---|---|
| causal M=10 | 2 3 4 | 7 7 5 (offsets -1, -2) | seed0: 1 partial; seed2: 1 single | 2 3 4 | .71 .78 .75 |
| non-causal M=10 | 7 2 6 | 2 7 3 (offsets +-1) | seed0: 1 single; seed1: 1 mixed; seed2: 1 single | 7 2 6 | .88 .75 .85 |
| causal M=40 (reported only) | 8 4 4 | 7 7 8 | single 7 18 25 | 8 4 4 | .95 .85 .86 |
| non-causal M=40 (reported only) | 8 6 8 | 3 5 3 | single 3 6 5 | 8 6 8 | .95 .90 .95 |

**Finding.** At M=10 the unmatched kernels are mostly time-shifted copies of a planted motif, not mixtures (at most 1 per run); this
resembles the shift ambiguity of convolutional sparse coding. Non-causal shifts go both ways (+-1). Causal shifts go only one way (the code
fires 1-2 steps into the motif and writes the rest). That is a learned bias, not forced: each planted direction belongs to one motif step,
so firing at onset was possible. 4x the atoms covers more motifs but does not remove the shifted copies, and it adds single-slot kernels
(reported only; the synthetic counterpart of the Pythia slot collapse, relevant to reading big4). Even at 4x atoms Conv (.85-.95) is not
above BatchTopK at 2 codes (.95-.98). Not tested on Pythia; no fix tried.
