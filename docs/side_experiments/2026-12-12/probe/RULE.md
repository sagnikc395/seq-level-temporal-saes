# Sparse probing on the structural behavior: Conv-SAE against BatchTopK. Rule fixed before any number.

Exploratory. Decides no preregistered hypothesis. Written after seeing that Conv K=4 trails BatchTopK on reconstruction; no #15 value
had been read. No probe has ever been fitted on any SAE code of these dictionaries.

**Question.** At the same number of probe features, does the Conv code at one position predict structural (quote or bracket still open) better
than a BatchTopK code at one position, or as well as BatchTopK codes over the same four tokens?

**Data.** `structural_v1.jsonl`, sha256 417363101f97dec255caadee35af9e07f65deb9c4322a0ef11fd5890b4bea4c1 (Stage 1's frozen file). Its
fit / select / test splits (2000 / 1000 / 1000). The test split has been read before by Stage 1's raw-activation probes and its calibration
runs; it is read once more here, and this side script scores it directly, bypassing Stage 1's test ledger (`probes.py` refuses direct test
scoring). Target position t as in the file.

**Model and dictionaries.** `EleutherAI/pythia-160m` @ 50f5173d, hidden_states[9], `x_s = c h_{s+1}` with c = 1.1172482264715626, the whole
256-token item, inference threshold. 500M non-deduped dictionaries, seeds 0 to 2, paired by seed: `bt16k-batchtopk-s*-b500M`, `bt16k-conv4-s*-b500M-nd`.

**Arms.**
- A1: BatchTopK codes at position t - tau, tau in 0..3 chosen per seed and k on the select split (ties: smallest tau).
- B4: BatchTopK codes at t-3, t-2, t-1, t concatenated.
- C1: Conv codes at position t only (its encoder reads t-3..t, the same four tokens as B4). No tau choice.

**Probe.** For k in {1, 5, 20}: keep the k features with the largest absolute difference of class means on the fit split (B4 picks from all four
positions together), then Stage 1's probe (`fit_logistic_probe_cv`: standardise, L2 logistic regression, C by 5-fold CV grouped by doc_id, on fit).
B4 selects from 65,536 candidates and C1 from 4,096; this favours B4.

**Metric.** Test AUROC, per seed; differences averaged over the three seed pairs. 95% interval and p-value from 10,000 bootstrap draws over test
doc_id clusters (seed 42), the same draws for every arm. Benjamini-Hochberg at 0.05 over the family of 6 (two comparisons x three k).

**Outcomes, per k.**
- "Conv beats one token": C1 - A1 >= 0.03, positive in all three seed pairs, BH-adjusted p < 0.05.
- "Conv matches four tokens": the lower 95% bound of C1 - B4 is above -0.01.  "Conv beats four tokens": C1 - B4 >= 0.03, positive in all three, BH p < 0.05.
- Otherwise: no advantage shown.

**Token-order control** (one seed, 50M, non-deduped): C1 from `bt16k-conv4-s0-b50M-nd` minus C1 from `bt16k-diag-convK4-shuffled-s0-b50M-nd`.
A win above is credited to learned token order only if this difference at that k is above 0 with its 95% interval excluding 0. Descriptive, not in the family.

**Gates, checked in this order before any SAE arm is scored.** (1) dataset hash; (2) raw hidden-state probes (all features) reproduce Stage 1's
run `s1-structural-v1_20261109`, each within 0.003: select AUROC at tau 0 to 3 = 0.7444, 0.7436, 0.7547, 0.7789 (so tau = 3) and window 0.8042;
test AUROC single 0.7547, window 0.7834; (3) each dictionary's FVE on these
items (positions 15 and later) is above 0.6. A failed gate stops the run and no comparison is reported.

**Reporting.** Every arm, k and seed is reported, whatever the outcome, with the mean number of active codes each arm's probe could choose
from at the probed position(s): equal probe features is not equal active codes (about 20 for A1, 80 for B4, 5 for C1).
