# Sparse probing on the structural behavior at 20 codes per token. Rule fixed before any number of this run.

**Why.** The 2026-12-12 probe gave Conv 5 codes per token against BatchTopK's 20 (about 5 active codes against 21) and Conv lost at every k. This
repeats it with matched codes. Exploratory; decides no preregistered hypothesis. **Post hoc**: designed after that result and after about a dozen
other comparisons showed no Conv advantage. The test split has been read before (Stage 1 and the earlier probe).

Data, model, gates, probe, k in {1, 5, 20}, bootstrap, and arms A1, B4, C1 as in `side_experiments/2026-12-12/probe/RULE.md`, with these dictionaries
(50M, non-deduped, seeds 0-2 paired):
- A1/B4: BatchTopK k=20, revival 1M (`bt-k20-dead1m`).
- C1: Conv K=4, M=4,096, k=20, revival 1M (`convK4-k20-dead1m`). Writes 4x as many entries as BatchTopK.
- **T1/T4 (new):** T-SAE k=20 (`bt16k-tsae`, default revival 10M; no new T-SAE training), one position (tau chosen on select) and four.

**Family:** C1-A1, C1-B4, C1-T1, C1-T4 at three k = 12 comparisons, Benjamini-Hochberg over all 12. Only `structural` is run. Stage 1 behaviors checked in
`s1-gap-v1_20261109/gap.json` at layer 8, K=4: structural D_L8 +0.029; langswitch -0.004 (no window gain); entities excluded (at ceiling);
persistence is not in that gap run, so it has no window-gap reference.

**T-SAE's revival setting favours Conv:** it ran at default revival (about 0.67 of features live), BatchTopK and Conv here at 1M (about 0.92 and
0.52 live). A Conv win against T1/T4 that does not also hold against A1/B4 is attributed to revival, not to the architecture.

**Outcomes, per k** (unchanged): "Conv beats one token" = difference >= 0.03, positive in all three seed pairs, BH p < 0.05. "Conv matches four
tokens" = lower 95% bound above -0.01; "beats four tokens" = the same three conditions as for one token. Otherwise "no advantage shown".

**Token-order control** (seed 0): C1 natural-order minus C1 trained on shuffled tokens (`../order20`). A win is credited to learned order only if this
difference at that k is above 0 with its 95% interval excluding 0. The shuffled-order dictionary is exempt from the FVE > 0.6 gate, because it is
descriptive only and must not void the run.

**Predicted** (guess): Conv at k=20 reaches 0.60-0.66 (was 0.558), stays below B4 (about 0.68), and does not beat A1 by 0.03.
