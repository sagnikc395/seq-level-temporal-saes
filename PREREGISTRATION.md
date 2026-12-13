# PREREGISTRATION.md

What counts as support for H1–H4, written down so that the thresholds are not
chosen after the numbers land. `PLAN.md` 2–4 is the design; this file is the
decision rule. Issue [#5](https://github.com/sagnikc395/seq-level-temporal-saes/issues/5);
it also carries [#44](https://github.com/sagnikc395/seq-level-temporal-saes/issues/44)
(multiple comparisons), [#46](https://github.com/sagnikc395/seq-level-temporal-saes/issues/46)
(the K each stage uses) and [#47](https://github.com/sagnikc395/seq-level-temporal-saes/issues/47)
(what the epiplexity go/no-go gates).

**Status:** frozen 2026-11-11 for H2, H3, H4 and the go/no-go. H1's rule was
frozen earlier, in code, and has already been evaluated — see §2 and the
amendment log.

**How to change anything here.** A PR that edits a threshold, a primary metric,
a seed count or a column, adds a dated row to §10 saying what changed and why,
and is reviewed by the other two owners. An edit made after seeing the number
it governs is still allowed — it is recorded as an amendment, and the affected
claim is reported as *exploratory*, not confirmatory. Thresholds are never
loosened silently (`PLAN.md` 8).

**One rule that makes the rest work:** every threshold below is evaluated from a
named column of a `results/stage*/*.csv` file, listed in §8. A decision rule we
cannot read off a column is not a decision rule. `tests/test_preregistration.py`
enforces that mechanically.

---

## 0. Scope

- **Model.** Pythia-160M, layer 8, for every headline number. Gemma-2-2B
  layer 12 is a stretch replication (#34) and never the primary.
- **Seeds.** Stage 3 training: 3 seeds (0, 1, 2) for the baseline and headline
  rows of `configs/grid.yaml`; the Pareto rows are seed 0 and are descriptive
  only. Stage 2: 3 judge seeds per (arm, α, behavior). Stage 1: no model seed —
  the probes are deterministic given the split; uncertainty is the cluster
  bootstrap, `B = 10000`.
- **Uncertainty.** 95% intervals throughout. Stage 1 uses the cluster bootstrap
  over documents already implemented in `measure/gap.py`. H2 and Stage 3 use a
  bootstrap over seeds × items, `n_bootstrap ≥ 10000`, recorded in the CSV.
  H3's observed teacher-forced forwards are deterministic in eval mode, so its
  interval resamples held-out examples only; independent direction-shuffle
  seeds × examples form the null interval.
- **α = 0.05** for every confirmatory test. Secondary tests use BH-FDR at
  `q = 0.10` (§7).
- **Exactly one primary metric per hypothesis.** Everything else in a stage is
  secondary or descriptive, and is labelled that way in the paper.

### 0.1 The K each stage uses for its headline claim (#46)

| Behavior | Stage 1 — probes | Stage 2 — steering | Stage 3 — Conv-SAE |
|---|---|---|---|
| `entities` | `K = 4`, confirmatory | `K = 4`, primary H2/H4 behavior if H1 supports it | `K = 4` shared headline model |
| `structural` | `K = 4`, confirmatory | `K = 4` secondary if H1 supports it | `K = 4` shared headline model |
| `langswitch` | `K = 4`, informational | `K = 4` only if selected for steering after H1 | `K = 4` shared headline model |
| `rhyme` (if measurable) | `K = 4`, exploratory | `K = 4` only if selected for steering after H1 | `K = 4` shared headline model |
| AxBench concepts | `K = 4`, negative control | prompting has no K; injection uses `K = 4` | `K = 4` shared headline model |

The primary K is fixed in advance (`measure/gap.py:PRIMARY_K`), not selected by
which K gives the largest observed gap. Stage 2 uses that same K for eligible
behaviors. Stage 3 is unsupervised and not behavior-specific; its K=4 headline
row is the common kernel compared with Stage 2 arm 3.

`entities` is the H2/H4 primary behavior, fixed before Stage 2 generation
because PLAN.md 2 predicts the largest gap for position-tied entity identity.
If it does not meet H1's support rule, the primary H2/H4 result is
inconclusive; a supported secondary behavior is reported separately.

**K=6 decision.** Keep K=6 in the Stage 1 descriptive sweep and the Stage 3
secondary grid; it is not a headline K. Param matching rounds `16,384 / 6` down
to 2,730 atoms (16,380 parameters, four fewer than the reference), and
`round(20 / 6) = 3` gives a nominal 18 writes, exactly the lower edge of the
20 ± 10% budget. Report measured writes and retain a run only if it passes the
existing write-count gate. K=2 and K=8 are also descriptive Stage 1 values and
secondary Stage 3 grid rows; K=1 remains the identity check.

H4 compares arm 7 (a learned kernel) against arm 3 (the supervised window
direction). Both are `K = 4`. Comparing arm 7 at one K against arm 3 at another
is not a comparison, and `results/stage2/arms.csv` carries `K` per row so this
is checkable rather than remembered.

---

## 1. Summary table

One line per hypothesis. The detail, and what a null means, is below.

| | Primary metric | Column | Supported when |
|---|---|---|---|
| **H1** | control-adjusted gap `G` at K=4 | `results/stage1/gap.csv:G` | `G ≥ 0.03` and Holm `p < 0.05` on ≥1 confirmatory behavior |
| **H2** | success–coherence AUC, arm 3 − arm 2 | `results/stage2/arms.csv:auc_delta` | `ΔAUC ≥ 0.05` and its paired seed × prompt 95% CI excludes 0 |
| **H3** | mean `R_τ` for τ ≥ 1 after slice-0-only injection | `results/stage2/regeneration.csv:mean_later_R` | mean ≥ 0.20 and its held-out-example CI lower bound exceeds the direction-shuffled null's upper bound |
| **H4** | arm 7 AUC as a fraction of arm 3 AUC | `results/stage2/arms.csv:auc` | ratio `≥ 0.50`, CI excludes 0.50, and arm 7 > arm 6 with CI excluding 0 |

---

## 2. H1 — the information gap is real and not the probe's extra inputs

**Primary metric.** The control-adjusted gap at the primary K, as
`measure/gap.py` computes it:

```
D_L8 = AUROC(window_untied_K_4) − max(AUROC(single_tau*), AUROC(control_K_4))
G    = D_L8                       for structural, langswitch   (L0 is sanity only)
G    = D_L8 − D_L0                for entities                 (L0 subtracted)
```

AUROC, not accuracy; 0.5 is chance. The `max(single, control)` inside every
bootstrap resample is what stops the gap being the window probe's extra inputs.

| Role | Metric | Column | Threshold |
|---|---|---|---|
| **primary** | control-adjusted gap at K=4 | `results/stage1/gap.csv:G` | `G ≥ 0.03`, Holm-corrected `p < 0.05` |
| secondary | untied − tied window probe (is it *ordered*?) | `results/stage1/gap.csv:S` | `S ≥ 0.03`, Holm `p < 0.05` |
| secondary | layer-8 raw gap, required for `entities` | `results/stage1/gap.csv:D_L8` | `D_L8 ≥ 0.03` |
| descriptive | the same gap at K ∈ {2, 6, 8}, other layers | `results/stage1/gap.csv:G` | no threshold; never used for a verdict |

**Confirmatory family.** `structural` and `entities`. `langswitch` is reported
for information and cannot move the verdict.

**Exclusions, decided before the run.** A behavior is excluded, rather than
counted as a null, when the best single-position probe is at ceiling
(`select_best_single ≥ 0.97`: no room for a gap) or at floor (`< 0.65`: the
behavior is not decodable at all, so a null says nothing about H1).

**Verdict.**

- *supported (broad)* — both confirmatory behaviors pass.
- *supported (single)* — exactly one passes.
- *not supported* — neither passes, neither is excluded, **and** the upper
  97.5% bound of `G` is below 0.03 for both. Only then.
- *inconclusive* — anything else, in particular any case where a confirmatory
  behavior was excluded.

**What a null means.** "Single-position intervention is not the bottleneck for
these behaviors" — a result we report, not a failure (`PLAN.md` 7). It does not
mean no multi-position information exists: the bounded reader is a linear
probe, and a different reader gives a different Δ. A null is only reported as
*not supported* under the bound above; otherwise it is *inconclusive*, and
Stages 2 and 3 still run.

**Already evaluated.** This rule was frozen in `measure/gap.py` (constants
`DEFAULT_THRESHOLD_G`, `DEFAULT_CEILING_THRESHOLD`, `PRIMARY_K`,
`CONFIRMATORY_BEHAVIORS`) before the run, and the run happened on 2026-11-11:
H1 is **inconclusive** on both model variants (`docs/stage1_results.md`). The
bar was not moved afterwards. Two things follow for this document: H1's section
is a transcription, not a new decision; and the planted-gain sensitivity check
named in that note is a *precondition* on any H1 redo — a redo that does not
first show the test can detect a gain it planted is exploratory.

---

## 3. H2 — a different direction per position beats one direction repeated

**Primary metric.** The area under the success–coherence curve over the α
sweep, per arm, per behavior, at K=4; the comparison is **arm 3 (window
difference-in-means, a different `w_τ` per position) minus arm 2 (the single
direction `v` repeated at all K positions)**. Both arms are rescaled to the
same total Frobenius norm at the registry boundary (`steer/arms.py`), so the
difference cannot be injection magnitude.

**Prompting reference.** Arm 8 has no injection strength α and is not assigned
an AUC. In every behavior panel, plot its judge success as a horizontal dashed
reference across the α range. Keep its fluency in the CSV and LaTeX table; leave
`alpha` and `auc` blank. This convention is fixed before grading.

| Role | Metric | Column | Threshold |
|---|---|---|---|
| **primary** | AUC(arm 3) − AUC(arm 2), K=4, primary behavior | `results/stage2/arms.csv:auc_delta` | `ΔAUC ≥ 0.05` on a [0,1] AUC scale, paired seed × prompt 95% CI excludes 0 |
| secondary | each other arm vs arm 2 | `results/stage2/arms.csv:auc` | BH-FDR `q = 0.10` (§7) |
| secondary | arm 4 (first slice only) vs arm 3 | `results/stage2/arms.csv:auc` | BH-FDR `q = 0.10` |
| secondary | arm 5 (later slices only) vs arm 3 | `results/stage2/arms.csv:auc` | BH-FDR `q = 0.10` |
| descriptive | per-α success and fluency | `results/stage2/arms.csv:success`, `:fluency` | never a single operating point |

**Prompting reference.** Arm 8 has no injection strength α and is not assigned
an AUC. In every behavior panel, plot its judge success as a horizontal dashed
reference across the α range. Keep its fluency in the CSV and table; leave
`alpha` and `auc` blank.

**Arms 4 and 5 norm matching.** The primary comparison matches total schedule
Frobenius norm α for every injection arm. Arms 4 and 5 zero inactive slices and
then rescale the remaining slices to α, so their active positions carry more
per-slice norm than the corresponding slices in arm 3. They are equal-total-
budget controls, not arm 3 with slices simply zeroed. Also report arm 4 at a
matched per-slice norm as a secondary row where available: set its α to the
norm of slice 0 in arm 3's schedule after arm 3 is rescaled to the primary α.
The registry exposes these values as `per_slice_norms(schedule)`, and their
squared values sum to α². If all slices of W have equal norm, arm 4's slice-0
L2 norm is √K times arm 3's (a K-fold squared-norm ratio); for arbitrary W the
ratio is `||W||F / ||w_0||2`.

**Primary behavior.** The confirmatory Stage 1 behavior with the larger
control-adjusted `G` on the *validation* split, named in §10 before the Stage 2
run. Because H1 came out inconclusive, if neither confirmatory behavior passes,
the primary behavior is the one with the larger per-position direction
divergence (`docs/stage1_results.md`), chosen before any Stage 2 generation and
recorded as an amendment.

**Judge.** Use the local open-weight `Qwen/Qwen2.5-3B-Instruct` at revision
`3ca5f5bff0f44b2b436a9aba99b900ab157c9a27`. Its smaller size is a quality
tradeoff, but it is deterministic under greedy decoding, has no API cost, and
can run on Unity without outbound internet once staged. Record model revision
and prompt SHA-256 in every scored completion, and the model plus revision in
`arms.csv:judge_id`. Changing judges mid-sweep invalidates the comparison;
re-running every arm under a second judge is a robustness check, reported
separately. See [the Stage 2 judge runbook](docs/stage2_judge.md).

**What a null means.** Position-specific directions buy nothing over repeating
one direction at the same norm: the window's extra structure is not causally
usable even where a probe can read it. That is a genuine negative result about
multi-position steering, and it is the single most likely way this project ends
up with a negative headline.

---

## 4. H3 — is the later effect slice 0 spreading forward?

**Primary metric.** After injecting slice 0 only (arm 4),
`R_τ = cos(x_steer[T+τ] − x_clean[T+τ], w_τ)`, averaged over τ ∈ {1, …, K−1}.
The null band is the same quantity against direction-shuffled `w_τ`, reported
per τ.

| Role | Metric | Column | Threshold |
|---|---|---|---|
| **primary** | mean `R_tau` over τ ≥ 1 | `results/stage2/regeneration.csv:mean_later_R` | ≥ 0.20 **and** held-out-example CI lower bound above `mean_later_null_hi` |
| secondary | `R_tau` per τ | `results/stage2/regeneration.csv:R_tau` | BH-FDR `q = 0.10` across τ |
| descriptive | `R_tau` at τ = 0 (sanity: injection landed) | `results/stage2/regeneration.csv:R_tau` | must be ≈ 1; a failure here invalidates the row |

**Both outcomes are results, and they are different results.**

- Above the threshold → the later-position effect is first-position information
  spread forward through attention. One intervention site is enough; the window
  direction describes the *consequence*.
- Inside the null band → the later slices are a **separate causal object**, and
  multi-position intervention is doing something single-position intervention
  cannot. This is the more interesting outcome and we say so in advance so that
  nobody has to argue for it afterwards.
- Between the two (point estimate ≥ 0.20 but CI touching the null, or CI clear
  of the null but point estimate < 0.20) → *partial spreading*, reported as
  such, with no claim either way.

---

## 5. H4 — unlabelled Conv-SAE kernels reach a large fraction of the supervised baseline

**Primary metric.** `ratio = AUC(arm 7) / AUC(arm 3)` at K=4 on the held-out
behavior split, with arm 7's kernel selected on a *separate* selection split.
"A large fraction" is **0.50**, fixed here.

| Role | Metric | Column | Threshold |
|---|---|---|---|
| **primary** | AUC(arm 7) / AUC(arm 3), K=4 | `results/stage2/arms.csv:auc` | ratio `≥ 0.50` and 95% CI excludes 0.50 |
| secondary | AUC(arm 7) − AUC(arm 6), matched effective L0 | `results/stage2/arms.csv:auc` | CI excludes 0 (BH-FDR, §7) |
| secondary | kernels actually use time | `results/stage3/core.csv:motif_frac_onset` | < 0.90 on the first checkpoint |
| secondary | Conv vs BatchTopK reconstruction at matched capacity | `results/stage3/core.csv:fve`, `:loss_recovered` | CI over 3 seeds excludes 0 |
| gate (not a claim) | sparsity budget honoured | `results/stage3/core.csv:measured_writes_mean` | within 20 ± 10%, else the row is void |
| gate (not a claim) | selection was disclosed | `results/stage2/arms.csv:n_candidates` | present and > 0 for arm 7 |

For arm 6, concatenate the T-SAE and Persistent-SAE feature pools in that
order. Choose the feature with the largest positive-minus-negative mean
activation on validation examples (ties go to the lowest index); never select
on the test split. Repeat its decoder direction across K slices and rescale to
the same total α as the other injection arms.

**Falsified when** arm 7's AUC is within CI of arm 1's (a single direction at
one position does as well as the learned kernel), or when the dictionary is
`collapsed_to_K1` — if >90% of kernels classify as `onset`, the temporal
capacity was unused and arm 7 is not a test of H4 at all. The `onset` check runs
on the *first* checkpoint of a new configuration, not the last (`PLAN.md` 7).

**What a null means.** Window structure exists and is steerable (if H1/H2 hold)
but is not what unsupervised dictionary learning finds at this scale and budget.
We report it as a negative about the method, with the measured sparsity and the
candidate count, so the reader can see it is not a capacity or a selection
artifact.

---

## 6. The epiplexity go/no-go, as a number

**Statistic.** Train two Conv-SAEs at K=8 on 50M tokens, Pythia-160M layer 8,
**identical** budget, seed, schedule and token count, one on natural token order
and one with the order shuffled *within* each window (`data.shuffle_tokens`).
`A` is the area under the training-loss curve above that run's final loss. The
decision is on

```
ΔE  = A_natural − A_shuffled
ρ   = ΔE / A_shuffled          (relative, so it does not depend on loss units)
```

over 5 seed pairs, each pair sharing a seed, defined exactly as follows.

- **Runs.** K=8, M=2048 (`param_matched`), **k=2.5** (20 effective writes at K=8; `batch_topk` rounds `k·B·L`), Pythia-160M layer 8,
  50M tokens, `log_every=1`, 5 seed pairs (seeds 0–4), `data.shuffle_from=7`.
- **Shuffled arm.** Permutes only the positions the loss scores, `s ∈ [K−1, L)`, so both orders score the same vectors at every step.
  The permutation uses its own generator; the stream of windows is identical in both arms.
- **Area.** `A` is **signed** (a curve that dips under its own `L_f` counts negative; no clipping) and integrates the **mse term only** (AuxK excluded; `loss` is reported alongside), by the trapezoid rule over tokens seen,
  from the first logged step. The final loss `L_f` is the mean mse over the last 1% of steps.
- **Refused runs.** A run whose log shows a resume, or whose token count, step count or lr schedule differs from its pair, is refused.
- **Interval.** `ρ_i` per pair, `ρ̄` their mean, and the 95% interval is a t-interval over the 5 values (4 degrees of freedom, t = 2.776).
  "CI excludes 0" therefore needs `ρ̄ / se > 2.776`.

| ρ (95% CI over seed pairs) | Decision |
|---|---|
| `ρ ≥ 0.10` and CI excludes 0 | **go** — the 150M grid runs as planned |
| CI upper bound `< 0.05` | **no-go** — the 150M grid and the Gemma stretch do not get the compute; Stages 1–2 carry the paper |
| anything else | **borderline** — run a third of the grid (K ∈ {1, 4, 8}, seed 0, 150M) and decide on whether Conv beats BatchTopK on `fve` there with a CI excluding 0 |

Column: `results/stage1/epiplexity.csv:rho`, with `delta_e`, `area_natural`,
`area_shuffled`, `ci_lo`, `ci_hi` and the matching-budget assertions beside it.
The driver refuses to report a difference at all when the two runs differ in
token count, step count or lr schedule (#16).

**What it gates (#47).** The 150M-token grid (#30) and the Gemma-2-2B stretch
(#34). It does **not** gate the Stage 3 architecture work — #25–#29, #32, #33
are correctness tickets with their own gates and proceed regardless; a no-go
means they are finished and published at the 50M scale.

**The threshold, as a number (#47).** The decision statistic is the unit-free `ρ`;
go needs `ρ̄ ≥ 0.10` with the 95% t-interval over the 5 seed pairs excluding 0
(`ρ̄ / se > 2.776`). `ΔE` is reported beside it in mse × tokens-seen units; it is not
thresholded, because it depends on loss units.
To read `epiplexity.csv`: `ρ̄` is the mean of the `rho` column over the 5 rows (one per seed pair); `ci_lo`, `ci_hi` and `decision` are the across-pair
values, repeated on every row. A single row's `rho` is not compared with 0.10.

**Borderline (#47).** The Stage 1 and Stage 3
owners decide together, on the third-of-the-grid evidence in the table above, and record
the call as a row in §10 within 3 working days of that run finishing; if they disagree,
the Stage 2 owner breaks the tie. No other evidence is admitted, and the threshold is not moved
after the number is seen.

### 6.1 Secondary and descriptive statistics (exploratory; cannot decide on their own, #44)

| Role | Statistic | Column in `results/stage1/epiplexity.csv` | Threshold |
|---|---|---|---|
| secondary | S1: `ρ` with both areas started at the first step whose logged lr is at its peak, i.e. the end of that run's lr warmup (logged step 611 of 12,207; step 101 of 2,000), `L_f` unchanged | `rho_post_warmup` | decides only under the insensitivity rule |
| descriptive | S2: `1 − L_f,nat / L_f,shuf`, per pair | `final_gap` | none |

### 6.2 Calibration, fixed before it is run

All calibration runs use the same loop, config and statistics as the real runs.

- **C0 (K=1 identity), as pre-registered: FAILED, kept on record.** K=1 natural vs shuffled (`shuffle_from=0`) on the real cached activations,
  forced onto CPU in a batch job, 300 steps, seed 0. Pass was `max |mse_nat − mse_shuf| / mse_nat ≤ 1e-5` at every step. Observed: step 1 agrees to
  7.65e-8; about 1e-7 or exactly 0 through step 50; 4e-5 at step 75; between 8e-6 and 3e-4 afterwards (max 5.98e-4 at step 266); 227 of 300 steps
  exceed 1e-5. The reading is float-summation-order noise amplified by training, not a different set of scored vectors, but that is an
  interpretation, not something this run proves.
- **C0′ (K=1 forward identity), specified after the C0 result was seen.** The same two runs: `|mse_nat − mse_shuf| / mse_nat ≤ 1e-6` at **step 1**
  (the forward pass at the shared initial weights, before any update). Observed 7.65e-8: pass. C0′ replaces C0 as the working check; C0 is not
  deleted. It changes no ρ threshold and no decision rule, and is logged in §10 as a post-hoc respecification.
- **C1 (no structure).** K=8 on i.i.d. Gaussian windows (`N(0, I)` scaled to `‖x‖ = √d`), 3 seeds, 2000 steps. Pass: `|ρ̄| < 0.02` and the t-interval (2 df) contains 0.
- **C2 (planted motifs).** K=8 motifs added to real cached activations after scaling: 64 motifs, each 8 independent random directions
  (`N(0, I)`, normalised) scaled to `λ · √d` per vector; each position starts a motif with probability 1/12 (overlaps add);
  `λ ∈ {0.25, 0.5, 1.0, 2.0}`, 3 seeds per λ, 2000 steps, natural and shuffled arms.
  C1 uses 32,000 generated windows and C2 the first 32,000 windows of the real cache (2000 steps x 16 windows = one epoch). The planting is fixed per λ
  (planting seed 0) and written into the cache before the loader permutes, so the shuffled arm gets the motifs scrambled; the 3 seeds vary
  the training seed (initialisation, window order) only, not the planted motifs. Same trainer, loader, config and statistics as the real runs.
- **C3 (noise floor and no-plant reference).** Uses a λ=0 cache: the same 32,000 real windows and the same code path as C2, with nothing planted.
  - **λ=0 pairs:** natural vs shuffled, seeds 0, 1, 2 (`ρ`, `S1`, `S2`). Reported descriptively: the part of each `ρ_λ` that is an order effect of the real
    activations, not of the planting. It does not enter the insensitivity rule.
  - **C3a:** for i = 0, 1, 2: shuffled (seed i, perm seed i) vs shuffled (seed i, perm seed i+100).
  - **C3b:** natural seed i vs natural seed i+3, for i = 0, 1, 2.
  Reported descriptively (the spread of `ρ` when there is no order effect); it does not change `n`, which is fixed at 5.

**Insensitivity rule (fixed before any C2 run).** For each λ let `S2_λ` and `ρ_λ` be the means over its 3 seeds.
- If some λ has `S2_λ ≥ 0.05` and `ρ_λ < 0.10`, the frozen `ρ` is declared **insensitive**, and S1 decides using the same
  go / no-go / borderline table.
- If S1 is also `< 0.10` at that λ, the test is declared **uninformative** and the borderline action runs.
- If no λ reaches `S2_λ ≥ 0.05`, the calibration is **inconclusive** and the frozen `ρ` decides unchanged.
- If some λ has `S2_λ ≥ 0.05` and every such λ has `ρ_λ ≥ 0.10`, `ρ` is **sensitive** and the frozen `ρ` decides.
- With several λ having `S2_λ ≥ 0.05` and `ρ_λ < 0.10`, the test is declared **uninformative** if S1 is `< 0.10` at any one of them ("that λ" is read as any qualifying λ); otherwise S1 decides.
- The rule is resolved from calibration alone, before any real pair is run.

- **Limitation (not a rule).** `dead_after_tokens` is 10M and a calibration run is 8.2M tokens, so AuxK cannot fire in calibration; the insensitivity rule is
  resolved in a regime without AuxK, and the real runs pass 10M.
- **Implementation notes (no number changed).** 2000 steps x 16 windows = 32,000 windows, but the loader keeps a 4,096-window shuffle buffer and cycles,
  so about 4,096 windows are read a second time near the end; identical in both arms. Every run is keyed by its condition and refuses to start if a result or checkpoint for
  that key exists (never resumes, never overwrites). The shuffle generator has its own `perm_seed`, which C3 varies while the window stream
  is held fixed. A calibration seed never shares a checkpoint directory with a real-run seed.

---

## 7. Multiple comparisons (#44)

The spaces are large: Stage 1 is behaviors × layers × K × probe families,
Stage 2 is arms × α × behaviors, and arm 7 selects one kernel out of thousands.

1. **One primary comparison per hypothesis**, named in §1, on one (behavior,
   layer, K). Nothing else can make a hypothesis "supported".
2. **Holm within a confirmatory family.** Stage 1's family is
   {structural, entities} on `G`, and separately on `S`; already implemented
   (`measure/gap.py:holm_step_down`). Holm, not BH, because this family is small
   and we want strong control.
3. **BH-FDR at `q = 0.10` for everything secondary**, one family per stage:
   Stage 1 secondaries (layers × K × behaviors), Stage 2 secondaries (arms × α),
   Stage 3 secondaries (K × arm). The family size used is written into the CSV
   (`n_tests`) so the correction is reproducible.
4. **Descriptive numbers carry no p-value** and are labelled descriptive in the
   paper. A descriptive number is never promoted to a claim after the fact
   without an amendment row in §10.
5. **Every selection reports its candidate count.** Arm 7 picks a kernel: the
   number of kernels considered (`n_candidates`), the selection split, and the
   selection criterion go in `arms.csv`. A number chosen as the best of N is
   reported as such.

---

## 8. Column registry

Every threshold above is read from one of these. This is also the spec that #6
(`results/SCHEMA.md`) must satisfy; where a column does not exist yet, the
ticket that creates it is named.

| File | Column | Meaning | Ticket |
|---|---|---|---|
| `results/stage1/gap.csv` | `behavior` | one of entities, structural, langswitch | #12 |
| `results/stage1/gap.csv` | `layer` | 8 for the headline, 0 for the sanity probes | #12 |
| `results/stage1/gap.csv` | `K` | probe window length | #12 |
| `results/stage1/gap.csv` | `G` | control-adjusted gap, the H1 primary | #12 |
| `results/stage1/gap.csv` | `S` | untied − tied window probe (ordered-ness) | #12 |
| `results/stage1/gap.csv` | `D_L8` | layer-8 raw gap | #12 |
| `results/stage1/gap.csv` | `select_best_single` | best single-position AUROC, for the ceiling/floor exclusions | #12 |
| `results/stage1/gap.csv` | `ci_lo` | 2.5% bootstrap bound | #12 |
| `results/stage1/gap.csv` | `ci_hi` | 97.5% bootstrap bound | #12 |
| `results/stage1/gap.csv` | `raw_p` | uncorrected bootstrap p | #12 |
| `results/stage1/gap.csv` | `holm_p` | Holm-corrected p within the confirmatory family | #12 |
| `results/stage1/gap.csv` | `n_bootstrap` | bootstrap replicates, ≥ 10000 | #12 |
| `results/stage1/gap.csv` | `verdict` | supported / not supported / inconclusive / excluded | #12 |
| `results/stage1/gap.csv` | `git_sha` | provenance | #6 |
| `results/stage1/epiplexity.csv` | `area_natural` | area under the loss curve above final loss, natural order | #16 |
| `results/stage1/epiplexity.csv` | `area_shuffled` | the same, token order shuffled within the window | #16 |
| `results/stage1/epiplexity.csv` | `delta_e` | `area_natural − area_shuffled` | #16 |
| `results/stage1/epiplexity.csv` | `rho` | `delta_e / area_shuffled`, the go/no-go statistic | #16 |
| `results/stage1/epiplexity.csv` | `ci_lo` | 95% lower bound on `rho` over seed pairs | #16 |
| `results/stage1/epiplexity.csv` | `ci_hi` | 95% upper bound on `rho` | #16 |
| `results/stage1/epiplexity.csv` | `seed` | the seed shared by the pair | #16 |
| `results/stage1/epiplexity.csv` | `decision` | go / no-go / borderline | #16 |
| `results/stage1/epiplexity.csv` | `rho_post_warmup` | S1 (secondary): `rho` with areas started at the end of lr warmup | #16 |
| `results/stage1/epiplexity.csv` | `final_gap` | S2 (descriptive): `1 − L_f,nat / L_f,shuf` | #16 |
| `results/stage1/context_correction.csv` | `variant` | which correction, or a difference of two at equal weight count | #15 |
| `results/stage1/context_correction.csv` | `lag` | tokens back | #15 |
| `results/stage1/context_correction.csv` | `error_removed` | 1 - SSE_ctx / SSE_base on evaluation documents | #15 |
| `results/stage1/context_correction.csv` | `ci_lo` | 2.5% document-bootstrap bound | #15 |
| `results/stage1/context_correction.csv` | `ci_hi` | 97.5% document-bootstrap bound | #15 |
| `results/stage2/arms.csv` | `arm` | 1–8, as numbered in `PLAN.md` 3.2 | #21 |
| `results/stage2/arms.csv` | `behavior` | behavior the arm was graded on | #21 |
| `results/stage2/arms.csv` | `K` | injection window length | #21 |
| `results/stage2/arms.csv` | `alpha` | total injection norm for this point | #21 |
| `results/stage2/arms.csv` | `success` | judge concept-success score at this α | #21 |
| `results/stage2/arms.csv` | `fluency` | judge fluency score at this α | #21 |
| `results/stage2/arms.csv` | `auc` | area under this arm's success–coherence curve | #21 |
| `results/stage2/arms.csv` | `ci_lo` | 95% lower bound on `auc` | #21 |
| `results/stage2/arms.csv` | `ci_hi` | 95% upper bound on `auc` | #21 |
| `results/stage2/arms.csv` | `auc_delta` | paired seed × prompt mean AUC(arm 3) − AUC(arm 2), on arm 3 rows | #21 |
| `results/stage2/arms.csv` | `delta_ci_lo` | paired seed × prompt bootstrap 95% lower bound on `auc_delta` | #21 |
| `results/stage2/arms.csv` | `delta_ci_hi` | paired seed × prompt bootstrap 95% upper bound on `auc_delta` | #21 |
| `results/stage2/arms.csv` | `n_bootstrap` | bootstrap replicates | #21 |
| `results/stage2/arms.csv` | `n_tests` | family size used for the BH correction | #21 |
| `results/stage2/arms.csv` | `n_candidates` | candidates a selected arm chose from (arm 7) | #24 |
| `results/stage2/arms.csv` | `judge_id` | judge model and revision | #20 |
| `results/stage2/arms.csv` | `seed` | judge/generation seed | #21 |
| `results/stage2/arms.csv` | `git_sha` | provenance | #6 |
| `results/stage2/regeneration.csv` | `tau` | lag from the injection site | #22 |
| `results/stage2/regeneration.csv` | `R_tau` | `cos(x_steer − x_clean, w_tau)` | #22 |
| `results/stage2/regeneration.csv` | `ci_lo` | 95% lower bound on `R_tau` | #22 |
| `results/stage2/regeneration.csv` | `ci_hi` | 95% upper bound on `R_tau` | #22 |
| `results/stage2/regeneration.csv` | `null_lo` | shuffled-direction null, lower edge | #22 |
| `results/stage2/regeneration.csv` | `null_hi` | shuffled-direction null, upper edge | #22 |
| `results/stage2/regeneration.csv` | `mean_later_R` | mean `R_tau` over tau >= 1, repeated on each row | #22 |
| `results/stage2/regeneration.csv` | `mean_later_ci_lo` | held-out-example bootstrap 95% lower bound on `mean_later_R` | #22 |
| `results/stage2/regeneration.csv` | `mean_later_ci_hi` | held-out-example bootstrap 95% upper bound on `mean_later_R` | #22 |
| `results/stage2/regeneration.csv` | `mean_later_null_lo` | lower bound for direction-shuffle-seed × example null later-lag mean | #22 |
| `results/stage2/regeneration.csv` | `mean_later_null_hi` | upper bound for direction-shuffle-seed × example null later-lag mean | #22 |
| `results/stage2/regeneration.csv` | `behavior` | behavior | #22 |
| `results/stage2/regeneration.csv` | `seed` | direction-shuffle seed; observed values are deterministic across seeds | #22 |
| `results/stage2/regeneration.csv` | `n_bootstrap` | bootstrap draws used for the intervals | #22 |
| `results/stage3/core.csv` | `run_id` | the `results/<run_id>/` this row came from | #31 |
| `results/stage3/core.csv` | `arm` | batchtopk / tsae / conv | #31 |
| `results/stage3/core.csv` | `kernel_width` | K | #31 |
| `results/stage3/core.csv` | `n_atoms` | dictionary size M | #31 |
| `results/stage3/core.csv` | `k` | per-position sparsity target | #31 |
| `results/stage3/core.csv` | `seed` | training seed | #31 |
| `results/stage3/core.csv` | `fve` | fraction of variance explained on G | #31 |
| `results/stage3/core.csv` | `loss_recovered` | cross-entropy loss recovered | #31 |
| `results/stage3/core.csv` | `frac_alive` | fraction of live features | #31 |
| `results/stage3/core.csv` | `trace_l0` | active traces per position | #31 |
| `results/stage3/core.csv` | `effective_l0` | (m, τ) pairs writing to an output position | #31 |
| `results/stage3/core.csv` | `measured_writes_mean` | measured mean of `n_s` over G; must be 20 ± 10% | #27 |
| `results/stage3/core.csv` | `motif_frac_onset` | fraction of kernels classified `onset` | #32 |
| `results/stage3/core.csv` | `ci_lo` | 95% lower bound over seeds | #31 |
| `results/stage3/core.csv` | `ci_hi` | 95% upper bound over seeds | #31 |
| `results/stage3/core.csv` | `n_tests` | family size used for the BH correction over the Stage 3 secondary family | #44 |
| `results/stage3/core.csv` | `git_sha` | provenance | #31 |

---

## 9. What a null means, in one place

| | Null reads as | Kills the paper? |
|---|---|---|
| H1 | single-position intervention is not the bottleneck for these behaviors | no — it is the first result |
| H2 | position-specific directions are not causally usable at matched norm | no — a real negative about multi-position steering |
| H3 | the later slices are a separate causal object | no — *more* interesting than the positive |
| H4 | unsupervised dictionary learning does not find the structure at this scale | no — reported with the sparsity and candidate counts |
| go/no-go | token order carries no structure a bounded learner can use | no — Stage 3 stays at 50M, Stages 1–2 carry the paper |

What does kill it is an unfalsifiable number: a gap that is the probe's extra
inputs, a steering win that is injection magnitude, a Conv-SAE that is a
BatchTopK SAE with extra parameters. The matched control probe, the norm match
at the registry boundary, and the K=1 identity gate each close one of those,
and none of them is droppable (`CONTRIBUTOR_TASKS.md` §1).

---

## 10. Amendment log

| Date | What changed | Why |
|---|---|---|
| 2026-11-11 | Initial version. H2, H3, H4 and the go/no-go frozen before any Stage 2 or Stage 3 run. | #5 |
| 2026-11-11 | H1's rule recorded as pre-existing, not new: thresholds (`G ≥ 0.03`, ceiling 0.97, floor 0.65, `PRIMARY_K = 4`, confirmatory family {structural, entities}) were frozen in `measure/gap.py` before the run and are transcribed here unchanged. The Stage 1 run of the same date returned **inconclusive**; the bar was not moved afterwards. | #5, `docs/stage1_results.md` |
| 2026-11-11 | Added: an H1 redo is exploratory unless the planted-gain sensitivity check passes first. | the Stage 1 note found the test's sensitivity was never demonstrated |
| 2026-11-11 | Recorded per-behavior K=4 alignment, named `entities` as the conditional H2/H4 primary behavior, and retained K=6 as a descriptive/secondary row with its param and sparsity rounding. | #46; K=4 was already frozen as `PRIMARY_K` before the Stage 1 run; the behavior is fixed before Stage 2 generation; K=6 remains subject to the existing measured-write gate. |
| 2026-11-21 | §6: definitions made explicit (mse not loss; permute `[K−1, L)`; `log_every=1`; resumed runs refused; t-interval, now 5 seed pairs; k=2.5); S1 and S2 added as secondary/descriptive; calibration C0–C3 and the insensitivity rule written; §8 rows for S1 and S2. | #16 design review; written before any 50M-token run exists. |
| 2026-11-22 | §6: C0 recorded as FAILED as written; C0′ (step-1 forward agreement ≤ 1e-6) added; C3 pinned (λ=0 cache, C3a, C3b); signed area, S1 start (first peak-lr step), multi-λ and "sensitive" cases of the insensitivity rule made explicit. | C0 was mis-specified; C0′ and C3 were written after the C0 result was seen (post-hoc); the area sign, S1 start and rule clarifications after the metric-code review, before any C1–C3 result was read. |
| 2026-11-22 | §6: C1 recorded as FAILED as written (ρ̄ = +0.088 against `\|ρ̄\| < 0.02`); no consequence attached; the calibration verdict is "sensitive: frozen ρ decides". All calibration runs are 2,000 steps; the real runs are 12,207. | The C1 pass bar was fixed before C1 ran and was not met; its reading as sampling noise is unproven. |
| 2026-11-23 | Order of work: the 5 real seed pairs were run **before** this text was merged, on the owner's decision, under the v2 text frozen by hash on the cluster (sha256 `73f61964…3ee7`, `~/stsae_epi/epiplexity_amendment_draft.frozen_v2.md`) and after the calibration was resolved. The v2 text's own order of work said merge first. Only the #47 paragraphs and the joining sentences were added afterwards (next row). | the merge was waiting on review while GPU time was available; recorded here so the sequence is not reconstructed from memory |
| 2026-11-26 | §6: added the threshold-as-a-number paragraph, how to read `epiplexity.csv`, and a PROPOSED borderline decision owner and window (#47). Written **after** the #16 result (go) was known. No threshold or decision rule changed; the borderline clause cannot affect #16, because a go does not reach it. | #47 |
| 2026-11-26 | Added a report-only check `measure/control_check.py` (97.5% bound of the paired cluster-bootstrap difference, control − single at τ*, below 0 → `control_below_single`). `gap.py` is unchanged (its sha256 is pinned by `tests/test_run_behavior.py`); the check reuses gap.py's cluster draws and feeds no verdict rule, `passed` or p-value. Added **after** the Stage 1 result: the rule was fixed before the check was read on the saved scores, but the committed recompute output (control below single for structural, point estimates) had been seen. Re-running the unchanged frozen `gap.py` on the saved non-deduped scores first reproduced every G, S, D_L8, D_L0, CI bound and p-value of the committed `gap_A_v1_20261109.json` exactly. | #12 must-fail ("a control probe scoring below the best single position is flagged") |
| 2026-11-26 | `results/stage1/gap.csv` now also holds G at K = 2, 6, 8 (layer 8), copied from the saved output of the frozen BH reader (`s1-bh-v1_20261109`, commit f5f67f1; family m = 6, q = 0.05, fixed at lock). That output pre-dates this row; only its copy into the CSV is new: `raw_p` and `n_tests` = 6, no `holm_p` (the BH q stays in the JSON), no verdict. No computation or rule changed. | #12, #13 (section 2 lists these as descriptive) |
| 2026-11-26 | New descriptive layer profile at K = 4 for layers 4 and 11 (`hidden_states` hooks 4 and 11; the headline layer 8 is hook 9) (`measure/gap_layers.py`, saved output `gap_layers_A_20261126.json`), computed **after** the Stage 1 result through `gap.py`'s own bootstrap (`gap.py` unchanged). The driver reproduced every committed layer-8 value exactly before any other layer was read. No p-value, no verdict, not in the BH family; no threshold or verdict rule changed. | #12, #13 |
| 2026-11-30 | AxBench control criterion, fixed **before any activation of the control set exists**. The control behavior `axbench` (build v3, 2,970 records, jsonl sha256 `7dfc9e0a61b035d6fc594e1b54ebee4de9e92ceb5e9c2a9617e9e0e353313590`, builder `measure/behaviors/axbench_control.py`) is scored with the unchanged frozen `gap.py` at K = 4, hook 9 of `EleutherAI/pythia-160m`, B = 10000, the same seed and cluster draws as the main run. It is not in the confirmatory family and cannot move the H1 verdict. It is read as: **clean** if the upper 97.5% bound of G is below 0.03; **contaminated** if G >= 0.03 and the lower 97.5% bound is above 0; **uninformative** if the best single-position probe scores at or above 0.97 or below 0.65 (the §2 ceiling and floor); otherwise **inconclusive**. If the control is contaminated, every confirmatory G is reported with that caveat and the paper does not call it an information gap. A clean control does not turn an inconclusive H1 into a result. No new number is introduced: 0.03, 0.97 and 0.65 are the §2 values. The concept filter (`EXCLUDE_WORDS`) was extended twice, after reading the v1 and v2 draws' concept descriptions and before any activation or probe score existed; v3 is frozen and is not re-drawn. | #10, `measure/behaviors/axbench_control.py` |
| 2026-11-30 | AxBench control, second row (before any AxBench probe was fit; supersedes the wording of the first row where they differ). **Layer-0 rule:** G for the control is `D_L8 - D_L0`, gap.py's entities rule, because the structural rule (`D_L0 := 0`) needs the window token ids to be identical across the two classes, and AxBench positives and donors are different texts. `D_L8` alone is reported beside it as descriptive. Scored by `measure/control_arm.py`, which calls gap.py's `bootstrap_gap_single_behavior` unchanged with the name `entities` (gap.py branches on that name only). **Seeds:** B = 10000, bootstrap seed 20261111 and probe seed 42, read from `configs/stage1/FREEZE.axbench.yaml`; "the same cluster draws as the main run" in the first row is withdrawn, since AxBench has its own clusters (instruction hashes). **Uninformative** means `select_best_single`, the best single-position AUROC on the select split as in section 2, is at or above 0.97 or below 0.65. The driver is first run on the saved structural and entities test metadata and must reproduce their committed G, interval, D_L8, `select_best_single` and tau* exactly. Reading order: uninformative, then clean, then contaminated, then inconclusive. | #10, `measure/control_arm.py`, `configs/stage1/FREEZE.axbench.yaml` |
| 2026-12-08 | §6: removed the PROPOSED marker from the borderline rule (#47). The Stage 1 owner confirmed the rule as written on #47 on 2026-12-08; the Stage 3 owner confirms by approving PR #126. Confirmed **after** the #16 result (go) was known. No threshold or rule text changed. | #47 |
| 2026-12-12 | #15 (context correction) recorded before any #15 run on a real SAE. **Status:** descriptive throughout; point values and 95% intervals only, no presence/absence call at any lag, and it decides none of H1 to H4. **Code:** main `b9d67c5`; `context_correction.py` sha256 `0d04cff04fbaa5616f885117c1d05a938892775d60166a4b5ebc989041e928bf`, `lag_lift.py` sha256 `d640c231d9841cd5c4fd8e93b533023d45557f44db5db7daf3d0e1f38d580a27`; their constants are unchanged (MAX_TAU 8, MIN_MARGINAL 20, R_NULL 20, Q_FDR 0.10; 10 epochs, lr 5e-3, weight decay 1e-3, batch 256, fit seeds 0 and 1, 2000 bootstrap draws). **Pair selection** (fit documents only): symmetric screen q <= 0.10 with at least 10 co-occurrences, one-sided sign test over documents with BH at q = 0.10 and at least 5 documents with a nonzero difference, lift at least 2 times the reverse lift. **SAEs:** the 500M BatchTopK dictionaries (k = 20, M = 16,384, hook 9): non-deduped seed 0, deduped seed 0 beside it; seeds 1 and 2 reported if run, not pooled. **Documents:** `NeelNanda/pile-10k` at revision `127bfedcd5047750df5ccf3a12979a47bfa0bafa`, one document per row, the first 300 documents in dataset order with at least 256 tokens (200 fit, 100 evaluation), truncated to 256 tokens. **Known-answer gate** (decided 2026-12-08, non-deduped): `results/stage1/context_correction.csv:error_removed` for `diagonal` at lag 1 is below 0.01; `results/stage1/context_correction.csv:ci_lo` is above 0; `diagonal - shuffled past` is above 0; and `diagonal` at lag 1 is above `diagonal` at lag 32. The raw value is compared with the paper's 0.89% only if `diagonal, shuffled past` is within 0.001 of zero; otherwise `diagonal - shuffled past` is compared. A failed gate is reported with its numbers. **Reported:** at lags 1, 2, 4, 8, `pairs - diagonal_top` (main), `diagonal+pairs - diagonal+symmetric`, `pairs - random_pairs`. Zero selected pairs at a lag is reported as such. Nothing here is changed after a value is read. | #15; the code (PR 138) computes these and applies none of them. |
| 2026-12-13 | H3's observed `R_tau` is deterministic because it uses eval-mode, teacher-forced model passes. The observed CI therefore resamples held-out examples only; direction-shuffle seeds × examples define the null interval. Repeated seed rows remain for the frozen CSV shape but do not count as independent observed samples. No H3 result has been run. | Stage 2 runner review found that duplicating each deterministic H3 example once per seed would artificially narrow its confidence interval. |

**Disclosure for the 2026-12-12 context-correction entry:** a separate side measurement regressed the deduped 500M SAE's residual on earlier **activations** (not SAE codes, no pair selection): a dense past-only map removed about 10% of the k = 20 residual, and about 1.7% once the current position was also given. No lag lift, pair list or context correction has been computed on any real 16k dictionary. The extra gate conditions were written on 2026-12-08, before both numbers; the "within 0.001 of zero" bound is new in this row.

The 2026-12-12 context-correction entry and this disclosure were frozen by sha256 (14024c9785d9c455e39ae1bb1c964f982b8a8e04468c68676530a341168ce9ad) on 2026-12-12, before the run, and added to this file after it, as with the 2026-11-23 epiplexity runs. The frozen file and the results are in `docs/stage1_evidence/context_correction/`. The frozen file also holds a row on H4 arm 6; it is left out here because arm 7 was cut (#24), so the comparison it governed will not be computed.
