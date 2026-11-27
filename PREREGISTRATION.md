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
  over documents already implemented in `measure/gap.py`. Stage 2 and Stage 3
  use a bootstrap over seeds × items, `n_bootstrap ≥ 10000`, recorded in the
  CSV.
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
| **H2** | success–coherence AUC, arm 3 − arm 2 | `results/stage2/arms.csv:auc` | `ΔAUC ≥ 0.05` and its 95% CI excludes 0 |
| **H3** | `R_τ` for τ ≥ 1 after slice-0-only injection | `results/stage2/regeneration.csv:R_tau` | mean over τ ≥ 1 of `R_tau ≥ 0.20` and CI above the shuffled-direction null |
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
| **primary** | AUC(arm 3) − AUC(arm 2), K=4, primary behavior | `results/stage2/arms.csv:auc` | `ΔAUC ≥ 0.05` on a [0,1] AUC scale, 95% CI excludes 0 |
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
| **primary** | mean `R_tau` over τ ≥ 1 | `results/stage2/regeneration.csv:R_tau` | ≥ 0.20 **and** CI lower bound above `null_hi` |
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

over 3 seed pairs, each pair sharing a seed.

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
| `results/stage2/arms.csv` | `arm` | 1–8, as numbered in `PLAN.md` 3.2 | #21 |
| `results/stage2/arms.csv` | `behavior` | behavior the arm was graded on | #21 |
| `results/stage2/arms.csv` | `K` | injection window length | #21 |
| `results/stage2/arms.csv` | `alpha` | total injection norm for this point | #21 |
| `results/stage2/arms.csv` | `success` | judge concept-success score at this α | #21 |
| `results/stage2/arms.csv` | `fluency` | judge fluency score at this α | #21 |
| `results/stage2/arms.csv` | `auc` | area under this arm's success–coherence curve | #21 |
| `results/stage2/arms.csv` | `ci_lo` | 95% lower bound on `auc` | #21 |
| `results/stage2/arms.csv` | `ci_hi` | 95% upper bound on `auc` | #21 |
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
| `results/stage2/regeneration.csv` | `behavior` | behavior | #22 |
| `results/stage2/regeneration.csv` | `seed` | seed | #22 |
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
| 2026-11-26 | Added a report-only check `measure/control_check.py` (97.5% bound of the paired cluster-bootstrap difference, control − single at τ*, below 0 → `control_below_single`). `gap.py` is unchanged (its sha256 is pinned by `tests/test_run_behavior.py`); the check reuses gap.py's cluster draws and feeds no verdict rule, `passed` or p-value. Added **after** the Stage 1 result: the rule was fixed before the check was read on the saved scores, but the committed recompute output (control below single for structural, point estimates) had been seen. Re-running the unchanged frozen `gap.py` on the saved non-deduped scores first reproduced every G, S, D_L8, D_L0, CI bound and p-value of the committed `gap_A_v1_20261109.json` exactly. | #12 must-fail ("a control probe scoring below the best single position is flagged") |
