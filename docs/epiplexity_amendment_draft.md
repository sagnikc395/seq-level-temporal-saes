# DRAFT amendment to PREREGISTRATION.md §6, §8 and §10 (#16): not applied, not frozen

**Superseded (2026-12-08). Do not apply.** This was written before any run. The runs exist now: see `results/stage1/epiplexity.csv` and `PREREGISTRATION.md` §6 and §10. Kept as history.

Status: draft for the Stage 1 owner's approval. Nothing here has been merged, and no 50M-token run, no area and no ρ exists.
The only training runs so far are a 200-step natural/shuffled smoke pair (K=8, 800k tokens) used to check that the trainer and the
`shuffle_tokens` flag run and to time the GPU; no area or ρ was computed from them.

Motivated by design review of #16 before any GPU run. Blockers found: the loss mask makes a full-window permutation score different
vectors in the two orders; a resumed run replays its data; the AuxK term switches on partway through and differs between orders;
and `k = round(20/8) = 2` gives 16 writes, outside the ±10% write rule.

## §6 — definitions, inserted after "over 3 seed pairs, each pair sharing a seed." (which becomes "over 5 seed pairs")

- **Runs.** K=8, M=2048 (`param_matched`), **k=2.5** (20 effective writes at K=8; `batch_topk` rounds `k·B·L`), Pythia-160M layer 8,
  50M tokens, `log_every=1`, 5 seed pairs (seeds 0–4), `data.shuffle_from=7`.
- **Shuffled arm.** Permutes only the positions the loss scores, `s ∈ [K−1, L)`, so both orders score the same vectors at every step.
  The permutation uses its own generator; the stream of windows is identical in both arms.
- **Area.** `A` is **signed** (a curve that dips under its own `L_f` counts negative; no clipping) and integrates the **mse term only** (AuxK excluded; `loss` is reported alongside), by the trapezoid rule over tokens seen,
  from the first logged step. The final loss `L_f` is the mean mse over the last 1% of steps.
- **Refused runs.** A run whose log shows a resume, or whose token count, step count or lr schedule differs from its pair, is refused.
- **Interval.** `ρ_i` per pair, `ρ̄` their mean, and the 95% interval is a t-interval over the 5 values (4 degrees of freedom, t = 2.776).
  "CI excludes 0" therefore needs `ρ̄ / se > 2.776`.

## §6 — secondary and descriptive statistics (exploratory; cannot decide on their own, #44)

| Role | Statistic | Column in `results/stage1/epiplexity.csv` | Threshold |
|---|---|---|---|
| secondary | S1: `ρ` with both areas started at the first step whose logged lr is at its peak, i.e. the end of that run's lr warmup (logged step 611 of 12,207; step 101 of 2,000), `L_f` unchanged | `rho_post_warmup` | decides only under the insensitivity rule |
| descriptive | S2: `1 − L_f,nat / L_f,shuf`, per pair | `final_gap` | none |

## §6 — calibration, fixed before it is run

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

## §8 — two new registry rows

`results/stage1/epiplexity.csv:rho_post_warmup` (S1, #16) and `results/stage1/epiplexity.csv:final_gap` (S2, #16); also added to
`analysis/make_tables.py:SCHEMA`, `results/SCHEMA.md` and the committed example CSV.

## §10 — amendment row

| Date | What changed | Why |
|---|---|---|
| 2026-11-xx | §6: definitions made explicit (mse not loss; permute `[K−1, L)`; `log_every=1`; resumed runs refused; t-interval, now 5 seed pairs; k=2.5); S1 and S2 added as secondary/descriptive; calibration C0–C3 and the insensitivity rule written before any run. | #16 design review; written before any 50M-token run exists. |
| 2026-11-22 | §6: C0 recorded as FAILED as written; C0′ (step-1 forward agreement ≤ 1e-6) added; C3 pinned (λ=0 cache, C3a, C3b); signed area, S1 start (first peak-lr step), multi-λ and "sensitive" cases of the insensitivity rule made explicit. | C0 was mis-specified (no correct implementation matches to 1e-5 at every training step once the summation order changes); C0′ and C3 were written after the C0 result was seen; the area sign, S1 start and rule clarifications after the metric-code review. All before any C1–C3 result was read. |

## Order of work

1. Approve this text (advisor-approved on the user's instruction). 2. Write `measure/epiplexity.py` and its tests, get the metric-code review, and compute
every calibration number with that module. 3. Run C0′–C3 while it is under review. 4. Open one PR containing the text, the code and the calibration
results (the user's yes needed to push or open it). 5. Merge. 6. Apply the insensitivity rule. 7. Run the 5 real pairs.
Any later edit to this text is recorded as an amendment and the affected result is reported as exploratory.
