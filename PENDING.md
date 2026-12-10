# Final report and remaining experiments

Last revised 2026-12-09, against `6d91ead`. The repo-wide index of work is
`TICKETS.md`; this file is only what stands between the current evidence and a
report that can be submitted, split by how conclusive that report is meant to
be.

**The submission deadline is 2026-12-15 — six days from this revision.** That
date is the owner's, recorded here on 2026-12-09; the authoritative instructions,
time zone, format and portal still have to be pinned in
[#102](https://github.com/sagnikc395/seq-level-temporal-saes/issues/102) and the
scope recorded in [#106](https://github.com/sagnikc395/seq-level-temporal-saes/issues/106).
Every estimate below is sized against the 15th.

## Decision for submission

**Target scope: Stage 1, plus Stage 3 trained on Unity, plus a reduced Stage 2
if the judge scores by the 13th.** Every experiment that is still worth running
runs on Unity, because Unity is the only machine in reach with array capacity —
`train_grid.sh` submits one array per size class at `STSAE_THROTTLE=8` on
`gpu-preempt` with `--requeue`, so 21 rows cost about as much wall time as 3 did
on COOK. That is the difference between a single descriptive Stage 3 row and the
headline K sweep at three seeds.

H1 is reported as inconclusive whatever happens: a conclusive H1 needs a new
pre-registered prospective study, which is protocol time, not GPU time, and no
amount of Unity changes it. The fresh shared-vs-separate reader comparison stays
the Stage 1 headline once its sign-offs land.

Each stage is severable, and the cut dates in *The Unity plan* say when to drop
which. In descending order of what the paper gains per hour spent: Stage 3
headline (H4, first learned-dictionary number in the project) > Stage 2 reduced
(H2/H3 on one behavior) > the Pareto block > Gemma (#34, still last).

The [December 8 internal freeze](https://github.com/sagnikc395/seq-level-temporal-saes/pull/132)
used [`6c2e039`](https://github.com/sagnikc395/seq-level-temporal-saes/tree/6c2e0392ea325e404025986bcf970ed9b0c9a13e)
as its evidence snapshot. It admitted archived H1 and kept the fresh comparison
in internal review.

**A Stage 1 report is not a conclusive report on the proposal.** The proposal
registers four hypotheses; only H1 has a read, and that read is inconclusive.
H2, H3 and H4 have no measured number at all — the committed
`results/stage2/arms.csv` and `results/stage3/core.csv` rows still carry
`git_sha=example`, and `results/stage3/temporal_use.csv` and the untracked
`results/stage3/effective_duration.png` come from the `dummy-*` runs, not from
trained weights. *The Unity plan* is how H4 and, if it fits, H2/H3 acquire one
by the 15th; *What a full conclusive report still needs* is the longer chain
those runs are a reduced version of.

## What the report can conclude today

| Question | Result and limits |
| --- | --- |
| Does the registered four-token, control-adjusted gap support H1? | **Inconclusive.** At `K=4`, structural `G` is +0.0287 on standard Pythia-160M and +0.0181 on deduped Pythia-160M, both below the registered 0.03 threshold. The variants share test items. Entities hit the single-reader ceiling, and language switch was descriptive. [Registration](PREREGISTRATION.md) · [Archived results](docs/stage1_results.md) |
| Which reader did better on the fresh structural task? | On deduped Pythia-160M at hook 9, shared minus separate AUROC is **+0.0177 [0.0084, 0.0270]** on **1,000 held-out records from 500 documents**. The paired 95% interval excludes zero for this specific reader comparison. The secondary shared-minus-single contrast is +0.0597 [0.0452, 0.0738], using the best single position within the four-token window. The 0.03 H1 threshold applies to the older control-adjusted `G`. [Saved contrasts](docs/workshop_results/paired.json) · [Fresh analysis plan](docs/workshop_analysis_freeze.md) |
| Is the temporal premise worth pursuing at all? | **Go**, descriptively. The epiplexity go/no-go passed on all five seeds (`rho` 0.097–0.177, `results/stage1/epiplexity.csv`, #16 closed). This licenses the Stage 3 sweep; it is not evidence for any of the four hypotheses. |
| Are the intervention or learned-dictionary hypotheses resolved? | **Not yet, and both are now runnable.** No job has ever landed on Unity, but the whole Stage 3 chain exists there (`uv_sync` -> `00_cache_acts` -> `05_check_acts` -> `90_smoke` -> `train_grid` -> `20_eval_core` -> `30_tables` -> `35_sync`), and Stage 2's injection, generation, judge-staging, direction and regeneration code is implemented and tested — what is missing is listed in *H2 and H3*. The Unity pilot needs no PI account and is the insurance run. [Stage 2 #21](https://github.com/sagnikc395/seq-level-temporal-saes/issues/21) · [Stage 3 #30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30) · [Unity pilot](README.md#pythia-pilot-with-repository-only-write-access) |

## Blockers before any cluster run or evidence bundle

The SLURM/Unity portability refactor **has landed** — `scripts/slurm/_setup.sh`
is tracked, `env.sh` is gone, and the working tree is clean at `6d91ead`, so the
launch procedure `CLAUDE.md` documents is now the one on `main`. The three BLAS
thread pins #117 added live in `_setup.sh`. What remains:

1. [ ] **Verify Unity before queueing anything — this gates the whole plan.**
   `scripts/slurm/_ladder.sh` says in its own header that the partitions, the
   `a100|vram40` constraint and the account are *guesses, checked once on day
   one*. Nothing in this project has ever run on Unity; Stage 1 ran on COOK. So:
   export the PI account as `STSAE_PI`, then
   `sacctmgr show assoc user=$USER format=account,partition`,
   `sinfo -o "%20P %10l %10D %N" | sort -u`, `sinfo -o "%20N %40f" | sort -u`,
   `sbatch scripts/slurm/uv_sync.sbatch` (wait for it), and
   `bash scripts/slurm/pipeline.sh --dry-run`. Record the corrected values as
   `_ladder.sh` defaults, not as per-submit overrides. Only the owner can do
   this. **Submit `sbatch scripts/slurm/91_pythia_pilot.sbatch` the same hour as
   insurance** — it needs no PI account and no shared scratch, builds its own
   hook-9 cache in the checkout, and is the fallback training demonstration if
   the shared path cannot be made to work.
2. [ ] **Fix the salted-hash flake in `tests/test_gap.py:148`.**
   `seed=seed + hash(layer) % 10000` re-randomizes the synthetic sweep per
   process, so `test_g9_determinism` fails under `PYTHONHASHSEED=3` and passes
   under 1/2/4/5/6/7/8. It will flake the independent final verification run
   (#111) at the worst possible moment. Replace it with a stable offset. The CI
   time cap is already fixed (`gates.yml` is at `timeout-minutes: 60`).
3. [ ] **Build real behavior records, or Stage 2 cannot report anything.**
   `data/behaviors/` holds only `example_handwritten.jsonl`, 20 records; #18
   needs >=100 positives, and `steer/sweep.py:sweep_alpha` *refuses* synthetic
   records in `results/stage2/arms.csv` by design, so `steer/_synth.py` is not a
   way around this. The builders in `src/stsae/measure/behaviors/` are the ones
   that produced 1,000 structural records on COOK, so this is a run, not new
   code. Pick one behavior (structural is the proven one) and build it on Unity
   in the same pass as the activation cache.
   [#7](https://github.com/sagnikc395/seq-level-temporal-saes/issues/7) · [#8](https://github.com/sagnikc395/seq-level-temporal-saes/issues/8) · [#49](https://github.com/sagnikc395/seq-level-temporal-saes/issues/49)
4. [ ] **Decide what happens to `results/stage3/effective_duration.png`.** It is
   produced by `eval/temporal_use.py` from the `dummy-*` run directories. It is
   fine as a plumbing check and must not reach a figure, a table or the bundle;
   either gitignore it or regenerate it from a verified run (#31, #33). The same
   applies to the `example`-sha rows in `results/stage2/arms.csv` and
   `results/stage3/core.csv`: they are schema fixtures, and `results/SCHEMA.md`
   should be the only thing citing them.

## The Unity plan

Written 2026-12-09 for a 2026-12-15 deadline, with **every remaining experiment
placed on Unity**. Queue work starts first because it is the only thing with
lead time; the writing runs beside it, never after it. Each day's commands are
the ones in `README.md#cluster-unity--slurm` — nothing here needs a new script.

### Day 0 — Dec 9: make Unity real

```bash
export STSAE_PI=<pi-account>            # blocker 1 verifies this is right
mkdir -p logs/misc logs/cache logs/train logs/eval
sbatch scripts/slurm/uv_sync.sbatch     # once, wait for it
sbatch scripts/slurm/91_pythia_pilot.sbatch          # insurance, no account needed
bash scripts/slurm/pipeline.sh --dry-run             # must pass preflight.sh
```

Also today, because they gate submission rather than code: record the target and
format (#102) and the scope (#106), and get #47 answered — one paragraph on the
go/no-go's scope and whether calibration check C1's failure changes the `go`.
**The grid is not submitted before #47 lands.**

### Day 1 — Dec 10: inputs and the smoke gate

```bash
STSAE_CACHE_TOKENS=50000000 sbatch scripts/slurm/00_cache_acts.sbatch   # 8-task array
STSAE_CACHE_TOKENS=50000000 sbatch scripts/slurm/05_check_acts.sbatch   # #3/#45 gate
sbatch scripts/slurm/90_smoke.sbatch                                    # FVE > 0.5
sbatch scripts/slurm/stage_judge.sbatch                                 # judge weights, offline
```

50M tokens, not 150M: the 150M shard is ~230 GB against a `/work` quota nobody
has checked, and 50M is the size the epiplexity jobs already ran at. Build the
Stage 2 behavior records in the same window (blocker 3) — they need the same
model and hook, so they ride along with the cache pass.

### Day 2–3 — Dec 11–12: the headline sweep, three seeds

```bash
bash scripts/slurm/train_grid.sh --dry-run     # 2 rows, 100 steps — ALWAYS FIRST
bash scripts/slurm/train_grid.sh baselines headline      # rows 0-20
```

Rows 0–20 are the six token-local baselines (`batchtopk` and `tsae` at `K=1`)
plus Conv at `K in {1,2,4,6,8}`, **all three seeds** — 21 rows at ~8 h each,
~170 GPU-hours, which at `STSAE_THROTTLE=8` on `gpu-preempt` is roughly a day
and a half of wall time. This is what Unity buys over COOK: across-seed spread
on the H4 contrast instead of one descriptive row. Run `eval/motifs.py:taxonomy`
on the **first** checkpoint, not the last.

```bash
sbatch scripts/slurm/20_eval_core.sbatch
sbatch scripts/slurm/30_tables.sbatch
sbatch scripts/slurm/35_sync.sbatch       # compact files off scratch, #105
```

Then export the kernels (#33) — that artifact is also Stage 2 arm 7's input.

**Cut rule.** If the smoke gate has not passed by the end of Dec 11, drop to the
seed-0 cut `--array=0,3,6,9,12,15,18` (7 rows) and report it as descriptive. If
*that* has not started by the end of Dec 12, drop Stage 3 claims entirely and
keep the pilot as a training demonstration.

### Day 3–4 — Dec 12–13: Stage 2, reduced

Three code pieces, all small, none of them cluster work:

1. `steer/sweep.py` — `sweep_alpha` and `success_coherence_auc` (#21). The
   span-filtering and synthetic-refusal guards are already written; what is
   missing is the curve and its area.
2. A driver that loops behavior × arm × α through `generate_completions` →
   `judge.score_file` → `arms.csv`, and `write_regeneration_results` for `R_τ`.
3. `steer/kernel_arm.py` + `arms.py:_build_conv_kernel` — arm 7 (#24), once #33
   has exported kernels. Fix the kernel-selection rule **before** scoring.

Then one behavior, 7–8 arms, 3–4 α values, norm-matched at the registry
boundary. `preflight_judge.sh` first; the judge id and seed go in every row.

**Cut rule.** If the judge has not scored by the end of Dec 13, Stage 2 reports
the mechanism and its five control arms with no AUC, and `arms.csv` keeps its
schema fixtures. Do not let Stage 2 eat the verification day.

### Day 5–6 — Dec 14–15: close it

Independent regeneration from a clean checkout, the three standing gates at the
final revision, `make_tables.py` for **stages 1, 2 and 3**, the claim audit
(#110) extended to whatever new rows exist, then approvals, upload, receipt and
the evidence bundle off scratch (#107).

### Who does what

| Owner | Dec 9–11 | Dec 12–13 | Dec 14–15 |
| --- | --- | --- | --- |
| Sagnik | Unity verification, cache, smoke, grid | eval, tables, kernel export, `paper/stage3.tex` | reviewer on the regeneration, submit |
| Deepesh | #47, behavior records, #96/#97/#99 sign-offs | Stage 1 figures, strata | claim audit, approvals |
| Harish | judge staging, `sweep.py` + driver | Stage 2 run, `paper/stage2.tex`, Methods/appendix | independent regeneration, final PDF |

### What stays out of scope

A conclusive H1 (new prospective study — protocol, not compute), the full 36-row
grid at 150M tokens, the Pareto block (rows 21–35, add only if the queue is kind
on the 12th), and Gemma-2-2B (#34). Each is a stated limitation, not an attempt.

## Submission checklist

1. [ ] **Confirm the target.** The deadline is the 15th; what is still unrecorded
   is whether this is the course report, a workshop paper, or both, with the
   authoritative instructions, time zone, required deliverables and experiments,
   format and page limits, anonymity requirements, and portal access. The current ACL
   review layout is a working draft. If the course explicitly requires Stage 2
   or 3 results, confirm what progress evidence the instructor will accept
   before expanding the run plan. [#102](https://github.com/sagnikc395/seq-level-temporal-saes/issues/102) · [#106](https://github.com/sagnikc395/seq-level-temporal-saes/issues/106)
2. [ ] **Decide whether to admit the fresh result.** The scores and paired analysis
   are on `main` through PR #126. Deepesh's strata, tokenized examples, and
   near-duplicate audit are already written on the replication branch through
   PR #127. Review and land the report-relevant outputs on `main` and record
   Sagnik and Harish's sign-offs. Disclose that COOK records place the plan
   before the test read and the git commit came after it. Also disclose the
   near-duplicate hits and the sensitivity excluding three flagged test
   documents: +0.0173 [0.0082, 0.0266]. Show the descriptive strata with
   counts. Use saved scores for verification and keep the existing test read
   closed. If this review misses the actual deadline, finalize the archived
   Stage 1 report and remove the fresh claim from the abstract and main results.
   [Run evidence](docs/stage1_evidence/issue-96/RESULT.md) · [Branch audit](https://github.com/sagnikc395/seq-level-temporal-saes/blob/d57c3d69d04141f115eb253761d679d4ea3e0e10/docs/stage1_evidence/issue-97/RESULT.md) · [#96](https://github.com/sagnikc395/seq-level-temporal-saes/issues/96) · [#97](https://github.com/sagnikc395/seq-level-temporal-saes/issues/97) · [#99](https://github.com/sagnikc395/seq-level-temporal-saes/issues/99)
3. [ ] **Settle the framing of the reader contrast.** Decide whether to adopt the
   equal-parameter framing (`single` vs `window_tied`, both 768 weights, +0.045
   standard and +0.034 deduped) as the main argument. If adopted, the sentence
   naming which contrast the 0.03 rule was registered against travels with it
   everywhere, so the gain cannot read as overturning the registered verdict
   after the fact. #110 already requires both readings be stated separately, so
   the paper is defensible without this; it is an upgrade, and it is the one
   upgrade that can damage the paper if done carelessly.
   [#120](https://github.com/sagnikc395/seq-level-temporal-saes/issues/120) · [#110](https://github.com/sagnikc395/seq-level-temporal-saes/issues/110)
4. [ ] **Finish the manuscript and audit the claims.** `paper/manuscript.tex`
   currently inputs only `introduction`, `related` and `stage1`; there is no
   conclusion section and the author block is empty. Harish completes Methods,
   appendix, availability, and the conclusion. Include the tokenized pair
   construction, fit/select/test split by document, one test read, reader
   equations and weight counts (768 single/shared, 3,072 separate), and offset
   selection by select-split AUROC among `τ=0…3`. Trace each reported claim
   to an artifact and replay command. Explain the constructed task, finite
   sample, one fresh backbone and hook, and the original entities condition
   on H2/H4. Keep the original H1 verdict in the abstract and conclusion.
   [#37](https://github.com/sagnikc395/seq-level-temporal-saes/issues/37) · [#109](https://github.com/sagnikc395/seq-level-temporal-saes/issues/109) · [#110](https://github.com/sagnikc395/seq-level-temporal-saes/issues/110)
5. [ ] **Independently regenerate and verify the final PDF.** A second person
   replays the admitted calculations from a clean checkout, runs the standing
   checks at the final revision, and checks the abstract, figures and tables,
   references, and page limits. Verify licenses, access to the linked artifacts,
   and anonymity of the PDF metadata and supplements where required. Resolve
   any replay dependency on the frozen JSONL or COOK logs before making that
   artifact part of the submission. [#111](https://github.com/sagnikc395/seq-level-temporal-saes/issues/111) · [#112](https://github.com/sagnikc395/seq-level-temporal-saes/issues/112)
6. [ ] **Admit the Stage 2 and Stage 3 numbers, if they exist.** Replace the
   `example`-sha rows, rerun `analysis/make_tables.py --stage 2` and `--stage 3`,
   extend the claim audit (#110) and the independent regeneration (#111) to the
   new rows, and state the seed count and token budget next to every Stage 3
   number so nobody reads a 50M three-seed sweep as the registered 150M one.
   Each stage that missed its cut date is a limitation sentence instead.
7. [ ] **Sign off and submit.** Confirm written approval from all authors, author
   order and affiliations, and required forms. Upload, download and verify the
   submitted PDF, then save the receipt and the exact evidence bundle off
   scratch. [#107](https://github.com/sagnikc395/seq-level-temporal-saes/issues/107)

Lead and reviewer pairs are recorded in #103: Deepesh and Harish for data and
scoring, Deepesh and Sagnik for figures, Harish and Sagnik for the manuscript,
Sagnik and Deepesh for submission.

The current draft compiles with typesetting warnings and its 132 Stage 1
values regenerate byte for byte. The independent final check is still pending.

```bash
uv run python analysis/make_tables.py --stage 1 --results results --out /tmp/stsae-stage1-tables
uv run python analysis/workshop_numbers.py --out /tmp/stsae-stage1_numbers.tex
cmp /tmp/stsae-stage1_numbers.tex paper/stage1_numbers.tex
make -C paper
```

## What a full conclusive report still needs

Everything in this section is unrun. It is listed as a dependency chain because
each item gates the next, and the GPU cost is almost entirely in steps 2 and 5.
Nothing here can be reported as a result until the three standing gates pass at
the revision that produced it (`CLAUDE.md`, `PLAN.md 8`).

### A conclusive H1

Plan a **new prospective Stage 1 study**. First use development data and
planted-gain calibration to choose a reader or statistic with adequate
sensitivity around the target effect and a behavior with room above the
single-position baseline. Set the sample size for the intended precision.
Freeze the behavior, test rule, effect threshold and exclusions before
scoring a new document-disjoint holdout. Read that holdout once and report
the outcome under the new plan. The original H1 verdict stays as recorded.
The saved larger-window and layer sweeps are descriptive, and SAE smoke
training measures reconstruction. [Registered verdict rule](PREREGISTRATION.md) · [Sensitivity and rationale for an H1 redo](docs/stage1_results.md#what-we-suggest-next-for-discussion)

Supporting, both optional and both cheap only if folded into a pass that is
already happening: the fresh-sample layer profile beyond hook 9
([#101](https://github.com/sagnikc395/seq-level-temporal-saes/issues/101)) and
Pythia's own next-token probability for the closer, logged from the same forward
pass as the activations, as a behavioural measure beside the probe AUROCs
([#122](https://github.com/sagnikc395/seq-level-temporal-saes/issues/122) — mind
the off-by-one against position 0).

### H4, the learned dictionary (Stage 3)

1. [ ] **Re-establish the K=1 identity gate** on positions `G` at the fixed
   scale `c`, for both the BatchTopK and the threshold inference path, with
   `models/sae.py` kept as an independent implementation. Until this passes,
   no Conv-vs-BatchTopK number means anything.
   [#29](https://github.com/sagnikc395/seq-level-temporal-saes/issues/29)
2. [ ] **Cache and verify the activations.** `python -m stsae.cache_acts` for the
   Pythia-160M layer-8 shard, then `05_check_acts`. Window-level shuffling and
   the `x_s = c·h_{s+1}` convention are what the check is for. The full
   150M-token shard is what a conclusive H4 wants; for the 15th the scope is
   **50M**, the size the epiplexity jobs already ran at.
3. [ ] **Pass the smoke gate**: FVE > 0.5 on 1M tokens
   (`sbatch scripts/slurm/90_smoke.sbatch`) before the grid spends GPU-hours.
4. [ ] **Run the taxonomy early-warning check on the first checkpoint**, not the
   last. If >90% of Conv kernels classify as `onset`, the temporal capacity is
   unused and the premise is in trouble — that is a finding to report, and it
   changes the rest of the plan. `eval/motifs.py:taxonomy`.
5. [ ] **Train the matched K sweep** with the real K=1 pair, resume on, after a
   `--array=0-1 --export=ALL,STSAE_MAX_STEPS=100` dry run. Arms matched on
   *effective* L0, with all three sparsity numbers recorded and the mean write
   count within ±10% of 20 or the run aborts.
   [#30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30)
   A conclusive H4 is all 36 rows, three seeds, 150M tokens. For the 15th it is
   rows 0–20 at three seeds on 50M tokens (`train_grid.sh baselines headline`),
   with the 7-row seed-0 cut as the fallback — see the cut rules in *The Unity
   plan*.
6. [ ] **Evaluate into the frozen schema**: real rows in
   `results/stage3/core.csv` and `temporal_use.csv`, replacing the `example`
   fixtures, and regenerate the figures from those runs.
   [#31](https://github.com/sagnikc395/seq-level-temporal-saes/issues/31)
7. [ ] **Export the learned kernels** in the frozen schema, which is also the
   input Stage 2 arm 7 needs.
   [#33](https://github.com/sagnikc395/seq-level-temporal-saes/issues/33)
8. [ ] **Record every attempt in the run ledger** and copy the compact part off
   scratch; `/work` is purged after 30 days with no undo.
   [#105](https://github.com/sagnikc395/seq-level-temporal-saes/issues/105)
9. [ ] **Write the Stage 3 section and its limitations.** No `paper/stage3.tex`
   exists. [#39](https://github.com/sagnikc395/seq-level-temporal-saes/issues/39)

### H2 and H3, intervention (Stage 2)

More of this exists than the November notes said. **Implemented and tested:**
`clamping.py` (mechanism, five control arms), `inject.py` (norm accounting,
`rescale_to_alpha`), `generate.py` (seeded completions persisted per
behavior/arm/alpha), `judge.py` (pinned local judge, offline staging, CLI,
`score_file`, `replay`), `directions.py` (difference-in-means, single and
window), `regeneration.py` (`R_τ`, a random-direction null, bootstrap
intervals, `write_regeneration_results`), with `tests/test_{inject,generate,
judge,judge_staging,regeneration,steer_arms,stage2_arms,control_arm}.py`
covering them. What is actually left:

1. [ ] **`steer/sweep.py`: `sweep_alpha` and `success_coherence_auc`** (#21).
   Both raise today. The span filter against `G` (#41) and the refusal of
   synthetic records are already written above the raise, so this is the curve
   and its area, nothing else.
   [#21](https://github.com/sagnikc395/seq-level-temporal-saes/issues/21)
2. [ ] **A driver**: behavior × arm × α through `generate_completions` →
   `judge.score_file` → `results/stage2/arms.csv`, plus
   `write_regeneration_results` for `R_τ` after first-slice-only injection. One
   entry point, no per-experiment wrappers. Norm matching stays at the registry
   boundary (`steer/arms.py`) — a win explainable by injection magnitude is not
   a result.
3. [ ] **Real behavior records with ≥100 positives** — see blocker 3. Without
   them nothing can be written to `arms.csv` at all.
4. [ ] **Score with the real judge**, judge id and seed in every row, after
   `preflight_judge.sh`. Compute nodes have no outbound internet, so
   `stage_judge.sbatch` must have staged the weights first.
5. [ ] **Add arm 7, the Conv-SAE kernel arm**: `kernel_arm.py:select_kernel` and
   `build_kernel_schedule` plus `arms.py:_build_conv_kernel` all raise `#24`
   today. Depends on #33, and the kernel-selection rule is fixed before scoring.
   [#24](https://github.com/sagnikc395/seq-level-temporal-saes/issues/24)
6. [ ] **Write the Stage 2 section.** No `paper/stage2.tex` exists.
   [#38](https://github.com/sagnikc395/seq-level-temporal-saes/issues/38)

### Cross-cutting, if the scope grows

- [ ] A Stage 1 → Stage 2 → Stage 3 report needs one consistent story about
  which behaviors, layer and model are shared across stages. The archived H1
  rows are non-deduped Pythia-160M layer 8; the fresh read is deduped at hook 9;
  Stage 3 is specified on Pythia-160M layer 8. State the alignment or the lack
  of it, and never pool readings across variants
  (`docs/stage1_evidence/README.md`).
- [ ] Rerun `analysis/make_tables.py` for stages 2 and 3 once real CSVs exist,
  and extend the claim audit (#110) and the independent regeneration (#111) to
  cover them.
- [ ] Gemma-2-2B layer 12 as a second-model repeat stays a stretch and should be
  the last thing considered, after H4 has one real number.
  [#34](https://github.com/sagnikc395/seq-level-temporal-saes/issues/34)

## Deferred work

| Work | What remains |
| --- | --- |
| Calibration and AxBench | Keep the calibration figure out of the frozen bundle. The newer results are branch-only, the no-gain gate missed, and the uniform-weight anchor is pending. AxBench PR #94 has merged. Finish the one-read ledger and review the post-extraction layer-0 rule and its impact before citing the control. [#98](https://github.com/sagnikc395/seq-level-temporal-saes/issues/98) · [#115](https://github.com/sagnikc395/seq-level-temporal-saes/issues/115) · [#108](https://github.com/sagnikc395/seq-level-temporal-saes/issues/108) |
| Extra Stage 1 experiments | Standard Pythia on the fresh items is an optional robustness check on shared test items. Extra layers, rhyme, cross-delimiter transfer, and context correction are follow-up. [#100](https://github.com/sagnikc395/seq-level-temporal-saes/issues/100) · [#101](https://github.com/sagnikc395/seq-level-temporal-saes/issues/101) · [#10](https://github.com/sagnikc395/seq-level-temporal-saes/issues/10) · [#116](https://github.com/sagnikc395/seq-level-temporal-saes/issues/116) · [#15](https://github.com/sagnikc395/seq-level-temporal-saes/issues/15) · [#13](https://github.com/sagnikc395/seq-level-temporal-saes/issues/13) |
| Unity slot | **Decided 2026-12-09: no second model.** Row 3 of #104's table; #104 is closed and the record is below. [#104](https://github.com/sagnikc395/seq-level-temporal-saes/issues/104) · [#100](https://github.com/sagnikc395/seq-level-temporal-saes/issues/100) · [#110](https://github.com/sagnikc395/seq-level-temporal-saes/issues/110) |
| Backup and ledger | The compact Stage 1 restore is verified and #54 is closed. Backfill missing COOK accounting and uncommitted artifacts for #105. Preserve and independently verify the artifacts cited by this report before submission. [Restore record](docs/stage1_evidence/issue-105/RESULT.md) · [#105](https://github.com/sagnikc395/seq-level-temporal-saes/issues/105) |

## Unity slot decision (#104)

**Decided 2026-12-09, before any second-model activation exists: do not run the
optional standard-Pythia check. Row 3 of #104's table — a stated single-model
limitation.** This is reversible until an extraction starts; it is recorded
here because #104 fixes the rule before the number, not after. Committed in
`ba8c2b3` (PR #136); #104 is closed.

| Field | Value |
| --- | --- |
| Cluster | COOK, the same cluster that produced the fresh structural replication. This row is about the optional second *model* only; it does not reserve Unity, and as of 2026-12-09 every remaining Stage 2 and Stage 3 experiment is placed there (*The Unity plan*). #117 landed the three BLAS thread pins that `rehearsal.py:14` asserts on; they live in `scripts/slurm/_setup.sh`, now on `main`. |
| Model used | `EleutherAI/pythia-160m-deduped` @ `582159a2dfe3e712a8d47ae83dec95ae3bde8e7e`, hook 9, float32 (`docs/workshop_analysis_freeze.md`). |
| Model declined | `EleutherAI/pythia-160m` @ `50f5173d932e8e61f858120bcb800b97af589f46`, the non-deduped variant behind the archived `results/stage1/gap.csv` rows. |

**Reason.** #104's own gate spends the slot only "if the GPU is idle and #96
through #99 are done". They are not: the replication's co-author sign-offs and
strata review are open (#96, #97), the calibration summary missed its no-gain
gate (#98), and the main figure is deferred from the bundle (#99). The slot is
also contended — Stage 3 has a concrete, higher-value use for idle COOK time in
the 150M cache and the FVE > 0.5 smoke gate (#30), which gate a claim the paper
does not yet have at all. A deduplication robustness line on shared test items
is worth less than the first learned-dictionary number.

**Limitation text that follows, for #110 and the manuscript.** The confirmatory
read uses one model family, one variant and one hook: deduped Pythia-160M at
`hidden_states[9]`. No deduplication robustness check was run, so the result is
not known to transfer to the non-deduped variant that the static EleutherAI
SAEs target, and the two residual streams are not aligned. The archived
`gap.csv` rows come from the non-deduped variant and are reported separately;
the two readings are never pooled, because both variants share test items and
neither is an independent replication of the other
(`docs/stage1_evidence/README.md`).

**What would reopen this.** If COOK sits idle after #96–#99 land, row 1 is
still the right choice: both variants sequentially on COOK, with #100's
`coef_sha256` parity line against `rehearsal.py` job 3799 produced first. Row 2
— the two variants on different clusters — stays ruled out, with or without a
free slot.
