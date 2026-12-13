# TICKETS.md

Every piece of open work, as a GitHub issue on
[sagnikc395/seq-level-temporal-saes](https://github.com/sagnikc395/seq-level-temporal-saes/issues).
`PLAN.md` says what the project is; this says who does what next.

**Rules.** One ticket, one deliverable, one verification gate — with a
known-answer case and a must-fail case (`PLAN.md 8`). Every ticket's inputs are
already in the repo or synthetic, so **no ticket blocks on another person's run
to start**: you can write the code and pass the gate against
`tests/fixtures/tiny_acts.npz` or `tests/fixtures/results/dummy-*/` today. What does have an
order is the *number* a ticket finally reports — that order is the `Needs`
column below. A gate is never weakened to pass: a failing gate keeps the issue
open with the failure recorded in it.

Branch per person (`d/measure`, `h/steer`, `s/discover`), PR into `main`, and
the PR quotes the gate command and its output.

## Dependency format

Every issue body ends with this block, so whoever picks it up knows what has to
exist first and who is waiting on them without reading anyone else's code:

```markdown
### Dependencies
**Needs (hard):** #26, #28 — G and θ must exist; without them this measures nothing.
**Needs (soft):** #5 — build and gate against the fixture now, reconcile before merge.
**Blocks:** #30, #31
**Cross-owner:** #33 (Sagnik) — ping before you start, it is not on your branch.
**First move:** `src/stsae/models/sparsity.py` + its fixture test — needs nothing.
```

Reading the tables:

| Field | Means |
|---|---|
| `Needs` | Hard: the deliverable is not meaningful until these land. Write the code, but the reported number waits. |
| `~#n` | Soft: a contract or a schema. Build against the fixture now; reconcile with the real thing before merge. |
| `#n †` | Cross-owner dependency — the blocker is on someone else's branch. Say so in the issue before you start. |
| `Blocks` | Who is waiting on you. If this column is long, the ticket is on the critical path. |
| `—` | Nothing. Start today. |

**Critical path** — the longest chain in the graph, eight deep:

```
#4 -> #3 -> #16 -> #30 -> #33 -> #24 -> #21 -> #38
configs  cache  go/no-go  grid  kernels  arm 7  AUC  writeup
```

Slipping any of those eight slips the paper. The eight tickets that need
nothing at all — #1, #2, #4, #5, #6, #17, #25, #36 — are the safe things to
hand to whoever is free.

## Stage 0 — shared contracts

Frozen interfaces, the activation cache, the pre-registration. Everything else is written against these, or against the fixture, so nobody waits.

| # | Ticket | Owner | Hyp. | Needs | Blocks |
|---|---|---|---|---|---|
| [#1](https://github.com/sagnikc395/seq-level-temporal-saes/issues/1) | Extend tiny_acts.npz fixture with token ids and doc boundaries | Sagnik | — | — | #11, #14, #15 |
| [#2](https://github.com/sagnikc395/seq-level-temporal-saes/issues/2) | Freeze the behavior-record schema and ship a validator | Sagnik | — | — | #7–#10, #18 |
| [#3](https://github.com/sagnikc395/seq-level-temporal-saes/issues/3) | Cache Pythia-160M layer-8 Pile activations (50M + 150M tokens) | Sagnik | — | ~#4 | #12, #14, #16, #18, #30, #34 |
| [#4](https://github.com/sagnikc395/seq-level-temporal-saes/issues/4) | Trim configs to the proposal's scope (Pythia-160M, 16k, K_max=8) | Sagnik | — | — | #3, #16, #27, #30 |
| [#5](https://github.com/sagnikc395/seq-level-temporal-saes/issues/5) | Pre-register the thresholds and decision rules for H1–H4 | Sagnik | — | — | #13, #16, #21, #22, #31, #35 |
| [#6](https://github.com/sagnikc395/seq-level-temporal-saes/issues/6) | Freeze results/stage{1,2,3}/*.csv schemas and teach make_tables.py to read them | Sagnik | — | — | #13, #21, #22, #31, #32 |

Nothing in Stage 0 needs anything outside Stage 0. #5 blocks no code at all —
it blocks *reading* a result, so it must land before the first table, not
before the first commit.

## Stage 1 — measurement (H1)

Is the information actually spread over positions? Behaviors, probes, the gap, and the unlabelled versions (lag lift, context correction, epiplexity).

| # | Ticket | Owner | Hyp. | Needs | Blocks |
|---|---|---|---|---|---|
| [#7](https://github.com/sagnikc395/seq-level-temporal-saes/issues/7) | Behavior dataset: multi-token entities being written | Deepesh | H1 | #2 † | #11, #12, #18 † |
| [#8](https://github.com/sagnikc395/seq-level-temporal-saes/issues/8) | Behavior dataset: structural commitments (open quote, open bracket, announced list) | Deepesh | H1 | #2 † | #11, #12, #18 † |
| [#9](https://github.com/sagnikc395/seq-level-temporal-saes/issues/9) | Behavior dataset: the point where the text switches language | Deepesh | H1 | #2 † | #11, #12, #18 † |
| [#10](https://github.com/sagnikc395/seq-level-temporal-saes/issues/10) | Behavior dataset: rhyme planning *(rhyme cut, never built)*, plus the AxBench concept control set | Deepesh | H1 | #2 † | #11, #12, #18 † |
| [#11](https://github.com/sagnikc395/seq-level-temporal-saes/issues/11) | Probe trainer: single-position, window (K ∈ {2,4,6,8}), and matched control | Deepesh | H1 | #1 †, ~#7–#10 | #12 |
| [#12](https://github.com/sagnikc395/seq-level-temporal-saes/issues/12) | Compute Δ_K with bootstrap CIs, swept over layers | Deepesh | H1 | #11, #7–#10, #3 † | #13, #19 †, #21 † |
| [#13](https://github.com/sagnikc395/seq-level-temporal-saes/issues/13) | Stage 1 table and figure: Δ_K vs K per behavior and layer | Deepesh | H1 | #12, #6 †, #5 † | #37 |
| [#14](https://github.com/sagnikc395/seq-level-temporal-saes/issues/14) | Lag lift C_ij(τ) over a token-level BatchTopK SAE, with a shuffled null | Deepesh | H1 | #1 †, #3 †, #30 † (baseline row) | #15, #23 † |
| [#15](https://github.com/sagnikc395/seq-level-temporal-saes/issues/15) | Replicate context correction: diagonal vs high-lift pairs at matched weight count | Deepesh | H1 | #14, #1 † | #37 |
| [#16](https://github.com/sagnikc395/seq-level-temporal-saes/issues/16) | Epiplexity go/no-go: natural vs shuffled token order | Deepesh | H1 | #3 †, #4 †, #5 † | **#30 †** (go/no-go), #37 |

#16 is the one Stage 1 ticket Stage 3 waits on: a difference near zero is a
reason not to spend ~90 A100-hours on the grid, so it lands *before* #30, not
alongside it. #12 is what tells Stage 2 which behaviors have a gap worth
steering — Harish can build every arm without it, but cannot choose targets.

## Stage 2 — intervention (H2, H3)

Plan numbers eight arms; arm 7 is cut. The remaining arms share one norm budget and are judged on success and coherence, plus the regeneration profile that tests whether later positions are a separate causal object.

| # | Ticket | Owner | Hyp. | Needs | Blocks |
|---|---|---|---|---|---|
| [#17](https://github.com/sagnikc395/seq-level-temporal-saes/issues/17) | Residual-stream injection hooks for generation, with norm accounting | Harish | H2 | — | #19, #20, #22 |
| [#18](https://github.com/sagnikc395/seq-level-temporal-saes/issues/18) | Difference-in-means directions: single v and window W | Harish | H2 | #2 †, #7–#10 †, #3 † | #19 |
| [#19](https://github.com/sagnikc395/seq-level-temporal-saes/issues/19) | Arms registry: all eight arms, every one norm-matched | Harish | H2 | #17, #18, ~#12 † | #21, #22, #23, #24 |
| [#20](https://github.com/sagnikc395/seq-level-temporal-saes/issues/20) | Generation harness and the AxBench-style judge (concept success + fluency) | Harish | H2 | #17 | #21, #22 |
| [#21](https://github.com/sagnikc395/seq-level-temporal-saes/issues/21) | α sweep and the success–coherence AUC per arm | Harish | H2 | #19, #20, #12 †, #6 †, #5 †, ~#24 | #38 |
| [#22](https://github.com/sagnikc395/seq-level-temporal-saes/issues/22) | H3 regeneration metric R_τ after first-slice-only injection | Harish | H3 | #17, #19, #20, #6 †, #5 †, ~#24 | #38 |
| [#23](https://github.com/sagnikc395/seq-level-temporal-saes/issues/23) | Wire T-SAE and Persistent-SAE feature directions in as arm 6 *(stretch)* | Harish | H2 | #19, ~#14 † | — |
| [#24](https://github.com/sagnikc395/seq-level-temporal-saes/issues/24) | Conv-SAE kernel arm (arm 7) and the kernel-selection rule **— CUT, never implemented** | Harish | H4 | #19, **#33 †** | #21, #22 |

#24 is the project's one hard cross-stage handoff: arm 7 *is* the Stage 3
contribution, so it cannot report a number until #33 exports kernels in the
frozen schema. Build it against `tests/fixtures/results/dummy-*/` and swap the path.

#19 did **not** wait on #23 or #24. Arm 6 is an optional stretch baseline;
arm 7 was cut after its Stage 3 handoff. The active registry keeps the original
arm numbers and includes arms 1–6 and 8, so neither optional baseline blocks the
core H2/H3 run.

## Stage 3 — discovery (H4)

The causal Conv-SAE: positions, burn-in, sparsity budget, the K=1 identity gate, the runs, and the temporal-use diagnostics.

| # | Ticket | Owner | Hyp. | Needs | Blocks |
|---|---|---|---|---|---|
| [#25](https://github.com/sagnikc395/seq-level-temporal-saes/issues/25) | Drop the attention sink and apply the fixed activation scale c | Sagnik | H4 | — | #26, #27, #28, #29 |
| [#26](https://github.com/sagnikc395/seq-level-temporal-saes/issues/26) | Burn-in exclusion: one position set G = {14 … 254} for every model and every K | Sagnik | H4 | #25 | #27, #29, #30, #31 |
| [#27](https://github.com/sagnikc395/seq-level-temporal-saes/issues/27) | Fixed sparsity budget: k̄ = 20/K, with the measured write count checked to ±10% | Sagnik | H4 | #25, #26, #4 | #30, #31 |
| [#28](https://github.com/sagnikc395/seq-level-temporal-saes/issues/28) | Inference-time global threshold θ, and causality on the threshold path | Sagnik | H4 | #25 | #29, #30, #31 |
| [#29](https://github.com/sagnikc395/seq-level-temporal-saes/issues/29) | Re-establish the K=1 identity gate on positions G and the new scale | Sagnik | H4 | #25, #26, #28 | #30 |
| [#30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30) | Train the K sweep on Pythia-160M layer 8 (with the smoke gate first) | Sagnik | H4 | #3, #4, #26, #27, #28, #29, **#16 †** | #14 †, #31, #32, #33, #34 |
| [#31](https://github.com/sagnikc395/seq-level-temporal-saes/issues/31) | Stage 3 core metrics → results/stage3/core.csv | Sagnik | H4 | #30, #26, #27, #28, #6, #5 | #39 |
| [#32](https://github.com/sagnikc395/seq-level-temporal-saes/issues/32) | Temporal-use diagnostics: lag differences and the fading-direction fraction | Sagnik | H4 | #30, #6 | #39 |
| [#33](https://github.com/sagnikc395/seq-level-temporal-saes/issues/33) | Export learned kernels for Stage 2 arm 7 in a frozen schema | Sagnik | H4 | #30 | **#24 †** |
| [#34](https://github.com/sagnikc395/seq-level-temporal-saes/issues/34) | Stretch: repeat the main comparison on Gemma-2-2B layer 12 *(stretch)* | Sagnik | H4 | #30, #3 (new cache) | — |

#25–#29 are a chain, in that order, and all five are fixture-only — none of
them needs the cache. The schema half of #33 can be frozen and tested against
`tests/fixtures/results/dummy-*/` before #30 finishes, which was how Harish was
to start #24 early. #24 is now cut (`WHERE_WE_ARE.md` 3.2), so #33's export has
no consumer.

## Writeup

Each owner writes their own stage from the CSVs; no hand-typed numbers.

| # | Ticket | Owner | Hyp. | Needs | Blocks |
|---|---|---|---|---|---|
| [#35](https://github.com/sagnikc395/seq-level-temporal-saes/issues/35) | Draft intro, problem framing, and the hypothesis table | Sagnik | — | #5 | — |
| [#36](https://github.com/sagnikc395/seq-level-temporal-saes/issues/36) | Draft the related-work section | Harish | — | — | — |
| [#37](https://github.com/sagnikc395/seq-level-temporal-saes/issues/37) | Draft the Stage 1 section: the information gap | Deepesh | H1 | #13, #15, #16 | — |
| [#38](https://github.com/sagnikc395/seq-level-temporal-saes/issues/38) | Draft the Stage 2 section: intervention, H2 and H3 | Harish | H2, H3 | #21, #22 | — |
| [#39](https://github.com/sagnikc395/seq-level-temporal-saes/issues/39) | Draft the Stage 3 section and the limitations | Sagnik | H4 | #31, #32 | — |

#36 needs nothing and is the thing to pick up while a grid is queued.

## Found reading the proposal against the code

Holes that no issue above covers, found reading the proposal against the code.
Filed as issues; `CONTRIBUTOR_TASKS.md` §5 is the long form of each. The batch
starts at #41 because #40 is a pull request — GitHub shares one number space
between issues and PRs.

| # | Ticket | Owner | Why it matters |
|---|---|---|---|
| [#41](https://github.com/sagnikc395/seq-level-temporal-saes/issues/41) | One position-index contract (`p` / `s` / `G`) shared by all three stages | Sagnik | An off-by-one across stages produces a plausible wrong number no existing gate catches |
| [#42](https://github.com/sagnikc395/seq-level-temporal-saes/issues/42) | CI: run the three standing gates on every PR | Sagnik | There is no `.github/`; the whole process is "a gate command passes" |
| [#43](https://github.com/sagnikc395/seq-level-temporal-saes/issues/43) | `CHANGELOG.md`, one line per merged PR | all | PLAN.md 6 promises it; impossible to reconstruct later |
| [#44](https://github.com/sagnikc395/seq-level-temporal-saes/issues/44) | Multiple-comparison policy (inside #5) | Sagnik | Only #14 mentions FDR; Stage 1 is behaviors × layers × K × probe families |
| [#45](https://github.com/sagnikc395/seq-level-temporal-saes/issues/45) | Pin dataset and model provenance in the manifest (inside #3) | Sagnik | "The Pile" and HF revisions move; Δ_K and FVE are not comparable across a silent change |
| [#46](https://github.com/sagnikc395/seq-level-temporal-saes/issues/46) | Agree the K used by Stage 1, Stage 2 and Stage 3 | all | Grid omits K=6; arm 7 and arm 3 must compare the same window length |
| [#47](https://github.com/sagnikc395/seq-level-temporal-saes/issues/47) | State what the epiplexity go/no-go actually gates | Deepesh + Sagnik | It gates the 150M grid, not the architecture tickets — say so before it fires |
| [#48](https://github.com/sagnikc395/seq-level-temporal-saes/issues/48) | Decide and provision the judge | Harish | Compute nodes have no outbound internet; an API judge cannot run inside a job |
| [#49](https://github.com/sagnikc395/seq-level-temporal-saes/issues/49) | A synthetic behavior generator for Stage 2 | Harish | #18 needs ≥100 positives; the example file has 20, so Stage 2 is blocked without it |
| [#50](https://github.com/sagnikc395/seq-level-temporal-saes/issues/50) | How the prompting arm enters the AUC table (inside #19/#21) | Harish | Arm 8 has no α; AxBench's headline finding must be visible in every figure |
| [#51](https://github.com/sagnikc395/seq-level-temporal-saes/issues/51) | Document total-vs-per-slice norm matching for arms 4 and 5 (inside #19) | Harish | At the same total α, arm 4 is not "arm 3 with slices zeroed" |
| [#52](https://github.com/sagnikc395/seq-level-temporal-saes/issues/52) | Resolve "delete ablations" vs "grid.yaml is append-only" (inside #4) | Sagnik | #4 and CLAUDE.md currently contradict each other |
| [#53](https://github.com/sagnikc395/seq-level-temporal-saes/issues/53) | Compute budget sheet before the grid | Sagnik | 37 rows × 150M tokens, ~230 GB of activations; decide the cut order first |
| [#54](https://github.com/sagnikc395/seq-level-temporal-saes/issues/54) | Back up `results/` off scratch | Sagnik | Only `tests/fixtures/results/dummy-*/` is in git; scratch is purged |

## Load

| Owner | Tickets | Stage | Unblocked today |
|---|---|---|---|
| Deepesh (`deepeshparpani`) | 11 | 1 — measurement | #7–#10 once #2 lands; #11 against the fixture |
| Harish (`Sykarius`) | 10 | 2 — intervention | #17, #20, #36 — no dependencies at all |
| Sagnik (`sagnikc395`) | 18 | 0 + 3 — contracts and discovery | all of Stage 0; #25 |

Sagnik owns every Stage 0 contract, so Stage 0 slipping stalls both other
people. #2, #4 and #6 are small and should go first for that reason.

## Where the code goes

```
src/stsae/measure/   Stage 1   Deepesh    stubs raising NotImplementedError("#N")
src/stsae/steer/     Stage 2   Harish     stubs, plus clamping.py (implemented)
src/stsae/models/    Stage 3   Sagnik     batchtopk | tsae | conv  (implemented)
src/stsae/data/      Stage 3   Sagnik     windows, activation shards, behavior schema
src/stsae/train/     Stage 3   Sagnik     config resolution + training loop
src/stsae/eval/      Stage 3   Sagnik     core.py (health), motifs.py (temporal use)
analysis/            all                  results/*.csv -> LaTeX
```

Each stub's docstring states its contract and its issue number, so the ticket
and the file agree without anyone reading the other's code.

`CONTRIBUTOR_TASKS.md` is the long form of this table: per issue, what is
actually being asked, why the paper needs it, the state of the code today, how
to pass the gate, and the trap.
