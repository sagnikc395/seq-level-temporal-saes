# CONTRIBUTOR_TASKS.md

The per-person working guide for
[sagnikc395/seq-level-temporal-saes](https://github.com/sagnikc395/seq-level-temporal-saes).

`PLAN.md` says **what** the project is. `TICKETS.md` says **who owns what**.
This file says, for each issue: **what is actually being asked, why the paper
needs it, what is in the repo today, how to build it, and exactly how to make
the gate pass.** Section 5 is the part that is not yet in any issue — the holes
I found reading the proposal against the code, written as proposed new tickets.

Agents: this repo ships the ponytail rules to everyone (`.claude/skills/`,
`.agents/rules/`), so an agent session here is already in lazy senior dev mode —
smallest complete change, reuse before addition, a `shortcut: <limit>, <when to
upgrade>` comment on every deliberate corner cut. Run `/ponytail-review` on your
branch before a PR into `main`. It may not cut a control (§1); see `CLAUDE.md`.

Read §1–§2 once. Then read only your own section in §3/§4, plus §5.

---

## 1. The thing we are actually claiming

One sentence: **a behavior that plays out over several tokens may not live at
any single token position, and if so the right unit of measurement, of
intervention, and of dictionary learning is a *window*, not a token.**

Everything decomposes into four hypotheses, and every ticket exists to move one
of them. If you cannot say which hypothesis your work serves, it is not on the
critical path (PLAN.md 2).

| | Claim | Decided by | What falsifies it |
|---|---|---|---|
| **H1** | For some multi-token behaviors, Δ_K(y) is positive and larger than the matched control for K ∈ [2,8] | Stage 1, `results/stage1/gap.csv` | Δ_K's bootstrap CI contains 0 once the control is subtracted, on every behavior |
| **H2** | A *different* direction per position beats one direction repeated, at the same total norm | Stage 2, arm 3 vs arm 2 in `results/stage2/arms.csv` | arm 3's success–coherence AUC is within CI of arm 2's |
| **H3** | Injecting only slice 0 produces later changes aligned with w_τ → the effect is slice 0 spreading forward | Stage 2, `results/stage2/regeneration.csv` | R_τ drops to the null band for τ > 0 → later slices are a *separate causal object* (also a result) |
| **H4** | Unlabelled Conv-SAE kernels reach a large fraction of the supervised window baseline and beat token-level SAE features at matched capacity | Stage 3 + Stage 2 arm 7 | arm 7's AUC ≈ arm 1's, or the kernels are all `onset` (no temporal capacity used) |

**Three of these four can come out negative and the paper still works.** H1
negative is a real finding ("single-position intervention is not the
bottleneck"). H3 negative is *more* interesting than H3 positive. What kills
the paper is an unfalsifiable number: a gap that is just the probe's extra
inputs, a steering win that is just injection magnitude, a Conv-SAE that is
just a BatchTopK SAE with extra parameters. **Every control in this repo exists
to close one of those three escapes.** Do not drop a control to save time —
drop a behavior, drop a layer, drop a seed, but never a control.

### The epiplexity framing, stated once

Δ_K is **not** a Shannon quantity. Attention has already copied the past into
x_t, so in the Shannon sense x_t may contain everything about y_t and the gap
would be zero by definition. Δ_K is a claim about a *computationally bounded*
reader — here, a linear probe. Epiplexity (Finzi et al.) formalises exactly
this: structure a bounded observer can extract. This is why (a) the gap is
allowed to be positive at all, (b) the go/no-go in #16 is an area-under-the-
loss-curve and not an entropy, and (c) the limitations section must say that a
linear probe is the bounded reader we chose, and a different reader would give
a different Δ. Write this paragraph once (#35) and cite it from everywhere else.

---

## 2. Conventions that cross all three stages

Break one of these and two other people's numbers become wrong silently.

### 2.1 Positions: there are three different indices

This is the single most likely source of a wrong number in the paper.

| Index | Range | Meaning | Who uses it |
|---|---|---|---|
| `p` | 0 … 255 | original token position in the 256-token window; `p = 0` is the attention sink | Stage 1 behavior spans, Stage 2 injection sites, tokenizer |
| `s` | 0 … 254 | SAE index, `x_s = c·h_{s+1}`, so `p = s + 1` | Stage 3 models, every `[B, M, L]` tensor |
| `G` | `s ∈ [14, 254]` ⇔ `p ∈ [15, 255]` | the metric/loss position set, `B = 2·K_max − 2 = 14`, `|G| = 241` | every reported Stage 3 number |

Rules:
- A behavior span in `data/behaviors/*.jsonl` is in **`p`**, always.
- Anything read out of an SAE tensor is in **`s`**, always.
- Convert with the one helper (#25, `index_to_position`), never by hand.
- A Stage 1 or Stage 2 example whose span falls at `p < 15` is unusable for
  any statement compared against Stage 3. Filter it, count the drops, log them.

### 2.2 Three sparsity numbers, never interchangeable

`trace_l0` (active traces per position, ≈ k̄) · `effective_l0` ((m,τ) pairs
writing to an output position, ≈ k̄·K) · `measured_writes_mean` (the actual
mean of n_s over G, which must land in 20 ± 10%). Arms are matched on
*effective* L0. All three go in every table (#31, #39).

### 2.3 Norm matching is a boundary property

Every Stage 2 schedule is rescaled to `‖schedule‖_F == α` **at the registry
boundary** (`steer/arms.py`), not inside each arm. One parametrised test over
all eight arms (#19). A win explainable by magnitude is not a win.

### 2.4 Frozen schemas

`results/<run_id>/` (config.yaml, flat metrics.json, dictionary.safetensors
with `W_enc [M,d,K]` / `W_dec [M,K,d]` / `threshold`), `results/stage{1,2,3}/*.csv`
(#6, `results/SCHEMA.md`), `data/behaviors/<behavior>.jsonl` (#2). Changing a
schema is a PR that updates the schema doc, the committed example file, and
every reader in the same commit.

### 2.5 What a verification gate is

Not "the test passes". A gate is a **known-answer case** (a planted signal with
a value you computed by hand) **plus a must-fail case** (the deliberately broken
input that the check has to reject). A gate with no must-fail case is a gate
that can pass vacuously — which is exactly why `models/sae.py` is an
independent dense implementation and not a wrapper around `ConvSAE`.

Gates are never weakened to pass. A failing gate keeps the issue open with the
failure pasted into it.

---

## 3. Repo state as of this writing

So nobody re-derives it. Verified by reading the tree, not assumed.

**Implemented:** `models/` (batchtopk, tsae, conv, sparsity), `data/windows.py`,
`data/activations.py` (three loaders), `train/` (config resolution + resumable
loop), `eval/core.py`, `eval/motifs.py`, `steer/clamping.py` (five control arms,
no harness around it), `analysis/make_tables.py`, the SLURM wrapper set,
`tests/test_{causality,k1_identity,conv_reference,eval,training}.py`.

**Stub, raising `NotImplementedError("#N")`:** all of `measure/` (10 modules),
all of `steer/` except `clamping.py` (10 modules), and
`data/behaviors.py` — note that last one is **Sagnik's #2 and it is a Stage 0
contract both other stages consume**.

**Does not exist yet and is referenced by docs or issues:**
`results/SCHEMA.md`, `results/stage{1,2,3}/`, `PREREGISTRATION.md`, `paper/`,
`data/behaviors/example_handwritten.jsonl`, `src/stsae/export.py`,
`.github/workflows/`, a changelog, and the `--stage` flag of
`analysis/make_tables.py` (README and CLAUDE.md document it; `main()` has only
`--results` and `--out`).

**Known divergences from PLAN/proposal in committed code:**
- `models/conv_sae.py:149` masks the loss with the **old `K−1` rule**, so a K=1
  and a K=8 model are currently scored on *different* position sets. This is
  #26, and until it lands the K=1 identity gate is comparing unlike things.
- `configs/base.yaml` has no `accounting.k_max`, `accounting.burn_in`,
  `data.scale_c`, `data.drop_sink`, and still has `CHANGEME` paths (#4).
- `configs/grid.yaml` sweeps `K ∈ {1,2,4,8}` — **K=6 is missing**, and the
  proposal and #4 both say `{1,2,4,6,8}`.
- `train/config.py:resolve_derived` passes an unknown sentinel through instead
  of raising (#4).
- `train/loop.py` writes no package versions into `metrics.json` (PLAN.md 8 asks
  for them); `burn_in`, `|G|`, `measured_writes_mean`, `scale_c` and `drop_sink`
  are there now (#26, #27, #25).
- `eval/core.py:load_run` raises a bare `KeyError` when `threshold` is absent;
  #28 and #31 both want a named, loud failure.

---

## 4. Per-person guide

Each entry: **what is really being asked** → **why the paper needs it** →
**how to do it** → **how the gate passes** → **the trap**.

---

### 4.1 Deepesh — Stage 1, measurement, H1 (`measure/`, `results/stage1/`)

Your stage decides whether the other two have anything to measure. It is also
the stage with the most ways to accidentally produce a positive number that
means nothing. Build the controls first.

**Suggested order:** #11 → #12 (on synthetic planted signals only) → #8 → #7 →
#9 → #10 → #13 → #14 → #15 → #16. Rationale: the probe trainer and the gap
estimator are the only things whose correctness you cannot check against a real
behavior, so build them against planted signals where you know the answer, then
feed real data in. #8 before #7 because the synthetic structural split has
*exact* labels, so it doubles as a second known-answer case for the probes.

---

#### #7 — Behavior dataset: multi-token entities being written

**Really being asked.** Mine Pile documents for 2–6-token named entities, emit
one record per position *inside* the span (positive) and per position outside
(negative), in the frozen schema, with the entity identity stored so the probe
can be multi-class.

**Why.** The proposal predicts the *largest* gap here, because "which entity am
I in the middle of writing" is definitionally not recoverable from one position
once you are past the first subword. If H1 fails here it probably fails
everywhere.

**How.** Tokenize with Pythia-160M's tokenizer (not a word tokenizer — the span
is in token space). An NER tagger (spaCy or a regex over capitalised runs +
gazetteer) gets you candidates; what matters is that the *recorded* span
decodes back to the entity string. Balance across span length 2–6 so the probe
cannot win by reading "how long have I been inside something". Draw negatives
from the **same documents**, outside spans — a different-document negative set
makes the probe a topic classifier.

**Gate.** Known answer: print 20 hand-checked documents in the PR with the
decoded span beside the claimed entity. Must-fail: single-token entities and
spans crossing a document boundary are *dropped with counts logged* — assert
the count is reported, not just that the drop happened.

**Trap.** Length confound. If positives are systematically longer or appear
later in documents than negatives, Δ_K will be positive for a reason that has
nothing to do with H1. Report the position and length histograms of both classes.

---

#### #8 — Behavior dataset: structural commitments

**Really being asked.** Two splits with the same schema: a **synthetic** one
where a 10-line matcher gives exact labels, and a **mined** one from Pile text.
Three sub-behaviors tagged in the record: `quote_open`, `bracket_open`,
`list_announced`.

**Why.** The cleanest ordered-structure behavior in the project: the label at
position t is *defined* by something that happened before t. And the synthetic
split is the only behavior where ground truth is exact, which makes it the
known-answer dataset for every downstream Stage 1 ticket.

**How.** Write the matcher first, then generate text that satisfies it. Train
on synthetic / test on mined (tagged so the probe code can do this) is the
generalisation check worth reporting.

**Gate.** Known answer: dataset labels equal the matcher's on 100% of the
synthetic split. Must-fail: one test each for `([)`, and for a quote "closed"
by a different quote character — labelled correctly or excluded, your choice,
but the behavior must be deliberate.

**Trap.** Tokenizer-level brackets. `(` and ` (` are different tokens; a
matcher written over characters and a span recorded over tokens will drift.
Match in token space.

---

#### #9 — Behavior dataset: language switch point

**Really being asked.** Splice two languages at a known token index; record the
index. Negatives are **same-language splices at the same index**.

**Why.** A position-tied variable with an exactly known location — the cleanest
test of "largest gaps for variables tied to a position" (H1's second clause).

**Gate.** Known answer: recorded switch index == splice index on every record.
Must-fail: a probe trained **only on the position index, no activations**
scores at chance on the balanced set — *report that number in the PR*. If it
does not score at chance, your negatives are not position-matched and every Δ
from this behavior is contaminated.

**Trap.** Splice artefacts. A hard splice leaves a tokenization seam the model
can detect for reasons unrelated to language. Splice at sentence boundaries and
keep whitespace conventions identical on both sides.

---

#### #10 — Rhyme planning + the AxBench concept control

**Really being asked.** Two datasets in one ticket, and the second one is the
more important.

**Why.** Rhyme is the behavior that motivated the proposal. The AxBench concept
set is where we expect **no gap** — and without a flat control curve on the same
axes, a positive Δ_K is uninterpretable. The control arm is what makes an H1
null credible too (PLAN.md 7). Treat `axbench_concept.jsonl` as the deliverable
and rhyme as the stretch within the ticket, not the other way round.

**How.** Restrict rhyme to cases where the target is *determinable from the
text* (CMUdict rhyme class of a word the poem has already committed to) —
otherwise your label is your own guess about the model's plan. For AxBench,
take the published concept list and build positives/negatives that match on
length distribution.

**Gate.** Known answer: 100 hand-checked rhyme records match CMUdict's rhyme
class. Must-fail: concepts whose positive and negative length distributions
differ are rebalanced or excluded — print the check.

**Trap.** Choosing AxBench concepts that happen to be multi-token-ish defeats
the control. Pick concepts that are plausibly single-position by construction.

---

#### #11 — Probe trainer (single / window / matched control)

**Really being asked.** Three probe families behind one `ProbeResult`, split
**by document**, deterministic given a seed, results cached to disk.

**Why.** The matched control probe — best single position plus K−1 positions
from an *unrelated* document — is part of the definition of Δ_K, not an extra
(PLAN.md 3.1). It is what makes the window probe's K× extra inputs a fair
comparison. This ticket is the one that can silently invalidate the whole stage.

**How.** Logistic / multinomial linear probes, standardised features, L2 chosen
on a validation split that is also document-disjoint. Cache keyed by
(behavior, layer, K, seed, split hash) so #12 re-reads instead of re-training —
you will re-run the gap computation many more times than the probes.

**Gate.** Known answer: synthetic data where positions t−3 and t carry a planted
linear signal and the rest is noise → window probe AUC > 0.9, single-position
probe < 0.7. Must-fail: positions shuffled across documents → chance; a
train/test split that leaks a document into both → **raises**.

**Trap.** Splitting by position is the classic leak and it will produce a large
positive Δ out of nothing: adjacent positions of the same document are nearly
identical, so a test position has its own training neighbours. Split by
`doc_id`, assert disjointness in code, not in a comment.

---

#### #12 — Δ_K with bootstrap CIs, swept over layers

**Really being asked.** `information_gap(behavior, layer, K)` returning window /
best-single / control scores, the raw Δ, the **control-adjusted** Δ, and a CI
from resampling **documents** (not positions, not examples).

**Why.** This is H1's number.

**How.** 1000 document-level bootstrap resamples, seeded. Report
`delta = window − best_single` and `delta_adj = window − control` side by side;
the paper's claim is about `delta_adj`.

**Gate.** Known answer: planted signal → CI excludes 0; pure noise → CI contains
0. Must-fail: the control probe scoring *below* the best single position is
flagged as a bug — it has strictly more inputs, so this means your control
construction or your regularisation is broken.

**Trap.** Bootstrapping positions instead of documents will shrink your CI by
roughly √(positions per document) and manufacture significance. Resample
documents, refit nothing (use the cached held-out predictions).

---

#### #13 — Stage 1 table and figure

**Really being asked.** `results/stage1/gap.csv` in the frozen schema, a
multi-panel Δ_K-vs-K figure (behavior × layer) with **the AxBench control drawn
in every panel**, and the LaTeX table.

**Why.** It is the paper's first result, and the control-in-every-panel rule is
what stops a reader from having to take the null on trust.

**Gate.** Known answer: regenerate from the committed example CSV; three plotted
values printed in the PR equal the CSV cells. Must-fail: a behavior with no
control rows is **refused** by the figure script.

**Trap.** Writing this after the numbers exist. Write it against the committed
example CSV from #6 *first* — then the real run is a re-run, not a scramble.

---

#### #14 — Lag lift C_ij(τ) with a shuffled null

**Really being asked.** For τ ≤ 8, P(f_j fires at t+τ | f_i fires at t) / P(f_j
fires), computed **streaming** — you cannot materialise 16384² × 8.

**Why.** This is the unlabelled version of H1: ordered structure at a fixed lag
with no behavior labels at all. Its output (the high-lift pair list) is #15's input.

**How.** Stream the activation shards, keep sparse co-occurrence counts keyed by
(i, j, τ) only for pairs that actually co-occur, and document the memory bound
in the module docstring. Add a τ-shuffled null and per-pair z / FDR (q-value) —
with 16384² × 8 candidate pairs, an uncorrected "top pair" is noise.

**Gate.** Known answer: planted pair (j always fires 3 after i) ranks first at
τ=3 with the hand-computed lift. Must-fail: self-pairs excluded by construction;
a feature that fires everywhere gives lift ≈ 1.

**Trap.** You can build and test all of this today against
`tests/fixtures/results/dummy-batchtopk-K1-M512-k20-s0/` — do not wait for the real 16k run.

---

#### #15 — Context correction: diagonal vs high-lift pairs

**Really being asked.** Both variants behind one interface with an **explicit
weight budget** so the comparison is matched, and the Persistent-SAE replication
number checked before ours is reported.

**Why.** Their diagonal version measures *persistence*; ours uses only high-lift
pairs i ≠ j at the same weight count, so it measures *ordered change* — which is
exactly the thing the proposal says T-SAEs and Persistent SAEs cannot express.
Reproducing their <1%-at-lag-1 first is what makes our number believable.

**Gate.** Known answer: diagonal removes <1% of error at lag 1 on the real
BatchTopK run. Must-fail: the code asserts equal `n_weights` and the test feeds
a mismatched pair to watch it raise.

**Trap.** The proposal already predicts small reconstruction gains here. That is
fine — say so, and point at steering as the real test. Do not go hunting for a
configuration that makes this number big.

---

#### #16 — Epiplexity go/no-go

**Really being asked.** Two small Conv-SAE runs (K=8, 50M tokens, Pythia) at
**identical budget, seeds and schedule**, one on natural token order and one with
the order shuffled *within* a window; the statistic is area under the training-
loss curve above its final loss, and the decision is on the **difference**.

**Why.** It is the pre-registered decision on whether Stage 3 gets the big
compute allocation, and it is the clearest operationalisation of the epiplexity
framing in the whole project.

**How.** Add `data.shuffle_tokens` as a config flag that shuffles *within* a
window (never across — that would break the window premise everywhere else) and
test that. Coordinate the threshold number with #5 before you run it.

**Gate.** Known answer: i.i.d. Gaussian windows → the two areas agree within
noise; windows with a planted K=8 motif → natural order's area is larger.
Must-fail: the driver **refuses to report a difference** if the two runs differ
in token count, step count or lr schedule.

**Trap (also a scheduling problem — see #47).** This gate nominally blocks
Stage 3, but Stage 3's correctness tickets (#25–#29, #33) are not waiting on it
and should not. Agree explicitly that the go/no-go gates **the 150M grid
(#30/#34)**, not the architecture work.

---

#### #37 — Writeup: Stage 1 section

Numbers read from the CSVs by `make_tables.py`, never typed. The AxBench control
sits in the same table as the positive behaviors. Keep the paragraph on what a
null gap would have meant even if the gap is positive — it is what makes the
positive result mean something. Must-fail in review: any Δ reported without its
control-adjusted value and CI.

---

### 4.2 Harish — Stage 2, intervention, H2/H3 (`steer/`, judge, `results/stage2/`)

Your stage is where a wrong result is easiest to produce and hardest to detect,
because a judge will happily score anything. The two things that make Stage 2
credible are **norm matching at the boundary** and **the prompting arm sitting
next to every steering number**.

**Suggested order:** #17 → #18 → #19 → #20 → #21 → #22 → #24 → #23. #17 first
because every other ticket is a schedule fed into it, and its α=0 bit-identity
test is the cheapest way to prove the mechanism is sound.

---

#### #17 — Residual-stream injection hooks, with norm accounting

**Really being asked.** `InjectionSpec(layer, start, schedule [K,d], alpha)` and
a context manager that installs and *removes* a hook, working under **KV-cached
incremental decoding**.

**Why.** Every arm is this function with a different schedule. If position
bookkeeping is off by one under KV caching, all eight arms are wrong together
and nothing in the comparison reveals it.

**How.** `steer/clamping.py` already has the injection idea and `_resolve_block`;
reuse the block resolution, not the arm list. Pythia-160M on CPU is fast enough
to test. The hard part is that with a KV cache the hook sees one position at a
time and `position_ids` is the only honest source of "where am I" — do not count
hook invocations.

**Gate.** Known answer: `alpha=0` → generated token ids **bit-identical** to
clean generation at the same seed; `schedule = e_0 * alpha` → the activation at
T changes by exactly that. Must-fail: K exceeding the remaining sequence raises;
an out-of-range layer raises; **the hook is removed even when generation
throws** (test with a deliberate exception).

**Trap.** A leaked hook silently contaminates every later generation in the
process — which looks like a steering effect. The try/finally test is not
optional.

---

#### #18 — Difference-in-means directions, single v and window W

**Really being asked.** `[K,d]` schedules (K=1 for the single case) with the
sample counts they were estimated from, cached by (behavior, layer, K, split),
plus a split-half cosine check written into the cache.

**Why.** These are the supervised directions H2 compares, and the supervised
*baseline* that H4's arm 7 has to reach a fraction of. A noisy W makes H2
unfalsifiable in both directions.

**Gate.** Known answer: synthetic positives = negatives + a known `[K,d]` offset
→ recovered W has cosine > 0.95 with that offset per slice. Must-fail: fewer than
100 positives **raises** instead of returning a noisy direction; all-positive
labels raises.

**Trap, and a real scheduling problem (see #49).** The 100-positive minimum
cannot be met by `example_handwritten.jsonl` (20 records). To stay off Deepesh's
critical path you need your **own synthetic behavior generator** emitting the
frozen schema — a few hundred records where positives are negatives plus a
planted `[K,d]` offset. That generator is also your known-answer case, so it is
not wasted work. Build it in `tests/` or `steer/_synth.py`, not in `measure/`.

---

#### #19 — Arms registry: eight arms, every one norm-matched

**Really being asked.** One `ARMS` dict and one `build_schedule(arm, …) -> [K,d]`
so PLAN.md 3.2 is a loop, with rescaling to α at the registry boundary.

**Why.** Eight code paths means eight places for α to drift. One boundary means
one test (`‖schedule‖_F == alpha` to 1e-6, parametrised over all arms) covers
the entire "it's just magnitude" objection.

**Gate.** Known answer: norm equality for every arm; **arm 4 plus arm 5
reconstruct arm 3's support exactly**. Must-fail: unknown arm name raises; arm 7
with a dictionary whose K ≠ the requested window raises instead of broadcasting.

**Two design holes to resolve in this ticket and write into `PREREGISTRATION.md`
(see #50, #51):**
1. **Arm 8 (prompting) has no α.** It cannot have a success–coherence *curve* in
   the same sense. Decide now: plot it as a horizontal reference line across the
   α axis, or as a single point reported in the caption. Either is defensible;
   silently leaving it out of the AUC table is not, and AxBench's central finding
   is that prompting wins, so it must be visible in every figure.
2. **Arms 4 and 5 at the same *total* α concentrate more magnitude per slice
   than arm 3** (one or K−1 slices instead of K). That is the right choice for
   "same intervention budget", but it means arm 4 ≠ "arm 3 with slices zeroed".
   State which matching you used and, if cheap, report arm 4 at matched
   *per-slice* norm as a secondary row.

---

#### #20 — Generation harness and the AxBench-style judge

**Really being asked.** Deterministic generation per (behavior, arm, α, seed)
written to `results/stage2/completions/…`, a judge scoring `{success, fluency}`
with its identity and revision in **every record**, responses cached by content
hash, and a `--replay` mode.

**Why.** The scores depend on the judge, so the judge is part of the result
(PLAN.md 7). Caching makes re-grading free, which is what lets you re-run the
analysis without re-spending money or re-introducing judge nondeterminism.

**Gate.** Known answer: a committed set of hand-written completions (clear
success / clear failure / fluent / gibberish) scores in the designed **ordering**
— assert the ordering, not exact values. Must-fail: gibberish → low fluency; an
empty completion is **rejected**, not scored; an unparseable judge response is
retried then recorded as an error, **never silently 0**.

**Trap, and an infrastructure problem (see #48).** Compute nodes have no
outbound internet (CLAUDE.md). An API judge cannot run inside a training job.
Decide early: a local judge model on the GPU node (deterministic, free, weaker)
or an API judge run from a login node as a separate batch step (stronger, costs
money, needs a budget). Either way the completions step and the judging step
must be separable — which the cache already gives you, if you build it that way
from the start.

---

#### #21 — α sweep and the success–coherence AUC

**Really being asked.** A resumable driver over (behavior, arm, α grid, seeds),
`results/stage2/arms.csv` with per-point scores and the AUC with CIs over seeds,
and the figure.

**Why.** This is H2's number. The AUC exists so that no claim hinges on one
operating point — which is the standard failure mode of steering papers.

**Gate.** Known answer: a synthetic arm whose success is a known function of α
reproduces the hand-computed AUC; α=0 sits at the clean-generation point for
*every* arm. Must-fail: arms graded at different α grids, or with different
completion counts, are **refused** by the AUC code.

**Trap.** CIs over 3 seeds are nearly meaningless. Decide the seed count with
#5 and state the power you have; more completions per point is usually a better
buy than more seeds, and the pre-registration should say which you chose.

---

#### #22 — H3 regeneration metric R_τ

**Really being asked.** Inject slice 0 only; measure
R_τ = cos(x_steer_{T+τ} − x_clean_{T+τ}, w_τ) for τ = 0 … K−1, with CIs over
examples, against a null of random unit directions at matched norm.

**Why.** It is the only experiment that distinguishes "the window effect is one
position spreading forward through attention" from "the later positions are a
separate causal object". Both answers are publishable; write both
interpretations **before** you look at R_τ (#38 says so explicitly).

**Gate.** Known answer: R_0 ≈ 1 by construction; a hand-built copy-forward
setting gives high R_τ at the copied lag. Must-fail: **the null band is centred
on 0** — if random directions give positive R_τ, your clean/steer pairing is
misaligned (almost always a generation-seed or position-offset bug) and the test
must say so rather than let you report it.

**Trap.** Clean and steered runs must be token-for-token comparable. Once the
steered run diverges in its sampled tokens, x_clean and x_steer are conditioned
on different prefixes and the cosine is meaningless. Either teacher-force the
same continuation in both, or restrict the measurement to τ within the window
before divergence — and say which, in the paper.

---

#### #23 — Arm 6: T-SAE and Persistent-SAE feature directions *(stretch)*

**Really being asked.** Load an external (or our own `models/tsae.py`)
dictionary into the `[K,d]` schedule interface with a documented
feature-selection rule chosen on a **held-out** split.

**Why.** It converts "T-SAEs and Persistent SAEs cannot express a change from
one state to a different one" from an assertion into a tested claim — which is
also what #36's related-work paragraph needs in order to be defensible.

**Gate.** Known answer: a loaded dictionary round-trips (feature i's direction
== the schedule the registry builds). Must-fail: dimension/layer mismatch raises;
a feature selected on the **test** split raises.

**Trap.** If the released checkpoints are for a different model or layer, say so
and use our own `tsae` arm instead — a mismatched checkpoint silently rescaled is
worse than no arm 6. Record which it was.

---

#### #24 — Arm 7: the Conv-SAE kernel arm

**Really being asked.** Select the top kernel per behavior by activation
difference (pos vs neg) on a held-out split, build the `[K,d]` schedule from
`W_dec`, and write the selection rule into `PREREGISTRATION.md` **before** the
numbers.

**Why.** H4's actual test lives here, not in Stage 3's reconstruction metrics. A
kernel learned without labels, injected at matched strength, compared against the
supervised window direction.

**How.** Build it today against `tests/fixtures/results/dummy-conv-K4-M128-k5-s0/`; the real
export (#33) substitutes with no code change. Record candidate count and split in
`results/stage2/kernel_selection.csv`.

**Gate.** Known answer: on a synthetic dictionary containing the planted window
direction as one kernel, the rule selects that kernel. Must-fail: selecting on
the same split used for grading **raises**; a kernel whose K ≠ the behavior's
window raises.

**Trap, cross-stage.** The K that Stage 1 finds best for a behavior, the K of the
exported Conv-SAE run, and the K of the injection window must be the same number
or the comparison is incoherent. Agree it with Sagnik in writing (see #46).
Selecting the top kernel out of thousands on a held-out split is itself a
multiple-comparison procedure — report the number of candidates.

---

#### #36, #38 — Writeup: related work, Stage 2 section

#36: every claim about a prior method cites a specific section or figure of that
paper, and **no sentence claims a baseline fails at something we did not run** —
review with `results/stage2/arms.csv` open. #38: judge model, revision and
prompts in the text or appendix; every arm in the table at the same α grid and
completion count, stated in the caption; **a steering win reported without the
prompting arm next to it is rejected in review**.

---

### 4.3 Sagnik — Stage 0 contracts + Stage 3 discovery, H4

You own the two things everyone else builds on (Stage 0) and the contribution
itself (Stage 3). Your Stage 0 tickets are the only ones in the project whose
delay actually blocks other people, even though the design says nobody blocks —
the no-blocking property is *purchased* by #1, #2 and #6 existing early. Do them
first, in that order, even though they are the least interesting work here.

**Suggested order:** #2 → #1 → #6 → #4 → #26 → #27 → #25 → #28 → #29 → #5 → #3
→ #30 → #31 → #32 → #33 → (#34) → #35, #39.

Why #26 and #27 come before #25: the burn-in and sparsity rules change what every
metric means, and the K=1 identity gate (#29) cannot be re-established until the
position set is unified. Right now `conv_sae.py:149` masks with the old `K−1`
rule, so K=1 and K=8 runs are scored on different position sets and the standing
gate is comparing unlike things.

---

#### #2 — Freeze the behavior-record schema and ship a validator *(do this first)*

**Really being asked.** Implement `data/behaviors.py` (currently a stub raising
`NotImplementedError("#2")`), write `data/behaviors/README.md`'s schema section,
and commit `example_handwritten.jsonl` with 20 records, 10 positive / 10 negative.

**Why first.** It is contract 3 of PLAN.md 6 and both other stages consume it.
CLAUDE.md already states the example file is committed; it is not. Deepesh's #7–#10
emit it and Harish's #18 reads it — until it exists, two people are writing against
a docstring.

**Gate.** Known answer: 20 records validate and `span` slices of `token_ids`
decode back to the substring claimed. Must-fail: one test each for
`span[1] <= span[0]`, a span outside `token_ids`, and a missing `behavior` field.

**Add while you are here.** Spans are in `p` (§2.1). Put that in the README and
in the validator's error messages, and consider a `window_pos` convention note so
Stage 2 knows whether a span is absolute in the document or relative to a window.

---

#### #1 — Extend the fixture with token ids and doc boundaries

**Really being asked.** `scripts/make_fixture.py` writes `acts`, `token_ids`,
`doc_id`, `version`, `model`, `layer`; `tests/conftest.py` exposes them; the
regenerated `.npz` stays under ~30 MB in fp16.

**Why.** Contract 1. A Stage 1 probe target is a token-level label and a Stage 2
arm injects at a token position — neither can be unit-tested without the tokens
that produced the activations.

**Gate.** Known answer: re-running the model on `token_ids[0]` reproduces
`acts[0]` within `atol=2e-2`. Must-fail: a fixture missing `token_ids` raises a
clear error rather than silently skipping.

**Trap.** "Silently skipping" is the real risk: a `pytest.skip` on a missing key
turns a broken contract into a green CI run. Raise.

---

#### #6 — Freeze the stage CSV schemas and teach `make_tables.py --stage`

**Really being asked.** `results/SCHEMA.md` with the columns for `stage1/gap.csv`,
`stage2/arms.csv`, `stage3/core.csv` (including `seed`, `git_sha`, `n_bootstrap`,
`ci_lo`, `ci_hi` where they apply), a `--stage {1,2,3}` flag, and a tiny committed
example CSV per stage.

**Why.** The example CSVs are what let #13, #21 and #31 be written before any run
finishes. This ticket is worth more than it looks: it converts three serial
pipelines into three parallel ones.

**State.** `make_tables.py:main()` has only `--results` and `--out`. README and
CLAUDE.md already document `--stage 3`, so the docs are ahead of the code — fix
both in the same PR.

**Gate.** Known answer: LaTeX numbers equal the CSV cells. Must-fail: a CSV with
a missing required column *or an unknown extra column* is rejected with a message
**naming the column**.

---

#### #4 — Trim configs to the proposal's scope

**Really being asked.** `accounting.k_max: 8`, `accounting.burn_in: 14`,
`data.scale_c`, `data.drop_sink: true`, real paths instead of `CHANGEME`; a grid
of baselines + the K sweep + the k sweep; `resolve_derived` erroring on unknown
sentinels.

**Gate.** Known answer: `K=4, n_atoms: param_matched, k: matched` → `M=4096, k=5`.
Must-fail: `n_atoms: typo_matched` raises; `expand_grid` returns the row count the
file's comment claims.

**Two concrete findings to fix in this ticket:**
1. **K=6 is missing.** `configs/grid.yaml` sweeps `{1,2,4,8}`; the proposal and
   this issue both say `{1,2,4,6,8}`. Note that `16384 // 6 = 2730` and
   `round(20/6) = 3`, so param-matching is inexact at K=6 — decide and document
   whether you accept the rounding or drop K=6 from the *training* grid while
   keeping it in Stage 1's probe sweep (where it is cheap).
2. **"Delete ablations" contradicts "grid.yaml is append-only."** The append-only
   rule exists because the row index is the SLURM array id and the contract with
   queued jobs. Deleting rows 33–36 renumbers nothing *if no jobs are queued*, and
   breaks everything if any are. Resolve explicitly: if the grid has never been
   submitted, do a one-time reset and record it at the top of the file with a date;
   otherwise append a replacement block and mark the old rows dead. Do not do it
   silently either way (see #52).

---

#### #25 — Drop the attention sink, apply the fixed scale c

**Really being asked.** `x_s = c·h_{s+1}` applied **at one place in the loader**,
`c` chosen once from cache statistics and documented, and an
`index_to_position(s) -> s + 1` helper used by every reporting path.

**Why.** Position 0's norm is ~10× the others; left in, it dominates the
reconstruction loss and every variance-based metric. A *fixed* c rather than
per-batch normalisation is what makes "kernels have unit norm and the model
learns each code's strength" (PLAN.md 3.3, choice 1) coherent.

**Gate.** Known answer: the sink's norm in the fixture is ≥5× the median position
norm (print it), and after dropping it `E‖x‖₂` equals the configured target
within 2%. Must-fail: `drop_sink: false` with the standard `c` is flagged as a
mismatch; an off-by-one in `index_to_position` is caught against the fixture's
token ids.

**Trap.** `c` must be a constant in the config, not re-estimated per run, or runs
are not comparable and the K=1 identity gate drifts. Record it in `metrics.json`.

---

#### #26 — Burn-in exclusion: one position set G for every model and every K

**Really being asked.** Replace the `K−1` rule in `conv_sae.py` with **one**
`burn_in_mask(L, k_max)` helper used by the loss and every metric, average
`L_recon` over `|G|·|B|`, and record `burn_in` and `|G|` in `metrics.json`.

**Why.** `x̂_s` depends on `x_{s−2K+2:s}`, all real exactly when `s ≥ 2K−2`. With
a per-K mask, a K=1 model is scored on 255 positions and a K=8 model on 241 — so
every cross-K comparison, and the K=1 identity gate itself, compares unlike
things. This is the highest-value correctness ticket in Stage 3.

**Gate.** Known answer: `|G| = 241` for L=256, K_max=8; a K=1 and a K=8 model
report metrics over **identical** position sets (asserted, not assumed).
Must-fail: changing a burn-in *input* **does** change sparsity selection (they
still compete), while changing a burn-in *target* does **not** change the
reported loss. That pair of assertions is the whole subtlety of the ticket —
burn-in positions are excluded from scoring, not from the forward pass.

**Trap.** One helper. A second copy in `eval/core.py` is how this regresses.

---

#### #27 — Fixed sparsity budget k̄ = 20/K, measured writes within ±10%

**Really being asked.** `measured_writes(z, G)` returning the mean and
distribution of `n_s = Σ_m Σ_{τ<K} 1[z_{s−τ}^{(m)} ≠ 0]` **over G only**, checked
at train start and at every eval, recorded in `metrics.json`, and a **hard
failure** in the training entry point.

**Why.** PLAN.md 3.3 choice 3: overlap must not buy capacity. Without the measured
check, "matched capacity" is an assumption the reviewer has no reason to believe —
and `effective_l0` ≈ k̄·K is a *derivation*, not a measurement.

**State.** `models/sparsity.py` has `trace_l0` and `effective_l0`, but
`effective_l0` averages over all positions, not over G, and nothing fails a run.

**Gate.** Known answer: hand-built codes with a known write pattern give the
hand-computed mean; at K=4, k̄=5 the measured mean is within ±10% of 20 on the
fixture. Must-fail: `k=20` at `K=4` (4× budget) aborts the run with a message
**naming the measured value**.

**Trap.** Hard failure means the run produces **no results directory** (#30 says
this explicitly). A warning gets ignored and a mis-budgeted row ends up in the table.

---

#### #28 — Inference threshold θ and causality on the threshold path

**Really being asked.** θ estimated once from the training distribution by a
documented rule, stored in `dictionary.safetensors`, used by every eval; and
`tests/test_causality.py` extended so perturbing `x_{t+1}` leaves `z_t`
bit-identical under **both** BatchTopK and threshold inference, with the
non-causal counter-test kept.

**Why.** Training-time BatchTopK selects across a batch and is therefore **not**
causal. The architecture's causality claim is about the *inference* path, so the
gate has to cover that path or it proves the wrong thing.

**State.** There is an EMA threshold in both `sae.py` and `conv_sae.py` and
`estimate_threshold` in `sparsity.py`; what is missing is the documented rule,
the test on the threshold path, and the loud failure when `threshold` is absent
at load (`eval/core.py:36` currently raises a bare `KeyError`).

**Gate.** Known answer: θ=0 reproduces ReLU codes exactly; θ above every
pre-activation gives all-zero codes. Must-fail: the non-causal variant **does**
see the future (the counter-test must fail the causal assertion), and a run
missing `threshold` raises at load.

---

#### #29 — Re-establish the K=1 identity gate on G and the new scale

**Really being asked.** Compare FVE, both L0s, alive fraction **and the codes
themselves** over G; the same check as a CLI (`python -m stsae.evaluate
--k1-identity`) so it runs against two real trained runs; a line in
`metrics.json` recording that it was run and passed.

**Why.** It is the project's implementation check, and both #25 and #26 move the
comparison, so the old gate no longer proves what it claims.

**Gate.** Known answer: codes and reconstructions agree within fp tolerance on
the fixture; the two real K=1 runs land within noise on every metric.
Must-fail: perturbing one decoder kernel makes the gate fail — the test asserts
the failure, which is what proves the gate is not vacuous.

**Trap.** `models/sae.py` stays an **independent dense implementation**. The
moment it becomes a wrapper around `ConvSAE`, the gate proves only that a
function equals itself. CLAUDE.md says this; say it again in the test's docstring.

---

#### #3 — Cache Pythia-160M layer-8 Pile activations (50M + 150M)

**Really being asked.** Two caches on shared scratch with a `manifest.json` each
(token count, window count, L, layer, model revision, dtype, shard sizes, SHA-256
per shard, the command line), and the shared scratch path configured for the Slurm jobs.

**Gate.** Known answer: a random shard's mean activation norm matches the
fixture's within 5% — print both. Must-fail: a truncated shard is caught by the
manifest hash, not by a confusing loader error.

**Trap (see #45).** "The Pile" is not a single stable artifact any more. Pin the
exact dataset repo, revision and split in the manifest, and pin the model
revision too — Δ_K and FVE are not comparable across a silent data or weights
change. Also size it before you run: 150M tokens × 768 dims × 2 bytes ≈ 230 GB in
fp16. Confirm the quota.

---

#### #30 — Train the K sweep (with the smoke gate first)

**Really being asked.** Smoke (FVE > 0.5 on 1M tokens) → dry run
(`--array=0-1`, 100 steps) → the grid; one `results/<run_id>/` per row with
`seed`, `git_sha`, `burn_in`, `measured_writes_mean`; a table in the PR of K, M,
k̄, measured writes, FVE and wall-clock.

**Gate.** Known answer: smoke FVE > 0.5; the K=1 `conv` row matches the
`batchtopk` row within noise. Must-fail: a run outside the ±10% write budget
produces **no** results directory; and **deliberately kill and requeue one job**
and show the log resuming from the last checkpoint with a matching loss.

**Trap.** Do not start this before #26 and #27 land — a grid trained with the old
`K−1` masking is a grid you will throw away. Also budget it first (see #53): the
current grid is 37 rows; at 150M tokens each on `gpu-preempt` that is a number
you should compute before you submit, not discover.

---

#### #31 — Stage 3 core metrics → `results/stage3/core.csv`

**Really being asked.** FVE, cross-entropy loss recovered **computed against the
real model, not approximated from FVE**, fraction alive, measured sparsity, and
temporal smoothness — all over G, one row per (run_id, seed).

**Gate.** Known answer: an identity "SAE" gives FVE = 1 and loss recovered = 1; a
zero reconstruction gives FVE = 0. Must-fail: metrics over the wrong position set
are caught against a hand-computed value over G; a run missing `threshold` is
skipped **loudly**.

**Trap.** Record the two baselines loss-recovered is relative to (clean loss and
zero-ablation loss). The number is meaningless without them and they differ by
layer.

---

#### #32 — Temporal-use diagnostics

**Really being asked.** A `--first-checkpoint` mode running the taxonomy on early
`ckpt/step_*.pt`, `results/stage3/temporal_use.csv` (run_id, step, onset fraction,
mean effective duration, mean participation ratio, median across-lag cosine), and
an effective-duration histogram per K.

**Why.** This is the early-warning system for the project's main risk. If >90% of
kernels classify as `onset`, the temporal capacity is unused and H4's premise is
in trouble — and you need that on the **first** checkpoint of a new configuration,
not the last, while there is still time to change something.

**State.** `eval/motifs.py` already has the energy profile, effective duration,
participation ratio, taxonomy and planted-shape tests. What is missing is the
first-checkpoint driver, the CSV and the warning.

**Gate.** Known answer: planted onset/offset/sustained/ramp/oscillatory kernels
classify correctly; a rank-1 fading kernel gives participation ratio ≈ 1.
Must-fail: >90% `onset` raises a **visible** warning in the run log and in the PR.

---

#### #33 — Export learned kernels for Stage 2 arm 7

**Really being asked.** `python -m stsae.export --run <id> --out
results/stage3/kernels/<id>/` writing kernels plus `meta.json` (model, layer, K,
M, k̄, scale c, burn-in, threshold, git_sha), a loader in the shape
`steer/arms.py` expects, and the schema documented. (Arm 7 itself is cut; see
`WHERE_WE_ARE.md` 3.2.)

**Why.** It is the Stage 3 → Stage 2 handoff for H4. `src/stsae/export.py` does
not exist yet.

**Gate.** Known answer: exported kernels are byte-equal to the source safetensors
after the documented permutation, and every kernel has unit Frobenius norm.
Must-fail: a run whose `meta.json` fields cannot all be filled **raises**; a
kernel whose norm is off by >1e-5 is **reported, not silently renormalised**.

**Trap.** `W_dec` is `[M, K, d]` in the file and `[M, d, K]` in the module. Write
the permutation down in `SCHEMA.md` and test the round trip; a transposed kernel
injected by Stage 2 will look like a failed hypothesis.

---

#### #5 — Pre-register the thresholds and decision rules *(do before any real run)*

**Really being asked.** `PREREGISTRATION.md`: one section per hypothesis with the
metric, the test, the threshold, the number of seeds, and what a null means; the
epiplexity go/no-go **as a number**; an amendment log.

**Why.** It is what converts "we looked at a lot of numbers and some were big"
into a result. It is also cheap insurance against the thing that actually
happens in a three-person course project: three people each pick the operating
point that looks best in their own stage.

**Gate.** Known answer: each of H1–H4 has exactly one pre-registered **primary**
metric, and a reader can tell pass from fail without asking us. Must-fail: any
threshold that cannot be evaluated from a `results/stage*/\*.csv` column is
rewritten or dropped.

**Must also cover (currently unassigned anywhere — see #44):** the multiple-
comparison policy. Stage 1 alone is behaviors × layers × K × probe families;
Stage 2 is arms × α × behaviors; #24 selects one kernel from thousands. Name one
primary (behavior, layer, K) per hypothesis and put everything else under FDR as
secondary.

---

#### #34 — Stretch: Gemma-2-2B layer 12

Explicit stretch; it does not block the paper. `configs/gemma.yaml` differing
only in model, layer, `d` and token budget; at least the K=1 identity gate plus
one Conv-SAE K; rows added to `core.csv` with the model recorded. Must-fail: a
config silently reusing Pythia's `d` or `c` is caught by a dimension assertion at
load. If compute is short, cut this before cutting seeds.

---

#### #35, #39 — Writeup: intro/hypotheses, and Stage 3 + limitations

#35: the `paper/` skeleton (which does not exist yet, and #36–#39 all run
`make -C paper`), the intro, and the Shannon-vs-epiplexity paragraph written once
and referenced, not restated. Every H maps to exactly one pre-registered metric.

#39: both L0s **and** the measured write count in every table, never one in place
of another. Limitations must name: single model family at headline scale, judge
dependence, one layer, training-time BatchTopK selection is **not causal**, what
the K=1 identity gate does and does not prove, and any gate that was run on a
stand-in (a dummy run, the fixture) rather than the real target. That last clause
is the one that is easy to forget and the one a reviewer will find.

---

## 5. What the issue list does not yet cover

Each of these is a real hole I hit reading the proposal against the code. They
are written in ticket form so they can be filed as-is. Numbering continues from
#39 — note the batch is filed as #41-#54, because GitHub shares one number
space with pull requests and #40 is a PR. Owner is a suggestion.

### #41 — One position-index contract, shared by all three stages *(Sagnik, blocking-ish)*
**Problem.** Three indices (`p`, `s`, `G`) live in three people's heads and three
codebases, and #25's `index_to_position` only covers Stage 3's reporting path.
Stage 1 records spans in `p`, Stage 2 injects at `p`, Stage 3 computes at `s` and
reports over `G`. One off-by-one anywhere produces a plausible, wrong number that
no existing gate catches. **Deliverable:** `src/stsae/positions.py` with
`index_to_position`, `position_to_index`, `burn_in_mask`, `in_G(p)`; a doc section;
and `tests/test_positions.py` taking one fixture window through all three stages'
conventions and asserting they agree. **Gate:** must-fail — a span at `p=3`
(inside burn-in) is rejected by the Stage 1/2 filters with a named error.

### #42 — CI: run the three standing gates on every PR *(Sagnik)*
**Problem.** There is no `.github/`. The entire ticket system is "a gate command
passes", and nothing re-runs the gate after the PR merges. With three people on
three branches touching one shared `models/` stack, the K=1 identity gate will
break silently. **Deliverable:** a workflow running `uv sync --extra dev`,
`make_fixture.py --synthetic`, `pytest -q`, and `make_tables.py` on the example
CSVs; required for merge into `main`. **Gate:** must-fail — a PR that deliberately
perturbs a decoder kernel is red.

### #43 — Changelog, one line per merged PR *(all three)*
PLAN.md 6 promises "one line per merged PR in the changelog so the methods
section writes itself." There is no changelog. Cheap now, impossible to
reconstruct later. **Deliverable:** `CHANGELOG.md` + a line in the PR template.

### #44 — Multiple-comparison policy *(Sagnik, inside #5)*
Only #14 mentions FDR. Stage 1 is behaviors × layers × K × probe families; Stage 2
is arms × α; #24 picks one kernel from thousands on a held-out split. **Deliverable:**
a section of `PREREGISTRATION.md` naming one primary comparison per hypothesis and
an FDR procedure for the rest, plus the candidate count reported wherever a
selection happened.

### #45 — Pin the data and weights provenance *(Sagnik, inside #3)*
"The Pile" is no longer one stable artifact, and HF model revisions move.
**Deliverable:** dataset repo + revision + split and model revision recorded in the
cache `manifest.json` and in `metrics.json`; a loader assertion that the run's
recorded revision matches the cache's. **Gate:** must-fail — a cache built from a
different revision than the config names is refused.

### #46 — Agree the K used by Stage 1, Stage 2 and Stage 3 *(all three)*
Stage 1 sweeps K ∈ {2,4,6,8} for probes; the training grid currently has
{1,2,4,8} and omits 6; Stage 2's injection window and arm 7's kernel K must match
each other and the behavior. **Deliverable:** one table in `PREREGISTRATION.md`
fixing, per behavior, the K used for the headline claim in each stage, with the
rule for choosing it (e.g. "the K maximising control-adjusted Δ on the validation
split"). Without it, H4's comparison of arm 7 against arm 3 may silently compare
different window lengths.

### #47 — State what the epiplexity go/no-go actually gates *(Deepesh + Sagnik)*
#16 says a near-zero difference means "do not run Stage 3", but Stage 3's
architecture tickets are correctly being built in parallel. **Deliverable:** one
paragraph in `PREREGISTRATION.md`: the go/no-go gates the **150M-token grid
(#30) and the Gemma stretch (#34)**, not #25–#29, #32 or #33. Also state what
happens on a borderline value.

### #48 — Decide and provision the judge *(Harish)*
Compute nodes have no outbound internet. An API judge cannot run inside a job; a
local judge needs a GPU slot and model weights on scratch. Either way there is a
cost or a quota. **Deliverable:** the decision written down, the weights or the
API budget provisioned, and the completions/judging steps split into two SLURM
steps so judging can run where it can actually run. **Gate:** one live scored
batch end to end, logged.

### #49 — A synthetic behavior generator for Stage 2 *(Harish)*
#18 requires ≥100 positives; `example_handwritten.jsonl` will have 20. Without a
synthetic generator, Stage 2 is blocked on Stage 1 — which the whole design says
it must not be. **Deliverable:** `steer/_synth.py` emitting the frozen schema with
positives = negatives + a planted `[K,d]` offset. It doubles as the known-answer
case for #18, #19 and #22.

### #50 — Decide how the prompting arm enters the AUC table *(Harish, inside #19/#21)*
Arm 8 has no α, so it has no success–coherence curve in the same sense. AxBench's
headline finding is that prompting beats representation steering, so it must be
visible in every figure. **Deliverable:** the convention (reference line vs single
point) fixed in `PREREGISTRATION.md` before any grading.

### #51 — Document the total-vs-per-slice norm matching for arms 4 and 5 *(Harish, inside #19)*
At the same **total Frobenius norm** α, arm 4 (slice 0 only) puts more L2 norm
into that slice than arm 3. For equal-norm slices of W, the ratio is √K (K for
squared norm/energy); for arbitrary W it is `||W||F / ||w_0||2`. This is
defensible as "same budget", but it means arm 4 is not "arm 3 with slices
zeroed", and H3's interpretation depends on which matching you meant.
**Deliverable:** the choice stated in the method section, plus a secondary row at
matched per-slice norm if cheap.

### #52 — Resolve "delete ablations" vs "grid.yaml is append-only" *(Sagnik, inside #4)*
#4 says delete rows the proposal does not claim; CLAUDE.md and PLAN.md say the row
index is the contract with queued jobs. **Deliverable:** a one-line policy at the
top of `grid.yaml` — either a dated one-time reset (valid only if nothing is
queued) or a dead-row marking convention — and a test asserting the row count the
comment claims.

### #53 — Compute budget sheet before the grid *(Sagnik)*
37 grid rows × 150M tokens on a preemptible partition, plus two 50M epiplexity
runs, plus two activation caches (~230 GB for the 150M one in fp16 at d=768),
plus Stage 2 generation and judging. **Deliverable:** a short `COMPUTE.md` with
GPU-hours and storage per stage, measured from the smoke run's tokens/sec, and the
cut order if it overruns (Gemma → feature-matched/tied ablations → seeds 1,2 →
K values). Decide the cut order *before* you are out of hours.

### #54 — Back up `results/` off scratch *(Sagnik)*
Only `tests/fixtures/results/dummy-*/` is in git; real runs land on `/work` scratch, which on
most clusters is purged. The paper's reproducibility claim (PLAN.md 8) depends on
those directories existing in March. **Deliverable:** a sync step in
`pipeline.sh` copying `metrics.json`, `config.yaml` and `dictionary.safetensors`
(not checkpoints) to a durable location, and the stage CSVs committed to git.

---

## 6. How the three of us stay unblocked

The design says nobody blocks on anybody, and that is true *conditional on*
three things existing early: the fixture with token ids (#1), the behavior schema
and example file (#2), and the stage CSV schemas with committed examples (#6).
All three are Sagnik's and all three are Stage 0. **Until they land, the
no-blocking property is a plan, not a fact.**

Everything else develops against a stand-in that is already in the repo:

| You need | Use today | Real thing arrives in |
|---|---|---|
| activations | `tests/fixtures/tiny_acts.npz` | #3 |
| a trained token-level SAE | `tests/fixtures/results/dummy-batchtopk-K1-M512-k20-s0/` | #30 |
| a Conv-SAE dictionary | `tests/fixtures/results/dummy-conv-K4-M128-k5-s0/` | #30, #33 |
| behavior records | `example_handwritten.jsonl` (#2), `_synth.py` (#49) | #7–#10 |
| stage CSVs | the committed example CSVs (#6) | each stage's run |

When you finish a ticket, the PR quotes the gate command **and its output**. When
a gate fails, paste the failure into the issue and leave it open. That is the
whole process.
