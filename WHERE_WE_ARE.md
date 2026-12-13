# Where we are — the whole project in one read

Written 2026-12-11, revised 2026-12-12 against `c209323`. For the three of us,
three days before the 15th.

This file is orientation, not design. `PLAN.md` is the design, `EXPLANATION.md`
is the file-by-file code walkthrough, `TICKETS.md` is the issue index,
`README.md` is the runbook. If you are confused right now, read only this one,
then go to `README.md` for the commands.

Section 3 is the part to read if you only read one: every experiment and
sub-experiment the proposal promised, marked with what is done and what needs
work.

---

## 0. The short version

We asked whether a behavior in a language model lives at one token position or
is spread across several, and whether interventions should be shaped like that
too. We split it into three stages: **measure** the spread (Stage 1), **steer**
with it (Stage 2), **discover** it without labels (Stage 3).

Six weeks from proposal to now, and the state changed materially on Dec 12.

Stage 1 has real, carefully controlled numbers and they say *"inconclusive,
with one small positive effect we can defend."* Stage 2 has working, tested
code and no scored experiment — that has not moved. Stage 3 now has **57 real
trained SAE runs**: the 21 baselines, plus **18 Conv-SAE `K=4` runs** (both
Pythia-160M models, 50M/150M/500M tokens, seeds 0–2), nine BatchTopK runs on
the deduped model and nine single-seed diagnostics. The experiment the project
is named after has been run.

**It came out negative.** Conv `K=4` reconstructs *worse* than a matched
BatchTopK SAE at every budget and on both models — gap 0.128 FVE at 50M
narrowing to 0.087 at 500M, three seeds agreeing to within 0.004 — and Conv
features are also worse than BatchTopK features at probing sentence structure.
No fault was found in the model or its training path: at `K=1` it lands on the
baseline (0.8618 against 0.8615), the write budget is met, and the forward taps
are demonstrably used.

So the honest state is: **we built the whole machine, ran the controls, and two
of the four hypotheses now have answers — H1 inconclusive against our own
registered bar, H4 negative. H2 and H3 are unmeasured and will stay that way.**
What is left is not compute. It is writing: `paper/stage3.tex`,
the Stage 2 section as stated open work, and moving the measured Conv numbers
out of `results/baseline_repro/` into the frozen stage CSVs.

---

## 1. The proposal — what we promised on 2026-10-28

`proposal/690SProjectProposal.pdf`, *"Beyond Single-Position Interventions:
Measuring, Steering, and Discovering Multi-Position Representations in Language
Models"* — Deepesh Parpani, Harish Srinivasan, Sagnik Chatterjee, all authors
contributed equally. Two pages. Everything below in §3 is traced back to it, so
here is what it actually says.

### The problem, as we stated it

> Most activation interventions change the model at a single token position, but
> many behaviors play out over several tokens. Steering a planned rhyme with a
> single-position direction works only about half the time, and on AxBench every
> representation-based steering method does worse than prompting.

One possible reason: the model spreads the relevant information over several
positions. We cannot *assume* that — attention already copies information about
earlier tokens into each position — so we measure it first.

### The information gap

$$\Delta_K(y) = \mathcal{A}(g_{\text{win}}(x_{t-K+1:t})) - \max_{0 \le \tau < K} \mathcal{A}(g_{\text{single}}(x_{t-\tau}))$$

$\mathcal{A}$ is held-out linear-probe performance. The window probe gets $K$
times as many inputs, so it is **always** compared with a control probe that
gets the same number: the best single position plus $K-1$ positions from an
unrelated document.

The proposal is explicit that this is an **epiplexity** claim, not a Shannon
one: $\Delta_K$ measures what a reader with limited computation (a linear probe)
can extract, which can *increase* when data passes through deterministic
computation. And it names the target precisely: **ordered structure at a fixed
lag — a direction A, followed a fixed number of tokens later by a *different*
direction B.** T-SAEs and Persistent SAEs model features that stay active;
neither models a change from one state to a different one.

### The four hypotheses, verbatim in substance

| | Name | Claim |
|---|---|---|
| **H1** | gap | For some multi-token behaviors the gap is positive and larger than the control for $K \in [2,8]$. Largest gaps expected for variables tied to a position: subword index, multi-token entity identity. |
| **H2** | footprint | On behaviors with a positive gap, adding a **different** direction at each window position steers better than repeating one direction, at the same total norm. |
| **H3** | regeneration | If we inject only at the first position and the later positions line up with the later parts of the window direction, the effect is first-position spread forward through attention. If not, the later parts are a separate causal object. |
| **H4** | discovery | Kernels a Conv-SAE learns **without labels** reach a large fraction of the supervised window baseline's steering performance on the same behaviors, and beat features from a token-level SAE of the same capacity. |

### The method, as proposed

**Stage 1 — measurement.** At each layer, train single-position, window
($K \in \{2,4,6,8\}$) and matched-control linear probes on five behaviors:
multi-token entities, structural commitments (quotes, brackets, announced
lists), the point where text switches language, rhyme planning, and **AxBench
concepts as a control where we expect no gap**. Then, in a standard token-level
BatchTopK SAE, look for ordered feature pairs with the lag lift
$C_{ij}(\tau) = P(f_j(t+\tau)>0 \mid f_i(t)>0)/P(f_j>0)$ for $\tau \le 8$. Then
replicate the Persistent-SAE context-correction experiment, with our own version
that uses only high-lift pairs $i \neq j$ at the same weight count, so it
measures ordered *change* rather than persistence. Finally, the **epiplexity
go/no-go**: small Conv-SAEs ($K=8$, 50M tokens, Pythia only) on residual windows
in natural token order and with the order shuffled; a difference near zero is a
reason not to run Stage 3.

**Stage 2 — intervention.** Eight arms, all at total Frobenius norm $\alpha$:
(1) single difference-in-means $v$ at $T$; (2) the same $v$ at all $K$
positions; (3) the window difference-in-means $W$; (4) only $W$'s first slice;
(5) only its later slices; (6) feature directions from T-SAE and Persistent SAE;
(7) the Conv-SAE kernel from Stage 3; (8) prompting. Graded with AxBench-style
judge scores for concept success and fluency, sweeping $\alpha$, reporting the
area under each arm's success–coherence curve. For H3, inject the first slice
only and measure $R_\tau = \cos(x^{\text{steer}}_{T+\tau} - x^{\text{clean}}_{T+\tau}, w_\tau)$.

**Stage 3 — discovery.** Windows of $L=256$ tokens; drop position 0 (the
attention sink, norm ~10× the rest); fixed activation scale $c$ so
$x_s = c\,h_{s+1}$. Each feature $m$ has an encoder filter and a decoder kernel,
both $K \times d$, $\lVert D^{(m)}\rVert_F = 1$. The encoder reads the last $K$
positions, the decoder writes $K$ forward, codes at every position (stride 1),
BatchTopK during training and one global threshold $\theta$ at inference. **At
$K=1$ it is an ordinary BatchTopK SAE — that is the implementation check.** Four
choices make overlap honest: learned scale, burn-in exclusion on
$G = \{s : 14 \le s \le 254\}$, fixed sparsity budget $\bar k = 20/K$ with the
measured write count checked to ±10%, and the cost-of-overlap argument.

**Evaluation, as proposed.** Conv-SAE vs a matched BatchTopK SAE on
**Pythia-160M layer 8**, Pile activations, 16k features, same parameter count,
same effective active features per token, same positions $G$; vary $K$; T-SAE
and Persistent SAE as secondary baselines if compute allows. Report FVE,
cross-entropy loss recovered, fraction alive, measured sparsity, temporal
smoothness; how kernel slices differ across lags and how much of each kernel is
one fading direction; and held-out steering with a learned kernel at matched
strength. If time permits, repeat on **Gemma-2-2B layer 12**.

### What happened to the proposal between then and now

Three amendments worth knowing, all recorded in the repo rather than silent:

- **`PREREGISTRATION.md` (2026-11-11, #5)** turned H1–H4 into decision rules
  with thresholds — notably the **0.03 bar** on the control-adjusted gap, the
  bootstrap procedure, and the multiple-comparison policy (#44). This is what
  makes "inconclusive" a verdict rather than a mood.
- **`configs/grid.yaml` was frozen at 36 rows (#4, #52)** before the first
  submit, cutting the feature-matched and tied-weight ablations: the proposal
  claims neither and neither is a control for anything. One dated index reset,
  append-only ever since.
- **A narrower workshop framing (2026-11-27)** was proposed — *"When does a
  four-token probe help?"* — built on the structural result alone.
  `paper/manuscript.tex` is currently written that way. This is the pivot nobody
  ever formally adopted or rejected; see §4.3.

---

## 2. The idea, in plain terms

### The observation

Almost every activation-steering paper does the same thing: pick one token
position, add one direction to the residual stream there, hope the behavior
changes. It half-works. If the representation is spread over a window, a
one-position poke is the wrong shape of intervention.

### The thing we are actually looking for

Not "a feature that stays on" — that is persistence, and it already exists in
the literature. We are after **ordered structure at a fixed lag**: direction $A$
at position $t$, then a *different* direction $B$ at $t+3$. A motif, not a
plateau.

### Why there are three stages

We refused to assume the premise. Each stage can kill it independently.

| Stage | Question | Hypothesis | Lives in |
|---|---|---|---|
| **1 — measure** | Is the information actually spread out? | H1 | `src/stsae/measure/` |
| **2 — steer** | Does a different direction per position beat one repeated direction? | H2, H3 | `src/stsae/steer/` |
| **3 — discover** | Can we find the same structure with no labels at all? | H4 | `models/`, `data/`, `train/`, `eval/` |

Three Stage-3 design decisions carry most of the weight and are what a reviewer
will go after:

1. **Burn-in.** Each active feature writes $K$ overlapping clips, so
   $\hat x_s$ depends on $x_{s-2K+2:s}$. Every model, at every $K$ *including
   $K=1$*, trains and scores only on $G$. Burn-in positions still go through the
   encoder and still compete for sparsity; they just leave the loss and every
   metric.
2. **Three sparsity numbers, all measured, never assumed equal.** `trace_l0`
   ($\approx k$), `effective_l0` ($\approx k \cdot K$), and the measured mean
   write count, which must sit within ±10% of the baseline's 20 or the run
   aborts. Arms are matched on *effective* L0. Overlap must not buy capacity.
3. **Unit-norm kernels, learned strength**, with the gradient projected
   orthogonal to each kernel before `opt.step()`.

---

## 3. Every experiment, and where it stands

Legend:

| Mark | Meaning |
|---|---|
| **DONE** | Ran, produced a number we can put in the paper |
| **BUILT** | Code written, tested, gated — never run on real data, no number |
| **PARTIAL** | Some of it ran; something named is missing |
| **TODO** | Not built |
| **CUT** | Deliberately dropped, reported as a limitation |

### 3.0 Stage 0 — shared contracts

Everything else was written against these, which is why no one ever waited on
anyone else's run to start coding.

| # | Deliverable | Status | Evidence / what is left |
|---|---|---|---|
| #1 | `tiny_acts.npz` fixture with token ids and doc boundaries | **DONE** | `tests/fixtures/tiny_acts.npz`, PR #56 |
| #2 | Behavior-record schema + validator | **DONE** | `data/behaviors.py`, PR #58 |
| #3 | Pythia-160M activation cache (50M + 150M) | **DONE** | 525M-token hook-9 cache on COOK, `c = 1.11725`; PR #59. The Unity cache was never built |
| #4 | Trim configs to the proposal's scope | **DONE** | PR #60; 36-row grid frozen |
| #5 | Pre-register thresholds and decision rules for H1–H4 | **DONE** | `PREREGISTRATION.md`, PR #61 — the 0.03 bar lives here |
| #6 | Freeze stage CSV schemas, teach `make_tables.py` | **DONE** | `results/SCHEMA.md`, PR #62 |
| #41 | One position contract (`p` / `s` / `τ` / `G`) | **DONE** | `positions.py`, PR #85; a second copy anywhere fails a test |
| #42 | CI running the three standing gates | **DONE** | PR #78; the 30-min cap that cancelled runs is now 60 |
| #43 | `CHANGELOG.md`, one line per PR | **DONE** | Maintained to Dec 10 |
| #44 | Multiple-comparison policy | **DONE** | Inside `PREREGISTRATION.md` §7.3; Holm in `gap.csv` |
| #45 | Pin dataset/model provenance in the manifest | **DONE** | PR #86; a mismatched `data.pin` refuses the cache at load |
| #46 | Agree the $K$ shared by all three stages | **PARTIAL — but it landed on 4 by itself** | Grid has $K \in \{1,2,4,6,8\}$; Stage 1 settled on $K=4$ and the Conv pilot ran at $K=4$, so stages 1 and 3 are matched. Stage 2 never confirmed against arm 7, and never will — it is cut |
| #53 | Compute budget sheet before the grid | **TODO** | Never written. In practice the 50M cut decision replaced it |
| #54 | Back up `results/` off scratch | **DONE** | PR #135; restore verified |

### 3.1 Stage 1 — measurement (H1). Owner: Deepesh

**The headline experiment: probes × behaviors × layers × $K$.**

| Sub-experiment | Proposal says | Status | Where it stands |
|---|---|---|---|
| #11 Probe trainer: single / window / matched control | all three families | **DONE** | `measure/probes.py`; fit/select/test split by document, one test read |
| #12 $\Delta_K$ with bootstrap CIs, swept over layers | "at each layer" | **DONE** | `results/stage1/gap.csv`: $K \in \{2,4,6,8\}$ at layer 8; $K=4$ at layers 4, 8, 11. 10,000 bootstrap resamples, Holm-corrected |
| #13 Stage 1 table and figure | $\Delta_K$ vs $K$ per behavior and layer | **PARTIAL** | Table generation done (`analysis/make_tables.py`, `workshop_numbers.py` — 132 values regenerate byte for byte). The main figure is **deferred from the evidence bundle** (#99) |
| #7 Behavior: multi-token entities | "largest gaps expected here" | **DONE, negative** | Gap is **negative at every $K$** (−0.041 at $K=4$), verdict `excluded`. The single-position probe is already at .975 — no headroom. This is the proposal's flagship prediction, and it failed |
| #8 Behavior: structural commitments | quotes, brackets, lists | **DONE — the headline** | 1,000 minimal pairs, 500 documents. $G = +0.0287$ (standard) / $+0.0181$ (deduped) at $K=4$ — **both under the registered 0.03 bar**. Gap grows with $K$: +0.0013 / +0.029 / +0.048 / +0.067 at $K = 2/4/6/8$ |
| #9 Behavior: language switch point | — | **PARTIAL** | Dataset built (`behaviors/langswitch.py`), result is descriptive only, no verdict |
| #10a Behavior: rhyme planning | — | **CUT** | Never built; the empty `behaviors/rhyme.py` stub was deleted on Dec 12 |
| #10b AxBench concepts as negative control | "we expect no gap" | **PARTIAL** | `behaviors/axbench_control.py` built and merged (PR #94), with the donor-concept negative design. Three things open before it can be cited: the no-gain gate was missed (#98), the one-read ledger is unfinished (#115), the post-extraction layer-0 rule needs review (#108) |
| — Persistence control (extra, not in proposal) | — | **DONE** | `behaviors/persistence.py` v2/v3 — a document-level readability label readable at every position |
| — Fresh prospective replication (extra) | — | **DONE** | Document-disjoint rebuild, blacklisted against all original splits. **shared − separate = +0.0177 [0.0084, 0.0270]**; survives dropping three near-duplicate documents (+0.0173 [0.0082, 0.0266]) |
| — Delimiter-order screen (extra, exploratory) | — | **DONE, not eligible** | `docs/side_experiments/2026-12-12/delim_screen/`: does the deduped model carry the order of `( [ {` vs `[ ( {` across positions at hook 9? **No** — one position already decodes the order (AUROC 0.99–1.00) at filler distance 0/8/24, the model favours `)` either way, and patching the four readout positions moves the decision by under 1%. Frozen rule, dated run log with file hashes |
| — Planted-gain calibration (extra) | — | **DONE, uncomfortable** | Under a *nominal zero* gain the pipeline measured −.016 to −.027; at a nominal .03 gain the frozen rule fired in **0–21%** of trials. This is why the verdict is "inconclusive" and not "refuted" |

**The unlabelled experiments.**

| Sub-experiment | Status | Where it stands |
|---|---|---|
| #14 Lag lift $C_{ij}(\tau)$, $\tau \le 8$, with a shuffled null | **BUILT, never run — and now unblocked** | `measure/lag_lift.py` is complete: within-window shuffled null with a closed-form mean, Poisson upper tail, BH at $q = 0.10$, eligibility decided on shuffle-preserved marginals, `lift_ji` reported beside every pair so co-persistence is visible. Since Dec 12 it also tests *order*: a symmetric screen on `n_ij + n_ji`, then an exact one-sided sign test over documents (reversing a window swaps `n_ij`/`n_ji`, so the test is exact under "no order"), BH, then a lift-ratio floor. **Still never run on a real SAE** — and the checkpoint has existed since Dec 10 (`bt16k-batchtopk-s0-b500M`). Its thresholds (q 0.10, 10 co-occurrences, 5 windows, ratio 2) are *proposals* and must be recorded as a `PREREGISTRATION.md` amendment before the real run. See §5 |
| #15 Context correction: diagonal vs high-lift pairs | **BUILT, never run** | Landed Dec 12 (PR #138). `measure/context_correction.py` fits one weight per feature (the published diagonal correction) or per ordered pair (ours) from codes `lag` tokens earlier, with document-bootstrap intervals and **four controls**: shuffled past, top-diagonal at the same weight count, random pairs, and an incremental comparison against symmetric-screen-only pairs. `results/stage1/context_correction.csv` is schema rows. No real SAE run scored |
| #16 Epiplexity go/no-go | **DONE — go** | Natural vs shuffled token order, 5 seeds, $\rho$ 0.097–0.177, all `go` (`results/stage1/epiplexity.csv`). **Caveat:** calibration check C1 is recorded as failed, and #47 — what the go/no-go actually gates — is still unanswered |

**Stage 1 verdict: H1 inconclusive.** Four positions do help over the best
single position, but the reader that **shares** one weight vector across them
beats the one that fits **separate** weights per position. That is evidence for
a common structural signal being averaged, not for position-specific structure.
It cuts slightly against our own premise and it is the cleanest number in the
project.

### 3.2 Stage 2 — intervention (H2, H3). Owner: Harish

The mechanism is in better shape than the old status files suggested — #21
landed after they were last revised. What is missing is **inputs and a driver**,
not machinery.

| # | Sub-experiment | Status | Where it stands |
|---|---|---|---|
| #17 | Injection hooks with norm accounting | **BUILT** | `steer/inject.py`, `clamping.py`; `rescale_to_alpha`; norm matching at the registry boundary |
| #18 | Difference-in-means directions, single $v$ and window $W$ | **BUILT** | `steer/directions.py` |
| #19 | Arms registry, implemented slots 1–6 and 8 | **BUILT** | `config.py:ARMS` preserves the plan's numbering. Arm 7 remains cut; all active injection arms use the same total Frobenius norm |
| — | Arms 1–5 (the five controls) | **BUILT** | Implemented and tested in `steer/arms.py` |
| #23 | Arm 6: T-SAE / Persistent-SAE feature directions | **PARTIAL — optional** | `run_stage2.py --baseline-run` wires a matching token-local T-SAE checkpoint. Persistent SAE is not available; core H2/H3 runs do not require arm 6 |
| #24 | Arm 7: Conv-SAE kernel + selection rule | **CUT** | Never implemented. The stubs, `conv_kernel` registry entry and K-consistency checker were deleted on Dec 12; `ARMS` numbers 1–6 and 8 |
| #50 | Arm 8: prompting in the AUC table | **BUILT** | `sweep.py` keeps success and fluency while leaving alpha and AUC blank; the table gate requires a prompting row per behavior and K |
| #20 | Generation harness + AxBench-style judge | **BUILT** | `generate.py` (seeded, persisted per behavior/arm/alpha), `judge.py` (pinned local vLLM judge, offline weight staging, `score_file`, `replay`), `preflight_judge.sh` |
| #21 | $\alpha$ sweep and success–coherence AUC | **BUILT** | **Landed late.** `sweep.py:sweep_alpha` + `success_coherence_auc`: trapezoid over the shared $\alpha$ grid normalised to [0,1], refusing a single operating point, mismatched grids, mismatched completion sets and a missing clean point |
| #22 | H3 regeneration $R_\tau$ | **BUILT** | `regeneration.py`: $R_\tau$, direction-shuffled null, later-lag mean, example bootstrap and shuffle-seed null intervals |
| #49 | ≥100 real behavior records | **TODO — the blocker** | `data/behaviors/` holds only `example_handwritten.jsonl`, 20 records. `sweep.py` *refuses* synthetic records in `arms.csv` by design, so `_synth.py` is not a way around it |
| — | The driver (behavior × arm × α → judge → CSV) | **BUILT, not run** | `steer/run_stage2.py` verifies records and activation provenance, fits on `fit`, generates and judges matched `test` prompts, then writes H2/H3 CSVs. Synthetic records are refused |
| #51 | Document total-vs-per-slice norm matching for arms 4/5 | **DONE** | Written into `PLAN.md 3.2`: at the same total $\alpha$, arm 4 is *not* arm 3 with slices zeroed — the ratio is $\lVert W \rVert_F / \lVert w_0 \rVert_2$ |
| #48 | Decide and provision the judge | **DONE** | Pinned local judge, offline staging (PR #68) — compute nodes have no outbound internet |

**Stage 2 verdict: H2 and H3 unmeasured.** The driver is ready, but
`data/behaviors/` still has no frozen run dataset and `results/stage2/` is
empty. The `arms.csv` and `regeneration.csv` under
`tests/fixtures/results/stage2/` carry `git_sha=example`; they are schema
fixtures, not results.

### 3.3 Stage 3 — discovery (H4). Owner: Sagnik

| # | Sub-experiment | Status | Where it stands |
|---|---|---|---|
| #25 | Drop the attention sink, apply fixed scale $c$ | **DONE** | $x_s = c\,h_{s+1}$; `c = 1.11725` measured over 12k windows |
| #26 | Burn-in exclusion, one $G$ for every model and every $K$ | **DONE** | $G = \{14 \ldots 254\}$, $\lvert G \rvert = 241$, one `burn_in_mask` helper |
| #27 | Fixed sparsity budget $\bar k = 20/K$, writes checked to ±10% | **DONE** | `models/sparsity.py`; fractional $\bar k$ on purpose; `conv_pareto` is the only exemption and says so in its config |
| #28 | Inference-time global threshold $\theta$, causal on that path | **DONE** | PR #123; gates for causal inference and a missing threshold |
| #29 | $K=1$ identity gate on $G$ at scale $c$ | **DONE as a unit gate** | PR #124. Ran Dec 11 at `78a739f`: `test_k1_identity.py` + `test_causality.py`, **25 passed**. `models/sae.py` is kept an independent implementation — that duplication *is* the gate. **Now also confirmed as a trained pair**: a Conv `K=1`, 16,384 atoms, `k=20` run on the hook-9 cache scores FVE 0.8618 against the baseline's 0.8615 (50M, seed 0) |
| #30 | Train the matched $K$ sweep on Pythia-160M layer 8 | **PARTIAL — $K=4$ done, Dec 12** | **18 Conv runs on COOK** (PR #139): $K=4$, $M=4096$, $k=5$ so effective L0 $\approx 20$, causal, hook 9, both Pythia-160M models, 50M/150M/500M, seeds 0–2. Plus nine single-seed diagnostics. **$K \in \{2,6,8\}$ at three seeds was not run** ($K=2$ exists only as one diagnostic); the registered 36-row grid was never submitted |
| — | Baseline reproduction (extra, not a numbered ticket) | **DONE** | **21 real runs on COOK**, merged Dec 10: BatchTopK and T-SAE, 16,384 features, $k=20$, at 50M/150M/500M tokens, seeds 0–2, plus three single-seed variants. Nine more BatchTopK runs on the **deduped** model landed Dec 12; T-SAE was not run on it |
| #31 | Stage 3 core metrics → `core.csv` | **PARTIAL — the loose end** | `eval/core.py`, `core_csv.py` written and tested, and real metrics now exist, but `results/stage3/core.csv` **still holds only the two `git_sha=example` rows**. Every measured Conv and baseline number lives in `results/baseline_repro/summary.md` and `docs/baselines/README.md` instead. Moving them into the frozen CSV is a half-hour job and the paper tables read the CSV |
| #32 | Temporal-use diagnostics: lag differences, fading-direction fraction | **PARTIAL — run, not filed** | `eval/temporal_use.py`, `motifs.py:taxonomy`. Real numbers exist for the Conv runs: `motif_frac_onset` 0.32 at 50M and 0.41 at 500M (seed 0, non-deduped), well under the 0.90 alarm line, and leave-one-tap-out drops FVE by 0.040 / 0.018 / 0.010 for taps 1/2/3 with tap 0 alone at 0.6089 — **the forward taps are used**. The `results/stage3/temporal_use.csv` and `effective_duration.png` that used to sit there came from the `dummy-*` laptop runs and were removed on Dec 12; the real numbers are still unfiled. The first-checkpoint onset values (0.0063 / 0.0059 at step 2000) exist only in job logs, and at step 2000 the kernels have barely left a flat initialisation, so that check is weak rather than reassuring |
| #33 | Export learned kernels in a frozen schema | **DONE** | `src/stsae/export.py` — `[M, K, d]`, with `tap_lag`, `position` and `hidden_states_index` written into `meta.json` so Stage 2 cannot inject at the wrong position |
| #34 | Stretch: Gemma-2-2B layer 12 | **CUT** | Config, dimension assertion and `40_gemma.sbatch` exist; never run. Cut first if the queue is tight |
| — | Persistent SAE as a secondary baseline | **TODO** | The proposal says "if compute allows". The uncommitted `sae.py` diff is the start of it — see §5 |

**What the baselines actually show:**

| arm | tokens | FVE | CE recovered | frac alive | trace L0 | paper FVE |
|---|---|---|---|---|---|---|
| BatchTopK | 50M | 0.8635 | 0.938 | 0.68 | 19.91 | ~0.94 |
| BatchTopK | 500M | 0.8854 | 0.955 | 0.97 | 19.88 | ~0.94 |
| T-SAE | 50M | 0.8635 | 0.937 | 0.67 | 19.94 | ~0.93 |
| T-SAE | 500M | 0.8851 | 0.955 | 0.97 | 19.92 | ~0.93 |

Under the papers' own FVE conventions our 500M numbers are 0.917–0.944, i.e.
0.005–0.023 short of published; the twelve deviations are written down in
`docs/baselines/README.md`. **BatchTopK and T-SAE agree to within the seed
spread at every budget** — our reimplemented temporal contrastive term changes
essentially nothing on reconstruction. That is itself reportable.

**What the Conv pilot actually shows (new, Dec 12).** Mean over three seeds;
`gap` is BatchTopK FVE minus Conv FVE. Conv is `K=4`, $M=4096$, $k=5$.

| model | tokens | BatchTopK FVE | Conv K=4 FVE | gap | Conv frac alive |
|---|---|---|---|---|---|
| non-deduped | 50M | 0.8635 | 0.7354 | 0.128 | 0.34 |
| non-deduped | 150M | 0.8783 | 0.7773 | 0.101 | 0.58 |
| non-deduped | 500M | 0.8854 | 0.7980 | 0.087 | 0.75 |
| deduped | 50M | 0.8737 | 0.7492 | 0.124 | 0.31 |
| deduped | 150M | 0.8874 | 0.7923 | 0.095 | 0.51 |
| deduped | 500M | 0.8947 | 0.8174 | 0.077 | 0.77 |

Measured writes are 19.4–20.2 for every run — inside the ±10% gate — and
`collapsed_to_K1` is false for all 18. The three seeds agree to within 0.004
FVE, so **the gap is not seed noise.** It does shrink with training
(0.128 → 0.087), but that trend is confounded with under-training: the Conv
alive fraction is still climbing (0.34 → 0.75 against BatchTopK's 0.97), the
evaluation windows are in-sample, and a lower learning rate was never tried.
Nothing here says where the gap ends.

**Where the loss comes from, as far as we checked** (one seed, 50M,
non-deduped; Conv `K=4` reference FVE 0.7333):

| diagnostic | FVE |
|---|---|
| BatchTopK 16384, k=20 (reference) | 0.8615 |
| Conv K=1, 16384, k=20 | 0.8618 |
| Conv K=2, 8192, k=10 | 0.7983 |
| BatchTopK 16384, k=10 | 0.8045 |
| BatchTopK 16384, k=5 | 0.7261 |
| Conv K=4, non-causal encoder | 0.7587 |
| Conv K=4, shuffled token order | 0.7091 |

The reading: **it is the fresh-code budget, not a bug.** A BatchTopK with the
same number of *fresh codes per position* scores close to Conv at the same $K$
(0.7261 vs 0.7333 at `k=5`; 0.8045 vs 0.7983 at `k=10`) even though Conv writes
4× and 2× as often — so the overlapping writes buy almost nothing. Causality
costs 0.025 (0.7587 non-causal), and natural token order is worth at most 0.024
over shuffled (and the shuffled run wrote less, so that is an upper bound).
Three of a `K=4` kernel's four taps forecast positions the encoder has not read.

**And the features are worse downstream, not just at reconstruction.** On the
sentence-structure probe — is a quote or bracket still open? — 20 Conv features
reach 0.56 against 0.65 for BatchTopK at one position and 0.68 at four
(chance 0.5), worse at every setting and in every seed pair.

**Three cautions on these numbers.**

- **Do not quote the deduped CE-loss-recovered values.** The deduped runs report
  clean CE 5.05 against 3.59, because the deduped model gives the
  end-of-document token effectively zero probability (744.8 nats on 4 of 2,040
  scored positions); elsewhere the two models score 3.598 and 3.594. FVE is
  unaffected. Cause found and written up in
  `docs/side_experiments/2026-12-12/ce_eos/`.
- **The pilot is descriptive, not the registered grid**: $K=4$ only, in-sample
  FVE, eight-window CE recovered, no T-SAE on the deduped model, no steering —
  and steering is H4's *primary* test, which remains unrun.
- The **headroom** side experiment, which asked how much of a BatchTopK SAE's
  error earlier positions could remove at all, **has no verdict**: two designs
  failed their own calibration check in opposite directions (0.0028 too low,
  0.044 too high, against the 0.0072–0.0144 Conv actually gained). What it does
  show is that a linear map from the *current position alone* already removes
  39% of the residual at `k=20`, and that future positions predict the residual
  almost as well as past ones.

**One trap that remains:** the baselines and the Conv pilot both used
`data.layer=9` (`hidden_states[9]`, the output of block 8). The Stage 3 defaults
in `configs/base.yaml` are `data.layer: 8`. **Any new run on the default layer is
not comparable to any of these numbers.** Use the hook-9 cache.

**Stage 3 verdict: H4 is answered on reconstruction and probing, and the answer
is no** — with the mechanism verified working, the controls intact and the cause
localised to the fresh-code budget rather than to a bug. H4's primary test
(steering with a learned kernel) is still unrun, and it depends on Stage 2,
which is cut. Report it as a negative result with the diagnostics, not as a
failure to run the experiment.

### 3.4 Writeup

| # | Deliverable | Status |
|---|---|---|
| #35 | Intro, problem framing, hypothesis table | **DONE** — `paper/introduction.tex` |
| #36 | Related work | **DONE** — `paper/related.tex` |
| #37 | Stage 1 section | **DONE** — `paper/stage1.tex`, numbers regenerate byte for byte |
| #38 | Stage 2 section | **TODO** — `paper/stage2.tex` does not exist |
| #39 | Stage 3 section + limitations | **TODO** — `paper/stage3.tex` does not exist. The numbers it needs now exist, which makes this the highest-value writing left |
| — | Conclusion, author block | **TODO** — `manuscript.tex` inputs intro, related, stage1 only; author block is empty |
| — | Presentation slides | **DONE** (Dec 12) — `slides/main.tex` → `main.pdf`, 28 slides in three parts, built with `make` (latexmk, else tectonic). `slides/SPEAKER_NOTES.md` has the 20-minute split (9/8/8 speaking slides), who owns which slide, and the handoff beats. Stage 3's result slides are titled for the negative finding, not around it |

### 3.5 The scorecard

| | Hypothesis | Status |
|---|---|---|
| **H1** | positive control-adjusted gap for $K \in [2,8]$ | **Inconclusive.** +0.0287 / +0.0181 at $K=4$, under the 0.03 bar. Entities — the flagship prediction — came out negative and was excluded. Defensible side finding: shared-weight > separate-weight, +0.0177 [0.0084, 0.0270] |
| **H2** | per-position direction beats one repeated direction | **Unmeasured.** Mechanism built and tested; no records, no driver, no judge run |
| **H3** | later positions are first-position spread, or a separate object | **Unmeasured.** $R_\tau$ built and tested |
| **H4** | unsupervised Conv kernels reach the supervised window baseline | **Negative on reconstruction and probing.** 18 Conv `K=4` runs: FVE gap 0.077–0.128 below matched BatchTopK at every budget, both models, three seeds within 0.004; Conv features also worse at probing open quotes/brackets (0.56 vs 0.65/0.68). Mechanism verified ($K=1$ matches, write budget met, forward taps used), cause localised to the fresh-code budget. The *steering* comparison — H4's primary test — is unrun and depends on cut Stage 2 work |

---

## 4. Why this feels confusing (it isn't only you)

Most of this was cleaned up on 2026-12-12; what is left is recorded here so the
history makes sense.

1. **The documentation outgrew the results.** `PLAN.md`, `TICKETS.md`,
   `PREREGISTRATION.md`, `EXPLANATION.md`, `CONTRIBUTOR_TASKS.md`, `docs/` —
   thousands of lines of planning against two directories of measured numbers.
   The four dated status files that contradicted this one (`PENDING.md`,
   `TODO.md`, `FLOW.md`, `EXPERIMENTATION_RUN.md`) were deleted; this file and
   `README.md` replace them.
2. **`example`-sha rows used to look like results.** Four committed CSVs had the
   right schema, plausible values, and no meaning: they existed so table code
   could be written before any run finished. They now live under
   `tests/fixtures/results/`, and `results/` holds measured numbers only. One
   consequence is still open: the real Stage 3 numbers sit in
   `results/baseline_repro/` and **not** in `results/stage3/core.csv`, the
   frozen schema the paper tables read. See §5.
3. **The project pivoted without anyone deciding — and then un-pivoted in the
   deck.** The workshop reframing (*"when does a four-token probe help?"*) is
   how `paper/manuscript.tex` is still written. `PLAN.md`, the tickets and all of
   Stage 3 describe the four-hypothesis project. `slides/main.tex` (Dec 12) takes
   the **four-hypothesis** framing — three parts, one hypothesis table, "four
   hypotheses, three answers and one honest blank". That is now the de facto
   decision; the manuscript has not caught up.
4. **The plan bet on a cluster we never used.** Every remaining experiment was
   planned for Unity, which has never run a single job, while COOK — the only
   machine that has ever produced a result in this project — was treated as
   historical.

---

## 5. What is left (Dec 12 – Dec 15)

**The governing decision held: everything ran on COOK, not Unity.** Unity has
still never run a job in this project, and that is now a limitation to state
rather than a plan to execute.

Priority 1 from the Dec 11 version of this file — *run the Conv-SAE rows* — is
**done**, overnight on Dec 11–12: 18 `K=4` runs, nine diagnostics, a deduped
BatchTopK baseline, the write-budget gate met on all of them, and a negative
result with the cause localised. The remaining work is writing and filing, with
exactly one cheap experiment left on the table.

### Priority 1 — `paper/stage3.tex` and the frozen CSVs (#39, #31, #32). Sagnik.

The numbers exist; nothing in the paper reads them yet. In order:

1. **Move the measured rows into the frozen schema.** As of Dec 12 the
   `example` / `dummy-*` versions of `results/stage3/core.csv` and
   `temporal_use.csv` are gone (they are fixtures under
   `tests/fixtures/results/` now), so `results/stage3/` is simply empty and the
   real numbers live only in `results/baseline_repro/`.
   **This cannot be done from a laptop checkout:** `eval/core_csv.py` skips a
   run with no `threshold` in `dictionary.safetensors` and a run whose
   `git_sha` is `unknown`, and all 57 committed runs are both — the dictionaries
   are on COOK and the trainer recorded no SHA. So it has to run on COOK, over
   the full run directories, with the SHA recorded: `python -m stsae.evaluate
   --results <COOK results root> --acts <cache>`, then
   `analysis/make_tables.py --stage 3`.
   Put the token budget, seed count and **`data.layer=9`** beside every number
   so nobody reads a 50M in-sample pilot as the registered 150M three-seed grid.
2. **Write `paper/stage3.tex`** around the negative result, in this order: the
   matched-comparison design and its three sparsity numbers; the baseline
   reproduction and its twelve deviations; the Conv table; the diagnostics that
   rule out a bug ($K=1$ identity trained *and* unit-gated, write budget met,
   leave-one-tap-out showing the forward taps are used); then the fresh-code
   explanation; then the limitations.
3. **Limitations, stated plainly**: $K=4$ only, in-sample FVE, eight-window CE,
   no steering, no T-SAE on the deduped model, a learning rate never tuned down
   for Conv, and an alive fraction still climbing at 500M. The gap shrinking
   with budget is confounded with under-training and we should say so before a
   reviewer does.
4. **Do not quote deduped CE recovered** anywhere. The EOS cause is written up;
   the recompute was not done. The deck's results slide quotes the non-deduped
   column only (0.798 FVE / 0.872 CE recovered at 500M) — keep it that way.

### Priority 1b — the lag lift (#14). The one experiment still worth running.

Unchanged from Dec 11 except that it is now the *only* cheap unrun experiment,
and #15's context correction has been built on top of it since. It needs **no
training**: encode the hook-9 cache through `bt16k-batchtopk-s0-b500M`'s
inference path, cache the codes once (9 passes otherwise), count pairs at
$\tau \le 8$, compare against the within-window shuffled null, then run the
ordered-pair sign test over documents.

Two things to do first, both small:

- **Record the thresholds as a `PREREGISTRATION.md` amendment before looking**
  (q 0.10, 10 co-occurrences, 5 windows, lift ratio 2). The code calls them
  proposals; a threshold fixed after the numbers are read is not a threshold.
- Decide whether #15 follows. It is built, with four controls, and it is the
  proposal's replication — but it is a second result on the same codes, so it
  only makes sense if #14 finds ordered pairs at all.

Why it still matters after H4 came out negative: #14 asks whether ordered
structure exists *in a plain token-level SAE's codes*, which is a different
question from whether our architecture can exploit it. A positive #14 beside a
negative H4 is a sharper paper than either alone — the structure is there and
our way of modelling it was wrong. A negative #14 explains the negative H4.

### Priority 2 — Stage 2: still cut. Harish.

Nothing changed here, and the reasoning is stronger now: arm 7 needed a Conv
kernel, the kernel now exists (#33's export is done), and it would still need
≥100 real behavior records (#49), a driver and a judge run in series. Report the
mechanism, the five control arms, the norm accounting, the $\alpha$ sweep, the
success–coherence AUC and the $R_\tau$ estimator as implemented and tested; H2
and H3 open. `arms.csv` keeps its schema fixtures.

Harish's remaining time goes to `paper/stage2.tex` (#38) as a methods-and-open-work
section, plus the appendix.

### Priority 3 — the writing and the talk. All three.

- **The framing question is effectively settled**: the deck is the proposal's
  four-hypothesis project, so `paper/manuscript.tex` should be brought in line
  rather than the other way round. Someone should say this out loud once so it
  stops being an open question in §4.3.
- Conclusion, author block, limitations. `manuscript.tex` still inputs intro,
  related and stage1 only, and the author block is still empty.
- The claim audit (#110): every number in the PDF and in the deck traced to an
  artifact and a replay command. The deck's closing slide promises exactly this
  ("every number in this deck regenerates from a committed artifact") — so it
  has to be true. `analysis/workshop_numbers.py` already does it for the 132
  Stage 1 values; the Conv rows need the same treatment.
- **The talk itself is built** — 28 slides, speaker notes, 20-minute split. What
  is left is rehearsal against a clock, which is the one thing nobody has done.
  Budget it on Dec 14, not Dec 15.

### Two small things, updated

- `tests/test_gap.py` — **fixed.** The salted `hash(layer)` seed is now a
  per-layer integer offset, so `test_g9_determinism` no longer depends on
  `PYTHONHASHSEED`.
- The `src/stsae/models/sae.py` diff (a `states()` hook splitting `trace_l0`
  from `effective_l0` for a Persistent-SAE arm) is **staged, not stashed.** The
  Dec 11 advice was to hold it until after submission, and that advice stands:
  it touches a gated file for an arm we are not reporting, three days out. If it
  does go in, it does not go in without `pytest tests/test_k1_identity.py
  tests/test_causality.py` green on the commit — the token-local path must keep
  returning `acts` so `effective_l0 == trace_l0` for every arm in the tables.

## 6. Dec 14 – 15

Nothing new gets run. Independent regeneration from a clean checkout by someone
who did not produce the numbers (#111), the three standing gates at the final
revision, `make_tables.py` for every stage with real rows, the claim audit over
the new rows, author sign-off, upload, download the submitted PDF and verify it,
keep the receipt, copy the evidence bundle off scratch (`/work` is purged after
30 days with no undo).

---

## 7. What to say when you present

The temptation is to apologise for the unrun experiments. Don't. The defensible
story is better than the one we planned:

> We asked whether model behaviors live at one token position or across several.
> We built the measurement, the intervention and the discovery machinery, and we
> pre-registered what would count as an answer before we looked. The measurement
> came back inconclusive against our own registered threshold — and the one
> effect that did survive points the other way: four positions help, but a
> reader that *shares* weights across them beats one that fits separate weights
> per position. Our flagship prediction, multi-token entities, came out negative
> and we report it. We calibrated the measurement well enough to know it could
> only barely have detected the effect we registered, which is why we say
> inconclusive rather than refuted. We reproduced both published baselines and
> found our T-SAE reimplementation indistinguishable from BatchTopK on
> reconstruction, with every deviation from the paper recipe written down. And
> our own architecture lost: a causal Conv-SAE at $K=4$ reconstructs worse than
> a matched BatchTopK SAE at every budget and on both models, consistently
> across three seeds — while demonstrably using its temporal capacity. We can
> say where the loss comes from: at a matched *effective* sparsity, the
> overlapping writes buy almost nothing over a token-local SAE with the same
> number of fresh codes per position.

A pre-registered inconclusive result and a clean negative one, with the
controls intact, the calibration published and the mechanism verified working
before we called it a loss, are a real contribution. Dropping a control to make
a number look positive would not have been. We never did.

---

## 8. Explicitly out of scope

State these as limitations, don't attempt them: a conclusive H1 (needs a new
prospective study — protocol time, not GPU time), rhyme planning (#10), the
Conv sweep at $K \in \{2,6,8\}$ with three seeds, a held-out or paper-protocol
Conv score, the Conv-vs-T-SAE comparison, the deduped CE recompute,
the full 36-row grid at 150M, the Pareto block (rows 21–35),
Gemma-2-2B (#34), the second-model deduplication check (decided against Dec 9,
#104), the Tinker text-only pilot, and the Persistent-SAE arm. Context
correction (#15) is now built rather than out of scope — it runs only if #14
runs and finds something.
