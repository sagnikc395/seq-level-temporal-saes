# Where we are — the whole project in one read

Written 2026-12-11, revised 2026-12-13 against `a398d8e`. For the three of us,
two days before the 15th.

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

Six weeks from proposal to now. The state changed materially on Dec 12 and
again on Dec 13.

Stage 1 has real, carefully controlled numbers and they say *"inconclusive,
and the one positive effect we had is no longer ours to claim."* Stage 2 has
working, tested code, an end-to-end driver and no scored experiment. Stage 3
has **57 trained SAE runs** plus a **113-dictionary rescoring pilot** on
held-out text, and the experiment the project is named after has been run.

**It came out negative, and it survived every check we ran on Dec 13.** Conv
`K=4` reconstructs worse than a matched BatchTopK SAE at every budget and on
both models, the gap holds on held-out documents (it gets slightly *larger*
there), it is not explained by dead features, by dictionary size, or by the
revival threshold, and the only setting where Conv leads is one the frozen rule
refuses to credit to the kernel. Conv codes also show no advantage on two
different probing tasks.

Two Dec 13 findings cut deeper than the headline:

- **Stage 1's defensible side finding is gone.** The AxBench control — texts
  chosen to have *no* temporal structure — also favours a shared-weight reader
  over a separate-weight one, +0.041 [+0.018, +0.063], which is larger than the
  +0.0177 we were quoting. A positive shared − separate does not show ordered
  structure.
- **The Stage 3 positive control failed.** On synthetic activations built from
  ten planted four-step motifs, training recovered two to seven per seed, and
  most unmatched kernels are time-shifted copies of a planted motif. So the
  slot collapse we measure on Pythia may be a training failure rather than a
  fact about layer 8. That caveat now sits on every Conv number.

So the honest state is: **we built the whole machine, ran the controls, and two
of the four hypotheses have answers — H1 inconclusive against our own
registered bar, H4 negative with a caveat on its own training. H2 and H3 are
unmeasured and will stay that way.** What is left is not compute. It is the
conclusion, the author block, and a claim audit over numbers that moved twice
in two days.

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
- **A fourth amendment landed Dec 12**, for the context correction (#15):
  thresholds, SAEs, documents and a known-answer gate frozen and hashed before
  any value was read
  (`docs/stage1_evidence/context_correction/AMENDMENT_FROZEN.md`). It is the
  reason #14 and #15 count as results rather than as exploration.

The narrower workshop framing proposed on 2026-11-27 — *"When does a four-token
probe help?"* — is **settled**: `paper/manuscript.tex` now carries all three
stages and a Stage 3 appendix, and the deck is the four-hypothesis project.
§4.3 is kept only as history.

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

A fourth distinction became load-bearing on Dec 13 and belongs here:
**codes and writes are not the same budget.** One Conv `K=4` code writes four
entries. Matching codes per token hands Conv four times the entries; matching
entries written per token is the registered comparison. Every Conv-vs-baseline
number has to say which one it is.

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
| #5 | Pre-register thresholds and decision rules for H1–H4 | **DONE** | `PREREGISTRATION.md`, PR #61 — the 0.03 bar lives here; the #15 amendment was frozen and hashed Dec 12 before its run |
| #6 | Freeze stage CSV schemas, teach `make_tables.py` | **DONE** | `results/SCHEMA.md`, PR #62; extended Dec 13 for `stage1/context_correction.csv` and the exploratory `stage3/pilot_dictionaries.csv` |
| #41 | One position contract (`p` / `s` / `τ` / `G`) | **DONE** | `positions.py`, PR #85; a second copy anywhere fails a test |
| #42 | CI running the three standing gates | **DONE** | PR #78; the 30-min cap that cancelled runs is now 60 |
| #43 | `CHANGELOG.md`, one line per PR | **DONE** | Maintained to Dec 13 |
| #44 | Multiple-comparison policy | **DONE** | Inside `PREREGISTRATION.md` §7.3; Holm in `gap.csv`, BH at $q=0.10$ in the #15 pair selection |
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
| #13 Stage 1 table and figure | $\Delta_K$ vs $K$ per behavior and layer | **DONE** | `analysis/workshop_tables.py` writes `docs/stage1_evidence/issue-99/main_table.csv` and `calibration.png`; two regenerations are byte-identical. The reader figure is `analysis/figures/assets/stage1_readers.pdf` |
| #7 Behavior: multi-token entities | "largest gaps expected here" | **DONE, negative** | Gap is **negative at every $K$** (−0.041 at $K=4$), verdict `excluded`. The single-position probe is already at .975 — no headroom. This is the proposal's flagship prediction, and it failed |
| #8 Behavior: structural commitments | quotes, brackets, lists | **DONE — the headline** | 1,000 minimal pairs, 500 documents. $G = +0.0287$ (standard) / $+0.0181$ (deduped) at $K=4$ — **both under the registered 0.03 bar**. Gap grows with $K$: +0.0013 / +0.029 / +0.048 / +0.067 at $K = 2/4/6/8$ |
| #9 Behavior: language switch point | — | **PARTIAL** | Dataset built (`behaviors/langswitch.py`), result is descriptive only, no verdict |
| #10a Behavior: rhyme planning | — | **CUT** | Never built; the empty `behaviors/rhyme.py` stub was deleted on Dec 12 |
| #10b AxBench concepts as negative control | "we expect no gap" | **DONE — and it bites** | In the main table (#99). The window gains at the embedding layer too, so part of its advantage may be averaging token identities. **And it favours shared weights, +0.041 [+0.018, +0.063]**, on texts chosen to have no temporal structure. The one-read ledger (#115) is still unfinished; the no-gain gate (#98) is now filed as failed-as-written rather than missed |
| — Persistence control (extra, not in proposal) | — | **DONE** | `behaviors/persistence.py` v2/v3 — a document-level readability label readable at every position |
| — Fresh prospective replication (extra) | — | **DONE, and reinterpreted** | Document-disjoint rebuild, blacklisted against all original splits. **shared − separate = +0.0177 [0.0084, 0.0270]**; survives dropping three near-duplicate documents (+0.0173 [0.0082, 0.0266]). After #99, this can no longer be read as evidence of ordered structure — the AxBench control is larger |
| — Delimiter-order screen (extra, exploratory) | — | **DONE, not eligible** | `docs/side_experiments/2026-12-12/delim_screen/`: does the deduped model carry the order of `( [ {` vs `[ ( {` across positions at hook 9? **No** — one position already decodes the order (AUROC 0.99–1.00) at filler distance 0/8/24, the model favours `)` either way, and patching the four readout positions moves the decision by under 1% |
| — Planted-gain calibration (extra) | — | **DONE, uncomfortable** | `docs/stage1_evidence/issue-98/`. Under a *nominal zero* gain the pipeline measured −0.031 (newest shard) against the −0.016 to −0.027 band, recorded as **failed as written**. At a nominal .03 gain the recovered $G$ is +0.001. shared − separate was negative for every two-direction plant. This is why the verdict is "inconclusive" and not "refuted" |
| — Near-duplicate audit (extra) | — | **DONE** | `docs/stage1_evidence/issue-97/neardup.json`: the fresh sample is *not* free of near-duplicates (site boilerplate, templated articles), the exact-hash audit could not see them, and the headline does not move when they are dropped |

**The unlabelled experiments.**

| Sub-experiment | Status | Where it stands |
|---|---|---|
| #14 Lag lift $C_{ij}(\tau)$, $\tau \le 8$, with a shuffled null | **DONE, as #15's pair selection** | Ran Dec 12 on the real 500M BatchTopK dictionaries (hook 9, $k=20$, $M=16{,}384$), both models, under the frozen amendment: symmetric screen at $q \le 0.10$ with ≥10 co-occurrences, then an exact one-sided sign test over documents with BH, then a lift ratio ≥ 2. **Ordered pairs exist** — about 5,900 selected at lag 1, falling to about 100 at lag 8. There is no standalone lag-lift CSV; the counts and the pairs live inside the #15 run |
| #15 Context correction: diagonal vs high-lift pairs | **DONE — descriptive, and negative for ordered pairs** | COOK jobs 10590/10591, `docs/stage1_evidence/context_correction/RESULT.md`, rows in `results/stage1/context_correction.csv`. Known-answer gate **PASS**: the same-feature (diagonal) correction removes +0.92% of the error at lag 1 against the paper's 0.89%. **Ordered pairs lose badly at a matched weight count**: `pairs − diagonal_top` is −0.728 [−0.802, −0.655] at lag 1 and still −0.050 at lag 8, every lag, both models. They do add a little over symmetric-screen-only pairs (+0.109 at lag 1) and over random pairs (+0.185). Persistence is worth roughly eight times what order is worth here |
| #16 Epiplexity go/no-go | **DONE — go** | Natural vs shuffled token order, 5 seeds, $\rho$ 0.097–0.177, all `go` (`results/stage1/epiplexity.csv`). **Caveat:** calibration check C1 is recorded as failed, and #47 — what the go/no-go actually gates — is still unanswered |

**Stage 1 verdict: H1 inconclusive, and the consolation prize was withdrawn.**
Four positions do help over the best single position, but the reader that
**shares** one weight vector across them beats the one that fits **separate**
weights per position — and so does the AxBench control, on text with no
temporal structure at all. The honest reading is that shared − separate
measures something generic about averaging, not position-specific structure.
Against that, #14 and #15 say ordered pairs *are* findable in a plain SAE's
codes and *are* worth more than random pairs, but far less than persistence.

### 3.2 Stage 2 — intervention (H2, H3). Owner: Harish

The mechanism is complete and the end-to-end driver landed on Dec 12 (PR #144).
What is missing is **inputs**, not machinery.

| # | Sub-experiment | Status | Where it stands |
|---|---|---|---|
| #17 | Injection hooks with norm accounting | **BUILT** | `steer/inject.py`, `clamping.py`; `rescale_to_alpha`; norm matching at the registry boundary |
| #18 | Difference-in-means directions, single $v$ and window $W$ | **BUILT** | `steer/directions.py` |
| #19 | Arms registry, implemented slots 1–6 and 8 | **BUILT** | `config.py:ARMS` preserves the plan's numbering. Arm 7 remains cut; all active injection arms use the same total Frobenius norm |
| — | Arms 1–5 (the five controls) | **BUILT** | Implemented and tested in `steer/arms.py` |
| #23 | Arm 6: T-SAE / Persistent-SAE feature directions | **PARTIAL — optional** | `run_stage2.py --baseline-run` wires a matching token-local T-SAE checkpoint. Persistent SAE is not available; core H2/H3 runs do not require arm 6 |
| #24 | Arm 7: Conv-SAE kernel + selection rule | **CUT** | Never implemented. The stubs, `conv_kernel` registry entry and K-consistency checker were deleted on Dec 12; `ARMS` numbers 1–6 and 8. The Dec 13 kernel steering (§3.3) is an exploratory stand-in with its own frozen rules, not this arm |
| #50 | Arm 8: prompting in the AUC table | **BUILT** | `sweep.py` keeps success and fluency while leaving alpha and AUC blank; the table gate requires a prompting row per behavior and K |
| #20 | Generation harness + AxBench-style judge | **BUILT** | `generate.py` (seeded, persisted per behavior/arm/alpha), `judge.py` (pinned local Qwen2.5-3B-Instruct judge, offline weight staging, `score_file`, `replay`), `preflight_judge.sh` |
| #21 | $\alpha$ sweep and success–coherence AUC | **BUILT** | `sweep.py:sweep_alpha` + `success_coherence_auc`: trapezoid over the shared $\alpha$ grid normalised to [0,1], refusing a single operating point, mismatched grids, mismatched completion sets and a missing clean point |
| #22 | H3 regeneration $R_\tau$ | **BUILT** | `regeneration.py`: $R_\tau$, direction-shuffled null, later-lag mean, example bootstrap and shuffle-seed null intervals |
| #49 | ≥100 real behavior records | **TODO — the blocker** | `data/behaviors/` holds only `example_handwritten.jsonl`, 20 records against a registered minimum of 100. `run_stage2.py` and `sweep.py` *refuse* synthetic records by design, so `_synth.py` is not a way around it |
| — | The driver (behavior × arm × α → judge → CSV) | **BUILT, not run** | `steer/run_stage2.py` (PR #144) verifies the manifest and dataset checksum, fits on `fit`, generates and judges matched `test` prompts, runs H3 before scoring, moves the generator to CPU so it does not fight vLLM for memory, then writes the H2/H3 CSVs. Runbook: `docs/stage2_run.md`. The repo deliberately does not freeze numeric $\alpha$ values; they must be chosen and recorded before scoring |
| #51 | Document total-vs-per-slice norm matching for arms 4/5 | **DONE** | Written into `PLAN.md 3.2`: at the same total $\alpha$, arm 4 is *not* arm 3 with slices zeroed — the ratio is $\lVert W \rVert_F / \lVert w_0 \rVert_2$ |
| #48 | Decide and provision the judge | **DONE** | Pinned local judge, offline staging (PR #68) — compute nodes have no outbound internet |

**Stage 2 verdict: H2 and H3 unmeasured.** The driver is ready and
`paper/stage_2.tex` is written as methods with `\emph{Results pending.}` in the
results subsection. `results/stage2/` is empty: the `arms.csv` and
`regeneration.csv` that used to sit there are now schema fixtures under
`tests/fixtures/results/stage2/`, carrying `git_sha=example`.

### 3.3 Stage 3 — discovery (H4). Owner: Sagnik

| # | Sub-experiment | Status | Where it stands |
|---|---|---|---|
| #25 | Drop the attention sink, apply fixed scale $c$ | **DONE** | $x_s = c\,h_{s+1}$; `c = 1.11725` measured over 12k windows |
| #26 | Burn-in exclusion, one $G$ for every model and every $K$ | **DONE** | $G = \{14 \ldots 254\}$, $\lvert G \rvert = 241$, one `burn_in_mask` helper |
| #27 | Fixed sparsity budget $\bar k = 20/K$, writes checked to ±10% | **DONE** | `models/sparsity.py`; fractional $\bar k$ on purpose; `conv_pareto` is the only exemption and says so in its config |
| #28 | Inference-time global threshold $\theta$, causal on that path | **DONE** | PR #123; gates for causal inference and a missing threshold |
| #29 | $K=1$ identity gate on $G$ at scale $c$ | **DONE as a unit gate and as a trained pair** | PR #124; `test_k1_identity.py` + `test_causality.py`, 25 passed. `models/sae.py` is kept an independent implementation — that duplication *is* the gate. A trained Conv `K=1`, 16,384 atoms, `k=20` run on the hook-9 cache scores FVE 0.8618 against the baseline's 0.8615 (50M, seed 0) |
| #30 | Train the matched $K$ sweep on Pythia-160M layer 8 | **PARTIAL — $K=4$ registered, widths 1/2/4/8 explored** | **18 Conv runs on COOK** (PR #139) at $K=4$, $M=4096$, $k=5$, causal, hook 9, both models, 50M/150M/500M, seeds 0–2. The Dec 13 pilot adds widths 1, 2, 4, 8 at 20 codes and other budgets as *post hoc* runs. **The registered 36-row grid was never submitted** and $K \in \{2,6,8\}$ at three seeds under the registered revival threshold was not run |
| — | Baseline reproduction (extra, not a numbered ticket) | **DONE** | **21 real runs on COOK**, merged Dec 10: BatchTopK and T-SAE, 16,384 features, $k=20$, at 50M/150M/500M tokens, seeds 0–2, plus three single-seed variants. Nine more BatchTopK runs on the **deduped** model landed Dec 12; T-SAE was not run on it |
| #31 | Stage 3 core metrics → `core.csv` | **PARTIAL — superseded in practice** | `results/stage3/core.csv` still has no measured rows (the `example` version is a fixture now). What the paper actually reads is **`results/stage3/pilot_dictionaries.csv`**: 113 dictionaries rescored from their saved weights on 128 held-out pile-10k documents, schema'd in `results/SCHEMA.md` and explicitly marked exploratory. Filling `core.csv` still needs COOK, because `eval/core_csv.py` skips runs with no `threshold` and `git_sha=unknown`, which all 57 are |
| #32 | Temporal-use diagnostics: lag differences, fading-direction fraction | **DONE as side experiments, still not in `temporal_use.csv`** | Leave-one-tap-out: zeroing the forward taps costs 0.733 → 0.609, so **the taps are used**. Trained on shuffled tokens costs 0.067 held-out. But `tmass/`: among the most frequently firing kernels the median is **1.36 effective slots of 4** at 20 codes, and `tsmooth/` finds no smoothness advantage — the raw advantage comes from spreading each code over tokens. `motif_frac_onset` 0.32 at 50M, 0.41 at 500M, under the 0.90 alarm line |
| #33 | Export learned kernels in a frozen schema | **DONE** | `src/stsae/export.py` — `[M, K, d]`, with `tap_lag`, `position` and `hidden_states_index` in `meta.json` so Stage 2 cannot inject at the wrong position |
| #34 | Stretch: Gemma-2-2B layer 12 | **CUT** | Config, dimension assertion and `40_gemma.sbatch` exist; never run |
| — | Persistent SAE as a secondary baseline | **TODO** | The proposal says "if compute allows". The staged `sae.py` diff is the start of it — see §5 |

**What the baselines actually show** (stored FVE on training-cache windows):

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

**What the Conv runs show (registered budget: equal entries written per
token).** Mean over three seeds; `gap` is BatchTopK FVE minus Conv FVE. Conv is
`K=4`, $M=4096$, $k=5$. Stored columns, plus the Dec 13 rescoring on 128
held-out pile-10k documents.

| model | tokens | BatchTopK FVE | Conv K=4 FVE | gap (stored) | gap (held-out) | Conv frac alive |
|---|---|---|---|---|---|---|
| non-deduped | 50M | 0.8635 | 0.7354 | 0.128 | 0.142 | 0.34 |
| non-deduped | 150M | 0.8783 | 0.7773 | 0.101 | 0.113 | 0.58 |
| non-deduped | 500M | 0.8854 | 0.7980 | 0.087 | 0.098 | 0.75 |
| deduped | 50M | 0.8737 | 0.7492 | 0.124 | 0.136 | 0.31 |
| deduped | 150M | 0.8874 | 0.7923 | 0.095 | 0.105 | 0.51 |
| deduped | 500M | 0.8947 | 0.8174 | 0.077 | 0.084 | 0.77 |

Measured writes are 19.4–20.2 for every run — inside the ±10% gate — and
`collapsed_to_K1` is false for all 18. The three seeds agree to within 0.004
FVE, so **the gap is not seed noise.** On other text it gets slightly *larger*,
not smaller.

**The Dec 13 pilot: every way we tried to explain the gap away.** All of it is
post hoc, each folder under `docs/side_experiments/2026-12-13/` holding a rule
fixed before its numbers were read; the verdict index is that directory's
`README.md`.

| Candidate explanation | Test | Verdict |
|---|---|---|
| Dead features | `dead1m/`: revive after 1M tokens instead of 10M | **No.** At 500M, 97% of Conv features live and it still trails by 0.078. The revival setting is a tenth of the gap at 500M, a third at 50M |
| Too few kernels | `big4/`: Conv `K=4` with 16,384 kernels, 4× the parameters | **No.** 0.821–0.823 against 0.851–0.854 |
| The budget, not the kernel | `lowk/`, `codes20/`, `revive20/`, `wide8/`, `ksweep/`: match *codes* per token instead of writes | **Partly.** Conv leads only at 5 codes (0.756 vs 0.708), where **under a quarter of the baseline's features ever fired** — the frozen rule refuses to credit that to the kernel. At 10, 20 and 40 codes Conv is behind. At 20 codes, held-out FVE falls monotonically with width: 0.852, 0.841, 0.801, 0.732 for $K=1,2,4,8$ |
| Conv's smaller dictionary explains the 5-code lead | `lowk4096/`: give the baseline 4,096 atoms too | **No.** BatchTopK 0.679–0.682 against Conv 0.754–0.757 — but Conv still writes 4× as much |
| The stored scores are wrong | `recheck/`: re-encode and rescore 113 dictionaries from saved weights | **No.** Every run reproduces except two diagnostic `const` runs that are in no comparison. First usable deduped cross-entropy (pile-10k, no end-of-text token): BatchTopK 0.942, Conv 0.808 |
| Untrained positions | `recheck/` C: cross-entropy over all positions vs $G$ only | **No.** The deficit is the same to three decimals |

**Does it use token order at all?** Yes for reconstruction (`order20/`: 0.800
natural against 0.733 trained on shuffled tokens, one seed), and the forward
taps are demonstrably used. But the kernels put their weight on about 1.4 of
four slots, and on synthetic data where order is everything, Conv showed no
advantage at all (`synth/`: causal Conv 0.44 against a one-token ceiling of
0.44 and a four-token control of 0.53).

**Steering with the kernels** (`steer/` … `steer5/`, five rounds, rules frozen
each time, three dictionaries). Under the budget measure fixed in advance:
kernels **do** steer, above a random kernel (+2.97 to +3.89) and above **their
own slices reordered** (+1.23 to +1.57), on all three dictionaries. Two claims
**fail** on all three: the kernel is never above **repeating its own average
direction**, and "token order matters" is not met. This is not arm 7 and does
not test H4's registered steering comparison.

**Downstream probing: no advantage, on two tasks.** On the open-delimiter task
with 20 probe features, Conv reaches 0.630 test AUROC against 0.663 for
four-token BatchTopK codes and 0.670 for four-token T-SAE codes, while writing
four times as many entries (`probe20/`). A five-way probe for a pile-10k
passage's source corpus is ahead on two of five sources against a rule that
required three (`passage/`).

**The positive control failed, and it is the most important caveat here.**
`motif/`: synthetic activations built from ten planted four-step motifs, rules
frozen first. Training recovered **2 to 7 of 10 motifs per seed** (mean best
$\lvert\cos\rvert$ 0.31–0.40 causal), and the diagnostic shows the unmatched
kernels are mostly **time-shifted copies** of a planted motif, firing one or two
steps into it — the shift ambiguity of convolutional sparse coding, and in the
causal arm it goes one way only. Four times the atoms covers more motifs and
adds single-slot kernels without removing the shifts. So the slot collapse we
measure on Pythia is **not shown to be a fact about layer 8**; it may be a
training failure. No fix was tried.

**Three cautions on these numbers.**

- **Quote only `ce_recovered_heldout`** from `results/stage3/pilot_dictionaries.csv`.
  The stored `loss_recovered` uses 8 training windows and is off by −0.22 to
  +0.12. Never quote cross-entropy for a non-causal Conv run: it sees the token
  being predicted. The deduped CE confusion is explained in
  `docs/side_experiments/2026-12-12/ce_eos/`.
- **The pilot is descriptive, not the registered grid.** It uses the 1M revival
  threshold rather than the registered 10M, mostly 50M tokens, and it changes
  no verdict on H1–H4.
- **Our T-SAE is not a repro**: BatchTopK plus the contrastive term, without the
  paper's nested reconstruction from the first 20% of atoms. That applies to
  every T-SAE number in the repo, the slides and the manuscript.

**One trap that remains:** the baselines and every Conv run used `data.layer=9`
(`hidden_states[9]`, the output of block 8). The Stage 3 defaults in
`configs/base.yaml` are `data.layer: 8`. **Any new run on the default layer is
not comparable to any of these numbers.** Use the hook-9 cache.

**Stage 3 verdict: H4 is answered on reconstruction and probing, and the answer
is no** — with the mechanism verified working, the controls intact, the result
reproduced on held-out text and six alternative explanations tested and
rejected. Two things keep it from being a clean architectural claim: H4's
primary test (steering with a learned kernel against the supervised window
baseline) is unrun because it depends on cut Stage 2 work, and the positive
control says our training does not reliably recover motifs even when they are
planted. Report it as a negative result with both caveats, not as a failure to
run the experiment and not as proof that the architecture cannot work.

### 3.4 Writeup

| # | Deliverable | Status |
|---|---|---|
| #35 | Intro, problem framing, hypothesis table | **DONE** — `paper/introduction.tex` |
| #36 | Related work | **DONE** — `paper/related.tex` |
| #37 | Stage 1 section | **DONE** — `paper/stage1.tex`, numbers regenerate byte for byte; the AxBench shared-weight reading is in it |
| #38 | Stage 2 section | **DONE as methods** — `paper/stage_2.tex` (note the underscore): question, directions, arms, the AUC and $R_\tau$ estimators, decision rules, limitations, and `\emph{Results pending.}` |
| #39 | Stage 3 section + limitations | **DONE, as two appendices** — there is no `paper/stage3.tex`. `manuscript.tex` carries *Reconstruction at matched sparsity* (the registered comparison, with the held-out rescoring and the dead-feature check) and *Exploratory pilot on the Conv-SAE dictionaries* (budget vs width, order, the failed positive control, probing), with three figures |
| — | Figures | **DONE** — `analysis/figures/presentation_results.py` regenerates `stage1_readers`, `stage3_reconstruction`, `stage3_budget`, `stage3_width`, `stage3_probe` from `results/stage3/pilot_dictionaries.csv`; paper and slides share them |
| — | Conclusion, author block | **TODO** — `\author{}` is still empty and there is no conclusion section. This is the last structural hole in the PDF |
| — | Presentation slides | **DONE, and rebuilt** — `slides/main.tex` → `main.pdf` is now **10 slides, about five minutes of speaking**, built with `make -C slides`. The Dec 12 28-slide/20-minute deck was replaced. `slides/SPEAKER_NOTES.md` has the per-slide owner and seconds. **Confirm the actual talk length before Dec 15** — the two decks were built for very different slots |

### 3.5 The scorecard

| | Hypothesis | Status |
|---|---|---|
| **H1** | positive control-adjusted gap for $K \in [2,8]$ | **Inconclusive.** +0.0287 / +0.0181 at $K=4$, under the 0.03 bar. Entities — the flagship prediction — came out negative and was excluded. The shared > separate side finding (+0.0177 [0.0084, 0.0270]) is no longer defensible as evidence of ordered structure: the AxBench control gains more (+0.041) |
| **H2** | per-position direction beats one repeated direction | **Unmeasured.** Mechanism, driver and judge built and tested; no records, no run |
| **H3** | later positions are first-position spread, or a separate object | **Unmeasured.** $R_\tau$ built and tested |
| **H4** | unsupervised Conv kernels reach the supervised window baseline | **Negative on reconstruction and probing.** FVE gap 0.077–0.128 stored and 0.084–0.142 held out, both models, three seeds within 0.004; not explained by dead features, dictionary size, revival threshold, scoring error or untrained positions. Conv codes no better on two probing tasks. Kernels steer and beat their own slices reordered, but never beat their own average direction repeated. **Caveat:** the planted-motif positive control failed. The registered steering test is unrun |
| — | ordered structure in a plain SAE's codes (#14/#15) | **Found, and small.** Thousands of ordered pairs survive the screen, and they beat random pairs — but at a matched weight count they remove far less error than the same-feature correction (−0.73 at lag 1) |

---

## 4. Why this feels confusing (it isn't only you)

Most of this was cleaned up on 2026-12-12 and 13; what is left is recorded here
so the history makes sense.

1. **The documentation outgrew the results, and then the results arrived all at
   once.** Two days produced 113 rescored dictionaries, twenty-odd side
   experiments and four Stage 1 evidence folders. The four dated status files
   that contradicted this one (`PENDING.md`, `TODO.md`, `FLOW.md`,
   `EXPERIMENTATION_RUN.md`) were deleted; this file and `README.md` replace
   them.
2. **`example`-sha rows used to look like results.** They now live under
   `tests/fixtures/results/`, and `results/` holds measured numbers only. One
   consequence is still open: `results/stage3/core.csv` has no measured rows,
   and the paper reads `pilot_dictionaries.csv` instead. See §5.
3. **The pivot is settled.** The workshop reframing (*"when does a four-token
   probe help?"*) lost: `manuscript.tex` now inputs intro, related, stage1 and
   stage_2 plus two Stage 3 appendices, and the deck is the four-hypothesis
   project. Nothing to decide here any more.
4. **The plan bet on a cluster we never used.** Every experiment ran on COOK.
   Unity has never run a single job in this project, and that is a limitation
   to state rather than a plan to execute.
5. **The deck halved overnight.** 28 slides and a 20-minute split on Dec 12,
   10 slides and five minutes on Dec 13. Somebody has the right number; make
   sure it is the one the deck is built for.

---

## 5. What is left (Dec 13 – Dec 15)

Priority 1 from the Dec 12 version — *write the Stage 3 section* — is **done**,
as two appendices in `manuscript.tex`, and so is Priority 1b, the lag lift,
which ran as the pair-selection step of #15. What remains is assembly and
audit.

### Priority 1 — close the manuscript. Sagnik and all three.

1. **The conclusion and the author block.** `\author{}` is empty and there is
   no conclusion section. These are the only structural holes left in the PDF,
   and they need all three names and a sign-off.
2. **Decide whether Stage 3 stays in the appendix.** It is the project's
   namesake experiment and its only completed discovery result, and it is
   currently behind the bibliography. If it moves to the main body, the
   registered comparison moves and the pilot stays back.
3. **Make the Stage 1 correction explicit.** `paper/stage1.tex` reports the
   AxBench shared-weight gain, but anywhere the +0.0177 is quoted as a finding
   — including the deck — it has to be read against +0.041 on text with no
   temporal structure, or it is overclaiming.
4. **Carry the failed positive control into the Stage 3 limitations.** The
   manuscript has the paragraph; make sure the limitations list and the talk
   both say that an unverified training procedure bounds how strong the
   negative claim can be.

### Priority 2 — the claim audit (#110) and independent regeneration (#111).

Every number in the PDF and in the deck traced to an artifact and a replay
command. `analysis/workshop_numbers.py` already does it for the 132 Stage 1
values and `analysis/workshop_tables.py` for the main table and the calibration
figure. The Stage 3 rows need the same treatment, and they moved twice in two
days — stored FVE, held-out FVE and the 1M-revival variants are three different
columns and the deck must not mix them. The closing slide promises exactly this,
so it has to be true.

#111 — regeneration from a clean checkout by someone who did not produce the
numbers — was explicitly excluded from #99's gate and has not happened.

### Priority 3 — the schema debt (#31, #32). Sagnik, if there is time.

`results/stage3/core.csv` and `temporal_use.csv` still hold no measured rows,
and `pilot_dictionaries.csv` is marked exploratory with no table generator
reading it. Filling the frozen CSVs needs COOK — `eval/core_csv.py` skips a run
with no `threshold` in `dictionary.safetensors` and a run whose `git_sha` is
`unknown`, and all 57 committed runs are both:

```
python -m stsae.evaluate --results <COOK results root> --acts <cache>
analysis/make_tables.py --stage 3
```

Put the token budget, seed count, revival threshold and **`data.layer=9`**
beside every number. This is schema hygiene, not a paper blocker any more.

### Priority 4 — Stage 2: still cut. Harish.

Arm 7 needed a Conv kernel, the kernel exists (#33), the driver exists (#144),
and it would still need ≥100 real behavior records (#49) and a judge run in
series. Report the mechanism, the five control arms, the norm accounting, the
$\alpha$ sweep, the success–coherence AUC and the $R_\tau$ estimator as
implemented and tested; H2 and H3 open. `paper/stage_2.tex` already reads that
way.

### Priority 5 — the talk. All three.

The deck is built: 10 slides, per-slide owners and seconds in
`slides/SPEAKER_NOTES.md`. What is left is **confirming the slot length** and
rehearsing against a clock, which nobody has done. Budget it on Dec 14.

### Two small things, updated

- `tests/test_gap.py` — **fixed.** The salted `hash(layer)` seed is now a
  per-layer integer offset, so `test_g9_determinism` no longer depends on
  `PYTHONHASHSEED`.
- The `src/stsae/models/sae.py` diff (a `states()` hook splitting `trace_l0`
  from `effective_l0` for a Persistent-SAE arm) is **staged, not stashed.** The
  advice to hold it until after submission stands: it touches a gated file for
  an arm we are not reporting, two days out. If it does go in, it does not go in
  without `pytest tests/test_k1_identity.py tests/test_causality.py` green on
  the commit.

## 6. Dec 14 – 15

Nothing new gets run. Independent regeneration from a clean checkout by someone
who did not produce the numbers (#111), the three standing gates at the final
revision, `make_tables.py` for every stage with real rows, the claim audit over
the Stage 3 rows, author sign-off, upload, download the submitted PDF and
verify it, keep the receipt, copy the evidence bundle off scratch (`/work` is
purged after 30 days with no undo).

---

## 7. What to say when you present

The temptation is to apologise for the unrun experiments. Don't. The defensible
story is better than the one we planned:

> We asked whether model behaviors live at one token position or across several.
> We built the measurement, the intervention and the discovery machinery, and we
> pre-registered what would count as an answer before we looked. The measurement
> came back inconclusive against our own registered threshold. Our flagship
> prediction, multi-token entities, came out negative and we report it. The one
> effect that survived — four positions help, and a reader that *shares* weights
> across them beats one that fits separate weights — turned out to hold just as
> strongly on a control built from text with no temporal structure, so we are
> not claiming it. In a plain token-level SAE we do find thousands of ordered
> feature pairs, and they beat random pairs, but at a matched weight count they
> correct far less of the error than the same feature's own past does. And our
> own architecture lost: a causal Conv-SAE at $K=4$ reconstructs worse than a
> matched BatchTopK SAE at every budget, on both models, on held-out text, and
> after we tested and rejected dead features, dictionary size, the revival
> threshold, scoring error and untrained positions as explanations. We can say
> where the loss comes from: at a matched *effective* sparsity, the overlapping
> writes buy almost nothing over a token-local SAE with the same number of fresh
> codes per position. And we can tell you what we do not know — on synthetic
> data with motifs planted by hand, our training recovered only two to seven of
> ten, so we cannot yet separate "layer 8 has no motifs" from "our optimiser
> does not find them."

A pre-registered inconclusive result, a withdrawn side finding, and a negative
result with six alternative explanations ruled out and its own positive control
reported as failed are a real contribution. Dropping a control to make a number
look positive would not have been. We never did.

---

## 8. Explicitly out of scope

State these as limitations, don't attempt them: a conclusive H1 (needs a new
prospective study — protocol time, not GPU time), rhyme planning (#10), the
registered Conv sweep at $K \in \{2,6,8\}$ with three seeds under the 10M
revival threshold, the Conv-vs-T-SAE comparison on the deduped model, a fix for
the failed motif positive control, the deduped stored-CE recompute, the full
36-row grid at 150M, the Pareto block (rows 21–35), Gemma-2-2B (#34), the
second-model deduplication check (decided against Dec 9, #104), the Tinker
text-only pilot, the Persistent-SAE arm, and the registered H4 steering test,
which depends on cut Stage 2 work.
