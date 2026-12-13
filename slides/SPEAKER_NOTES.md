# Speaker notes — CS690S presentation, December 15 2026

Deck: `main.tex` → `main.pdf`, 28 slides. Build with `make` (latexmk, else tectonic).

Target **20 minutes**: ~6.5 min each, ~30 s of handoff between parts. The split
below is 9 / 8 / 8 speaking slides. Deepesh has one more slide because Stage 1
is the only stage with a full result set; Harish's slides carry more argument
per slide, so the minutes come out even.

| Speaker | Slides | Role |
|---|---|---|
| **Harish** | 2, then 13–18, then 27 | Opens with the roadmap, owns Stage 2, delivers the closing synthesis |
| **Deepesh** | 4–11 (Part I) | Problem framing, core bets, Stage 1 measurement |
| **Sagnik** | 20–26 (Part III), 28 | Stage 3 discovery, results, closes |

Dividers (3, 12, 19) are handoff beats — the incoming speaker reads the part
title and starts. Slide 1 is on screen as people sit down; nobody speaks to it.

---

## Harish — opening (slide 2) · ~40 s

Set the shape: one behavior, followed from measurement → intervention →
unsupervised discovery. Name the three speakers. **Say the last line out loud**
— that we will report where the answer is *no* and where it is *we could not
tell*. It buys credibility for everything after, and it is the honest frame.

Hand to Deepesh.

---

## Deepesh — Part I, measurement (slides 4–11) · ~6.5 min

**4 · The problem.** The one-sentence version: interpretability reads and edits
one position at a time, but a commitment — an open quote, a half-emitted name —
persists across positions. Land the closing line: a one-position method cannot
report what it cannot see.

**5 · The core bets.** Three bets map one-to-one onto the three stages, so this
slide is also the outline. Do not rush bet 3; it is Sagnik's whole part.

**6 · The gap and its control.** The equation, then **spend your time on the
control**. The matched control gets the best single position plus K−1 positions
from an *unrelated* document. Without it a window probe wins just by having more
inputs. Also say: test set read **once**, bootstrap resamples **documents**.
→ `src/stsae/measure/probes.py`

**7 · Experiments.** Four behaviors, bar set in advance at Δ₄ ≥ 0.03. Flag that
AxBench is a *negative* control — we expect no gap there.

**8 · H1 is inconclusive.** The key beat of Part I. Two things to say plainly:
structural is positive and excludes zero but is **under the bar we set
ourselves**, and we did not move the bar. Entities — the proposal's flagship —
had no headroom at all, single-position probe already 0.975.
→ `results/stage1/gap.csv`, `docs/stage1_results.md`

**9 · Two complications.** Left: the gap grows monotonically with K, which is
what real spread would look like — but it is descriptive, no registered verdict.
Right, and more important: **the planted-gain calibration**. We injected a known
gap and our own rule fired 0–21% of the time. That is why the word is
*inconclusive*, not *refuted*. Do not soften this; it is the strongest
methodological point in the talk.

**10 · The effect we will defend.** Fresh, document-disjoint, analysis plan
frozen and hashed before the read. +0.0177 [0.0084, 0.0270]. The reason it
matters: the shared reader uses **768 weights** and beats the separate reader's
**3,072** — so it is not extra capacity.
→ `docs/workshop_results/paired.json`

**11 · Stage 1 with more compute.** Lead with power — the calibration result
means "what effect size can we resolve" is the real open question.

Hand to Harish: *"So we can partly read it. Can we use it?"*

---

## Harish — Part II, intervention (slides 13–18) · ~5.5 min

**13 · From reading to intervening.** The motivating line: a probe shows
information is *present*, not that the model *uses* it. Then H2 and H3 in plain
words.

**14 · Eight arms, one norm budget.** Say **H2 is arm 3 vs arm 2** and
everything else is a control. Then the norm-matching point: a win explainable by
injection magnitude is not a result, so matching happens at one registry
boundary every arm passes through. The arm-4 subtlety is a good detail if you
have time, skippable if not.
→ `src/stsae/steer/arms.py`

**15 · How each arm gets scored.** Point: nothing hinges on one operating point,
hence the α sweep and the area under the success–coherence curve. The detail
worth landing is that the code **refuses** mismatched grids rather than
comparing them.

**16 · What we built vs what we ran.** Six rows built and tested, one row in
red: no scored experiment. Say it straight. Then the reason we are not quoting
anything: the committed CSVs hold schema-valid *example* rows, and a claim built
on those looks sound until someone traces it.

**17 · Why it didn't run.** 20 records against the 100 needed. Two beats: the
sweep **refuses synthetic records by design**, so there was no way to fake a
number — and the lesson, that we under-budgeted *data*, not compute. Expect a
question here; this is the most askable slide in the deck.

**18 · Stage 2 with more compute.** R_τ is the one to sound curious about — is
the later-position signal an attention echo or its own object. Note arm 7 is the
only real cross-stage handoff and the export already exists.

Hand to Sagnik: *"Both of those needed labels. Sagnik's part needs none."*

---

## Sagnik — Part III, discovery (slides 20–26) · ~6.5 min

**20 · The unsupervised question.** Why it matters: labels do not scale and only
find what you thought to look for. The architectural point in one line — a
standard SAE atom is one vector at one position, so it *structurally cannot*
represent a four-token motif.

**21 · The Conv-SAE.** Causal encoder (left-only padding), decoder writes the
whole [K,d] kernel **forward** from the firing position. The unit-norm detail is
worth 10 seconds: we project the gradient orthogonal to each kernel before the
step, or Adam spends its budget on a norm we immediately discard.

**22 · Making it a fair fight.** Most of Stage 3 is accounting. Three sparsity
numbers, all measured, never substituted for each other. The sentence to land:
a K=4 Conv with k=5 and 16384/4 atoms writes the **same ~20 values per position**
as a k=20 BatchTopK with 16,384 atoms. Same budget, same parameters.

**23 · The gates.** The non-causal counter-test is the point — it stops the
causality gate passing for the wrong reason. Same for keeping the BatchTopK
baseline an *independent* implementation: a shared code path makes the K=1
identity gate vacuous. 25 tests pass on the submitted commit.

**24 · Results.** The headline: **Conv loses.** 0.798 vs 0.885 FVE at matched
effective L0. Consistent across both model variants, three token budgets, three
seeds — per-seed values do not overlap. Then the K=1 row: Conv 0.862 vs
BatchTopK 0.867, so the identity gate holds on **real trained runs**, not just
the fixture. That is what makes the comparison trustworthy.
→ `results/baseline_repro/summary.csv`, regenerates byte-identical via
`scripts/baselines_cook/collect.py`

**25 · Why it lost.** The slide that makes the negative result interesting.
Onset fraction is 1.00 for BatchTopK and T-SAE but **0.40 for Conv** — ~60% of
Conv kernels are genuinely temporal, so the architecture used its capacity and
still lost. Then the two measured prices: causality ≈0.024 FVE, within-window
shuffling ≈0.026. The second one says token order carries signal the kernels
use — the premise is not empty, the reconstruction trade is just bad.

**26 · Stage 3 with more compute.** Be honest that we ran **one K**, not the
registered sweep, and that FVE is in-sample. The strongest forward-looking point
is the last one: reconstruction FVE is the wrong final test for a *causal*
claim — a dictionary can reconstruct worse and steer better. That is arm 7.

Hand back to Harish for the close.

---

## Harish — closing (slide 27) · ~1 min

Walk the four rows, do not re-explain them. Then the final paragraph, which is
the thesis of the whole talk: **the controls are what let us say "inconclusive"
and "no" with a straight face.** A matched control probe, norm matching, an
independent baseline implementation, a planted-gain calibration, a causality
counter-test. Without them we would have had a positive number and no way to
know whether to believe it.

Sagnik advances to 28 and takes questions.

---

## Likely questions, and who takes them

| Question | Who | Short answer |
|---|---|---|
| Isn't "inconclusive" just a null result? | Deepesh | No — the calibration shows our test fires 0–21% of the time at the registered effect size. We cannot distinguish "no effect" from "no power", and we say so. |
| Why didn't you just lower the 0.03 bar? | Deepesh | It was pre-registered. Moving it after seeing the data is the exact failure pre-registration prevents. |
| Why is Stage 2 empty if the code works? | Harish | 20 real behavior records against the 100 needed. The sweep refuses synthetic ones by design. |
| Is the Conv-SAE result just a bad hyperparameter? | Sagnik | Possible, and we say so. We matched on effective L0 at one point rather than sweeping a Pareto frontier. But it loses at every budget and seed we ran, and the K=1 identity gate holds, so it is not an implementation bug. |
| Why trust the baseline comparison? | Sagnik | The K=1 Conv matches the independently-implemented BatchTopK on real trained runs (0.862 vs 0.867). |
| What would you do first with more compute? | any | The registered K sweep, then arm 7 — steer with the kernels, because FVE is the wrong final test for a causal claim. |

---

## Checks before Monday

- [ ] `make` in this folder builds `main.pdf` with no overfull-vbox warnings
- [ ] Read the deck once on the projector — the accent blue (`#1F4E79`) is dark enough for washed-out rooms, the grey (`#767676`) is the risk
- [ ] One full timed rehearsal; Part I is the one that runs long
- [ ] Decide who drives the clicker (suggest Sagnik, since he closes)
