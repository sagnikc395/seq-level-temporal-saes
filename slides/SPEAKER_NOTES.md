# Speaker notes — CS690S presentation, December 15 2026

Deck: `main.tex` → `main.pdf`, 8 slides. Build with `make` (latexmk, else tectonic).
From the repository root, regenerate the shared paper and slide charts with
`uv run python analysis/figures/presentation_results.py`.

Target **5 minutes**. That is one slide per beat and roughly 50 seconds each, so
nothing can be re-explained. Slide 1 is on screen as people sit down; nobody
speaks to it. There are no section dividers and no future-work slides: the one
forward-looking line lives on slide 7.

| Slide | Speaker | Budget |
|---|---|---|
| 1 | nobody | title card, silent |
| 2 | Harish | 25 s |
| 3 | Deepesh | 65 s |
| 4 | Harish | 50 s |
| 5 | Sagnik | 70 s |
| 6 | Sagnik | 50 s |
| 7 | Harish | 30 s |
| 8 | Sagnik | questions |

Handoffs cost about 10 seconds each and are inside the budget above. Say the
name of the next stage, not a summary of your own.

---

## 2 · Harish opens · 25 s

One behavior, followed from measurement to intervention to unsupervised
discovery. Read out the three results: inconclusive readout, unmeasured
steering, and lower reconstruction. The last line introduces the controls.

Hand to Deepesh.

---

## 3 · Deepesh, Stage 1 · 65 s

The whole stage on one slide, so pick three things and let the rest be read.

1. The registered gap compares window AUROC with the stronger of the single
   position and matched-control readers.
2. The control, which is the part worth spending time on. Best single position
   plus K−1 positions from an *unrelated* document. Without it a window probe
   wins just by having more inputs.
3. The verdict. Structural is +0.029 and excludes zero, and it is still under
   the 0.03 bar we set ourselves, which we did not move. Entities, the
   proposal's flagship, had no headroom at all: the single-position probe is
   already at 0.975.

Then the calibration, which is the strongest methodological point in the talk
and must not be softened: we injected a gap of known size and our own rule fired
0–21% of the time. That is why the word is inconclusive and not refuted.

The plot compares the original and fresh document-disjoint samples for the
deduped model. Both points compare shared and separate weights, and the bars
are 95% intervals. The shared reader wins with 768 weights against 3,072.

→ `results/stage1/gap.csv`, `docs/stage1_results.md`, `docs/workshop_results/paired.json`

Hand to Harish: *"So we can partly read it. Can we use it?"*

---

## 4 · Harish, Stage 2 · 50 s

A probe shows the information is there; an edit shows the model uses it. H2 is
arm 3 against arm 2 at the same total norm, and everything else is a control.
H3 injects at the first slice and measures what appears downstream: an attention
echo, or its own object.

Then the honest half. Six components built and tested, no scored experiment, and
the blocker is 20 real records against the 100 needed. Two beats worth landing:
the sweep refuses synthetic records by design, so there was no way to fake a
number, and we budgeted compute and code and forgot to budget data. Expect a
question here.

→ `src/stsae/steer/arms.py`

Hand to Sagnik: *"Both of those needed labels. Sagnik's part needs none."*

---

## 5 · Sagnik, Stage 3 result · 70 s

Open with the architectural point, because it is the reason the stage exists: a
standard SAE atom is one vector at one position, so it structurally cannot be a
four-token motif. Each atom becomes a [K,d] kernel, causal encoder, decoder
writing the kernel forward from where it fires.

Then point to the budget curves. On standard Pythia-160M, Conv reaches 0.798
against 0.885 FVE at 500M tokens. Each budget uses three seeds at matched
effective L0. The registered H4 steering comparison is unmeasured.

The K=1 row is what makes the comparison trustworthy, so do not skip it: Conv
0.862 against an independently implemented BatchTopK 0.867, on real trained
runs rather than the fixture. If the identity gate held only on the fixture,
none of the rest would mean anything.

→ `results/baseline_repro/summary.csv`, regenerates byte-identical via
`scripts/baselines_cook/collect.py`

---

## 6 · Sagnik, why it lost · 50 s

The slide that makes a negative result worth presenting. Onset fraction is 1.00
for BatchTopK and T-SAE and 0.40 for Conv, so about 60% of Conv kernels are
genuinely temporal: the architecture used its capacity and still lost. Then the
two measured prices, causality at about 0.024 FVE and within-window shuffling at
about 0.026. The second one is the interesting number, because it says token
order carries signal the kernels do use. The premise holds; what fails is the
trade it makes for reconstruction.

Hand back to Harish for the close.

---

## 7 · Harish closes · 30 s

Let the four rows be read. Emphasize that the registered steering comparisons
remain unmeasured. The matched probe, independent baseline, planted-gain
calibration, and causality diagnostics support the comparisons we ran.

Sagnik advances to 8 and takes questions.

---

## Likely questions, and who takes them

| Question | Who | Short answer |
|---|---|---|
| Isn't "inconclusive" just a null result? | Deepesh | No. The calibration shows our test fires 0–21% of the time at the registered effect size, so we cannot separate "no effect" from "no power", and we say so. |
| Why didn't you just lower the 0.03 bar? | Deepesh | It was pre-registered. Moving it after seeing the data is the exact failure pre-registration prevents. |
| Why is Stage 2 empty if the code works? | Harish | 20 real behavior records against the 100 needed. The sweep refuses synthetic ones by design. |
| Is the Conv-SAE result just a bad hyperparameter? | Sagnik | Possible, and we say so. We matched on effective L0 at one point instead of sweeping a Pareto frontier. But it loses at every budget and seed we ran, and the K=1 identity gate holds, so it is not an implementation bug. |
| Why trust the baseline comparison? | Sagnik | The K=1 Conv matches the independently implemented BatchTopK on real trained runs, 0.862 against 0.867. |
| What would you do first with more compute? | any | The registered K sweep, then arm 7: steer with the kernels, because reconstruction FVE is the wrong last word on a causal claim. |
| What happened to the other K values, the α sweep, the layer profile? | any | Cut for time, all on slide 7's one line. The 20-minute version of this deck is in git history for `main.tex`. |

---

## Checks before Monday

- [ ] `make` in this folder builds `main.pdf` with no overfull-vbox warnings
      (it does on the current commit; `rm main.pdf` first, since an incremental
      latexmk run hides them)
- [ ] Read the deck once on the projector. The accent blue (`#1F4E79`) is dark
      enough for washed-out rooms; the grey (`#767676`) is the risk, and slides
      3 and 5 both put real content in it
- [ ] Two timed rehearsals. At five minutes the failure mode is slide 3, which
      holds a stage that used to have eight slides
- [ ] Decide who drives the clicker (suggest Sagnik, since he closes)
