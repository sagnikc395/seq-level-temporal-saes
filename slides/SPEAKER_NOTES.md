# Speaker notes — CS690S presentation, December 15, 2026

Build the ten-slide deck with `make -C slides`. From the repository root,
regenerate the shared paper and slide figures with
`uv run python analysis/figures/presentation_results.py`.

The spoken slides total five minutes, including handoffs. The title card and
questions slide sit outside that time.

| Slide | Speaker | Time |
|---|---|---:|
| 1 | — | Title card |
| 2 | Harish | 40 s |
| 3 | Deepesh | 50 s |
| 4 | Deepesh | 35 s |
| 5 | Harish | 40 s |
| 6 | Sagnik | 40 s |
| 7 | Sagnik | 35 s |
| 8 | Sagnik | 35 s |
| 9 | Harish | 25 s |
| 10 | All | Questions |

## 2 · The research question

Read the two prefixes aloud and point to the same suffix. At that point, the
model gets the same recent words, but the earlier punctuation differs. Because
attention can carry the earlier evidence forward, a one-position readout could
already do well. We test what a short window adds, whether that motivates
changing generation at several positions, and whether features spanning several
positions can be learned from unlabeled activations.

Sources: [Project plan](../PLAN.md), [paper introduction](../paper/introduction.tex).

## 3 · Measuring the open state

A probe is a linear classifier fitted to predict whether the delimiter is open.
AUROC measures how well it ranks open cases above closed ones, with 0.5 at
chance and 1.0 for perfect ranking. The registered gap subtracts the stronger
of the best single-position probe and the width-matched control from the
four-position probe. The control keeps the best position and fills the other
three slots with unrelated activations.

The original structural result was +0.029 on standard Pythia and +0.018 on
deduped Pythia. Both were below +0.03. The entity probe already scored 0.975
from one position, which triggered the ceiling exclusion. In calibration at a
nominal +0.03 gain, the decision rule fired in only 0–21% of trials.

The plot asks a separate question on deduped Pythia. Reusing the same weights
at all four positions beat giving each position its own weights on 1,000 fresh
records from 500 documents, by +0.0177 [+0.0084, +0.0270].

**Say the third row out loud.** The AxBench control — texts chosen to have *no*
temporal structure — favours the shared reader by +0.0408 [+0.0183, +0.0634],
which is more. So a positive shared − separate does not show ordered structure,
and we no longer present it as a finding. If asked why the control is still
useful: on the registered gap it reads clean, G = −0.0582 [−0.1107, −0.0013].

Sources: [Registered gaps](../results/stage1/gap.csv),
[fresh paired results](../docs/workshop_results/paired.json),
[AxBench control and the four-column table](../docs/stage1_evidence/issue-99/main_table.csv),
[the reading](../docs/stage1_evidence/issue-99/RESULT.md),
[calibration summary](../WHERE_WE_ARE.md#31-stage-1--measurement-h1-owner-deepesh).

## 4 · Latest result on ordered sparse features

Introduce an SAE as a dictionary that reconstructs each activation using a
small number of active features. When a feature was active one token ago,
can it help correct the current approximation? Compare correction by the same
feature with correction by a different feature selected for occurring later.
We fit the same number of weights in both arms. The table shows the percent of
the SAE's remaining error removed on evaluation documents.

At one token back on standard Pythia, same-feature correction removed 0.844%
of error and ordered pairs removed 0.115%. Ordered pairs beat randomly chosen
pairs at the tested lags, but the matched same-feature baseline performed
better. This descriptive result comes from one dictionary per model. It does
not change any registered hypothesis verdict.

Sources: [Context-correction result](../docs/stage1_evidence/context_correction/RESULT.md),
[measurement CSV](../results/stage1/context_correction.csv).

## 5 · Testing whether edits affect generation

H2 asks whether distributing different directions across the window changes
the target behavior more effectively than repeating one direction at the same
total edit strength. H3 asks whether editing the first position alone shifts
later activations in the expected directions. Point to the two comparisons and
then state the status. We built the edits, generation harness, judge, and
comparison code.

The record shortage is fixed. The five frozen behavior datasets have landed and
verify against their pinned checksums: 4,000 records each (2,970 for the AxBench
control), split fit/select/test, with 1,000 positive fit records per behavior
against a minimum of 100. The scored end-to-end run is underway and has not
reported, so `results/stage2/` is still empty and **no H2 or H3 number is in
this talk.** The planned Conv-kernel steering arm was cut before implementation,
so it yielded no H4 steering result.

Sources: [Stage 2 status](../WHERE_WE_ARE.md#32-stage-2--intervention-h2-h3-owner-harish),
[intervention arms](../src/stsae/steer/arms.py),
[runbook](../docs/stage2_run.md),
[dataset checksums](../SHA256SUMS).

## 6 · Learning four-token features

A standard feature contributes one vector at one position. The convolutional
SAE uses a four-vector kernel. At position t, it reads t−3 through t and writes
t through t+3, so it can learn a sequence of contributions without reading
future activations. Explain the fairness constraint: roughly 20 writes per
token, counting all the positions a kernel writes to.

The chart shows fraction of variance explained, the share of the original
activation variation recovered by the reconstruction. The small points show
individual seeds. On standard Pythia at 500M tokens, Conv reaches 0.798 and
both token-local baselines round to 0.885. Rescored on 128 held-out pile-10k
documents, the same comparison is 0.776 against 0.874. If anyone asks about
dead features: reviving them after 1M instead of 10M tokens leaves 97% of Conv
features live at 500M, and Conv still trails by 0.078.

Sources: [Baseline and Conv results](../results/baseline_repro/summary.md),
[held-out rescore](../docs/side_experiments/2026-12-13/recheck/RESULT.md),
[revival check](../docs/side_experiments/2026-12-13/dead1m/RESULT.md).

## 7 · Budget or kernel

This slide answers the obvious objection to slide 6: maybe the write budget,
not the kernel, is what hurts. Left panel matches codes chosen per token, right
panel matches entries written per token, which is the registered budget. At
matched writes Conv is below at every setting. At matched codes Conv is ahead
only at five codes, 0.756 against 0.708, and there only 10–22% of the
baseline's features were ever active, so the frozen rule does not let us call
that a kernel effect. Widening the kernel at 20 codes costs accuracy
monotonically: 0.852, 0.841, 0.801, 0.732 at widths 1, 2, 4, 8, with the
dictionary shrinking as the kernel widens.

Dictionary size is part of the story and not all of it. Giving Conv four times
the kernels at K=4, so four times the parameters, moves held-out FVE from 0.801
to 0.822 against the baseline's 0.852. Running the baseline at Conv's atom
count does not take away the five-code lead either (0.680 against 0.756), so
that lead is left unexplained rather than credited to the kernel.

Everything on this slide is post hoc and uses the 1M revival threshold, not the
registered 10M one.

Sources: [Code budgets](../docs/side_experiments/2026-12-13/lowk/RESULT.md),
[kernel widths](../docs/side_experiments/2026-12-13/wide8/RESULT.md),
[4x kernels](../docs/side_experiments/2026-12-13/big4/RESULT.md),
[atom-count control](../docs/side_experiments/2026-12-13/lowk4096/RESULT.md),
[pilot table](../results/stage3/pilot_dictionaries.csv).

## 8 · What the kernels learned

Three findings, in order of how much they qualify the project's premise.

The kernels do use order. Removing the contributions to the next three
positions of the trained four-token model reduces reconstruction from 0.733 to
0.609. A model trained on shuffled tokens and scored on normal text loses 0.067
held-out. Injecting a kernel across four positions steers generation above a
random kernel and above the same kernel's slices reordered, on all three
dictionary seeds.

The width is mostly unused. Among the kernels that fire most often, the median
is about 1.4 effective slots out of four, and the steering tests never beat
repeating the kernel's own average direction. That is the honest version of the
steering result.

The positive control failed. On synthetic data with ten planted four-step
motifs, training recovered two to seven of them; the rest are time-shifted
copies. So the slot collapse may be a training problem rather than a fact about
layer 8, and that caveat applies to every Conv number in the talk.

The probe chart asks whether the sparse codes expose the open-delimiter signal.
With 20 features, Conv is 0.630 against 0.663 for four-token BatchTopK codes
and 0.670 for T-SAE: no advantage, and Conv writes four times as many entries.
A second probe, guessing which of five Pile sources a passage came from, is the
same story: Conv is ahead on two sources against a rule that asked for three.
The registered H4 steering test is still unmeasured.

Sources: [Structural probe](../docs/side_experiments/2026-12-13/probe20/RESULT.md),
[steering](../docs/side_experiments/2026-12-13/steer5/RESULT.md),
[kernel slots](../docs/side_experiments/2026-12-13/tmass/RESULT.md),
[motif control](../docs/side_experiments/2026-12-13/motif/RESULT.md),
[passage probe](../docs/side_experiments/2026-12-13/passage/RESULT.md),
[token order](../docs/side_experiments/2026-12-13/order20/RESULT.md).

## 9 · Close

Return to the example. We can read a small amount more about delimiter state
with a short window, but it missed our own registered bar, and the shared-reader
side finding does not survive its control. The four-token Conv configuration
lost on reconstruction and sparse probing, and its kernels lean on one position
even though they are trained with four — with the planted-motif failure bounding
how hard we can push that as a claim about the model rather than about our
training. Whether an edit needs several positions remains the open question, and
the run that would answer it is in flight.
