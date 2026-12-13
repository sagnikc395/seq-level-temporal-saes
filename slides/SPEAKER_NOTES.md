# Speaker notes — CS690S presentation, December 15, 2026

Build the nine-slide deck with `make -C slides`. From the repository root,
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
| 6 | Sagnik | 60 s |
| 7 | Sagnik | 50 s |
| 8 | Harish | 25 s |
| 9 | All | Questions |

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
at all four positions beat giving each position its own weights on 1,000
fresh records from 500 documents. A recurring signal is one interpretation.
A generation intervention would test whether the model uses that signal.

Sources: [Registered gaps](../results/stage1/gap.csv),
[fresh paired results](../docs/workshop_results/paired.json),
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
comparison code. We have 20 handwritten records toward a minimum of 100, and
no scored end-to-end result. The planned Conv-kernel steering arm was cut before
implementation, so it yielded no H4 steering result.

Sources: [Stage 2 status](../WHERE_WE_ARE.md#32-stage-2--intervention-h2-h3-owner-harish),
[intervention arms](../src/stsae/steer/arms.py).

## 6 · Learning four-token features

A standard feature contributes one vector at one position. The convolutional
SAE uses a four-vector kernel. At position t, it reads t−3 through t and writes
t through t+3, so it can learn a sequence of contributions without reading
future activations. Explain the fairness constraint: roughly 20 writes per
token, counting all the positions a kernel writes to.

The chart shows fraction of variance explained, the share of the original
activation variation recovered by the reconstruction. The small points show
individual seeds. On standard Pythia at 500M
tokens, Conv reaches 0.798 and both token-local baselines round to 0.885.
The Conv deficit also appears against BatchTopK on deduped Pythia. These
numbers were measured on windows from the training cache.

Sources: [Baseline and Conv results](../results/baseline_repro/summary.md),
[run design](../docs/baselines/README.md).

## 7 · Checking the mechanism and the learned features

The one-token Conv check uses the 50M, seed-0 comparison against independently
implemented BatchTopK. Removing the contributions to the next three positions
of the trained four-token model reduces reconstruction from 0.733 to 0.609.
The later contributions are doing work, while the fixed write budget gives
Conv five newly activated codes per position versus BatchTopK's twenty.

The exploratory structural probe asks whether those sparse codes expose the
open-delimiter signal. With 20 selected features, the mean AUROCs are 0.558,
0.645 and 0.681. The one-position Conv probe observes only codes that start at
that position. The four-position BatchTopK probe can select from a larger pool.
These comparisons measure readout. The registered H4 test requires evaluating
steering with selected kernels.

Sources: [Reconstruction diagnostics](../docs/side_experiments/2026-12-12/README.md#3-why-conv-k4-trails-batchtopk),
[sparse probe results](../docs/side_experiments/2026-12-12/probe/RESULT.md).

## 8 · Close

Return to the example. We can read a small amount more about delimiter state
with a short window, and the fresh shared reader is the strongest readout
result. The four-token Conv configuration lost on reconstruction and sparse
probing. Whether an edit needs several positions remains the open question.
