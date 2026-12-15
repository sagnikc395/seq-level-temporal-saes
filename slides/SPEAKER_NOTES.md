# CS690S final presentation

December 15, 2026. Ten slides in four minutes. The script targets 3:40 and
reserves 20 seconds for handoffs and pauses.

## Four-minute script

| Slide | Speaker | Time budget | Cumulative speaking time |
| --- | --- | --- | --- |
| 1 · Proposed experiments | Sagnik Chatterjee | 0:25 | 0:25 |
| 2 · How ours differs from prior temporal SAEs | Sagnik Chatterjee | 0:35 | 1:00 |
| 3 · Reconstruction | Deepesh Parpani | 0:30 | 1:30 |
| 4 · Delimiter probes | Deepesh Parpani | 0:25 | 1:55 |
| 5 · Token-order controls | Deepesh Parpani | 0:25 | 2:20 |
| 6–9 · Steering (4 slides) | Harish Srinivasan | 0:40 | 3:00 |
| 10 · Conclusions | Harish Srinivasan | 0:40 | 3:40 |

### Slide 1

> Can looking across several tokens help us read or steer a language model? We compare a probe on neighboring tokens with the best single position and a same-width control using unrelated text. For steering, we compare repeated and position-specific edits at equal strength and test whether the first edit carries forward. Finally, we train a convolutional sparse autoencoder to learn multi-position features without behavior labels.

### Slide 2

> Two recent SAEs already model time, and we differ from both in the same way. Temporal SAEs keep a token-local dictionary and add a contrastive term to the loss, which pushes a feature to recur on adjacent tokens. Persistent SAEs give each feature its own decay, but the recurrence is diagonal, so a feature only ever writes along its own direction. In both, a learned atom is still a single direction. We make the dictionary element itself a four-step motif, a direction that changes from step to step. Persistence is then the special case where all four steps point the same way, and at K equals one we reduce exactly to BatchTopK. Deepesh will take the reconstruction numbers.

### Slide 3

> Each convolutional code writes to four positions, and each baseline code writes to one. Five Conv-SAE codes and twenty baseline codes each give about twenty writes per token. The Conv-SAE reconstructed less at all three training budgets. After five hundred million training tokens, it explained seventy-seven point six percent of the variance on held-out text. BatchTopK explained eighty-seven point four percent.

### Slide 4

> For open delimiters, the four-token probe improved AUROC, our ranking score, by point zero two nine on standard Pythia and point zero one eight on deduped Pythia. Both gains fell below our registered threshold, so H1 was inconclusive. Wider windows showed larger gains, but the single-position comparison searched only the first four offsets. For entities, the best single position already scored above our ceiling.

### Slide 5

> Why be cautious about token order? Sharing the same probe weights across positions helped on delimiters and helped even more on our AxBench control. Replicating the context-correction test of the Persistent SAE paper, reusing the same feature from the previous token removed more error than using ordered feature pairs at the same weight count. Both results motivate simpler explanations for window gains. Harish will cover steering.

### Slides 6-9

> We generated entity completions using four position-specific directions or one direction repeated four times, at the same total strength. The archive contains more than fifty-five thousand rows. The judge failed to load its dependencies, leaving us without behavior scores for H2. The archive also has no saved profile showing whether the first edit carried forward, so H3 remains open.

### Slide 10

> The probe result was inconclusive, H2 and H3 remain open, and we did not run the planned learned-kernel comparison for H4. Conv-SAE reconstructed less at matched writes. In an exploratory next-token test, repeating the average direction scored higher than the learned ordered kernel on all three dictionaries. Conv-SAE recovered only two to four of ten planted patterns at their original alignment, so training may have limited what we recovered.

## Background and evidence for Q&A

### 1 · Beyond Single-Position Interventions

We'll start by comparing linear probes on windows of 2, 4, 6, and 8 tokens
with the best single position and a control that keeps that position and
fills the rest with activations from an unrelated document. The proposal
covers multi-token entities, structural commitments, language switches,
and rhyme where measurable, with AxBench concepts as a control.

For behaviors with a gap, we'll compare repeated and position-specific
steering directions at the same total norm, score success and fluency,
and see whether the first edit alone produces the intended changes later.

Finally, we'll train a causal convolutional sparse autoencoder on unlabeled
Pile activations from Pythia-160M layer 8. We'll match parameter count and
active writes per token to a token-level BatchTopK SAE and compare learned
kernel steering with supervised window directions and token-level SAE features.

[Project proposal](../proposal/690SProjectProposal.pdf)

### 2 · Prior temporal SAEs put time in the loss or in a decay

T-SAE and Persistent SAE are the two prior works that model time, and this
slide exists to say exactly where we differ from them. Both keep a dictionary
whose element is a single vector in R^768, written at a single position; they
differ from plain BatchTopK only in how the code is selected or regularised,
never in the shape of what gets written.

- **BatchTopK.** The top-k cut is pooled over the whole batch rather than per
  token, so the per-position L0 varies. Training-time BatchTopK is therefore
  not causal; inference uses one global threshold and is.
- **T-SAE** (Bhalla et al., 2026). Same token-local dictionary as BatchTopK,
  plus an InfoNCE term on the first 20% of atoms with adjacent positions as
  positives and random ones as negatives. The temporal structure is in the
  *loss*, so a learned atom still cannot express an ordered motif. Ours is a
  reimplementation, not a verified repro.
- **Persistent SAE** (Luo et al., 2026). BatchTopK encoder plus a per-feature
  exponential state, h_j(t) = λ_j h_j(t−1) + (1 − λ_j) a_j(t), with
  λ_j = 0.999·σ(l_j). The recurrence is **diagonal**: a feature's state only
  ever writes along that feature's own decoder direction. So a persistent
  feature is one direction held and faded, and cannot represent a direction
  that changes from one position to the next. The authors list exactly this as
  a limitation — one fixed timescale per feature, no interactions between
  features, no context-dependent reset.
- **Conv-SAE (ours).** The dictionary element is a K×d motif, a K-step
  trajectory; x_hat[t] = b_dec + Σ_m Σ_{τ<K} z_m[t−τ] D_m[τ]. The encoder is
  left-padded by K−1, so a trace at t sees only inputs ≤ t, and the motif is
  written *forward* from where it fires. Persistence is the special case where
  all K steps are collinear. At K=1 it reduces exactly to BatchTopK — that
  identity is a standing gate (`tests/test_k1_identity.py`), which is why
  `models/sae.py` is an independent implementation rather than a wrapper.

Matching: 4,096 four-step kernels against 16,384 one-step features for equal
encoder and decoder weight counts, and about five active codes against 20 for
equal writes per token. We report all three sparsity numbers — traces per
position, (m, τ) pairs per output position, and the mean write count.

[Reading notes](../papers/reading/) · [papers index](../papers/README.md)

### 3 · Conv-SAE reconstructed less at the same write budget

The causal Conv-SAE reads the current activation and the previous three.
It writes to the current position and the next three, so each active code
costs four writes. We used 4,096 four-position kernels and about five active
codes per token. The baselines used 16,384 one-position atoms and about 20
active codes per token. This matches the encoder and decoder weight counts
and the effective writes per token. Our T-SAE variant adds the temporal
contrastive loss to BatchTopK and omits nested reconstruction.

The reconstruction plot uses training-corpus windows from standard Pythia-160M,
layer 8, with three seeds at each budget. After 500M training tokens, Conv-SAE
explained 79.8% of variance. Both BatchTopK and T-SAE were around 88.5%.
On 128 held-out Pile documents, the same per-batch FVE calculation averaged
over three seeds gives 77.6% for Conv-SAE and 87.4% for BatchTopK. The Stage 3
summary pools activations before computing FVE within each seed and reports
77.8% and 87.5%. In a separate 500M-token, one-seed check on training-cache
windows, earlier revival brought the live Conv-SAE fraction up to 97%.
Conv-SAE still trailed by 7.8 percentage points in that run.

[Reconstruction plot](../analysis/figures/assets/stage3_reconstruction.pdf) ·
[Baseline and Conv-SAE results](../results/baseline_repro/summary.md) ·
[Held-out rescore, raw results](../docs/side_experiments/2026-12-13/recheck/recheck6.json) ·
[Stage 3 summary, pooled FVE](../paper/stage3.tex) ·
[Feature revival](../docs/side_experiments/2026-12-13/dead1m/RESULT.md)

### 4 · Four-token delimiter gains fell short of the H1 threshold

AUROC tells us how often the probe ranks a positive example above a negative
one, counting ties as half. For open delimiters, the four-token gain was
+0.0287 [0.0152, 0.0422] on standard Pythia and +0.0181 [0.0040, 0.0320] on
deduped Pythia. Both intervals exclude zero and contain +0.03. The registered
decision required the estimate to reach +0.03 and a Holm-corrected p-value
below 0.05. The variants used the same test items.

On standard Pythia we saw larger gains at six tokens (+0.048) and eight
(+0.067). These descriptive results kept the single-position search within
offsets 0–3. A wider search could give the baseline a stronger position.
We excluded entities under the 0.97 ceiling rule. Their selected single
position scored 0.97464 on standard Pythia and 0.97301 on deduped Pythia.
Language-switch probes were informational and rhyme was cut. The planted-gain
calibration showed weak sensitivity near +0.03, so H1 remains inconclusive.

[Registered gaps](../results/stage1/gap.csv) ·
[Stage 1 analysis and wider-window caveat](../docs/stage1_results.md) ·
[Standard, deduped, and control results](../docs/stage1_evidence/issue-99/main_table.csv) ·
[Calibration](../docs/stage1_evidence/issue-98/RESULT.md)

### 5 · What the controls told us about token order

Reusing the same probe weights across four positions gained +0.0177 AUROC
[0.0084, 0.0270] on 1,000 fresh examples from 500 documents. On our AxBench
control, where we selected concepts to avoid temporal structure, the gain was
larger at +0.0408 [0.0183, 0.0634]. Sharing can help on this control, too.
The fresh delimiter sample used deduped Pythia and AxBench used standard
Pythia. The plotted points summarize separate experiments.

We also tried using active features from the previous token to correct the
current reconstruction. At lag 1, the same-feature subset matched to the
ordered pairs by weight count removed 0.844% of the error on standard Pythia
and 0.781% on deduped Pythia. Ordered pairs removed 0.115% and 0.085%.
At the four lags with pair comparisons (1, 2, 4, and 8), ordered pairs beat
random pairs, and same-feature correction beat ordered pairs. We used one
dictionary per model for this descriptive comparison.

In a separate five-seed test of natural and shuffled token order, the
relative difference ranged from 0.097 to 0.177 and met our numerical cutoff.
The calibration check for that test failed.

[Reader results and AxBench control](../docs/stage1_evidence/issue-99/RESULT.md) ·
[Context correction](../docs/stage1_evidence/context_correction/RESULT.md) ·
[Token-order diagnostic](../results/stage1/epiplexity.csv) ·
[Diagnostic calibration](../WHERE_WE_ARE.md#31-stage-1--measurement-h1-owner-deepesh)

### 6-9 · Entity steering generated completions and stopped at scoring

For H2 we generated with four position-specific directions (arm 3) and one
direction repeated four times (arm 2), at the same total norm. We set the bar
at a +0.05 difference in normalized success AUC across edit strengths, with
a paired interval that excludes zero. We planned to score fluency separately.
For H3, we wanted to see which way the later activations moved after we
edited the first position, holding the tokens fixed and using shuffled
directions as a control.

The archive has five injection arms (1–5) at 0.0, 5.8, 11.6, and 17.3,
plus a clean reference (arm 8). Each condition has the same 880 prompt indices
and three seeds, for 2,640 rows per condition and 55,440 saved rows total.
Arm 8 is labeled prompting in the code. The archive shows identical prompt
tokens and completion text for arm 8 and all five zero-strength files, so
it serves as an unedited baseline. Only 39,600 rows are from positive-strength
conditions. Neither SAE steering arm (6 or 7) is in this archive.

The only judge-cache entry records a dependency error and no response.
There are no H2 scores. The runner computes H3 before judging and writes
its profile after scoring. The archive has no saved profile, so whether
the H3 calculation completed cannot be verified from it.

[Stage 2 run archive](../results/stage2.tar.gz) ·
[Runbook and reported outputs](../docs/stage2_run.md) ·
[Stage 2 runner](../src/stsae/steer/run_stage2.py) ·
[H2 and H3 methods](../paper/stage_2.tex)

### 10 · What we found on Pythia-160M

The four-token probe fell short of the H1 threshold, and the archived
generation run leaves H2 and H3 open. For H4, we'd planned to compare a learned
kernel with supervised window steering and a sparse-feature baseline on the
same behaviors. We cut the kernel arm for that comparison.

In an exploratory test, at matched increases in next-token loss on reference
text, the learned kernels promoted their target tokens more than random
kernels or versions with their own slices reordered on all three
dictionaries. Repeating each kernel's average direction had a higher point
estimate on all three. Two paired intervals favored the repeated direction
and the third included zero. The targets came from each kernel's own offsets.
For the separate delimiter probe at 20 codes, the four-token BatchTopK
readout got 0.663 AUROC and the Conv-SAE got 0.630. That probe matched the
code count, so Conv-SAE had four times as many writes.

With ten planted four-step patterns and ten available kernels, the causal
Conv-SAE matched two to four patterns at their original alignment across
three seeds. Most unmatched kernels were shifted copies. Training and
alignment may also limit what we recovered in Pythia.

[Stage 3 summary](../paper/stage3.tex) ·
[Exploratory kernel steering](../docs/side_experiments/2026-12-13/steer5/RESULT.md) ·
[Sparse-code probe](../docs/side_experiments/2026-12-13/probe20/RESULT.md) ·
[Planted-motif control](../docs/side_experiments/2026-12-13/motif/RESULT.md)
