# PLAN.md — Beyond Single-Position Interventions

Authoritative design document. `proposal/690SProjectProposal.pdf` is the
submitted proposal; this file is its engineering form. Section numbers here are
what code comments point at (`PLAN.md 3.2`, …). `README.md` is the runbook,
`TICKETS.md` the index of open work.

**Team.** Deepesh Parpani · Harish Srinivasan · Sagnik Chatterjee (CS690S).
All authors contributed equally.

---

## 1. The claim

Most activation interventions change the model at one token position, but many
behaviors play out over several tokens. Single-position steering of a planned
rhyme works about half the time, and on AxBench every representation-based
steering method loses to prompting. One candidate reason: the relevant
information is spread over several positions. We do not assume that — we
measure it, then steer with it, then look for it without labels.

**Information gap.** For residual stream $x_t \in \mathbb{R}^d$, target
variable $y_t$, window length $K$, and $A(\cdot)$ the held-out performance of a
linear probe:

$$\Delta_K(y) = A\big(g_{\mathrm{win}}(x_{t-K+1:t})\big) - \max_{0 \le \tau < K} A\big(g_{\mathrm{single}}(x_{t-\tau})\big)$$

The window probe sees $K\times$ more inputs, so every gap is reported against a
**matched control probe**: the best single position plus $K-1$ positions drawn
from an unrelated document. A gap is a claim about a *computationally bounded*
reader (epiplexity), not about Shannon information — attention may already have
copied everything into $x_t$.

What we are looking for is **ordered structure at a fixed lag**: direction $A$,
then a *different* direction $B$ a fixed number of tokens later. T-SAEs and
Persistent SAEs model features that *stay* active; neither models a change from
one state to a different one.

## 2. Hypotheses (= the four research questions)

| | Hypothesis | Decided by |
|---|---|---|
| **H1** | For some multi-token behaviors the gap is positive and larger than the control for $K \in [2, 8]$; largest for position-tied variables (subword index, multi-token entity identity). | Stage 1 |
| **H2** | On behaviors with a gap, a *different* direction per position beats repeating one direction at the same total norm. | Stage 2 |
| **H3** | Injecting only the first position produces later changes that line up with the later slices of the window direction → the effect is first-position spread through attention. If not, the later slices are a separate causal object. | Stage 2 |
| **H4** | Conv-SAE kernels learned without labels reach a large fraction of the supervised window baseline's steering performance, and beat token-level SAE features at matched capacity. | Stage 3 |

Every ticket carries the hypothesis label it serves. Work that serves none is
not on the critical path.

## 3. Method

### 3.1 Stage 1 — measurement (H1)

Per layer, train three probe families on each behavior: single-position,
window ($K \in \{2,4,6,8\}$), and matched control.

Behaviors: multi-token entities being written; structural commitments (open
quote, open bracket, announced list); the point where text switches language;
rhyme planning where measurable; **AxBench concepts as a negative control**
(we expect no gap).

Then, in a standard token-level BatchTopK SAE, look for ordered feature pairs
via the **lag lift**

$$C_{ij}(\tau) = \frac{P\big(f_j(t+\tau) > 0 \mid f_i(t) > 0\big)}{P(f_j > 0)}, \qquad \tau \le 8$$

and replicate the **context-correction** experiment of Persistent SAEs: their
diagonal version lets a past code write only along its own direction, so it
measures *persistence*; our version uses only high-lift pairs $i \neq j$ at the
same weight count, so it measures *ordered change*. The diagonal version
removes <1% of reconstruction error at lag 1, so we expect small reconstruction
gains and treat steering as the real test.

**Go/no-go for Stage 3 — the epiplexity heuristic.** Area under a model's
training-loss curve above its final loss. Train small Conv-SAEs ($K=8$, 50M
tokens, Pythia only) on residual windows in natural token order and with the
token order shuffled; the difference between the two areas estimates the
structure a bounded learner can extract *only* from token order. A difference
near zero is a reason not to run Stage 3.

### 3.2 Stage 2 — intervention (H2, H3)

For each behavior with a gap, perturb positions $T \ldots T+K-1$ during
generation, every arm at the same total Frobenius norm $\alpha$:

1. single difference-in-means direction $v$ at $T$
2. the same $v$ at all $K$ positions
3. window difference-in-means $W = (w_0,\dots,w_{K-1})$, $w_\tau = \mathbb{E}[x_{T+\tau}\mid \text{pos}] - \mathbb{E}[x_{T+\tau}\mid \text{neg}]$, added at $T+\tau$
4. the first slice of $W$ only
5. the later slices of $W$ only
6. feature directions from T-SAE and Persistent SAE
7. the Conv-SAE kernel from Stage 3
8. prompting

The injection arms are matched on total schedule Frobenius norm:
$$\lVert S \rVert_F = \sqrt{\sum_{\tau=0}^{K-1}\lVert S_\tau\rVert_2^2} = \alpha.$$
Arms 4 and 5 zero the inactive slices and rescale the remaining slices to the
same total $\alpha$, so their per-slice norms are larger than the corresponding
arm 3 slices. For equal-norm slices of $W$, arm 3 has per-slice norm
$\alpha/\sqrt{K}$ and arm 4 has slice-0 norm $\alpha$ ($\sqrt{K}$ times larger;
the squared-norm ratio is $K$). For arbitrary $W$, the ratio is
$\lVert W\rVert_F/\lVert w_0\rVert_2$.

Grading: AxBench-style judge scores for concept success and fluency, sweeping
$\alpha$, reporting the area under each arm's success–coherence curve.

**H3 regeneration.** After injecting slice 0 only,
$R_\tau = \cos\big(x^{\mathrm{steer}}_{T+\tau} - x^{\mathrm{clean}}_{T+\tau},\, w_\tau\big)$.

### 3.3 Stage 3 — discovery (H4)

Windows are $L=256$ tokens of residual stream $h_p$. Position 0 is the
attention sink (norm ~10× the others) and is dropped. With a fixed activation
scale $c$:

$$x_s = c\,h_{s+1}, \quad s \in \{0,\dots,N-1\}, \quad N = L-1$$

so SAE index $s$ is original position $p = s+1$; for $s<0$ we left-pad with
$x_s - b_d := 0$. Feature $m$ has encoder filter $E^{(m)}$ and decoder kernel
$D^{(m)}$, both $K \times d$, with $\lVert D^{(m)}\rVert_F = 1$. The encoder
reads the last $K$ positions, the decoder writes $K$ positions forward, codes
are computed at every position (stride 1) so one kernel can explain a pattern
wherever it starts, and the code marks where it starts:

$$\tilde a^{(m)}_s = \mathrm{ReLU}\Big(\sum_{\tau=0}^{K-1}\big\langle E^{(m)}_\tau, x_{s-\tau} - b_d\big\rangle + b^{(m)}\Big), \quad z_s = \mathrm{TopK}(\tilde a_s), \quad \hat x_s = b_d + \sum_m \sum_{\tau=0}^{K-1} z^{(m)}_{s-\tau} D^{(m)}_\tau$$

BatchTopK during training, one global threshold $\theta$ at inference
($z_s = \tilde a_s \mathbb{1}[\tilde a_s > \theta]$). Pre-activations and
inference codes at $s$ depend only on $x_{\le s}$; training-time BatchTopK
selection is across a batch and so is *not* causal. At $K=1$ the model is an
ordinary BatchTopK SAE — that is the implementation check.

**The four choices that make overlap honest.** Each active feature writes $K$
overlapping clips, so $\hat x_s$ depends on $x_{s-2K+2:s}$, and all of those
inputs are real exactly when $s \ge 2K-2$.

1. **Learned scale.** Kernels have fixed unit norm, the model learns each
   code's strength, so overlapping clips add up to the right scale without
   extra rescaling.
2. **Burn-in exclusion.** Train and evaluate *every* model, at every
   $K \le K_{\max}$ **including $K=1$**, on the same positions
   $$G = \{\, s : B \le s \le N-1 \,\}, \qquad B = 2K_{\max} - 2 = 14$$
   i.e. original positions $p \in \{15,\dots,255\}$, $|G| = 241$ per window.
   Burn-in positions still go through the encoder and compete in sparsity
   selection, but are left out of every metric and of the loss over a batch
   $\mathcal{B}$: $\;L_{\mathrm{recon}} = \frac{1}{|G||\mathcal{B}|}\sum_{b}\sum_{s \in G} \lVert x_{b,s} - \hat x_{b,s}\rVert_2^2$.
   The end of the window needs no mask: the encoder is causal, so every code
   that writes to a late position is inside the window.
3. **Fixed sparsity budget.** Writes at position $s$ are
   $n_s = \sum_m \sum_{\tau<K} \mathbb{1}[z^{(m)}_{s-\tau} \neq 0]$, averaging
   $K\bar k$ away from the window start. To match a $k=20$ baseline, set
   $\bar k = 20/K$ and **check that the measured mean of $n_s$ over $G$ is
   within ±10% of 20**. Overlap cannot buy capacity. $\bar k$ is the exact
   ratio, not its rounding: BatchTopK pools the selection over a batch, so a
   fractional per-position mean is expressible, and $\mathrm{round}(20/8)=2$
   would leave $K=8$ a fifth short of the baseline. The check runs at train
   start and at every eval and aborts the run; the only exemption is the
   `conv_pareto` grid block, which varies $k$ on purpose to draw the
   FVE-vs-effective-$L_0$ curve and says so in its config.
4. **Cost of overlap.** Explaining one event with two clips costs twice the
   sparsity budget, which discourages redundant overlap.

**The one position contract (#41).** Three indices exist and all three stages
touch all three, so each stored field names exactly one of them. `src/stsae/positions.py`
is the only home for the conversions (`index_to_position`, `position_to_index`,
`in_G`, `require_in_G`, `burn_in_mask`, `g_region`); a second copy anywhere in
the tree fails `tests/test_positions.py`.

| Index | Range | Means | Stored in |
|---|---|---|---|
| $p$ | $0 \dots 255$ | original token position, $p=0$ is the attention sink | `data/behaviors/*.jsonl` `span` and `t`; Stage 2's `InjectionSpec.start`; `token_ids` offsets in the activation shards |
| $s$ | $0 \dots 254$ | SAE index, $x_s = c\,h_{s+1}$, so $s = p-1$ | the position axis of every `[B, M, L]` activation and of `W_enc`/`W_dec`'s kernels |
| $\tau$ | $0 \dots K-1$ | lag inside a window or kernel, never an absolute position | `results/stage2/regeneration.csv` `tau`; the $K$ axis of `dictionary.safetensors` |
| $G$ | $s \in [14, 254] \Leftrightarrow p \in [15, 255]$ | the loss/metric set | every number in `results/stage3/core.csv`; `measured_writes_mean` is the mean over it |

Stage 1 and Stage 2 both drop a record whose `span` starts at $p < 15$ and log
the count — Stage 2 through `data/behaviors.py:filter_spans_in_G`, Stage 1
through its label-blind unit drop over the same `G_MIN_P`, which `FREEZE.yaml`
pins. A dataset with nothing left raises an error naming the position. Grading a span inside the burn-in would score it against positions no
Stage 3 model ever fit, and the number that comes out looks plausible.

## 4. Evaluation

Conv-SAE vs a matched BatchTopK SAE on **Pythia-160M, layer 8**, Pile
activations, 16k features. Same parameter count, same effective number of
active features per token, same positions $G$. $K=1$ must make the two models
identical. We vary $K$; T-SAE and Persistent SAE are secondary baselines if
compute allows. Available compute decides the training budget, the number of
seeds, and the $K$ values.

Reported: reconstruction quality (FVE, cross-entropy loss recovered), feature
health (fraction alive, *measured* sparsity), temporal smoothness. To check
whether kernels actually use time: how kernel slices differ across lags, and
how much of each kernel is one fading direction (rank-1 / participation ratio).
Finally, held-out steering with a learned kernel at matched strength. If time
permits, repeat the main comparison on **Gemma-2-2B, layer 12**.

## 5. Repo layout

```
src/stsae/
  measure/      # Stage 1 — behaviors, probes, gap, lag lift, epiplexity, context correction
  steer/        # Stage 2 — injection hooks, directions, arms, judge, regeneration, clamping
  models/       # shared SAE stack: batchtopk | tsae | conv  (+ sparsity accounting)
  data/         # Pile -> 256-token windows -> cached activation shards
  train/        # config resolution, training loop (resume by default)
  eval/         # Stage 3 metrics: core.py (health), motifs.py (temporal use)
configs/        # base.yaml + grid.yaml (array index -> config row; append only)
scripts/        # fixtures, dummy results, slurm wrappers
analysis/       # results/ -> tables + CSV
tests/          # everything above, against tests/fixtures/tiny_acts.npz
results/        # results/<run_id>/ frozen schema; results/stage{1,2,3}/*.csv
```

## 6. Ownership

Split by stage, so the three of us touch disjoint directories.

| Owner | Stage | Owns |
|---|---|---|
| **Deepesh** (`deepeshparpani`) | 1 — measurement, H1 | `measure/`, the behavior datasets, `results/stage1/` |
| **Harish** (`Sykarius`) | 2 — intervention, H2/H3 | `steer/`, the judge harness, `results/stage2/` |
| **Sagnik** (`sagnikc395`) | 3 — discovery, H4 | `models/`, `data/`, `train/`, `eval/`, `configs/`, `scripts/`, `results/stage3/` |

**Nobody blocks on anybody.** Every ticket's inputs are either already in the
repo or synthetic. Three contracts make that true, and they are frozen:

1. `tests/fixtures/tiny_acts.npz` — real Pythia-160M layer-8 activations plus
   the token ids that produced them. All three stages unit-test against it on a
   laptop, no GPU.
2. `results/<run_id>/` — `config.yaml`, flat `metrics.json`,
   `dictionary.safetensors` (`W_enc [M,d,K]`, `W_dec [M,K,d]`, `b_enc`,
   `b_dec`, `threshold`). `tests/fixtures/results/dummy-*/` are committed
   examples, so analysis code is written before a run exists.
3. `data/behaviors/<behavior>.jsonl` — one record per example:
   `{text, token_ids, span: [start, end], label, behavior, doc_id}`. Stage 1
   produces them, Stage 2 consumes them, both can hand-write a few to start.

Conventions: branch per person (`d/measure`, `h/steer`, `s/discover`), PR into
`main`, one line per merged PR in the changelog so the methods section writes
itself.

## 7. Risks

| Risk | Mitigation |
|---|---|
| **No gap anywhere** (H1 negative) | That is the paper's first result, not a failure: it says single-position intervention is not the bottleneck for these behaviors. Keep the AxBench control arm so a null is credible. |
| **Kernels collapse to $K=1$ behavior** (all energy at $\tau=0$) | `eval/motifs.py` taxonomy on the *first* checkpoint of a new configuration, never the last. If >90% of kernels are `onset`, temporal capacity is unused. |
| Epiplexity difference ≈ 0 | Pre-committed go/no-go: Stage 3 does not get the compute. Stages 1–2 still carry the paper. |
| Gap is just the probe's extra inputs | The matched control probe is in the definition of $\Delta_K$, not an afterthought. |
| Steering wins explained by injection magnitude | Every arm norm-matched to the same total $\alpha$, asserted in code. |
| Judge-dependent autointerp/steering scores | Report judge identity and sweep $\alpha$; use the area under the success–coherence curve, never a single operating point. |
| Compute runs out | Pythia-160M is the headline model; Gemma-2-2B and extra seeds are explicitly stretch. |

## 8. Verification

A ticket is done when its **verification gate** passes and the PR says how it
was run. Each gate includes a **known-answer** case (planted signal, synthetic
pair, $K=1$ identity, hand-written judge inputs) and at least one **must-fail**
case. Gates are not weakened to pass; a failing gate keeps the ticket open with
the failure recorded.

The three standing gates:

| Gate | Command |
|---|---|
| Causal encoder cannot see the future (defines the architecture) | `pytest tests/test_causality.py` |
| $K=1$ reduces exactly to BatchTopK, on positions $G$ | `pytest tests/test_k1_identity.py` |
| Smoke run FVE > 0.5 before any grid | `sbatch scripts/slurm/90_smoke.sbatch` |

Reproducibility: every table and figure regenerated by `analysis/make_tables.py`
from `results/`; seeds, `git_sha` and package versions in `metrics.json`;
`uv.lock` committed. The **inputs** are pinned the same way: the activation
cache records the dataset repo, config name, revision and split and the model
repo and revision — both revisions as commit shas, never a branch name, since
"the Pile" is no longer one artifact and HF revisions move — `metrics.json`
carries them for every run, and a run whose config names a revision other than
the cache's is refused at load rather than producing an FVE nothing can be
compared against (#45).
