# PLAN.md — Sequence-Level Temporal Sparse Coding (1D Conv-SAEs)

## Context

**The problem.** Standard SAEs (BatchTopK, Matryoshka) treat every token position as i.i.d., so their dictionary atoms are single vectors in $\mathbb{R}^{d}$ and the features they recover are token-local, noisy, and syntactic. Bhalla & Oesterling et al. (*Temporal Sparse Autoencoders*, ICLR 2026, `papers/2511.05541v2.pdf`) fix this with a **loss-side** change: a temporal contrastive term pushing a designated high-level feature split to activate consistently across adjacent tokens. It works — T-SAEs recover smoother, more semantic features and Pareto-dominate baselines on steering — but the dictionary is still token-local. Temporal structure lives in the *activations*, not in the *atoms*.

**Our claim.** Move the temporal structure into the dictionary itself. A 1D **Conv-SAE** learns $M$ causal kernels $D^{(m)} \in \mathbb{R}^{K \times d}$, each a *temporal motif* — a $K$-step trajectory through the residual stream — with a sparse activation trace $z^{(m)} \in \mathbb{R}^{L-K+1}$ saying when that motif fires:

$$\hat{X}_{t,c} = b_{d,c} + \sum_{m=1}^{M}\sum_{\tau=0}^{K-1} z^{(m)}_{t-\tau} D^{(m)}_{\tau,c}, \qquad Z = \mathrm{TopK}\!\left(\mathrm{Conv1D}(X, W_{\mathrm{enc}}) + b_{\mathrm{enc}},\, k\right)$$

Encoder padding is left-only by $K-1$, so a motif firing at $t$ depends only on $\le t$. This gives us something T-SAEs structurally cannot: a feature whose *unrolled trajectory* can be injected into the forward pass — **Dynamic Motif Clamping** — instead of a static vector clamp that bleeds semantics across tokens and wrecks fluency.

**Two deliverables, one codebase:**
- **M1 — ARR short paper (4 pp), Oct 12 2026 (15 days).** Pythia-160m. **Three arms: BatchTopK, T-SAE, Causal Conv-SAE.** $K$ sweep, core metrics, probing, motif taxonomy, clamping pilot. Commitment window to COLING 2027 main conf closes Dec 23.
- **M2 — COLING 2027 workshop long paper (8 pp), ~Feb–Mar 2027.** Adds the **non-causal Conv-SAE** control, Gemma-2-2b, full autointerp, steering, and the complete Dynamic Motif Clamping study.

The non-causal arm is deferred by explicit decision. In M1 we cannot claim *"the advantage comes specifically from autoregressively-valid temporal context"* — that requires the non-causal control. M1 claims only *"dictionary-side temporal structure beats loss-side temporal regularization at matched sparsity."* Say exactly that; flag the missing control in Limitations.

**Compute: Unity only.** Everything runs on Unity GPUs via SLURM. No Kaggle, no Colab, no laptop training. One cluster, one precision (bf16), one filesystem, one set of `sbatch` scripts. This is the simplifying decision the rest of the plan is built around.

---

## 0. Day-1 blocker: Unity accounts for all three

**A currently has the only Unity account. B and C need one by Day 2 or they cannot run anything.**

Unity is a multi-institution cluster; student accounts are sponsored by a PI and are routine for a course project. **A files the account requests on the morning of Day 1** (via the Unity onboarding form, naming the 690s instructor/PI as sponsor) and asks the instructor to confirm the same day. Turnaround is typically 1–3 business days.

Until accounts land, B and C work on laptop CPU against the committed fixture (§6.1) — which is exactly what Days 1–2 assign them anyway, so a short delay costs nothing. **If accounts have not landed by Day 4, escalate to the instructor immediately**; a 15-day project cannot absorb a week of waiting, and the fallback (A running every job for three people) will not scale past Day 6.

---

## 1. The three technical decisions reviewers will attack

Get these right in the code from day one; they are also §Limitations material.

### 1.1 Sparsity accounting (the #1 reviewer objection)

A Conv-SAE trace active at position $t$ contributes to $K$ output tokens. So "$k$ active traces" is **not** comparable to "$k$ active features" in a BatchTopK SAE. Define:

- **Trace-L0** = mean active traces per position = $k$.
- **Effective per-token L0** $= \mathbb{E}_t\big|\{(m,\tau) : z^{(m)}_{t-\tau} \neq 0\}\big| \approx k \cdot K$ (measure it empirically, do not assume).

**Rule: all headline comparisons match effective per-token L0 to the baseline's $k{=}20$.** So $K{=}4 \Rightarrow k{=}5$; $K{=}8 \Rightarrow k{\approx}2$–3. Report both numbers in every table, plus an FVE-vs-effective-L0 Pareto curve (sweep $k \in \{1,2,5,10,20\}$ per $K$) so nothing hinges on one operating point.

### 1.2 Parameter accounting

Conv-SAE has $2MKd$ params vs $2md$. Match by setting $M = 16384/K$ ($K{=}4 \Rightarrow M{=}4096$). Also run a **feature-matched** variant ($M{=}16384$) as a clearly-labelled ablation.

### 1.3 $K=1$ must reduce exactly to BatchTopK

A Conv-SAE with $K{=}1$, $M{=}16384$ is algebraically identical to a BatchTopK SAE. **This is the correctness gate**: FVE / L0 / alive-fraction must land within noise of the reference BatchTopK SAE. If not, the bug is in our harness. Build this before anything else.

---

## 2. Method details to fix up front

| Component | Decision |
|---|---|
| Encoder | `nn.Conv1d(d, M, K)` on left-padded input; BatchTopK over flattened $(m,t)$ within a batch; threshold-based at eval |
| Decoder | `nn.ConvTranspose1d(M, d, K)` with causal crop; not weight-tied (ablation only) |
| Normalization | Unit Frobenius norm per kernel, $\|D^{(m)}\|_F = 1$, projected after each step + gradient projection |
| Dead features | AuxK (Gao et al. 2024), $k_{\mathrm{aux}}{=}512$, coeff $1/32$; dead = inactive for 10M tokens |
| Input norm | Scale so $\mathbb{E}\|x\|_2 = \sqrt{d}$; subtract $b_d$ pre-encode |
| Windows | $L = 256$ contiguous tokens from Pile; first $K-1$ positions masked out of the loss |
| Optimizer | Adam, lr $3\times10^{-4}$, cosine decay, 5% warmup |
| Precision | **bf16 everywhere** (all Unity GPUs are Ampere or newer). One precision, no per-device branching. |
| Tokens | M1: 150M (Pythia-160m, layer 8). M2: 300M + Gemma-2-2b layer 12 @ 200M |

**M1 arms (3):** BatchTopK · T-SAE (repro, 20/80 split, $\alpha{=}1.0$) · Causal Conv-SAE.
**M2 adds:** Non-causal Conv-SAE · Matryoshka · Conv + temporal-contrastive hybrid.

---

## 3. Evaluation

### 3.1 T-SAE Table 1 analogue (M1)
FVE, cosine similarity, fraction alive, smoothness $\Delta_s$ (for Conv-SAEs compute on the reconstructed per-token feature attribution so it is defined for both architectures), autointerp score.

### 3.2 Metrics the T-SAE paper omits — cheap, high reviewer value (M1)
- **Loss recovered / KL divergence** under reconstruction-patching at the SAE layer. They report no downstream-loss metric; this is the standard SAE health check.
- **Cross-seed dictionary stability** (Paulo & Belrose 2025): mean max cosine sim across 3 seeds. Motifs should be *more* stable if they capture real structure.

### 3.3 Probing (M1)
k-sparse probing (Kantamneni et al., $k \in \{1,5,10,20,\text{dense}\}$) on MMLU with semantic (subject), contextual (question ID), syntactic (spaCy POS) labels. Wikipedia + FineFineWeb secondary (M2). For Conv-SAEs, probe trace activations aligned to firing position.

### 3.4 Conv-specific analyses — our novelty, no baseline analogue (M1)
- **Motif taxonomy**: cluster kernels by energy profile $\|D^{(m)}_\tau\|_2$ over $\tau$ → onset / sustained / offset / oscillatory / ramp. Histogram per $K$. >90% onset-only means the temporal capacity is unused — an honest negative we must be ready to report.
- **Effective duration**: $\tau$-entropy of the energy profile; participation ratio of kernel singular values (rank-1 direction rotating in time, or genuinely multi-directional?).
- **$K$ sweep**: $K \in \{1,2,4,8\}$ for M1 ($K{=}16$ deferred). Answers *does sequence-level structure emerge at a particular temporal scale?*

### 3.5 Steering (M2)
Bhalla et al. (2411.04430) protocol, 30 features, success-vs-coherence Pareto, Llama-3.3-70B judge + manual verification of ~50 samples.

### 3.6 Dynamic Motif Clamping (pilot in M1, full in M2)
Inject $x_{T+\tau} \leftarrow x_{T+\tau} + \alpha D^{(m^*)}_\tau$ for $\tau \in \{0,\dots,K-1\}$ during generation.

| Control arm | Isolates | M1? |
|---|---|---|
| Full kernel trajectory | the method | ✅ |
| $\tau{=}0$ slice held constant for $K$ steps | does the *shape over time* matter, or just the direction? | ✅ |
| Random kernel, matched norm | is any of it semantic? | ✅ |
| Time-averaged kernel $\bar{D}^{(m^*)}$ | mean-field version of the above | M2 |
| Shuffled $\tau$ ordering | does the *ordering* matter? | M2 |
| Static T-SAE / BatchTopK clamp | vs. prior art | M2 |

**Metrics:** steering success (judge), coherence (judge), and **perplexity degradation on non-targeted tokens**. The `CORE_IDEA.pdf` claim is that multi-token clamping steers *without* the fluency collapse of static clamping — so plot success-vs-Δppl and show we sit up-and-left. Sweep $\alpha$.

---

## 4. Compute — Unity / SLURM

### 4.1 Activation caching

Everything reads from one cached activation store on shared scratch. Cache once, reuse across ~40 training runs.

- **Shuffle at the window level, never the token level** — convolution needs contiguous sequences. This is the one place our pipeline differs structurally from a standard SAE pipeline. Shard = a block of whole 256-token windows, bf16, `safetensors` or `np.memmap`; dataloader keeps a ~4096-window shuffle buffer. Document that within-window order is preserved by necessity.
- **Size**: Pythia-160m, $d{=}768$, 150M tokens, bf16 ≈ **230 GB**. (M2: 300M tok ≈ 460 GB; Gemma-2-2b $d{=}2304$ @ 200M ≈ 920 GB.)
- **Location**: Unity `/work/pi_<sponsor>/stsae/` — **not** `/home` (small quota) and not node-local `/tmp`. **A checks the group quota on Day 1**; if under ~300 GB, cut M1 to 100M tokens rather than fighting for space.
- Cached loader is the default. Keep an `OnTheFlyLoader` behind the same interface as a fallback for Gemma in M2 (920 GB of scratch I/O may cost more than recomputing).

### 4.2 Job structure

```
scripts/slurm/
  00_cache_acts.sbatch # array over shard ranges; gpu:1, ~4h
  10_train.sbatch      # array job; $SLURM_ARRAY_TASK_ID -> config row in configs/grid.yaml
  20_eval_core.sbatch  # FVE/L0/smoothness/KL; gpu:1, short
  30_probe.sbatch      # k-sparse probing; CPU-only array
  40_autointerp.sbatch # 70B judge via a vLLM server job
  50_clamp.sbatch      # generation + judge
```

Every script is a thin wrapper over the same CLI (`python -m stsae.train --config ...`) so a job can be reproduced interactively with `srun`.

**Conventions:**
- **Preemption**: `#SBATCH --requeue`, checkpoint every 2000 steps to `/work/.../ckpt/$SLURM_JOB_ID`, entrypoint **resumes by default** from the newest checkpoint. A 150M-token run is ~4–6 h and preempt partitions will kill it at least once.
- **Partitions**: `gpu-preempt` for the training grid (cheap, and we're checkpointed), `gpu` for time-sensitive eval jobs near the deadline.
- **Resources**: `--gres=gpu:a100:1 --mem=64G --cpus-per-task=8` for training/eval; `--gres=gpu:2 --constraint=vram80` for the 70B judge; CPU-only for probing.
- **W&B offline** (`WANDB_MODE=offline`) + a `sync_all.sh` run from a login node — compute nodes lack outbound internet.
- **Job naming**: `<initial>-<stage>-<tag>` (`a-train-convK4`) so `squeue -u $USER` and the shared queue stay readable across three people.

### 4.3 Sharing one allocation across three people

All three submit to the same group allocation, so queue etiquette is a real constraint, not a formality:

- **A owns the training grid.** It is the big, long, array-shaped workload and it goes in first. B and C do not submit training jobs during M1 without telling A.
- **B and C submit short eval/probe jobs** (minutes to an hour). These interleave fine around a long array.
- **Nobody submits an un-dry-run array.** `--array=0-1` with a 100-step cap first, every time (§10).
- Post `squeue` state in the standup doc daily — it is the cheapest way to avoid two people queueing the same 40-job array.

### 4.4 Budget (M1)

| Stage | A100-hours |
|---|---|
| Activation cache (150M tok) | 6 |
| Headline grid: 3 arms × 4 $K$ × 3 seeds | 90 |
| $k$-sweep Pareto points + ablations | 45 |
| Core evals + probing | 25 |
| Autointerp (70B judge) | 40 |
| Clamping pilot | 15 |
| Slack (~30%) | 65 |
| **M1 total** | **≈285** |

M2 adds Gemma (~160 h), full steering (~60 h), non-causal arm (~50 h).

---

## 5. Repo layout

Current repo is a bare `uv` skeleton (`pyproject.toml` with no deps, stub `main.py`, empty `README.md`).

```
src/stsae/
  models/sae.py          # [A] BatchTopK baseline
  models/tsae.py         # [A] T-SAE repro (port from AI4LIFE-GROUP/temporal-saes)
  models/conv_sae.py     # [A] ConvSAE: causal flag, K, M, BatchTopK, AuxK
  models/sparsity.py     # [A] batch_topk, auxk_loss, effective_l0()
  data/windows.py        # [A] Pile -> contiguous 256-token windows
  data/activations.py    # [A] CachedShardLoader (default) | OnTheFlyLoader (M2)
  train/loop.py          # [A] resume-by-default, checkpointing
  eval/core.py           # [B] fve, cos_sim, frac_alive, smoothness, loss_recovered, kl
  eval/probing.py        # [B] k-sparse + logistic probes
  eval/motifs.py         # [B] taxonomy, effective duration, kernel SVD
  eval/autointerp.py     # [C] SAEBench-compatible explain+judge
  eval/steering.py       # [C] Bhalla-protocol intervention
  eval/clamping.py       # [C] dynamic motif clamping + control arms
configs/                 # base.yaml + grid.yaml (array index -> config)
scripts/slurm/*.sbatch   # [A]
tests/fixtures/          # tiny_acts.npz  <-- the contract, see §6.1
analysis/make_tables.py  # [B] results/ -> LaTeX
paper/                   # [C] ACL/ARR template
```

Deps: `torch`, `transformers`, `datasets`, `einops`, `safetensors`, `wandb`, `spacy`, `scikit-learn`, `sae-bench`, `vllm` (judge). **Set `requires-python = ">=3.11"`** — 3.13 (current setting) will fight the ML stack; check what Unity's module system ships and pin to that.

**Reuse, don't rewrite:** port BatchTopK + AuxK from `EleutherAI/sae` or `bartbussmann/BatchTopK`; T-SAE from the authors' repo (they release code, trained SAEs, and interpreted latents). Only `conv_sae.py`, `motifs.py`, and `clamping.py` are genuinely new.

---

## 6. Three-person division of labor

**A = you** · **B** · **C**. All three on Unity (§0). Roles split by pipeline stage, so you touch disjoint files and rarely conflict.

| | Owns | Deliverable |
|---|---|---|
| **A — Models & Training** | `models/`, `data/`, `train/`, `scripts/slurm/`, the training grid | Working `ConvSAE`; the $K{=}1$ gate; the headline runs |
| **B — Evaluation & Analysis** | `eval/core.py`, `eval/probing.py`, `eval/motifs.py`, `analysis/` | Every number and figure in the paper, regenerable by one script |
| **C — Interpretability & Paper** | `eval/autointerp.py`, `eval/steering.py`, `eval/clamping.py`, `paper/` | The clamping result; the 4-page draft |

### 6.1 The two interfaces that make this work — freeze on Day 1

**A writes both on Day 1, before any modelling.** They are what let B and C build at full speed while the cluster is still empty.

1. **`tests/fixtures/tiny_acts.npz`** — 64 windows × 256 tokens × 768 dims of real Pythia-160m layer-8 activations, fp16, ~25 MB, committed to git. B and C develop and unit-test *everything* against this on a laptop, with no GPU and no dependency on A's runs or on their Unity accounts arriving.
2. **`results/<run_id>/` schema** — `config.yaml`, `metrics.json` (flat `{metric: value}`), `dictionary.safetensors` (`W_enc [M,d,K]`, `W_dec [M,K,d]`, `b_enc`, `b_dec`, `seed`, `git_sha`). B's `make_tables.py` reads only this. A commits one hand-written dummy `results/` directory on Day 1 so B can build against the schema before a single run finishes.

**Do not let B or C block on A's runs.** They build against fixtures and the dummy results dir; real numbers are a late substitution.

### 6.2 Shared results directory

All runs write to `/work/pi_<sponsor>/stsae/results/<run_id>/`, group-readable. B and C read it directly — no artifact copying, no syncing, no HF uploads. `analysis/make_tables.py` points at that path and at nothing else. Small artifacts (final dictionaries, `metrics.json`) get copied into the repo under `results/` at freeze time so the paper is reproducible from the git history alone.

### 6.3 Working agreements

- Branch per person (`a/models`, `b/eval`, `c/interp`); PR into `main`; no direct pushes.
- **Daily 15-min standup.** At a 15-day deadline this is the entire coordination budget. One shared doc: what's queued, what's blocked, what landed, current `squeue` state.
- One shared `env.sh` on Unity (module loads + venv activation) that everyone sources. Three divergent environments is a bug source nobody will find at 2am on Oct 11.
- One `CHANGELOG` line per merged PR, so the methods section writes itself.

---

## 7. Timeline — M1 (Sep 27 → Oct 12)

### Days 1–2 (Sep 27–28) — Foundations

| | |
|---|---|
| **A** | **File Unity account requests for B and C (first thing, §0).** Check `/work` group quota. Repo scaffold, deps, `requires-python>=3.11`, `env.sh`. Pile windowing + `CachedShardLoader`. Launch the activation cache job. Generate and commit `tiny_acts.npz` + the dummy `results/` dir. |
| **B** | `eval/core.py` against `tiny_acts.npz`: FVE, cos sim, frac alive, smoothness, loss_recovered, KL. Unit tests. Stub `make_tables.py` against the dummy results. |
| **C** | Read the T-SAE repo; pull their released Pythia-160m SAEs. Set up `paper/` with the ACL template, skeleton sections, and the related-work paragraph (needs none of our results). |

**Gate (end of Day 2):** activation cache is populating; a 100-step training job runs under `sbatch` and writes a schema-valid `results/` dir.

### Days 3–5 (Sep 29–Oct 1) — Correctness

| | |
|---|---|
| **A** | `models/sae.py` (BatchTopK + AuxK) → `models/conv_sae.py` (causal conv, unit-norm kernels). **Run the $K{=}1$ identity test.** Then `models/tsae.py`. |
| **B** | `eval/motifs.py` (taxonomy, τ-entropy, kernel SVD) — testable on random kernels. `eval/probing.py` + MMLU/spaCy label pipeline (CPU jobs). |
| **C** | `eval/clamping.py` against T-SAE's *released* dictionaries — static clamping baseline + the Δppl metric, working before our own Conv-SAE exists. |

**Gate (end of Day 5): the $K{=}1$ test passes.** If not, stop and debug — everything downstream is meaningless otherwise. Slips past Oct 2 → fallback §7.1.

### Days 6–9 (Oct 2–5) — The grid

| | |
|---|---|
| **A** | Dry-run, then launch the full array: 3 arms × $K \in \{1,2,4,8\}$ × matched-$k$ × 3 seeds, 150M tokens, on `gpu-preempt`. Then the $k$-sweep Pareto points. Babysit requeues. |
| **B** | Core evals + probing + motif taxonomy on each run as it lands. First real figures. |
| **C** | Clamping pilot on the first Conv-SAE checkpoint: 5 motifs × 3 control arms. |

**Gate (end of Day 9):** Pareto curve exists; motif taxonomy is not degenerate (§9).

### Days 10–12 (Oct 6–8) — Results lock

| | |
|---|---|
| **A** | Re-run failures; freeze the run set; copy final artifacts into the repo. Autointerp job for B and C. |
| **B** | **Freeze all tables and figures.** (a) FVE vs effective-L0 Pareto, (b) $K$ sweep, (c) motif taxonomy + 2 kernel heatmaps, (d) clamping pilot. |
| **C** | Full draft of Methods + Results. |

**Hard rule: no new experiments after Day 12.** Writing 4 pages in 3 days is the binding constraint, not the science.

### Days 13–15 (Oct 9–11) — Writing

C leads narrative and the final pass; A writes Methods §2 + the reproducibility appendix; B writes the eval protocol and verifies every number against `results/`. **Limitations must state: no non-causal control, Pythia-160m only, single layer, autointerp judge variance.**

### Oct 12 — ARR submit.

### 7.1 Fallback

- **$K{=}1$ gate slips past Oct 2** → drop the clamping pilot and $K{=}8$; submit on metrics + probing + $K$ sweep. Never submit with an unverified $K{=}1$ check — a wrong headline number is worse than a thinner paper.
- **Gate slips past Oct 5** → **skip ARR entirely.** M1 is disposable by design; the workshop paper is the real deliverable, and burning the team on a doomed 4-pager costs it.
- **B and C's Unity accounts slip past Day 4** → A runs their jobs by proxy through Day 6 while escalating to the instructor. This does not scale past Day 6; if accounts still haven't landed, cut the clamping pilot and probing from M1.

---

## 8. M2 — COLING 2027 workshop (~Feb–Mar 2027)

| Window | Work | Lead |
|---|---|---|
| Oct 13 – Nov 15 | **Non-causal Conv-SAE arm** (the control M1 lacks) + Gemma-2-2b at layer 12, autointerp at scale | A |
| Nov 15 – Dec 15 | Full steering eval (30 features) + full Dynamic Motif Clamping (≥30 motifs, all 6 controls, $\alpha$ sweep, success-vs-Δppl Pareto) | C |
| **Dec 23** | **ARR commitment decision** — if M1's meta-reviews are strong, commit to COLING main conf and retarget the workshop paper to the extension | all |
| Jan | Conv+contrastive hybrid; ablations (tied weights, feature- vs param-matched, window length); cross-seed stability; motif catalogue appendix | B |
| Feb | Write 8 pages; Limitations; release code + dictionaries + a Neuronpedia-style motif browser | C |

**Confirm the workshop CFP when posted** — only the main-conference call is up (ARR Oct 12, commitment Dec 23, conference May 9–14, Shanghai). Workshop dates here are ACL-family estimates. **Check the COLING 2027 workshops page monthly from November.**

### Later extensions (name in Future Work)
1. **Variable-duration motifs** — group-sparsity/TV penalty over $\tau$ so each kernel learns its own length instead of a fixed $K$.
2. **Cross-layer temporal crosscoders** — motifs whose $\tau$ axis runs across layers as well as positions.
3. **Motif → attention-head attribution** — the bridge from "interesting dictionary" to "circuit".
4. **Scaling** — Gemma-2-9b / Llama-3-8B; Gemma Scope layer sweep.
5. **Reasoning-chain motifs** — CoT traces; `CORE_IDEA.pdf`'s "conditional reasoning switch" claim is most natural on a reasoning model.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| **Kernels collapse to $K{=}1$ behavior** (all energy at $\tau{=}0$) | The premise dies quietly if we don't look. B's motif taxonomy (§3.4) is the early-warning system — run it on the *first* Conv-SAE checkpoint on Day 6, not Day 12. Mitigations: temporal-energy-spread regularizer, larger $K$ / smaller $M$, init kernels from smoothed random walks. If it still collapses, that is a publishable negative result about where temporal structure does and doesn't live. |
| **B and C have no Unity access** | §0 — file Day 1, escalate Day 4. Days 1–5 of their work is fixture-based and CPU-only by design, which buys exactly the right amount of slack. |
| **Single point of failure: everything is on one cluster** | Accepted deliberately for simplicity. The cost is that a Unity outage near the deadline stops all work. Mitigation is schedule, not infrastructure: the Day-12 freeze exists so an outage in the final 72 h hits only writing. |
| `/work` quota too small for 230 GB | Check Day 1. Cut to 100M tokens rather than negotiate for space mid-sprint. |
| Preemption thrash on `gpu-preempt` | Checkpoint + `--requeue` from the first commit, not retrofitted. Move to the `gpu` partition for anything time-critical after Day 10. |
| Three people, one allocation, one queue | §4.3 conventions; daily `squeue` in standup. |
| L0 comparison disputed | §1.1 — report both L0s and full Pareto curves; pre-empt it in the paper's §3.1. |
| Conv-SAE wins only by having more params | Both param-matched and feature-matched arms, clearly labelled. |
| T-SAE repro fails | Use their released SAEs and say so. Budget 2 days max before switching. |
| Reviewer demands the non-causal control | Unavoidable in a 4-page M1. Name it in Limitations as in-progress. |
| 70B judge unavailable / OOM | Fall back to Llama-3.1-8B-Instruct; report judge identity — autointerp scores are judge-dependent and noisy (the T-SAE authors say so themselves). |

---

## 10. Verification

- **Unit tests** (`pytest`, laptop, no GPU, against `tiny_acts.npz`):
  - causal masking — perturbing $x_{t+1}$ leaves $z_t$ bit-identical (**the test that defines the architecture**);
  - `effective_l0()` vs a brute-force count;
  - conv decoder vs an explicit double-loop reference on a tiny tensor;
  - kernel unit-norm holds after an optimizer step;
  - `make_tables.py` runs against the dummy `results/` dir.
- **$K{=}1$ identity test** — end-to-end, the project's single most important check (§1.3).
- **Smoke run** before any array submission: 1M tokens, $M{=}256$, ~10 min in an interactive `srun`; FVE must exceed 0.5.
- **SLURM dry run**: `--array=0-1` with a 100-step cap, confirm the `results/` dirs are schema-valid, *then* the full array.
- **Checkpoint/resume test**: `scancel` a running job and confirm it resumes from the last checkpoint with matching loss. Do this on Day 2, not the night preemption first bites.
- **Reproducibility**: every figure/table regenerated end-to-end by `analysis/make_tables.py`; seeds, `git_sha`, and versions logged in `metrics.json`; `uv.lock` committed.
