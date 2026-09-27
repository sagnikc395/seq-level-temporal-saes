# PLAN.md — Sequence-Level Temporal Sparse Coding (1D Conv-SAEs)

## Context

**The problem.** Standard SAEs (BatchTopK, Matryoshka) treat every token position as i.i.d., so their dictionary atoms are single vectors in $\mathbb{R}^{d}$ and the features they recover are token-local, noisy, and syntactic. Bhalla & Oesterling et al. (*Temporal Sparse Autoencoders*, ICLR 2026, `papers/2511.05541v2.pdf`) fix this with a **loss-side** change: a temporal contrastive term pushing a designated high-level feature split to activate consistently across adjacent tokens. It works — T-SAEs recover smoother, more semantic features and Pareto-dominate baselines on steering — but the dictionary is still token-local. Temporal structure lives in the *activations*, not in the *atoms*.

**Our claim.** Move the temporal structure into the dictionary itself. A 1D **Conv-SAE** learns $M$ causal kernels $D^{(m)} \in \mathbb{R}^{K \times d}$, each a *temporal motif* — a $K$-step trajectory through the residual stream — with a sparse activation trace $z^{(m)} \in \mathbb{R}^{L-K+1}$ saying when that motif fires. Reconstruction is a causal 1D convolution:

$$\hat{X}_{t,c} = b_{d,c} + \sum_{m=1}^{M}\sum_{\tau=0}^{K-1} z^{(m)}_{t-\tau} D^{(m)}_{\tau,c}, \qquad Z = \mathrm{TopK}\!\left(\mathrm{Conv1D}(X, W_{\mathrm{enc}}) + b_{\mathrm{enc}},\, k\right)$$

Encoder padding is left-only by $K-1$, so a motif firing at $t$ depends only on $\le t$. This gives us something T-SAEs structurally cannot: a feature whose *unrolled trajectory* can be injected into the forward pass — **Dynamic Motif Clamping** — instead of the usual static vector clamp that bleeds semantics across tokens and wrecks fluency.

**Intended outcome.** Two deliverables off one codebase:
- **M1 — ARR short paper (4 pp), deadline Oct 12 2026.** Pythia-160m, the core benchmark, the $K$ sweep, causal-vs-non-causal, and a clamping pilot. Commitment window to COLING 2027 main conf closes Dec 23 2026.
- **M2 — COLING 2027 workshop long paper (8 pp), deadline ~Feb–Mar 2027** (workshop CFPs not yet posted; ACL-family workshops are direct-submission, 8 pp + unlimited refs/appendix, mandatory Limitations section). Adds Gemma-2-2b, full autointerp, steering, and the complete Dynamic Motif Clamping study.

M1 is 15 days out. Everything in Phase 0–2 below is M1-critical; Phase 3+ is M2. If M1 slips, the workshop paper is unharmed — do **not** let M1 cannibalize M2 quality.

---

## 1. The three technical decisions reviewers will attack

Get these right in the code from day one; they are also §Limitations material.

### 1.1 Sparsity accounting (the #1 reviewer objection)

A Conv-SAE trace active at position $t$ contributes to $K$ output tokens. So "$k$ active traces" is **not** comparable to "$k$ active features" in a BatchTopK SAE. Define:

- **Trace-L0** = mean active traces per position = $k$.
- **Effective per-token L0** $= \mathbb{E}_t\big|\{(m,\tau) : z^{(m)}_{t-\tau} \neq 0\}\big| \approx k \cdot K$ (measure it empirically, do not assume).

**Rule: all headline comparisons match effective per-token L0 to the baseline's $k{=}20$.** So for $K{=}4$ train at $k{=}5$; for $K{=}8$ at $k{\approx}2$–3. Report both numbers in every table. Additionally report an FVE-vs-effective-L0 Pareto curve (sweep $k \in \{1,2,5,10,20\}$ per $K$) so the comparison does not hinge on one operating point.

### 1.2 Parameter accounting

Conv-SAE has $2MKd$ params vs $2md$ for a baseline with $m$ features. Match by setting $M = 16384/K$ (so $K{=}4 \Rightarrow M{=}4096$). Also run a **feature-matched** variant ($M{=}16384$, $K\cdot$ the params) as a clearly-labelled ablation — some reviewers want each, and we have the compute for both on Pythia.

### 1.3 $K=1$ must reduce exactly to BatchTopK

A Conv-SAE with $K{=}1$ and $M{=}16384$ is algebraically identical to a BatchTopK SAE. **This is our correctness test**: train it and confirm FVE/L0/alive-fraction land within noise of the reference BatchTopK SAE. If they don't, the bug is in our harness, not in the idea. Write this as a CI-style check before anything else.

---

## 2. Method details to fix up front

| Component | Decision |
|---|---|
| Encoder | `nn.Conv1d(d, M, K)` on left-padded input; BatchTopK over the flattened $(m,t)$ axis within a batch (matches Bussmann et al.), threshold-based at eval |
| Decoder | `nn.ConvTranspose1d(M, d, K)` with matching causal crop; **not** weight-tied (tied convs are awkward; report as ablation) |
| Normalization | Each kernel constrained to unit Frobenius norm $\|D^{(m)}\|_F = 1$, projected after each step + gradient projection (the conv analogue of unit-norm decoder columns) |
| Dead features | AuxK auxiliary loss (Gao et al. 2024), $k_{\mathrm{aux}}{=}512$, coefficient $1/32$; a trace is "dead" if inactive for 10M tokens |
| Input norm | Scale activations so $\mathbb{E}\|x\|_2 = \sqrt{d}$; subtract decoder bias $b_d$ from input pre-encode |
| Windows | $L = 256$ tokens, contiguous, sampled from Pile documents; first $K-1$ positions masked out of the loss (no valid left context) |
| Optimizer | Adam, lr $\in\{1,3\}\times10^{-4}$ (sweep), cosine decay, 5% warmup, bf16 autocast with fp32 master weights |
| Tokens | 300M for Pythia-160m, 200M for Gemma-2-2b (T-SAE-comparable) |

**Four arms** (from `CORE_IDEA.pdf` §4), each at matched effective L0:
1. **BatchTopK SAE** — reference, retrain ourselves for identical data/seeds.
2. **T-SAE** — reproduce from `github.com/AI4LIFE-GROUP/temporal-saes`, 20/80 split, $\alpha{=}1.0$. **Reproducing their Table 1 numbers is Phase 1's gate.**
3. **Causal Conv-SAE** — ours.
4. **Non-causal Conv-SAE** — symmetric padding; isolates *temporal context in general* from *autoregressively-valid temporal context*.

Plus **Conv + temporal-contrastive** (stack our kernels on their loss) — the "are these complementary or redundant?" arm. Cheap, and it is the honest experiment.

---

## 3. Evaluation

### 3.1 Replication of the T-SAE paper's own metrics (Table 1 analogue)
FVE, cosine similarity, fraction alive, smoothness $\Delta_s$ (their Lipschitz-style measure — for Conv-SAEs compute it on the *reconstructed per-token feature attribution* so it is defined for both architectures), autointerp score.

### 3.2 Metrics they omit that we should add (cheap, high reviewer value)
- **Loss recovered / KL divergence** under reconstruction-patching at the SAE's layer. The T-SAE paper reports no downstream-loss metric; this is the standard SAE health check and a genuine contribution of our eval.
- **Cross-seed feature stability**: mean max cosine similarity between dictionaries from 3 seeds (Paulo & Belrose 2025). Motif kernels should be *more* stable if they capture real structure.

### 3.3 Probing (their §4.2)
k-sparse probing (Kantamneni et al., $k \in \{1,5,10,20,\text{dense}\}$) on MMLU with semantic (subject), contextual (question ID), and syntactic (spaCy POS) labels; Wikipedia + FineFineWeb as secondary. For Conv-SAEs, a "feature" at token $t$ is the set of contributions $z^{(m)}_{t-\tau}D^{(m)}_{\tau}$ — probe on the trace activations aligned to their firing position.

### 3.4 Conv-specific analyses (our novelty; no baseline analogue)
- **Motif taxonomy**: cluster kernels by their energy profile $\|D^{(m)}_\tau\|_2$ over $\tau$ → onset / sustained / offset / oscillatory / ramp. Report the histogram per $K$. A dictionary that is >90% "onset-only" means the temporal capacity is unused — an honest negative we must be prepared to report.
- **Effective duration**: $\tau$-entropy of the energy profile; participation ratio of the kernel's singular values (is a motif a rank-1 direction rotating in time, or genuinely multi-directional?).
- **$K$ sweep**: $K \in \{1,2,4,8,16\}$. The headline question — *does sequence-level structure emerge at a particular temporal scale?* — is answered by where FVE-per-effective-L0 and autointerp peak.

### 3.5 Steering (M2)
Bhalla et al. (2411.04430) intervention protocol, 30 features, success-vs-coherence Pareto plot, Llama-3.3-70B judge with manual verification of ~50 samples. Baselines: BatchTopK, Matryoshka, T-SAE high-level split.

### 3.6 Dynamic Motif Clamping (M2, the paper's punchline)
Inject $x_{T+\tau} \leftarrow x_{T+\tau} + \alpha D^{(m^*)}_\tau$ for $\tau \in \{0,\dots,K-1\}$ during generation.

**Controls — each isolates one thing:**
| Arm | Isolates |
|---|---|
| Full kernel trajectory | the method |
| $\tau{=}0$ slice held constant for $K$ steps | is the *shape* over time doing work, or just the direction? |
| Time-averaged kernel $\bar{D}^{(m^*)}$ | same, mean-field version |
| Shuffled $\tau$ ordering | is the *ordering* doing work? |
| Random kernel, matched norm | is any of it semantic? |
| Static T-SAE / BatchTopK feature clamp | vs. prior art |

**Metrics:** steering success (judge), coherence (judge), and **perplexity degradation on non-targeted tokens** — the specific claim from `CORE_IDEA.pdf` is that multi-token clamping steers *without* the fluency collapse of static clamping, so plot success-vs-Δppl and show we sit up-and-left of static clamping. Sweep $\alpha$ to show the "forgiving" behavior T-SAEs exhibit is stronger for motifs.

---

## 4. Compute plan — Unity (SLURM)

### 4.1 Activation caching (the main engineering risk)

Standard SAE pipelines shuffle activations at the *token* level. **We cannot** — convolution needs contiguous sequences. Design:

- Shard unit = one $(B, L, d)$ block of **whole 256-token windows**, bf16, written as `safetensors`/`np.memmap` to Unity `/work` or `/scratch` (not `/home` — quota).
- Shuffle at the **window** level across shards, plus a shuffle buffer of ~4096 windows in the dataloader. Document that within-window order is preserved by necessity.
- Sizes: Pythia-160m, $d{=}768$, 300M tokens, bf16 ≈ **460 GB**. Gemma-2-2b, $d{=}2304$, 200M tokens ≈ **920 GB**.
- **Decision:** cache Pythia (reused across ~40 training runs — caching pays for itself immediately). For Gemma, **generate activations on the fly** with the model resident on the same GPU (only ~8 runs; 920 GB of scratch I/O is worse than recomputing). Build the dataloader with both backends behind one interface from the start.
- Check `/work` quota on Unity *before* Phase 0 finishes; if under ~500 GB, cut Pythia to 150M tokens.

### 4.2 Job structure

```
scripts/slurm/
  00_cache_acts.sbatch      # array over shard ranges, gpu:1, 4h, cpu-heavy writes
  10_train_sae.sbatch       # array job = one config per task ID, reads configs/grid.yaml
  20_eval_core.sbatch       # FVE/L0/smoothness/KL — cheap, cpu+1gpu
  30_probe.sbatch           # k-sparse probing, cpu-only array over (dataset,label)
  40_autointerp.sbatch      # Llama-3.3-70B judge, gpu:2 (80GB) or vLLM server job
  50_steer_clamp.sbatch     # generation + judge
```

- Request: `--gres=gpu:a100:1` (Pythia + most evals), `--gres=gpu:a100:1 --mem=128G` for Gemma on-the-fly, `--gres=gpu:2` 80GB for the 70B judge (or quantized / one shared vLLM server job the eval jobs hit over the network).
- **Preemption safety**: Unity preempt partitions kill jobs. Checkpoint every 2000 steps to `/work/ckpt/$SLURM_JOB_ID`, `#SBATCH --requeue`, and make the training entrypoint resume-by-default from the newest checkpoint. Non-negotiable — a 300M-token run is ~6–10 h.
- **W&B offline** (`WANDB_MODE=offline`) + a `sync_all.sh`; Unity compute nodes generally lack outbound internet.
- Every run writes `results/<run_id>/{config.yaml,metrics.json,dictionary.safetensors}`. All tables in the paper are generated by one script from `results/` — never hand-copied.

### 4.3 Rough budget
| Stage | GPU-hours |
|---|---|
| Pythia activation cache | 8 |
| Pythia training (≈40 runs × 6 h) | 240 |
| Gemma training (≈8 runs × 20 h, on-the-fly) | 160 |
| Core + probing evals | 60 |
| Autointerp (70B judge) | 80 |
| Steering + clamping | 60 |
| Slack (30%) | 180 |
| **Total** | **≈790 A100-hours** |

---

## 5. Repo layout

Current repo is a bare `uv` skeleton (`pyproject.toml` with no deps, stub `main.py`, empty `README.md`). Build out:

```
src/stsae/
  models/sae.py          # BatchTopK baseline (reference impl)
  models/tsae.py         # T-SAE reproduction (port from AI4LIFE-GROUP/temporal-saes)
  models/conv_sae.py     # ConvSAE: causal/non-causal flag, K, M, BatchTopK, AuxK
  models/sparsity.py     # batch_topk, auxk_loss, effective_l0()  <-- shared, tested
  data/activations.py    # CachedShardLoader | OnTheFlyLoader, one interface
  data/windows.py        # Pile -> contiguous 256-token windows
  train/loop.py          # resume-by-default, checkpointing, offline wandb
  eval/core.py           # fve, cos_sim, frac_alive, smoothness, loss_recovered, kl
  eval/probing.py        # k-sparse + logistic probes
  eval/autointerp.py     # SAEBench-compatible explain+judge
  eval/motifs.py         # taxonomy, effective duration, kernel SVD
  eval/steering.py       # Bhalla-protocol intervention
  eval/clamping.py       # dynamic motif clamping + all 6 control arms
configs/                 # base.yaml + grid.yaml (SLURM array -> config)
scripts/slurm/*.sbatch
analysis/make_tables.py  # results/ -> LaTeX
paper/                   # ARR/ACL template
```

Add deps to `pyproject.toml`: `torch`, `transformers`, `datasets`, `einops`, `safetensors`, `wandb`, `spacy`, `scikit-learn`, `vllm` (judge), `sae-bench`. Pin `requires-python = ">=3.11"` — 3.13 will fight you on the ML stack; check what Unity's module system ships.

**Reuse, don't rewrite:** port BatchTopK + AuxK from `EleutherAI/sae` or `bartbussmann/BatchTopK`, and T-SAE from the authors' repo (they release code, trained SAEs, and interpreted latents). Only `conv_sae.py`, `motifs.py`, and `clamping.py` are genuinely new code.

---

## 6. Timeline

### M1 — ARR short paper, Oct 12 2026 (15 days)

| Days | Work | Gate |
|---|---|---|
| **Sep 27–29 (Phase 0)** | Unity env + quota check; repo scaffold; Pile windowing; activation cache for Pythia-160m L8 (150M tokens to start) | Cache readable, throughput measured |
| **Sep 29–Oct 1 (Phase 1)** | BatchTopK baseline reproduces published FVE≈0.95; **Conv-SAE at $K{=}1$ matches it within noise**; T-SAE repro | The $K{=}1$ identity test passes. *Do not proceed otherwise.* |
| **Oct 1–5 (Phase 2)** | Launch full Pythia grid: 4 arms × $K \in \{1,2,4,8,16\}$ × matched-L0 × 3 seeds. Core evals + probing + motif taxonomy as runs land | Pareto curve exists; motif taxonomy is not degenerate |
| **Oct 6–8** | Clamping pilot: 5 motifs, 3 control arms, qualitative + Δppl. Gemma cache/loader started in parallel | One convincing clamping figure |
| **Oct 8–11** | Write 4 pages. Figures: (a) FVE vs effective-L0 Pareto, (b) $K$ sweep, (c) motif taxonomy + 2 example kernel heatmaps, (d) clamping pilot | — |
| **Oct 12** | ARR submit | — |

**M1 fallback:** if Phase 1's gate slips past Oct 2, submit ARR on the observational result only (metrics + probing + $K$ sweep, no clamping) and move everything else to M2. Do not submit a 4-pager with an unverified $K{=}1$ check.

### M2 — COLING 2027 workshop, ~Feb–Mar 2027

| Window | Work |
|---|---|
| Oct 13 – Nov 15 | Gemma-2-2b: full grid at layer 12, 200M tokens. Autointerp at scale (both models). Cross-seed stability. |
| Nov 15 – Dec 15 | Full steering eval (30 features, 4 arms). Full Dynamic Motif Clamping: ≥30 motifs, all 6 controls, $\alpha$ sweep, success-vs-Δppl Pareto. |
| Dec 23 | ARR commitment decision for COLING main conf (if M1 meta-reviews are strong, commit there instead and retarget the workshop paper to the extension). |
| Jan | Conv+contrastive hybrid arm; ablations (tied weights, feature-matched vs param-matched, window length); qualitative motif catalogue for the appendix. |
| Feb | Write 8 pages. Mandatory Limitations section. Release code + trained dictionaries + a Neuronpedia-style motif browser. |
| ~Feb–Mar | Submit (confirm the actual workshop CFP when posted; COLING 2027 is May 9–14, Shanghai). |

**Monitor the COLING 2027 workshop CFP page monthly from November** — dates below are estimates from the ACL-family norm, not published.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| **Kernels collapse to $K{=}1$ behavior** (all energy at $\tau{=}0$) | This is a *result*, not a failure — report the taxonomy honestly. Mitigations to try first: temporal-energy-spread regularizer, larger $K$ with smaller $M$, initializing kernels from smoothed random walks. |
| L0 comparison disputed | §1.1 — report both trace-L0 and effective-L0, plus full Pareto curves. Pre-empt it in the paper's §3.1. |
| Conv-SAE just wins by having more parameters | Both param-matched and feature-matched arms, clearly labelled. |
| T-SAE repro fails | Authors release trained SAEs — use theirs as the baseline and say so. Budget 2 days max on repro before switching. |
| Unity preemption / queue | Checkpoint+requeue from day one; submit the grid as one array job early, not serially. |
| 70B judge unavailable | Fall back to Llama-3.1-8B-Instruct or an API judge on a login node; report judge identity — autointerp scores are judge-dependent and noisy (the T-SAE authors say so in their own footnote). |
| ARR deadline slips | M1 is explicitly disposable; M2 is the real paper. |

---

## 8. Scope for later extension (name these in the paper's Future Work)

1. **Variable-duration motifs** — group-sparsity/total-variation penalty over $\tau$ so each kernel learns its own effective length instead of a fixed $K$.
2. **Cross-layer temporal crosscoders** — motifs whose $\tau$ axis runs across *layers* as well as positions; connects to the transcoder/circuit line of work.
3. **Motif → attention-head attribution** — which heads move information along a motif's trajectory? This is the bridge from "interesting dictionary" to "circuit".
4. **Scaling** — Gemma-2-9b / Llama-3-8B, and the Gemma Scope layer sweep.
5. **Reasoning-chain motifs** — run on CoT traces; the claim in `CORE_IDEA.pdf` about "forcing a conditional reasoning switch" is most natural on a reasoning model, and is a strong standalone follow-up.
6. **Conv + temporal contrastive** — if the hybrid arm beats both, that is a follow-up paper on its own.

---

## 9. Verification

- **Unit tests** (`pytest`): causal masking (perturbing $x_{t+1}$ must leave $z_t$ bit-identical); `effective_l0()` against a brute-force count; conv decoder vs an explicit double-loop reference on a tiny tensor; kernel unit-norm constraint holds after an optimizer step.
- **The $K{=}1$ identity test** as an end-to-end integration test (§1.3) — the single most important check in the project.
- **Smoke run**: 1M tokens, $M{=}256$, on a login-node GPU or a 15-min interactive `srun`; FVE must exceed 0.5 before any array job is submitted.
- **SLURM dry run**: submit the array with `--array=0-1` and a 100-step cap before the full grid.
- **Reproducibility**: every figure/table regenerated end-to-end by `analysis/make_tables.py` from `results/`; seeds fixed and logged; `uv.lock` committed.
