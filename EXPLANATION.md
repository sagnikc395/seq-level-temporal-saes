# EXPLANATION.md

A walkthrough of this repository as it stands today: what the project is
claiming, how the three stages fit together, and what every file in the tree
does. `PLAN.md` is the authoritative design document and `TICKETS.md` is the
index of open work — this file sits between them and the code, so a new reader
can open any file and know why it exists.

Status note up front (2026-12-13): all three stages are implemented. What
differs is what has been **run**. Stage 1 has measured numbers and reports H1
inconclusive against its own registered bar. Stage 2 is built and tested but
never scored — there is no behavior dataset of real records, so
`results/stage2/` is empty. Stage 3 has 57 trained runs plus a 113-dictionary
exploratory pilot, and H4 came out **negative**: the Conv-SAE reconstructs
worse than the matched baseline. Section 6 lists what the design documents
describe and the code still does not do; `WHERE_WE_ARE.md` §3 is the
per-experiment status.

---

## 1. The idea, in one page

Almost every activation-steering method picks one token position, adds one
direction to the residual stream there, and hopes the behavior changes. Many
behaviors are not like that: writing a multi-token entity, closing a quote you
opened four tokens ago, or setting up a rhyme is something the model does
*across* several positions. The project's bet is that the relevant information
is spread over a short window of positions, and that interventions should be
shaped like that too.

The bet is not assumed. It is split into three stages, each with its own
hypothesis and its own falsifiable measurement:

| Stage | Question | Hypothesis | Directory |
|---|---|---|---|
| 1 — measurement | Is the information really spread out? | H1 | `src/stsae/measure/` |
| 2 — intervention | Does a per-position direction beat one repeated direction? | H2, H3 | `src/stsae/steer/` |
| 3 — discovery | Can we find the same structure with no labels? | H4 | `models/`, `data/`, `train/`, `eval/` |

### Stage 1 — the information gap

For residual stream `x_t`, a target `y_t`, a window length `K`, and `A(·)` the
held-out accuracy of a linear probe:

```
Δ_K(y) = A(probe over x_{t-K+1 .. t})  −  max_τ A(probe over x_{t-τ})
```

A window probe sees `K×` more input than a single-position probe, so it will
look better even if nothing is spread out. That is why the gap is always
reported against a **matched control probe**: the best single position plus
`K−1` positions sampled from an *unrelated* document. The control is part of
the definition of Δ_K, not an extra robustness check.

A positive gap is a claim about a *computationally bounded* reader — attention
may already have copied everything into `x_t`, so this is epiplexity, not
Shannon information.

Stage 1 also has unlabelled versions of the same question, so a null result in
one place can be cross-checked in another:

- **lag lift** `C_ij(τ) = P(f_j(t+τ)>0 | f_i(t)>0) / P(f_j>0)` over a
  token-level BatchTopK SAE, with a τ-shuffled null — looks for ordered feature
  pairs at a fixed lag.
- **context correction**, replicating the Persistent-SAE experiment. Their
  diagonal variant lets a past code write only along its own direction, so it
  measures *persistence*; the variant here uses high-lift pairs `i ≠ j` at the
  same weight count, so it measures *ordered change*.
- **epiplexity go/no-go**: the area under a training-loss curve above its final
  loss, for small Conv-SAEs trained on natural vs. token-shuffled order. The
  difference estimates how much structure a bounded learner gets purely from
  token order. A difference near zero is the pre-committed reason not to spend
  compute on Stage 3.

The distinction that motivates the whole project: T-SAEs and Persistent SAEs
model features that *stay* active. Neither models direction `A`, then a
*different* direction `B` a fixed number of tokens later.

### Stage 2 — eight arms at one norm budget

For each behavior with a gap, perturb positions `T … T+K-1` during generation.
Eight arms, every one rescaled to the same total Frobenius norm `α`:

1. one difference-in-means direction `v` at `T`
2. the same `v` at all `K` positions
3. the window direction `W = (w_0 … w_{K-1})`, `w_τ` added at `T+τ`
4. the first slice of `W` only
5. the later slices of `W` only
6. T-SAE / Persistent-SAE feature directions
7. a Conv-SAE kernel from Stage 3
8. prompting

Graded by an AxBench-style judge on concept success and fluency, sweeping `α`
and reporting the **area under each arm's success–coherence curve** — never a
single operating point, because a single point is a judge-threshold artifact.

**H3** asks whether arms 3–5 are really a multi-position object. Inject slice 0
only, then measure

```
R_τ = cos(x_steer[T+τ] − x_clean[T+τ], w_τ)
```

If `R_τ` is high for τ>0, the window effect is just the first position spreading
through attention. If it is low, the later slices are a separate causal object
and worth intervening on directly.

### Stage 3 — the causal Conv-SAE

A dictionary atom stops being a vector and becomes a **temporal motif**
`D^(m) ∈ R^{K×d}`: a K-step trajectory through the residual stream, with a
sparse trace `z^(m) ∈ R^L` saying *when* that motif fires.

```
x̂_s = b_dec + Σ_m Σ_{τ<K} z^(m)_{s−τ} · D^(m)_τ
```

The encoder reads the last `K` positions (left-padded by `K−1`, so a code at
`s` depends only on `x_{≤s}`); the decoder writes the motif *forward* from the
firing position, which is why `pad_left = K−1` but `dec_offset = 0`. Codes are
computed at every position (stride 1), so one kernel explains a pattern
wherever it starts, and the code marks where.

At `K=1` the whole thing collapses to an ordinary BatchTopK SAE. That is the
central correctness gate (§5).

Four accounting choices keep the comparison against a token-level SAE honest:

1. **Learned scale.** Kernels stay at unit Frobenius norm; the model learns
   each code's strength, so overlapping clips sum to the right scale.
2. **Burn-in exclusion.** `x̂_s` depends on `x_{s−2K+2 .. s}`, which are all
   real only when `s ≥ 2K−2`. So every model at every `K ≤ K_max` — including
   `K=1` — is trained and evaluated on the same position set
   `G = {s : 14 ≤ s ≤ 254}` with `B = 2·K_max − 2 = 14`, `|G| = 241`. Burn-in
   positions still go through the encoder and compete for sparsity, but are out
   of the loss and out of every metric.
3. **Fixed sparsity budget.** Writes at position `s` are
   `n_s = Σ_m Σ_{τ<K} 1[z^(m)_{s−τ} ≠ 0]`, which averages `K·k̄`. To match a
   `k=20` baseline, set `k̄ = 20/K` and *measure* that the mean of `n_s` over
   `G` lands within ±10% of 20. Overlap must not buy capacity.
4. **Cost of overlap.** Explaining one event with two clips costs twice the
   sparsity budget, which discourages redundant overlap on its own.

Positions: a window is `L = 256` residual-stream vectors. Position 0 is the
attention sink (norm ~10× the rest) and is dropped, so with a fixed activation
scale `c`, SAE index `s` is original position `p = s+1` and `N = 255`.

Three sparsity numbers are reported, and never substituted for one another:

- `trace_l0` — active traces per position (≈ `k`)
- `effective_l0` — `(m, τ)` pairs writing to an output position (≈ `k·K`)
- mean write count `n_s` over `G` — the ±10% check

---

## 2. Data flow

```
Pile (streaming)
   │  data/windows.py          pack documents into contiguous 256-token windows
   ▼
activation shards on cluster scratch
   │  cache_acts.py / data/activations.py      Pythia-160M layer 8, bf16
   ▼
training
   │  train/loop.py  +  models/{sae,tsae,conv_sae}.py
   ▼
results/<run_id>/     config.yaml · metrics.json · dictionary.safetensors · ckpt/
   │  evaluate.py  →  eval/core.py (health) + eval/motifs.py (temporal use)
   ▼
analysis/make_tables.py   →   LaTeX tables + pareto.csv
```

Stages 1 and 2 read the same activation shards, plus `data/behaviors/*.jsonl`.

On the cluster that pipeline is submitted as one dependency chain
(`scripts/slurm/pipeline.sh`): cache → check → smoke → grid → eval → tables.
The smoke job exits non-zero below FVE 0.5 and the grid waits on it with
`afterok`, so the standing gate is enforced by slurm rather than by whoever
remembers to read the log.

Two invariants hold throughout:

- **Windows, not tokens.** Convolution needs contiguous sequences, so shuffling
  happens at the *window* level everywhere. Within-window order is preserved by
  necessity, and the paper has to say so. The one exception is the deliberate
  `shuffle_tokens` flag, which shuffles *within* a window and exists only for
  the epiplexity comparison.
- **One `[B, M, L]` activation convention** for all three arms, and one
  `SAEOutput` dataclass. That is what lets `models/sparsity.py` serve a dense
  SAE (the `L=1`-style special case) and a Conv-SAE from the same code.

---

## 3. Repo structure, file by file

### Top level

| File | What it is |
|---|---|
| `README.md` | The runbook: laptop setup, cluster setup, the three gates, the accounting rules, the frozen results schema. |
| `PLAN.md` | The authoritative design document. Code comments cite its section numbers (`PLAN.md 3.3`, …). Check here before changing a design decision. |
| `TICKETS.md` | Every open piece of work as a GitHub issue, with owner and hypothesis. 39 tickets across Stage 0 (contracts), Stages 1–3, and the writeup. |
| `CLAUDE.md` | Working notes for Claude Code: architecture summary, the standing gates, the conventions that will bite. |
| `EXPLANATION.md` | This file. |
| `pyproject.toml` | Package `stsae`, src-layout, Python 3.11–3.12. Core deps are torch / numpy / pyyaml / einops / safetensors / tqdm. Optional extras keep the laptop install small: `cluster` (transformers, datasets, wandb), `eval` (sklearn, spacy, pandas), `judge` (vllm), `dev` (pytest). |
| `uv.lock` | Committed lockfile — part of the reproducibility claim. |
| `.python-version`, `.gitignore` | `data/behaviors/*.jsonl` is ignored except `example_handwritten.jsonl`. |
| `proposal/690SProjectProposal.pdf` | The submitted proposal. |
| `papers/` | Reference PDFs (`CORE_IDEA.pdf`, `2511.05541v2.pdf`). |

### `configs/`

| File | What it is |
|---|---|
| `base.yaml` | Every tunable in one flat place: arm, seed, window length, the `accounting` block (`budget_atoms: 16384`, `effective_l0_target: 20`), the `model` block (one block configures all three arms, since `build_model` drops keys an arm doesn't use), `data`, `train`, `wandb`. The sentinel strings `param_matched` / `feature_matched` / `matched` are resolved by `train/config.py`. |
| `grid.yaml` | SLURM array index → config row, **append-only**. Three blocks expanding to 36 rows: `0–5` token-local baselines (batchtopk and tsae × 3 seeds), `6–20` the headline Conv-SAE sweep (`K ∈ {1,2,4,6,8}` × 3 seeds), `21–35` the k-sweep for the FVE-vs-effective-L0 Pareto curve. The feature-matched and tied-weight ablations were cut at #4. `runs: []` at the bottom is where new rows go. The index is a contract with jobs already in the queue, so reordering is never allowed. |

### `src/stsae/models/` — the shared SAE stack (implemented)

| File | What it does |
|---|---|
| `__init__.py` | The `ARMS` registry (`batchtopk` / `tsae` / `conv`) and `build_model(arm, d_model, **kwargs)`, which filters kwargs against the arm's dataclass fields. That filtering is what lets one flat YAML block configure every arm. |
| `conv_sae.py` | The contribution. `ConvSAEConfig` (the `M = budget // K` rule itself lives in `train/config.py:resolve_derived`), the shared `SAEOutput` dataclass, and `ConvSAE`. Encoder is a `conv1d` over `[B, d, L]` with `pad_left = K−1`; decoder is a `conv_transpose1d` cropped at offset 0, because a motif writes forward. `_init_weights` builds smoothed random walks along τ so kernels start with a reason to use their temporal extent instead of collapsing to τ=0. `normalize_decoder_` projects kernels back to unit Frobenius norm; `project_decoder_grad_` first removes the gradient component parallel to each kernel, so Adam doesn't spend its step budget on a norm that is about to be discarded. `kernels()` exports `[M, K, d]`, the form clamping and the taxonomy consume. |
| `sae.py` | The BatchTopK baseline, deliberately written as an independent dense autoencoder rather than a wrapper over `ConvSAE`. A shared code path would make the K=1 identity gate vacuous. Asserts `kernel_width == 1`, but carries the field so eval code stays architecture-agnostic; `kernels()` returns `[M, 1, d]`. |
| `tsae.py` | A reimplementation of T-SAE (Bhalla & Oesterling et al.) as a `BatchTopKSAE` subclass: same token-local dictionary plus an InfoNCE temporal-contrastive term on the first `hi_frac` of atoms, with adjacent positions as positives. Its docstring carries the honest caveat — this is a reimplementation, and before it counts as a repro it must be diffed against the authors' release and checked against their released Pythia-160m numbers. Budget 2 days, then fall back to their checkpoints and say so. |
| `sparsity.py` | The primitives all three arms share, all on `[B, M, L]`: `batch_topk` (keep the `k·B·L` largest positive pre-activations, pooled over the batch — so individual positions may use more or fewer than `k` while the batch mean is exactly `k`), `threshold_acts` (the eval-time global-θ path, no batch coupling), `estimate_threshold` (feeds the EMA), `effective_l0` (via a `conv1d` with a ones kernel — the honest `(m, τ)` count), `trace_l0`, and `auxk_loss` (Gao et al.: let dead atoms explain the residual). |

### `src/stsae/data/` — windows and activation shards (implemented)

| File | What it does |
|---|---|
| `windows.py` | Pile → contiguous `L`-token windows. `pack_windows` concatenates EOS-separated documents and emits only full windows; `stream_windows` wraps a streaming HF dataset plus tokenizer. The window is the unit of everything downstream; a window never spans a shard boundary. |
| `activations.py` | The biggest data file. `CacheMeta` (window length, `d_model`, shard count, the dataset/model provenance pinned to commit shas, and the fixed scale `c` chosen so `E‖x‖₂ = √d`, measured over `p ≥ 1` since the sink is dropped first) and its on-disk `meta.json`. `cache_activations` runs the LM over windows and writes bf16 safetensors shards; `shard_range` lets a SLURM array split the work, and only task 0 writes `meta.json`. One `XConvention` applies `x_s = c·h_{s+1}` for all of them and checks the sink drop against the scale on the first batch (#25). Then three loaders behind one interface: `CachedShardLoader` (cluster — infinite iterator, shuffled at the *window* level, with a shuffle buffer), `OnTheFlyLoader` (recompute instead of paying ~920 GB of scratch I/O, for the Gemma stretch), and `TensorLoader` (laptop/CI, over the fixture, at the committed `FIXTURE_SCALE_C`). `build_loader(cfg)` dispatches on `cfg.data.kind`. `check_provenance` is the #45 half of the cache gate (every provenance field present, both revisions commit shas, both re-resolving to themselves on the Hub) and `assert_provenance_matches` refuses, at load, a cache whose revisions differ from the ones `data.pin.*` names. |
| `behaviors.py` | **Stub (#2).** The frozen behavior-record schema `{text, token_ids, span, label, behavior, doc_id}` — the Stage 1 → Stage 2 contract. `REQUIRED_FIELDS` is defined; `write_jsonl` / `read_jsonl` / `validate` raise. |
| `../../data/behaviors/README.md` | Documents the record format and points at the builders in `measure/behaviors/`. Generated `.jsonl` is gitignored; `example_handwritten.jsonl` is meant to be committed so both stages can work before any pipeline exists (see §6 — it is not there yet). |

### `src/stsae/train/` — config resolution and the loop (implemented)

| File | What it does |
|---|---|
| `__main__.py` | `python -m stsae.train --config … [--grid … --index N] --results … --set k=v`. `--index` falls back to `$SLURM_ARRAY_TASK_ID`. Resume is the default; `--no-resume` is the opt-out. |
| `config.py` | Deep merge, dotted-path `--set` overrides with YAML coercion, and `expand_grid` (cartesian `sweep` blocks then explicit `runs`, in a fixed order — that order is the SLURM contract). `resolve_derived` is where the accounting rules live: `n_atoms: param_matched → 16384 // K`, `feature_matched → 16384`, `k: matched → round(20 / K)`. `run_id` builds the directory name (`conv-K4-M4096-k5-s0`, with `noncausal` and a `tag` inserted when present). |
| `loop.py` | Training. Cosine LR with warmup; Adam at `eps=6.25e-10`; the fixed ordering of `backward → project_decoder_grad_ → clip → opt.step → normalize_decoder_` around each step. Checkpoints are written atomically (`.tmp` then rename) and pruned to the last two; `latest_checkpoint` plus a checkpoint dir keyed by array job id is what makes `--requeue` on `gpu-preempt` resume rather than restart. `save_dictionary` writes the frozen `dictionary.safetensors` schema; the final `metrics.json` carries seed, `git_sha` and torch version. wandb is initialised offline. |

### `src/stsae/eval/` — Stage 3 metrics (implemented)

| File | What it does |
|---|---|
| `core.py` | `load_run` rebuilds a trained model from a schema-valid results dir (and is the only reader of that schema besides `make_tables.py`). Then: `fve`, `cos_sim`, `frac_alive`; `per_token_attribution`, which turns `[B, M, L]` traces into per-token contribution magnitudes `‖Σ_τ z[m,t−τ] D[m,τ]‖` — the object that makes `smoothness` (Δ_s, adjacent-token cosine) comparable across architectures instead of favouring whichever one you define it on; `loss_recovered`, which patches the reconstruction into the residual stream via a forward hook and reports `ce_clean` / `ce_recon` / `ce_zero`, the recovered ratio, and KL (the T-SAE paper reports no downstream metric, so this pre-empts the obvious reviewer question); `dictionary_stability`, mean max cosine between two dictionaries' flattened motifs; `evaluate`, the architecture-agnostic driver; and `write_metrics`, which merges into the flat `metrics.json`. `_resolve_block` locates transformer blocks across GPT-NeoX / Llama / GPT-2 naming, and is reused by `steer/clamping.py`. |
| `motifs.py` | The Conv-specific novelty and the early-warning system for the project's main risk. `energy_profile` (‖D_τ‖ normalised over τ), `tau_entropy`, `effective_duration` (`exp(H)`, in `[1, K]`), `participation_ratio` (from singular values: ≈1 means one fading direction, >1 means genuinely multi-directional), `classify` into `onset / offset / sustained / ramp / oscillatory` (with a deadband so float noise on a flat tail doesn't read as oscillation), and `taxonomy`, which emits flat keys straight into `metrics.json` — including `collapsed_to_K1`, true when >90% of kernels are `onset`. Run this on the **first** checkpoint of a new configuration, not the last. |

### `src/stsae/` — entry points

| File | What it does |
|---|---|
| `__init__.py` | Version string. |
| `cache_acts.py` | `python -m stsae.cache_acts`. Computes the shard range for this array task and calls `cache_activations`. Every task re-streams the corpus from the same seed, so shard `i` holds the same windows no matter which task writes it. |
| `evaluate.py` | `python -m stsae.evaluate`. Walks `results/`, rebuilds each run, runs core metrics + motif taxonomy (+ optional downstream loss metrics, which need the LM and are wrapped in try/except so a missing cluster dep doesn't lose the rest), merges into `metrics.json`, then computes cross-seed dictionary stability once per `(arm, K, M, k)` family and writes it back to every member. |

### `src/stsae/measure/` — Stage 1, Deepesh (implemented, measured)

Each module's docstring states its contract and its issue number, so the file
and the ticket agree without either owner reading the other's code. The table
below is the contract each module was written against; the measured results
are in `results/stage1/` and `docs/stage1_evidence/`.

| File | Ticket | Contract |
|---|---|---|
| `__init__.py` | — | States the stage's question and that the modules are stubs. |
| `probes.py` | #11 | `train_single`, `train_window` (`K ∈ {2,4,6,8}`), `train_control` — the matched control is part of the definition, not an extra. |
| `gap.py` | #12 | `information_gap` with bootstrap CIs over documents, and `layer_sweep`. |
| `lag_lift.py` | #14 | `lag_lift` `C_ij(τ)` for `τ ≤ 8`, `high_lift_pairs`, `shuffled_null`. |
| `context_correction.py` | #15 | `correct_diagonal` (persistence) vs `correct_pairs` (ordered change) at a matched weight count. |
| `epiplexity.py` | #16 | `loss_curve_area` and `order_comparison` — Stage 3's pre-committed go/no-go. |
| `behaviors/entities.py` | #7 | Multi-token entities being written. |
| `behaviors/structural.py` | #8 | Open quote / bracket / announced list, with a synthetic and a mined split. |
| `behaviors/langswitch.py` | #9 | The position where the text switches language. |
| `behaviors/axbench_control.py` | #10 | AxBench concepts — the arm where a null is *expected*, which is what makes a null credible elsewhere. |

### `src/stsae/steer/` — Stage 2, Harish (implemented, never scored)

| File | Ticket | Contract |
|---|---|---|
| `__init__.py` | — | An arm is a `[K, d]` schedule added to the residual stream at `T … T+K−1`; the arms differ only in that schedule, and every schedule is rescaled to the same Frobenius norm *at the registry boundary*. |
| `inject.py` | #17 | Injection hooks with norm accounting. `α=0` must reproduce clean generation bit-identically. |
| `directions.py` | #18 | Difference-in-means: single `v`, and the window `W`. |
| `arms.py` | #19 | `build_schedule` — the registry where norm-matching is enforced. |
| `baselines.py` | #23 | Arm 6: T-SAE and Persistent-SAE feature directions (stretch). |
| `generate.py` | #20 | Deterministic generation under injection, cached to `results/stage2/completions/`. |
| `judge.py` | #20 | AxBench-style judge (concept success + fluency). Judge identity is recorded in every record, because the scores depend on it. |
| `sweep.py` | #21 | The `α` sweep and the success–coherence AUC. |
| `regeneration.py` | #22 | H3's `R_τ`, plus a random-direction null. |
| **`clamping.py`** | — | **Implemented.** Dynamic Motif Clamping: inject a motif's unrolled trajectory `x_{T+τ} += α·D^(m)_τ` instead of a static vector. `build_trajectory` returns the `[K, d]` schedule for each of five arms — `trajectory`, `static_tau0`, `random_kernel`, `time_averaged`, `shuffled_tau` — all norm-matched to the true trajectory, because a full-trajectory win means nothing without those controls beside it. `_Clamper` is a forward hook that tracks the KV-cache offset across generation steps so τ lands at the right *absolute* positions. `generate_clamped` and `perplexity` (Δppl on non-targeted tokens is what makes the fluency claim falsifiable). It lives under `steer/` rather than `eval/` because clamping is an intervention, not a reconstruction metric. |

### `analysis/`

`make_tables.py` — `results/` → LaTeX, and nothing else feeds the paper. Loads
every `metrics.json` under the results root, groups by `(arm, K, M, k)`,
aggregates over seeds with mean ± sd, and writes three files:
`table1_core.tex` (the T-SAE Table-1 analogue: FVE, cosine similarity, alive
fraction, Δ_s, loss recovered, KL, trace-L0, effective-L0), `table2_motifs.tex`
(the motif taxonomy per `K`, plus effective duration and participation ratio),
and `pareto.csv` (FVE vs effective-L0 — the figure that answers "you just used
more sparsity"). It prints a loud warning if any loaded run is a dummy.

`--stage {1,2,3}` is the other half: instead of the run dirs it reads only
`results/stage<N>/*.csv`, whose columns are frozen in `results/SCHEMA.md` and
mirrored machine-readably in `SCHEMA` (the two are kept in step by
`tests/test_tables.py`, which also checks that every column
`PREREGISTRATION.md` §8 puts a threshold on is actually required). Each CSV
becomes one tabular with its cells copied *verbatim* — a LaTeX number is the
CSV's own text, never a reformat of it — and a header that does not match the
schema is rejected naming the offending column, so a renamed column fails loudly
instead of emitting a blank cell. The committed example CSV at each path is what
lets Stage 1, 2 and 3 table code be written before any run exists.

### `scripts/`

| File | What it does |
|---|---|
| `make_fixture.py` | Builds `tests/fixtures/tiny_acts.npz`, the Day-1 interface: 64 windows × 256 tokens × `d` dims of fp16 `acts`, plus the `token_ids` that produced them, a per-token `doc_id` (so Stage 1 can split probes document-disjoint), and `version` / `model` / `layer` / `eos_id` / `seed`. `--synthetic` plants 32 random `K=4` motifs into noise and packs random EOS-separated documents, with no heavy dependencies, so the fixture exists on a laptop and the eval code has a non-degenerate signal; the default path runs real Pythia-160M layer-8 activations. Read it with `data.activations.load_fixture`, which **raises** on a pre-`token_ids` fixture. |
| `make_dummy_results.py` | Writes hand-made, schema-valid `tests/fixtures/results/dummy-*/` directories (one batchtopk, one conv) so analysis code can be written before any run finishes. Their `metrics.json` carries `"DUMMY": true`, which `make_tables.py` warns on. |
| `sync_wandb.sh` | `wandb sync --sync-all`, **login node only** — compute nodes have no outbound internet. |
| `slurm/uv_sync.sbatch` | Build the shared `/work` venv as a batch job. torch is a ~2.5 GB download and three people doing it interactively on the same login node is how you get a talking-to from RC. |
| `slurm/00_cache_acts.sbatch` | 8-task array, disjoint shard ranges, 150M tokens of Pythia-160M layer 8 (~230 GB). Not resumable — a preempted task restarts its shard range. |
| `slurm/05_check_acts.sbatch` | Verifies the cache before ~90 A100-hours read from it: shard count (exact), then a sampled scan for NaN/Inf, wrong shapes, all-zero shards, and the attention-sink norm ratio (position 0 should be ~10× the rest — if it isn't, the layer index is wrong). Recomputes the stored scale. Writes `$STSAE_RESULTS/ACTS_CHECK.md`, which `preflight.sh` reads. |
| `slurm/90_smoke.sbatch` | 1M tokens, `M=256`, ~10 minutes. **Exits non-zero when FVE ≤ 0.5**, so an `afterok` dependency makes the standing gate a real gate rather than a number nobody read. |
| `slurm/10_train.sbatch` | One array task = one grid row. `STSAE_CKPT` is keyed by array job id + task id so `--requeue` on `gpu-preempt` resumes. `STSAE_MAX_STEPS` turns it into a dry run. Prefer `train_grid.sh`, but submitting this directly still works. |
| `slurm/20_eval_core.sbatch` | Core metrics + taxonomy for every finished run; short enough to interleave around the long training array. Idempotent — `evaluate.py` merges into each `metrics.json`. |
| `slurm/30_tables.sbatch` | `results/` → LaTeX. The tail of the chain. |
| `slurm/run.sbatch` | Generic runner: everything after the script name goes to python. For anything run more than twice, write a named sbatch file — the point of a wrapper is that the command is recorded, not retyped. |

Every sbatch script is a thin wrapper over a `python -m stsae.*` command, so
anything reproduces interactively in an `srun` shell.

#### The launcher layer

`.sbatch` files are what runs on a worker; the four files below run on a
**login node** and decide what gets submitted. The split exists because
`#SBATCH` directives cannot expand variables, so the things that depend on the
environment — Unity's per-PI `--account`, a log directory that has to exist at
submission time, and per-row resources — have to be passed at submit time.

| File | What it does |
|---|---|
| `slurm/_setup.sh` | Shared scratch paths and venv activation used by the Unity jobs and launchers. |
| `slurm/_ladder.sh` | Sourced by the others. Partitions, GPU constraint, account, array throttle, and `size_for`, which maps a grid row's `(arm, K, M, block)` to `MEM` / `TIME`. One place to correct after the first real grid is watched with `seff`, instead of five sbatch headers. Every value is `${VAR:-default}`, so a one-off override never needs an edit. Also `log_dir` (mkdir-then-echo), `sbatch_common`, `dep_args`, `require_env`. |
| `slurm/gridinfo.py` | The single source of truth for what a grid index *is*. Resolves selectors (block names, aliases, bare indices, `lo-hi` ranges) against `expand_grid`, so the mapping is never reimplemented in bash. Reports per-row state: `done` (a real `fve` in `metrics.json`, dummies excluded), `running`/`pending` (parsed out of `squeue`, which renders a pending array as `12345_[18-32%8]` and a running element as `12345_19`), `partial`, `todo`. In-flight progress comes free from the last JSON line `train/loop.py` printed. `--indices` emits a compressed slurm array spec (`0-5,18,20-22`) for the launcher to consume. |
| `slurm/preflight.sh` | Everything that should be true before the grid burns ~90 A100-hours, split into **fatal** and **warn**. Fatal: shared scratch or the venv is missing, the activation cache missing or short of shards, or either of the two CPU-only standing gates failing. Warn: no smoke run or a smoke FVE below 0.5, low disk, no resolvable account. The gates are re-run here because they take seconds and catch a change to `models/` pushed between the last test run and the submit. |
| `slurm/train_grid.sh` | The main entry point. Runs preflight, drops rows that already finished, groups the rest into size classes and submits **one array per class** (so a 96 GB `featmatch` row doesn't size all 37), and prints the job ids. Options: `FORCE`, `PRINT_ONLY`, `NO_PREFLIGHT`, `DEPEND`, `CHAIN_EVAL`, plus the `STSAE_*` ladder overrides. `--dry-run` is two rows at 100 steps with wandb off and `tag=dryrun`, so the run ids cannot be mistaken for real ones. |
| `slurm/pipeline.sh` | The whole Stage 3 run as one dependency chain: cache → check → smoke → grid → eval → tables, with `--from <stage>` to start partway in. The cache stage is skipped when the cache is already complete. Grid waits on smoke with `afterok`; eval waits on the grid with `after**any**`, because one preempted row that never requeues should not cost the eval of the other thirty-six. `--kill-on-invalid-dep` keeps a dead dependency from leaving jobs parked in the queue forever. |

### `tests/`

| File | What it covers |
|---|---|
| `conftest.py` | The `tiny_batch` session fixture (`acts`, `token_ids`, `doc_id` and provenance; skips only if the `.npz` isn't built at all), `tiny_acts` as its activations, and a per-test seed. |
| `test_fixture.py` | The fixture contract: shapes line up, the recorded seed and ids regenerate the recorded `acts`, `doc_id` matches the EOS boundaries, and a fixture missing `token_ids` raises instead of skipping. |
| `test_causality.py` | **Standing gate.** Perturbing the future leaves past pre-activations bit-identical, for `K ∈ {1,2,4,8}`; the non-causal counter-test asserts the opposite, so the gate can't pass for the wrong reason; and a trace at `t` writes only to outputs `t … t+K−1`. |
| `test_k1_identity.py` | **Standing gate.** Two independent implementations with copied weights: identical forward pass, identical 20-step training trajectory under the same optimizer, and matching FVE / effective-L0 / alive-fraction end to end on the fixture. |
| `test_conv_reference.py` | The conv encoder and decoder against explicit double-loop references, and `effective_l0` against brute force. |
| `test_training.py` | Kernels stay unit-norm after optimizer steps; BatchTopK hits its target L0; the accounting rules resolve (`K=4 → M=4096, k=5`); the grid is index-stable (row 0 is `batchtopk`, row 6 is `conv`); an end-to-end mini run writes a valid results schema; resume picks up where it stopped; `build_model` ignores foreign keys. |
| `test_tables.py` | **The #6 gate.** Every cell of the committed example stage CSVs appears verbatim in the emitted LaTeX; a missing, extra, duplicated or non-numeric column is rejected by name; and `make_tables.py:SCHEMA`, `results/SCHEMA.md` and the `PREREGISTRATION.md` §8 registry are checked against each other. |
| `test_eval.py` | `classify` recovers planted motif shapes; effective-duration bounds and ordering; participation ratio detects rank-1; `taxonomy` flags collapse; every clamping arm is norm-matched and `static_tau0` is actually constant; `make_tables.py` runs against the dummy results. |
| `fixtures/tiny_acts.npz` | The committed activation fixture everything develops against. |

### `results/`

A frozen schema (`README.md`, `PLAN.md 6`). Changing it breaks
`analysis/make_tables.py`, `eval/core.py:load_run`, and the
`tests/fixtures/results/dummy-*/` dirs that laptop development builds against.
`SCHEMA.md` is the same freeze one level up, for the per-stage CSVs
(`stage1/{gap,context_correction,epiplexity}.csv`,
`stage2/{arms,regeneration}.csv`, `stage3/{core,pilot_dictionaries}.csv`).
`results/` holds measured numbers only, so the example row set for each of
those paths -- marked `git_sha: example` -- ships under
`tests/fixtures/results/` in the same layout.

```
results/<run_id>/
  config.yaml             # fully-resolved config
  metrics.json            # flat {metric: value}, with seed + git_sha + cache provenance
  dictionary.safetensors  # W_enc [M,d,K], W_dec [M,K,d], b_enc, b_dec, threshold
  ckpt/step_*.pt          # last two only
```

Measured today: `stage1/{gap,context_correction,epiplexity}.csv`, the 57
trained runs under `baseline_repro/` (`summary.md` is their table), and
`stage3/pilot_dictionaries.csv` — 113 dictionaries rescored from their saved
weights on 128 held-out pile-10k documents, which is the table every Stage 3
pilot number is read from. `stage2/` is empty. The two dummy runs
(`dummy-batchtopk-K1-M512-k20-s0/`, `dummy-conv-K4-M128-k5-s0/`) are fixtures
under `tests/fixtures/results/`.

**What the Stage 3 numbers say** (details and rules in
`docs/side_experiments/2026-12-13/README.md`, which is the verdict index):

- Under the registered budget — equal entries written per token — Conv `K=4`
  reconstructs worse than BatchTopK at every token budget and on both models:
  0.885 against 0.798 stored FVE at 500M tokens, 0.874 against 0.776 on
  held-out documents. Dead features are not the cause: reviving them leaves
  97% of Conv features active at 500M and it still trails by 0.078.
- Matching *codes* instead of writes, Conv leads only at five codes per token
  (0.756 against 0.708), where under a quarter of the baseline's features ever
  fired, so the frozen rule does not credit that to the kernel. Held-out FVE
  falls monotonically with kernel width at 20 codes: 0.852, 0.841, 0.801,
  0.732 for `K` = 1, 2, 4, 8.
- The kernels do use order — zeroing their forward taps costs 0.733 → 0.609,
  training on shuffled tokens costs 0.067 held-out, and injected kernels steer
  above a random kernel and above their own slices reordered — but the most
  frequently firing kernels put their weight on about 1.4 of four slots, and
  injection never beat repeating the kernel's own average direction.
- Conv codes are no better at probing delimiter state: 0.630 test AUROC at 20
  probe features against 0.663 for four-token BatchTopK codes. A five-way
  probe for a passage's source corpus shows no advantage either — ahead on two
  of five sources against a rule that required three.
- **The positive control failed.** On synthetic activations with ten planted
  four-step motifs, training recovered two to seven per seed and most
  unmatched kernels are time-shifted copies. So the slot collapse may be a
  training failure rather than a fact about layer 8. That caveat sits on every
  Conv number above.

Everything in the pilot is post hoc and uses the 1M revival threshold rather
than the registered 10M one; it changes no registered verdict.

---

## 4. Ownership

Split by stage so the three owners touch disjoint directories, and no ticket
blocks on another person's run — every ticket's inputs are already in the repo
or synthetic.

| Owner | Stage | Owns | Tickets |
|---|---|---|---|
| Deepesh (`deepeshparpani`) | 1 — measurement, H1 | `measure/`, the behavior datasets, `results/stage1/` | 11 |
| Harish (`Sykarius`) | 2 — intervention, H2/H3 | `steer/`, the judge harness, `results/stage2/` | 10 |
| Sagnik (`sagnikc395`) | 0 + 3 — contracts and discovery | `models/`, `data/`, `train/`, `eval/`, `configs/`, `scripts/`, `results/stage3/` | 18 |

Three frozen contracts make that independence real: the fixture
(`tests/fixtures/tiny_acts.npz`), the results schema (`results/<run_id>/`, with
committed dummies), and the behavior-record schema
(`data/behaviors/<behavior>.jsonl`).

Convention: branch per person (`d/measure`, `h/steer`, `s/discover`), PR into
`main`, and the PR quotes its gate command and that command's output.

---

## 5. The three standing gates

| Gate | Command | Why it exists |
|---|---|---|
| A causal encoder cannot see the future | `pytest tests/test_causality.py` | It *defines* the architecture. The non-causal counter-test guards against it passing vacuously. Both the BatchTopK and the threshold inference path are covered. |
| `K=1` is bit-comparably a BatchTopK SAE, on positions `G` at scale `c` | `pytest tests/test_k1_identity.py` | If this fails every downstream number is meaningless. It is also why `models/sae.py` is an independent implementation — a shared code path would make the gate prove nothing. |
| Smoke FVE > 0.5 on 1M tokens | `sbatch scripts/slurm/90_smoke.sbatch` | Before the grid burns GPU-hours. |

Per-ticket gates add a known-answer case and a must-fail case on top. A gate is
never weakened to pass; a failing gate keeps its issue open with the failure
recorded in it.

### Conventions that will bite

- `configs/grid.yaml` is **append-only**. The row index is the SLURM array id
  and the contract with queued jobs.
- `results/<run_id>/` is frozen, and so are the stage CSVs.
- Every steering arm is norm-matched at the registry boundary. A win explained
  by injection magnitude is not a result.
- Resume is the default path, not a flag.
- `project_decoder_grad_()` before `opt.step()`, `normalize_decoder_()` after.
  Keep that ordering.
- Compute nodes have no outbound internet; wandb is offline and synced later
  from a login node.
- Dry-run before any grid submit:
  `sbatch --array=0-1 --export=ALL,STSAE_MAX_STEPS=100 scripts/slurm/10_train.sbatch`.
- Training-time BatchTopK selects across a whole batch and is therefore **not**
  causal. Inference uses one global threshold `θ` and is.

---

## 6. Where the code and the design documents currently disagree

Worth knowing before trusting a number or opening a ticket. The six items this
section listed in November — burn-in `G`, the attention sink and `c`, the
`n_s` abort, `results/SCHEMA.md`, the committed behavior example, and
`shuffle_tokens` — have all been implemented since; `positions.py:burn_in_mask`
is the one helper, the loaders drop position 0 before forming `x`, and
`train/loop.py` aborts a misbudgeted run. What is left:

1. **`models/tsae.py` is a reimplementation, not a repro.** Its own docstring
   says so: it is BatchTopK plus the temporal contrastive term, and it lacks
   the paper's nested reconstruction from the first 20% of atoms. That applies
   to every T-SAE number in this repository, the slides and the manuscript
   included. Diff it against `AI4LIFE-GROUP/temporal-saes` and check FVE/L0
   against their released Pythia-160m SAEs before calling it a repro.
2. **Arm 7 is cut, not pending.** The Conv-SAE kernel schedule (#24) was never
   implemented, so `config.py:ARMS` numbers 1–6 and 8, and the registered H4
   steering comparison is unmeasured. The kernel steering in the 2026-12-13
   pilot is an exploratory stand-in with its own frozen rules, not that test.
3. **Stage 2 has no data.** `steer/` is implemented and tested end to end, but
   `data/behaviors/` holds only `example_handwritten.jsonl` (20 records
   against a registered minimum of 100), so H2 and H3 have no scored result.
4. **Stored `loss_recovered` is unreliable.** It is computed over 8
   training-corpus windows and is off by −0.22 to +0.12 against the held-out
   recomputation. Quote `ce_recovered_heldout` from
   `results/stage3/pilot_dictionaries.csv` instead, and never quote
   cross-entropy for a non-causal Conv run — it sees the token being
   predicted.

## 7. Risks the design already plans for

| Risk | Mitigation already in the repo |
|---|---|
| No gap anywhere (H1 negative) | That is the paper's first result, not a failure. The AxBench control arm is what makes a null credible. |
| Kernels collapse to `K=1` behavior | `eval/motifs.py:taxonomy` and its `collapsed_to_K1` flag, run on the *first* checkpoint of a new configuration. |
| Epiplexity difference ≈ 0 | Pre-committed go/no-go: Stage 3 doesn't get the compute, Stages 1–2 carry the paper. |
| The gap is just the probe's extra inputs | The matched control probe is inside the definition of Δ_K. |
| Steering wins explained by injection magnitude | Norm matching asserted in code, and tested in `test_eval.py`. |
| Judge-dependent scores | Judge identity recorded per record, `α` swept, success–coherence AUC rather than one operating point. |
| Compute runs out | Pythia-160M is the headline; Gemma-2-2B and extra seeds are explicitly stretch. |

Two of these have now fired. The kernel-collapse risk is real — the frequently
firing kernels use about 1.4 of their four slots — and the epiplexity go/no-go
was passed, so Stage 3 did get the compute and returned a negative result.
The mitigation that paid off was the control set: the `K=1` identity gate, the
shuffled-token arm, the matched write budget and the planted-motif positive
control are what let the negative result be stated as a result rather than a
suspected bug.
