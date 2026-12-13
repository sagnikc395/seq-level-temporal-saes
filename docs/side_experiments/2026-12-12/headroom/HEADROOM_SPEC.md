# Spec: temporal headroom measurement (direction 1)

Status: DRAFT for your approval. Nothing here has been run. Thresholds in section 6 are **proposals**: you fix them before any run, and they are not changed after results are seen (if they must change, log why). Written 2026-12-12.

## 1. Question

How much reconstruction error that a trained per-position BatchTopK SAE leaves behind can be predicted from the activations at the **previous three positions**, beyond what the current position and the window's general context already give? That is the most a width-4 causal temporal dictionary could gain at this layer through linear temporal structure. If it is small, no Conv-SAE recipe wins on reconstruction at hook 9, and the project should change layer or objective rather than tune the Conv-SAE further.

Why it is the right first measurement: at 50M tokens (non-deduped, one seed) Conv K=4 with k=5 scores 0.7333 and BatchTopK with the same k=5 scores 0.7261 (M=16384) and 0.7189 (M=4096). The three extra taps added about 0.01 FVE. Nothing so far separates "no headroom" from "headroom the Conv-SAE failed to use".

## 2. Setup

**Dictionaries (frozen, read-only; all on COOK under `~/stsae_base/results/`):**

| role | run | activations |
|---|---|---|
| primary | `bt16k-batchtopk-s0-b500M-dd` (deduped, k=20, 16384 atoms, FVE 0.8947 seed-mean) | `~/stsae_base/acts525M_dd` (hook 9, scale c = 1.1010) |
| replicates | `bt16k-batchtopk-s1-b500M-dd`, `...-s2-b500M-dd` | same |
| calibration | `bt16k-diag-bt-M16384-k5-s0-b50M-nd`, `bt16k-diag-bt-M4096-k5-s0-b50M-nd` (non-deduped, k=5, 50M) | `~/stsae_base/acts525M` |
| bridge | `bt16k-batchtopk-s0-b50M` (non-deduped, k=20, 50M; same model and budget as the calibration pair) | same |
| optional | `bt16k-conv4-s0-b500M-dd` (Conv K=4): how much headroom is left after the Conv-SAE | `acts525M_dd` |

**Data and split.** Read cache shards directly (`safetensors` key `acts`, `[4096, 256, 768]` bf16) and apply the loader's own `XConvention(meta.scale, drop_sink=True, d_model=768)`, so `x_s = c·h_{s+1}`, 255 positions per window. `CachedShardLoader` is not usable because it shuffles windows and never ends. Split by **shard** so neighbouring windows from one document never straddle fit and test: shards with index mod 10 = 9 test, = 8 select, the rest fit (start with 30 fit, 10 select, 20 test; enlarge if the precision rule in section 6 is not met).

**Positions.** Use the repo's G region from `positions.g_region` (14..254) minus its last 3 positions, so that `s+3` exists for the non-causal control: G′ = 14..251. Do not hand-write the range. Report the SAE's own FVE on G′ next to the stored one.

**Held-out caveat.** The 500M run saw about 95% of this cache, so the SAE's residual here is in-sample, as are all reported FVEs. The regression below is fitted and scored on separate shards, so this affects only the level of the residual, not the temporal-structure estimate. A pile-10k version (true held-out, needs a small extraction script; data already on COOK) is deferred.

## 3. Quantities

For each position s in G′: `x_s` (768), SAE reconstruction `x̂_s = decode(encode(x, use_threshold=True))` (the inference path, never the batch-wide training top-k), residual `r_s = x_s − x̂_s`.

Ridge regression of `r_s` (768 outputs) on:

| variant | features (plus intercept) |
|---|---|
| base | `x_s` |
| causal | `x_s, x_{s−1}, x_{s−2}, x_{s−3}` |
| non-causal | `x_s, x_{s+1}, x_{s+2}, x_{s+3}` (diagnostic, not usable by a causal model) |
| window-shuffle control (past only) | `x_s` plus three positions drawn uniformly from the same window at s−4 or earlier (at s=14 there are 11 to draw from) |
| two-sided window-shuffle (diagnostic only) | `x_s` plus three positions drawn from anywhere in the window outside s−3..s+3; it can see the future, so it is not used in `Q` |
| other-window control | `x_s` plus the same offsets s−1..s−3 taken from a different, random window of the same shard |

Everything is in FVE units so it is directly comparable with Conv's realised gain. Let `Var_x` be the pooled variance of `x` about its mean over the test rows (the definition in `eval.core.fve`) and `SSE_v = mean ‖r − r̂_v‖²` on the test shards.

- `ΔFVE_v = (SSE_base − SSE_v) / Var_x`
- **Primary quantity `Q = ΔFVE_causal − ΔFVE_window-shuffle`.** The window-shuffle control is drawn from the past only, so it has the same causal access as the causal variant (it keeps what earlier text in the window says about the topic and removes order and locality). A two-sided draw could see the future, and Conv's non-causal run gained 0.025 FVE, so it could push `Q` down for the wrong reason. `Q` is the part a width-4 causal kernel could use that earlier context does not already supply.
- Report also `ΔFVE_causal`, `ΔFVE_non-causal`, `ΔFVE_other-window`, base-only explained share, and the residual share `Q / (1 − FVE_sae)`.

**Estimator, two passes.** Pass 1 (fit and select shards): accumulate the Gram matrix and cross-product in float64 from float32 batch products (all seven position blocks x_{s−3}..x_{s+3} give the base, causal and non-causal variants from one 5377-dim Gram by sub-blocking; the controls are separate accumulators), solve ridge for a grid of penalties relative to `trace(G)/dim` (1e-6 to 1), and choose the penalty on the select shards by direct prediction error. Pass 2 (test shards): with the fitted weights fixed, predict, subtract and sum squared error directly, per shard, for every variant. This is exact and avoids resolving a difference of about 0.002 out of 0.105 through Gram-matrix cancellation. Uncertainty: bootstrap over test **shards** (1000 resamples) of the per-shard sums (`SSE_v`, and the pieces of `Var_x`); resample shards, not rows.

**Cost (estimate, unmeasured).** About 6e7 tokens for the small run, two passes (fit and select shards for the Gram, test shards for scoring; the SAE encode is repeated in pass 2 for the test shards only): one GTX 1080 Ti for 1-2 hours, mostly encode plus Gram accumulation; shard reads from NFS about 100 GB. Time two shards first. CPU-only would be much slower.

## 4. Gates (before any number is read)

1. **Known answer (unit test, laptop):** build synthetic `x` and a "residual" `r = A·x_{s−1} + noise` with a known explained share; the causal variant must recover `ΔFVE` within 10% of the planted value, the base variant must not, the other-window control must give about 0.
2. **Must fail:** plant `r` depending on `x_{s+1}` only; the causal variant must stay near 0 and the non-causal variant must recover it (guards the off-by-one that would make the causal variant look better than it is).
3. **Harness sanity:** the SAE FVE on G′ over the test shards is within 0.005 of the stored FVE (primary: 0.8947 mean over seeds, per-seed in each `metrics.json`).
4. **Null sanity on real data:** `ΔFVE_other-window` within ±0.002 of 0. If it is not, something leaks (position statistics, norm differences) and nothing else is read until it is explained.
5. Metric code gets one advisor review before results are trusted (project rule). Every run gets a config file, a fixed seed (shard split and control draws) and one line in `docs/experiment_log.md` once you approve writing it.

## 5. Calibration arm and bridge (what makes `Q` interpretable)

The primary dictionary (deduped, 500M, k=20) and the calibration pair (non-deduped, 50M, k=5) differ in model, budget and k at once, so the bridge puts `Q` at k=5 and at k=20 on the **same** model and budget: run the measurement on the k=5 pair and on `bt16k-batchtopk-s0-b50M` (k=20). Then:

- Conv K=4 at the same fresh codes per position realised +0.0072 (over M=16384) and +0.0144 (over M=4096). Compare with `Q` at k=5:
  - `Q_k5` well above the realised gain: the Conv-SAE leaves linear temporal headroom unused (motivates direction 2, motifs as an add-on).
  - about equal: the Conv-SAE already takes what linear temporal structure offers.
  - well below: the Conv-SAE's gain is nonlinear or sparse structure the linear readout cannot see; then `Q` is a weak guide and a linear spec is insufficient.
- `Q_k20 / Q_k5` on the same model says how headroom shrinks as the per-position code gets bigger; with that ratio the deduped 500M `Q` can be read against the k=5 numbers.
- A second anchor for what an add-on is worth: a per-position SAE gains about 0.006 FVE per extra write between k=10 and k=20 (50M non-deduped: 0.8045 to 0.8615 over 10 writes) and about 0.016 per write between k=5 and k=10 (0.7261 to 0.8045 over 5). A temporal add-on that cost a few extra writes should beat that rate to be worth building.

This is the measurement's known answer on real data, not an extra.

## 6. Decision rule (PROPOSED thresholds; you confirm or change before the run)

Primary: `Q` on the deduped 500M seed 0 residual with its 95% shard-bootstrap interval. Precision rule: the interval half-width must be at most 0.002, otherwise enlarge the test set and rerun before deciding. For reference the whole residual at k=20 is 0.105 FVE.

| outcome | condition | consequence |
|---|---|---|
| no headroom | upper bound of `Q` < 0.005 | stop reconstruction-motivated temporal SAE work at hook 9; next is a different layer or steering as the objective |
| ambiguous | `Q` between 0.005 and 0.02, or interval straddles a bound | same order as the 0.01 Conv already realised; the add-on idea is not justified by reconstruction; read the calibration arm before deciding |
| headroom | lower bound of `Q` ≥ 0.02 | write the design memo for direction 2 (per-position codes plus a small motif dictionary) |

Replicates (seeds 1 and 2) must give the same outcome; if they differ, the verdict is "ambiguous". Rationale for the proposed numbers: the primary `Q` is measured on a residual of 0.105 FVE, against about 0.27 at k=5, so headroom there is naturally smaller than Conv's +0.007 to +0.014 at k=5. The lower threshold (0.005) is roughly what 1 extra per-position write buys at k=20 (about 0.006); the upper (0.02) is roughly 3 writes. That is a judgement, not a derivation, which is why you set them. Read the thresholds together with the bridge ratio `Q_k20 / Q_k5`.

## 7. What this does and does not show

- A dense linear readout is neither an upper nor a lower bound on a sparse temporal dictionary: it ignores the sparsity constraint (optimistic) and nonlinear temporal structure (pessimistic). The calibration arm is how the two are weighed. A small nonlinear check (a small MLP on the same features) is the follow-up if the result is ambiguous. `shortcut: linear readout only, upgrade if the outcome is ambiguous`.
- It measures hook 9 only. **Hooks 4 and 11 need a per-position dictionary at those hooks, which do not exist** (the cache and every dictionary are hook 9). My earlier plan to run all three hooks was wrong about the cost: each extra hook needs a new activation cache and a 50M BatchTopK run first. Defer until this result says headroom exists.
- Causal predictability from the past is exactly what a left-padded Conv-SAE encoder can read, but a Conv-SAE also writes forward, so the matching quantity for the decoder side is what position s−1's code could add at s; the regression on `x_{s−1}` covers both reading and writing only approximately.
- In-sample SAE residual; one dictionary family; seeds 1 and 2 as replicates only.

## 8. Deliverables (after your approval; nothing is built yet)

- `src/stsae/measure/headroom.py`: the Gram accumulation, ridge solve and per-shard sums (pure tensor functions), plus `tests/test_headroom.py` with the two known-answer tests in section 4 (your lane: `measure/`).
- `scripts/baselines_cook/headroom.py` and `headroom.sbatch`: the COOK driver in the same style as `diag_eval.py`; writes one JSON per dictionary to `results/baseline_repro/diagnostics/headroom_<run>.json`; one GPU, `gtx` partition, under 2 hours, no login-node compute.
- A short results note.

## 9. What I need from you

1. Confirm or change the two thresholds (0.005, 0.02) and the precision rule (half-width 0.002).
2. Approve building the code and test (local, no GPU), then a 2-shard timing run on COOK, then the full run.
3. Say whether to include the optional Conv K=4 residual and seeds 1 and 2 in the first run or only after the primary result.
