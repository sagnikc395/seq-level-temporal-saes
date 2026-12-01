# Runbook Feedback & Next Steps

**Author:** Deepesh  
**Date:** November 30, 2026  
**Target Internal Freeze:** December 8, 2026  
**Codebase Snapshot:** `origin/main` at `7c2c7ef` (`FLOW.md`, `PREREGISTRATION.md`, `stage1_results.md`, `calib_summary.json`, `gap_A_v1_20261109.json`, `probes.py`, `run_behavior.py`, `structural.py`, `calib.py`, `extract.py`, `rehearsal.py`, and both `env.sh` files)

The runbook already has strong experimental hygiene—exact-hash document blacklisting, document-level paired bootstrapping, the deterministic token-ID $\text{AUROC} = 0.50$ check, and strict isolation from the archived `TEST_READ` ledger should all stay intact. The notes below cover four immediate code/environment traps to fix before launching jobs, ways to sharpen the scientific framing using our archived numbers, execution/compute streamlining (including the deduped vs. non-deduped SAE backbone split and uncapped Tinker credits), and a brainstorm of possible next steps.

---

## 1. Immediate Code & Environment Traps to Fix First

* **`extract.py` CLI will crash on the fresh JSONL:** `extract_activations()` checks the input file's SHA-256 against the hardcoded `FROZEN_DATASET_SHA256["structural"]` (`41736310...`) unless `expected_sha256` is passed, and `main()` does not expose an `--expected-sha256` flag. Running the exact CLI command in the runbook on a fresh dataset will immediately raise `ValueError: Input file sha256 mismatch`. Wrap `extract_activations(..., expected_sha256=new_sha)` in a thin workshop script (or add `--expected-sha256` to the CLI) without mutating `FROZEN_DATASET_SHA256`.
* **Unity `env.sh` is missing the BLAS thread pins ($\sim 17\times$ slowdown + assertion crash):** COOK's `scripts/stage1_cook/env.sh` exports `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` (noting multithreaded BLAS was $\sim 17\times$ slower on small sklearn L-BFGS fits), and both `calib.py` and `rehearsal.py` run `assert os.environ.get("OMP_NUM_THREADS") == "1"`. Root `env.sh` for Unity sets none of these three variables—export them before any CPU probe fit or calibration job on Unity.
* **`structural.py` 2 GB raw-stream cap and near-duplicate gap:** `MAX_RAW_STREAM_BYTES = 2_000_000_000` increments *before* subset and blacklist filtering, while `run_construction_checks()` hardcodes `assert total_pairs == 2000` ($500/250/250$ per sub-behavior). Streaming `monology/pile-uncopyrighted` from record 0 with all prior hashes blacklisted risks hitting the 2 GB cap early and crashing the assertion; pass a `doc_iter` that skips past the previously scanned prefix or raise the cap in our wrapper. Separately, because `doc_id` is `sha256(full_text)`, add a 256-token-prefix overlap check against the archived `structural_v1.jsonl` (which also recovers all 2,000 original `doc_id`s directly).
* **`tau*` selection rule mismatch between the runbook, `probes.py`, and `calib.py`:** The runbook says to choose `tau*` using the *"existing fit-CV rule"*—which matches `calib.py` (`singles[k].best_cv_auroc`, since `calib.py` scores on `select` and never loads `test`)—whereas `probes.py:run_probe_sweep()` selects `tau*` on the **`select`** split (`select_aurocs_by_tau`). Lock one rule before coding the workshop driver: using `select` matches archived Table 1 identically, whereas using `fit`-CV matches `calib.py` and keeps `select` untouched for tuning attention pooling.

---

## 2. Scientific Framing & Calibration Insights

`FLOW.md` currently hedges that `shared > separate` ($+0.016$) might simply be a finite-sample estimation effect ($768$ vs. $3{,}072$ weights). Our own archived data already supports a much stronger, cleaner argument:

* **Equal-parameter gain (`window_tied` vs. `single`) clears $+0.03$ on both models:** Both `single` and `window_tied` fit exactly 768 weights, yet `window_tied` beats `single` by **$+0.045$** on Pythia-160M ($0.800$ vs. $0.755$) and **$+0.034$** on Pythia-160M-deduped ($0.813$ vs. $0.779$). In `gap_A_v1_20261109.json`, `window_tied` climbs monotonically with window width—$0.755$ ($K=1$) $\to 0.768$ ($K=2$) $\to 0.800$ ($K=4$) $\to 0.821$ ($K=6$) $\to 0.842$ ($K=8$)—while `control_K_8` drops to $0.728$, and single-position AUROCs decay smoothly away from the closer $c$: $\tau=7$ ($0.778$) $\to \tau=6$ ($0.773$) $\to \tau=5$ ($0.760$) $\to \tau=4$ ($0.755$). That is textbook repeated noisy readout of a persistent, decaying state.
* **Calibration rules out a pure parameter-count artifact:** Flipping `calib_summary.json`'s `mean_S` ($\text{wu} - \text{wt}$) into our prospective sign ($\text{wt} - \text{wu} = -\text{mean\_S}$) shows that fewer weights do **not** let `wt` win unless a genuinely shared direction persists across the window:

| Condition (Layer 8, $K=4$) | Nominal Gap | `mean_G` ($\text{wu} - \text{single}$) | $\text{wt} - \text{wu}$ ($-\text{mean\_S}$) | Diagnostic takeaway |
|---|---:|---:|---:|---|
| `avg` / `twodir`, target $0.0$ ($\rho = 0$, offset 0 only) | $0.000$ | $-0.0274$ | **$-0.0497$** | Fewer weights do not rescue `wt` when only one offset has signal; `wt` drops by $-0.050$. |
| `twodir`, target $0.03$ (distinct dirs at offsets 0, 2) | $0.032$ | $-0.0078$ | **$-0.0452$** | Even where $G$ has $0\%$ power, $\text{wt} - \text{wu}$ sharply flags distinct directions. |
| `twodir`, target $0.05$ (distinct dirs at offsets 0, 2) | $0.052$ | $+0.0106$ | **$-0.0487$** | Same: $\text{wt} - \text{wu}$ cleanly separates `twodir` from `avg` despite low $G$ power ($10.4\%$ pass at $p < 0.025$). |
| `avg`, target $0.05$ (shared dir across offsets 0..3) | $0.052$ | $+0.0155$ | **$+0.0104$** | Only a repeated shared direction flips $\text{wt} - \text{wu}$ positive. |
| **Archived `structural` (both Pythia-160M variants)** | — | $+0.029$ / $+0.018$ | **$+0.0162$ $[+0.008, +0.024]$** | Sits squarely in the shared-direction regime—opposite `entities` ($-0.0201$) and `langswitch` ($-0.0390$). |

* **Enforce one canonical sign:** Because `gap.csv`, `gap_A_v1_20261109.json`, and `calib.py` store $S = \text{wu} - \text{wt}$ (the opposite sign of our prospective $\text{shared} - \text{separate}$ contrast), add a hard unit-test assertion (`contrast == auroc_shared - auroc_separate`) in the workshop driver and plotting code so captions never invert.
* **Check achieved $\rho$ in `avgdir`:** In `calib.py`, `avg` and `avgdir` construct logits as $Z_0 + \rho(Z_1 + Z_2 + Z_3)$. Whenever $\rho < 1$, offset 0 carries strictly more weight than offsets $1..3$, handicapping equal-weight `wt` relative to `wu` (which is why `avgdir` at $0.05$ still shows $\text{wt} - \text{wu} = -0.0032$). Inspecting achieved $\rho$ and adding one uniform-weight ($\rho = 1.0$) calibration condition will explain why real `structural` ($+0.0162$) favors `wt` even more strongly than `avg`.
* **Elevate calibration to a main-text figure:** Framing the `avg` vs. `twodir` detectability analysis as a primary contribution makes the paper resilient even if the fresh $\text{shared} - \text{separate}$ interval is narrower or noisier than archived.

---

## 3. Compute, Backbones & Baseline Decisions

* **Run both Pythia-160M variants sequentially on one cluster:** Extracting $4{,}000 \times 256$ tokens ($\approx 1\text{M}$ tokens) in float32 takes only a few minutes on a single GPU ($5.86\text{ GiB}$ per model for two hooks). Running both `pythia-160m-deduped` and `pythia-160m` on whichever cluster gets the first GPU slot after the JSONL freezes eliminates cross-cluster drift and environment-parity checks completely. Dedicate the second cluster to CPU-bound work (dataset prep, calibration shards, 10,000-draw bootstrapping, figure generation) or keep it as a clean failover.
* **Keep both backbones as a bridge across SAE releases:** Our repo spans both variants—`gap.csv` and the 50M epiplexity cache use non-deduped `pythia-160m` (matching standard static EleutherAI SAEs), whereas Persistent SAEs (`arXiv:2607.17117`) and temporal SAE baselines target `pythia-160m-deduped`. Because the two backbones have unaligned residual streams, running the exact same frozen JSONL and locked linear probes on both gives us (1) a deduplication robustness check now, and (2) paired, backbone-matched raw-activation ceilings for every downstream T-SAE, Persistent SAE, and static SAE comparison.
* **Keep attention pooling tightly bounded:** Our three primary readers are convex L2 logistic regressions (`probes.py`), whereas the Kantamneni et al. attention-pooling baseline introduces non-convex training choices. Lock a single, fixed-budget configuration on `fit`/`select` without an open-ended sweep—or drop it cleanly before Dec 8 and scope the paper to linear tied vs. untied readouts.
* **Right-size Hook 0 and subgroup strata:** Because `extract.py` computes `hs[0]` strictly from `embed_in(input_ids)` with no transformer layers, Hook 0 $\approx 0.50$ only re-verifies token identity (already guaranteed by the deterministic 4-token-ID check). Meanwhile, 1,000 pairs per delimiter split $50/25/25$ leaves 250 test pairs per delimiter ($\approx 83$ pairs per $t - c$ distance bin), so treat strata as descriptive checks anchored by one concrete success pair and one failure pair.
* **Use uncapped Tinker credits only after Dec 8 (and add a $\$0$ Pythia-native check):** Tinker does not expose residual-stream hooks on pinned Pythia weights, so keep it off the critical path before the freeze. For a zero-confound Pythia behavioral check, log Pythia-160M's own next-token probability for `)` / `”` at position $t$ directly during local extraction. After Dec 8, uncapped Tinker credits can cleanly fund full-test-set validity and synthetic-pair fluency audits (see Phase 2 below).

---

## 4. Brainstorm of Possible Next Steps

### Phase 1: Core Sprint (Nov 30 – Dec 8 Freeze)

1. **Patch the four blockers in one small PR:**
   * Add `--expected-sha256` to `extract.py` (or a thin workshop extraction wrapper).
   * Add the 256-token-prefix overlap check and raised raw-stream cap for fresh `structural` generation, recovering all 2,000 archived `doc_id`s from `structural_v1.jsonl`.
   * Export `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` in Unity `env.sh`.
   * Lock the `tau*` selection rule (`select` vs. `fit`-CV).
2. **Freeze the fresh 2,000-pair JSONL and extract both Pythia-160M models on one GPU:**
   * Consider saving `hs7` (layer 6 output) alongside `hs9` during the `pythia-160m-deduped` forward pass ($\approx 2.93\text{ GiB}$ extra, negligible GPU time) so we already have the exact hook needed for the released `haoyanl78/persistent-sparse-autoencoders` checkpoint without re-extracting.
3. **Build a narrow `workshop_driver.py` (strictly isolated from archived `TEST_READ`) with two zero-GPU extras:**
   * **Cross-delimiter transfer (`paren` $\to$ `curly_quote` and `curly_quote` $\to$ `paren`):** Listed as a follow-on in `FLOW.md`, takes $\sim 10$ seconds on CPU on the same `hs9.npy`, and tests whether Pythia tracks an abstract open-state direction rather than delimiter-specific punctuation.
   * **Secondary $K \in \{2, 6, 8\}$ scaling curve:** Keep $K=4$ as the sole confirmatory primary while logging $K \in \{2, 6, 8\}$ on the same cached array to replicate the monotonic `window_tied` climb ($0.768 \to 0.800 \to 0.821 \to 0.842$).
4. **Upgrade the calibration figure:**
   * Plot both $G$ and $\text{wt} - \text{wu}$ across `avg`, `twodir`, and `avgdir`, and run one uniform-weight ($\rho = 1.0$) calibration shard to anchor the real `structural` contrast.

### Phase 2: Post-Freeze Extensions (Dec 9 Onward, Pick One Primary Upgrade)

* **Option A — Released Persistent SAE layer-6 bridge:** Using the `hs7` array saved in Phase 1, compare `haoyanl78/persistent-sparse-autoencoders` native persistent states vs. instantaneous SAE codes vs. raw `single`/`wt`/`wu` probes on the exact same fresh documents.
* **Option B — One scale-up checkpoint:** Run the locked driver and frozen JSONL on `pythia-410m-deduped` or `pythia-1b-deduped` (under an hour on one GPU) to preempt *"is this just a 160M artifact?"* reviewer critiques.
* **Option C — Supervised $K=4$ ordered vs. permuted steering:** Run the matched-norm ordered, permuted, and mean-direction intervention from `FLOW.md` on `structural` to pair our linear-readout finding with a causal generation test.
* **Option D — Uncapped Tinker validity & synthetic-pair fluency audit:** Run `compute_logprobs` on the full fresh test set (full context vs. last-4-tokens-only) plus an automated grammaticality/artifact audit of all 2,000 constructed minimal pairs to strengthen the Methods and Limitations sections.

---

## 5. Quick Team Sign-Off Items

1. **`tau*` selection rule:** Match archived Table 1 / `probes.py` (`select` split) or match `calib.py` (`fit`-CV, keeping `select` clean for attention pooling)?
2. **Extra hook:** Include `hs7` (layer 6) during the `pythia-160m-deduped` extraction to enable the Persistent SAE bridge without a second GPU pass?
3. **Attention pooling:** Who owns locking a single fixed-budget 4-token attention-pooling baseline before Dec 3, or do we formally scope to linear probes?
4. **Phase 2 priority:** If we have runway after the Dec 8 freeze, which single extension (Option A, B, C, or D) do we prioritize first?