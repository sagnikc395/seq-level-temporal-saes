# BatchTopK and T-SAE baseline reproduction (Pythia-160M)

Reproduction of the two baselines on Pythia-160M with 16,384 features and k=20,
at 50M, 150M and 500M Pile tokens, seeds 0, 1 and 2 (18 runs), plus three
single-seed 50M variants. It was run on COOK (GTX 1080 Ti / TITAN X, 11-12 GB),
outside the Unity pipeline in `scripts/slurm/`. Nothing here is a Conv-SAE run.

The targets are the Persistent SAE paper (BatchTopK FVE 0.94 +- 0.01, T-SAE about
0.93, ~500M tokens, Pythia-160M-deduped) and the T-SAE paper (BatchTopK 0.95,
T-SAE 0.94, token count not stated).

**We do not match the paper recipe exactly, and the T-SAE arm is this repo's own
reimplementation, not the authors' code.** The deviations are listed first because
they decide how to read the numbers.

## Deviations from the paper recipe

| # | Our run | Paper | Effect, if measured |
|---|---|---|---|
| 1 | `EleutherAI/pythia-160m` (not deduped), revision `50f5173d` | Persistent SAE paper: Pythia-160M-**deduped**. The T-SAE repo's scripts default to `EleutherAI/pythia-160m`. | Not measured. |
| 2 | Hook `hidden_states[9]` (output of block 8). `PREREGISTRATION.md` (amendment of 2026-11-26) calls this the headline layer 8. | "layer 8" in the Persistent paper; what it indexes is not stated | The Stage 3 defaults are `hidden_states[8]` (`configs/base.yaml` `data.layer: 8`, `scripts/slurm/00_cache_acts.sbatch` default layer 8), so a default Unity grid is **not** matched to these baselines. A Conv-SAE comparison must use the hook-9 cache. |
| 3 | Headline FVE on positions at or after the 14-position burn-in (the repo's G region); loss also on these positions | Papers train and score on all positions after BOS removal | Largest single cause of the gap, see "FVE under other conventions". |
| 4 | Each step is 16 contiguous 256-token windows (4096 tokens/step, 122,070 steps at 500M), so tokens within a batch are correlated | Persistent paper, App. B: BatchTopK uses shuffled individual tokens and T-SAE adjacent token pairs; only the Persistent SAE uses contiguous sequences. 8 x 256 per step, 244,140 steps. | Not measured. BatchTopK selects across the whole batch, so correlated batches could matter. |
| 5 | Cosine LR with 5% warmup (repo default), lr 3e-4 | Adam lr 3e-4, 1,000-step linear warmup; the paper mentions no decay | Constant LR after a 1,000-step warmup, batch 16, 50M: 0.8676 (+0.006). Batch 8 **and** constant LR together: 0.8683 (+0.007), so batch 8 alone adds about +0.0007. |
| 6 | `k_aux` 512 (repo default); `auxk_coeff` 0.03125 | Persistent paper: aux weight 0.03125, `k_aux` not stated | Not measured. |
| 7 | Evaluation windows come from the training cache, not a held-out split | - | Affects BatchTopK and T-SAE equally. Not measured. |
| 8 | `frac_alive` is counted over about 261k evaluation tokens and CE-loss recovered over 8 windows | - | Both are noisy; `frac_alive` is biased low at small budgets. |
| 9 | 500M tokens, drawn from a 525M-token cache | Persistent paper: ~500M. T-SAE paper: not stated (its repo defaults suggest ~1.6B; unconfirmed) | Not measured. |
| 10 | The 150M and 500M runs were split into several 6-hour Slurm links, each resumed from a checkpoint. The data stream is reseeded at each resume, so a resumed run is not bit-identical to an uninterrupted one and some windows may repeat across links. | - | Not measured. |
| 11 | The T-SAE arm is `src/stsae/models/tsae.py`: the BatchTopK loss plus a temporal contrastive term on the first 20% of atoms, with negatives drawn uniformly from the whole batch (including the same window). It has not been diffed against the authors' release (AI4LIFE-GROUP/temporal-saes); the module's own docstring says it must be before it counts as a reproduction. | Bhalla and Oesterling et al. | Not measured. At 500M the smoothness metric in `metrics.json` is 0.497 and 0.489 for T-SAE seeds 0 and 1 and 0.419 for seed 2, against 0.412-0.416 for BatchTopK, so in one of three seeds the temporal term left that metric where BatchTopK has it. FVE agreeing with BatchTopK does not show the term did anything. |
| 12 | Write-budget enforcement is off (`accounting.enforce_write_budget=false`); measured writes per token are 19.7-20.3 in every final run | - | The check fails an untrained SAE at step 0 (about 6 writes against 20); see the note under the patch list. |

The variants were each run once, seed 0 at 50M. The seed spread at 50M is 0.004, so
+0.006 and +0.007 are barely outside it. The constant-LR and batch-8 variants are
nested, as the table says; the hook variant was not combined with anything. The
500M runs use none of them.

The `hidden_states[8]` run (+0.023, 0.8842 against 0.8615) is not a clean hook
comparison. It used an older cache (`stsae_epi/acts50M`, a local Pile sample, not
pinned to a dataset revision), with scale `c` 1.0659 against 1.1172, and 256
evaluation batches against 64 for the main runs (the two constant-LR variants also
use 256). Its CE-loss recovered fell from 0.936 to 0.923 while FVE rose. Treat it
as a reason to test the hook properly, not as an estimate of its effect.

### Code patches (`cook_baseline.patch`, applied to a copy, not to `src/`)

The patch is `diff -ruN` of `src/` on `origin/main` at 6d91ead against the copy
used on COOK. This PR does not change `src/`. Each patch below would also
affect a Unity run.

1. `data/activations.py`, `X_NORM_TOL` 0.02 to 0.10. The first-batch norm check
   uses 16 windows and failed about 19% of random batches at 2% even with the
   correct scale; the global scale checked over 12k windows from all 501 shards
   is 1.11698 against the stored 1.11725.
2. `data/activations.py`, `cache_acts` task skip. Each task of the multi-task
   cache forwarded the language model over every window before its own shard, so
   the last task cost a full single-GPU pass. The shards written are unchanged.
   The scale stored in `meta.json` still comes from task 0's range only.
3. `train/loop.py`, loader reseed on resume (item 10) and `lr_at()`, which adds
   `train.lr_schedule: constant` (default stays cosine). The constant schedule
   was used only for the variant in item 5.
4. `models/tsae.py`, `temporal_contrastive` rewritten as a dense matmul plus
   `gather`. Same indices and same dot products; it avoids a 3.4 GB tensor that
   ran out of memory on 12 GB cards.

Separately from the patch, every run sets `accounting.enforce_write_budget=false`
on the command line (deviation 12), because the step-0 check fails an untrained SAE.

The cache is `data.layer=9`, 525M tokens, `monology/pile-uncopyrighted`
(revision `3be90335`), scale `c = 1.11725`. The 25 standing gate tests passed on
the COOK copy (`scripts/baselines_cook/gates.sbatch`).

## Results

FVE on positions at or after the burn-in (evaluation windows are not held out),
mean over three seeds with the range in brackets. `paper FVE` is the target, not a measurement of the
same convention.

| arm | tokens | FVE | CE-loss recovered | frac_alive | trace L0 | effective L0 | measured writes | paper FVE |
|---|---|---|---|---|---|---|---|---|
| BatchTopK | 50M | 0.8635 (0.8615-0.8656) | 0.938 | 0.68 | 19.91 | 19.91 | 19.83 | ~0.94 |
| BatchTopK | 150M | 0.8783 (0.8774-0.8795) | 0.950 | 0.83 | 19.94 | 19.94 | 20.13 | ~0.94 |
| BatchTopK | 500M | 0.8854 (0.8850-0.8859) | 0.955 | 0.97 | 19.88 | 19.88 | 20.11 | ~0.94 |
| T-SAE | 50M | 0.8635 (0.8617-0.8647) | 0.937 | 0.67 | 19.94 | 19.94 | 19.83 | ~0.93 |
| T-SAE | 150M | 0.8773 (0.8758-0.8786) | 0.948 | 0.81 | 19.95 | 19.95 | 20.11 | ~0.93 |
| T-SAE | 500M | 0.8851 (0.8848-0.8852) | 0.955 | 0.97 | 19.92 | 19.92 | 20.08 | ~0.93 |

For these token-local arms `K = 1`, so trace and effective L0 coincide. The paper
column is the Persistent paper's figure for 500M (BatchTopK 0.94, T-SAE about
0.93); the T-SAE paper reports 0.95 and 0.94 with no token count.

BatchTopK and T-SAE agree to within the seed spread at every budget. Given
deviation 12, read that as "this repo's T-SAE reimplementation matches BatchTopK on
FVE", not as a statement about the authors' T-SAE. We did not reproduce the paper
FVE: at 500M we are about 0.005 to 0.023 below it on the conventions closest to
the papers' own (next section).

Per-run numbers are in `results/baseline_repro/runs/*/metrics.json` and
`results/baseline_repro/summary.csv`. Checkpoints (about 20 GB) stay on COOK at
`~/stsae_base/results/`.

## FVE under other conventions

The diagnostics (`scripts/baselines_cook/fve_diag*.py`, outputs in
`results/baseline_repro/diagnostics/`) rescore saved checkpoints on windows of the
training cache (2,048 windows in `fve_diag` and `fve_diag_all`, 1,536 in `fve_diag2`). Numbers below are BatchTopK seed 0 (50M, 150M) and seed 1
(500M) unless noted. They are for the comparison with the papers only. They do
not enter `metrics.json` or any Conv-SAE comparison, where positions at or after
the burn-in stay the headline.

| convention | 50M | 150M | 500M |
|---|---|---|---|
| positions >= burn-in (headline) | 0.862 | 0.879 | 0.885 |
| all positions, variance pooled over tokens (Persistent SAE paper's definition) | 0.900 | 0.912 | 0.917 |
| T-SAE paper's evaluation, approximated: first 127 positions of our windows, variance within each context, averaged | 0.923 | 0.932 | 0.936 |
| first 127 positions, variance pooled | 0.932 | 0.941 | 0.944 |

- T-SAE seed 2 at 500M gives 0.9163 pooled over all positions and 0.9354 in the
  T-SAE evaluation, within 0.001 of BatchTopK seed 1.
- The first 14 positions have a mean squared norm of 5976 against 947 afterwards,
  and the five largest dimensions carry 93% of their variance. They reconstruct
  at FVE 0.986, so including them raises FVE by about 0.03.
- Outside the five largest-variance dimensions FVE is about 0.82 at 500M
  (0.81 at 150M, 0.78 at 50M) in both regions. The BatchTopK threshold and
  batch-top-k rules differ by under 0.0005, and the paper's residual-mean
  removal changes FVE by under 0.001, so neither explains the gap.
- The per-context 127-position convention follows the evaluation code in the T-SAE
  repo (`train_temporal.py` and `evaluation.py`: `NeelNanda/pile-10k`, 128-token
  contexts, BOS removed, variance within each context). It is not stated in the
  paper text, and ours uses windows from the Pile cache, so it is an approximation.
- On that convention BatchTopK is 0.936, 0.014 below the T-SAE paper's 0.95, and
  our T-SAE arm is 0.935, 0.005 below its 0.94. Against the Persistent paper's
  pooled-all definition (0.917) we are 0.013 to 0.023 below 0.93-0.94.
- Candidate causes that remain, none tested at 500M: the hook layer (item 2), the
  number of tokens (item 9), the deduped model (item 1), training on positions at or
  after the burn-in only (item 3), and window batches against shuffled-token
  batches (item 4).

## Not tested

- `pythia-160m-deduped` against `pythia-160m` (item 1).
- `hidden_states[8]` beyond one 50M seed (item 2).
- Constant LR and batch 8 at 150M and 500M, or combined with the hook change.
- Token-shuffled batches for BatchTopK, as in the Persistent paper (item 4).
- The T-SAE arm against the authors' release (item 12).
- Training on all positions including the burn-in (item 3).

## Reproducing

Apply `docs/baselines/cook_baseline.patch` to `src/` first (`git apply -p1`; it
applies to `origin/main` at 25de24b and was made against 6d91ead, and none of the
patched files changed between them). Without it, `train.lr_schedule: constant` is
ignored without an error, because the config has no unknown-key check, so the
constant-LR configs silently train with cosine, and resumed runs replay the first
link's windows. `metrics.json` has `git_sha: unknown` for every run because the COOK
copy was a `git archive`; the commit is 6d91ead plus this patch.

`scripts/baselines_cook/` holds the COOK launchers. `env.sh` sets the cache and
results paths under `$HOME/stsae_base`; `cache.sbatch` and `cache_finish.sbatch`
build the cache; `train_run.sbatch ARM SEED BUDGET_M` trains and evaluates one
baseline run and `submit_all.sh` queues the 18; `train_variant.sbatch` and
`train_hs8.sbatch` run the variants; `collect.py RESULTS_DIR OUT_PREFIX` builds
the table above. These scripts are COOK-specific (nodes `cook033` and `cook034`
are excluded; the first was unreliable and the second has a broken CUDA stack),
four `#SBATCH --output` lines and the committed `config.yaml` files contain the
author's COOK home path, and `env.sh` sources a personal venv (`~/venvs/cs684`).
The older cache for the `hidden_states[8]` variant is not built by any script here.
`scripts/` is Sagnik's directory in the ownership table; these files are kept in
their own subfolder for that reason.
