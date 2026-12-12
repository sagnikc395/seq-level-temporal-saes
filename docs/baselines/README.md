# BatchTopK and T-SAE baseline reproduction (Pythia-160M)

Reproduction of the two baselines on Pythia-160M with 16,384 features and k=20,
at 50M, 150M and 500M Pile tokens, seeds 0, 1 and 2 (18 runs), plus three
single-seed 50M variants. It was run on COOK (GTX 1080 Ti / TITAN X, 11-12 GB),
outside the Unity pipeline in `scripts/slurm/`. The sections up to "Not tested" are token-local baselines; "Conv-SAE K=4 against BatchTopK (pilot)" adds the first Conv-SAE runs and a BatchTopK on the deduped model.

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

## Conv-SAE K=4 against BatchTopK (pilot)

Run after the baselines above, on the same recipe and cache layout. Conv-SAE `K = 4`,
`M = 4096` atoms (`M * K = 16384`), `k = 5` fresh codes per position so that the
effective L0 (`k * K`) is about 20, causal, on `hidden_states[9]`. Both models,
non-deduped `EleutherAI/pythia-160m` and `EleutherAI/pythia-160m-deduped`, at 50M, 150M
and 500M tokens, seeds 0, 1 and 2 (18 Conv runs). A BatchTopK baseline on the deduped model
was added with the same recipe as the non-deduped one (9 runs). T-SAE was not run on the
deduped model. The evaluation is the one above: FVE on positions at or after the burn-in
over windows of the training cache (not held out), `loss_recovered` on 8 windows.

Mean over three seeds. `gap` is BatchTopK FVE minus Conv FVE.

| model | tokens | BatchTopK FVE | Conv K=4 FVE | gap | BatchTopK CE recovered | Conv CE recovered | Conv frac_alive |
|---|---|---|---|---|---|---|---|
| non-deduped | 50M | 0.8635 | 0.7354 | 0.128 | 0.938 | 0.798 | 0.34 |
| non-deduped | 150M | 0.8783 | 0.7773 | 0.101 | 0.950 | 0.847 | 0.58 |
| non-deduped | 500M | 0.8854 | 0.7980 | 0.087 | 0.955 | 0.872 | 0.75 |
| deduped | 50M | 0.8737 | 0.7492 | 0.124 | 0.937 | 0.683 | 0.31 |
| deduped | 150M | 0.8874 | 0.7923 | 0.095 | 0.949 | 0.841 | 0.51 |
| deduped | 500M | 0.8947 | 0.8174 | 0.077 | 0.954 | 0.877 | 0.77 |

**Do not quote the deduped CE-loss recovered values (here and in `results/baseline_repro/summary.md`).**
The deduped runs report a clean cross-entropy of 5.05 against 3.59 for the non-deduped model. The cause is that
the deduped model gives the end-of-document token effectively zero probability (744.8 nats against 3.6, on 4 of
2,040 positions in the 8 windows scored); elsewhere the two score 3.598 and 3.594. FVE is computed from correct
activations. Details: [ce_eos/RESULT.md](../side_experiments/2026-12-12/ce_eos/RESULT.md) (added 2026-12-12).

The full table with ranges, trace L0 and effective L0 is `results/baseline_repro/summary.md`.
Measured writes per position are 19.4 to 20.2 for every run in it, inside the 20 +- 10%
gate, and `collapsed_to_K1` is false for all 18 Conv runs.

What the numbers say:

- Conv K=4 reconstructs worse than BatchTopK at every budget and on both models. The
  three seeds agree to within 0.004 FVE, so the gap is not seed noise.
- The gap shrinks as training lengthens (0.128 to 0.087 non-deduped, 0.124 to 0.077
  deduped) while the Conv alive fraction rises (0.34 to 0.75). At these budgets the
  trend is confounded with under-training, and the evaluation windows are in-sample, so
  nothing here says where the gap ends.
- BatchTopK on the deduped model scores 0.009 FVE higher than on the non-deduped model at
  500M (0.8947 against 0.8854) and has the same CE recovered. Neither reaches the papers'
  0.94 on the convention above (see the previous sections).
- Deduped Conv at 50M has one poor `loss_recovered` seed (0.542, against 0.730 and 0.775
  for the other two). `loss_recovered` uses 8 shared windows, so read single values loosely.

Diagnostics at one seed, 50M, non-deduped (`scripts/baselines_cook/submit_diag.sh`; most
are off the 20-write budget on purpose). The Conv K=4 reference at this budget and seed
is FVE 0.7333.

| run | FVE | CE recovered | trace L0 | measured writes |
|---|---|---|---|---|
| BatchTopK 16384 atoms, k=20 (reference) | 0.8615 | 0.936 | 19.9 | 19.9 |
| Conv K=1, 16384 atoms, k=20 | 0.8618 | 0.936 | 19.9 | 19.9 |
| BatchTopK 16384 atoms, k=5 | 0.7261 | 0.796 | 5.0 | 4.8 |
| BatchTopK 4096 atoms, k=5 | 0.7189 | 0.793 | 4.9 | 4.9 |
| Conv K=2, 8192 atoms, k=10 | 0.7983 | 0.879 | 9.9 | 19.8 |
| BatchTopK 16384 atoms, k=10 | 0.8045 | 0.889 | 10.0 | 9.8 |
| Conv K=4, non-causal encoder | 0.7587 | 0.916 | 5.0 | 20.0 |
| Conv K=4, shuffled token order | 0.7091 | 0.774 | 4.9 | 19.4 |
| Conv K=4, lr 1e-3 | 0.7140 | 0.432 | 5.0 | 19.9 |
| BatchTopK, lr 1e-3 | 0.8672 | 0.941 | 20.0 | 20.2 |

- A one-tap Conv (K=1) trains to the baseline's score at this seed (0.8618 against 0.8615).
  The bit-level identity is the `tests/test_k1_identity.py` gate, not these runs.
- A BatchTopK with the same number of fresh codes per position (k=5 or k=10) scores close
  to Conv K=4 and K=2 (0.72 against 0.7333, 0.80 against 0.7983), although the Conv models
  write 4 and 2 times as often. Within one Conv model the taps are not redundant (see the
  leave-one-tap-out below), so this is a comparison of capacity at equal fresh codes, not a
  statement about the taps. One seed.
- Training on shuffled token order lowers Conv K=4 FVE from 0.7333 to 0.7091, and the
  shuffled run's write count is lower (19.4), so the 0.024 is an upper bound on what order
  explains at this seed and budget.
- With a non-causal encoder the FVE rises to 0.7587, so the causal restriction costs some
  reconstruction. A higher learning rate (1e-3) hurts Conv K=4 and not BatchTopK.
- Leave-one-tap-out on the Conv K=4 seed 0 50M run (`results/baseline_repro/diagnostics/e12_conv4-s0-b50M-nd.json`):
  FVE is 0.7333 with all taps; zeroing tap 1, 2 or 3 gives 0.6930, 0.7157 and 0.7231
  (drops of 0.040, 0.018 and 0.010); tap 0 alone gives 0.6089. The decoder energy per tap
  is 0.39, 0.22, 0.19 and 0.19. The fraction of kernels classified as onset
  (`motif_frac_onset`) is 0.32 at 50M and 0.41 at 500M for seed 0 non-deduped, and 0.40 for seed 0 at 500M deduped.
  These are in-sample, include dead kernels, and come from the last checkpoint. At the first
  checkpoint (step 2000) of the 50M seed-0 runs the onset fraction was 0.0063 non-deduped and
  0.0059 deduped, printed by the chain's `--first-checkpoint --temporal-use` call and kept
  only in its logs. Both are below the 0.90 line `PREREGISTRATION.md` section 5 sets for the
  first checkpoint, but at step 2000 it is a weak test: the kernels have barely left their
  flat initialisation, where all four taps have equal energy and the kernel classifies as
  `sustained` (the deduped seed-0 run's mean effective duration at step 2000 is 3.99 of 4).
  The onset share among live kernels at the last checkpoint is not computed here.

What this does not settle: the Conv comparison with T-SAE (the T-SAE arm is not reproduced
against the paper, see above), a held-out or paper-protocol score (a Pile-10k, 128-token
reader is not computed by `evaluate.py`), and H4's primary test, which is steering
(`PREREGISTRATION.md` section 5). These runs use the recipe at the top of this file (its
listed deviations, hook 9, its own schedule), not the registered grid, so they are
descriptive and do not stand in for that section's secondary row on reconstruction at
matched capacity.

Code and provenance. The COOK copy was run without `.git` (`git_sha: unknown` in every
`metrics.json`). Its `src/` and `configs/` are byte-identical to `origin/main` at 78a739f
except the three files `docs/baselines/cook_baseline.patch` changes and
`src/stsae/steer/sweep.py`, which these runs do not use; applying the patch to
78a739f reproduces the three files. Nothing under `src/` or `configs/` other than
`steer/sweep.py` differs between 6d91ead, which the baselines above report, and 78a739f, so
all runs share the training and evaluation code. Each chain link had a 5 h 55 min limit and resumed from the last checkpoint, with
a check after the 50M seed-0 run (`gate.py`: config, finite metrics, 18 to 22 writes,
alive above 0.3, onset fraction at most 0.9) that stops the longer runs if it fails;
all three gates passed. The deduped cache was verified against its manifest before use.
Checkpoints stay on COOK at `~/stsae_base/results/`.

## Not tested

- T-SAE on `pythia-160m-deduped`, and Conv K=6 and K=8 (item 1 is now tested for BatchTopK and Conv K=4 only).
- `hidden_states[8]` beyond one 50M seed (item 2).
- Constant LR and batch 8 at 150M and 500M, or combined with the hook change.
- Token-shuffled batches for BatchTopK, as in the Persistent paper (item 4).
- The T-SAE arm against the authors' release (item 12).
- Training on all positions including the burn-in (item 3).

## Reproducing

Where the caches, dictionaries and checkpoints are, their format, and who can read them: [COOK_ARTIFACTS.md](COOK_ARTIFACTS.md).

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
five `#SBATCH --output` lines and the committed `config.yaml` files contain the
author's COOK home path, and `env.sh` sources a personal venv (`~/venvs/cs684`).
The older cache for the `hidden_states[8]` variant is not built by any script here.

The Conv and deduped runs used a resumable chain: `train_link.sbatch CFG BUDGET_M SEED` runs one
5 h 55 min link through `train_link_body.sh` (train, evaluate, check the metrics), `submit_cfg.sh`
and `submit_seeds.sh` queue the chains behind the gate, `gate.py` and `gate.sbatch` are the
gate after the 50M seed-0 run, `env_dd.sh` points at the deduped cache, `submit_diag.sh` and
`diag_run.sbatch` run the nine diagnostics, and `diag_eval.py` and `diag_eval.sbatch` the leave-one-tap-out.
`env.sh` now also excludes `cook037` (its GPU failed). `collect.py` takes a `model` column from the
`-nd`/`-dd` suffix and lists the diagnostics separately.
`scripts/` is Sagnik's directory in the ownership table; these files are kept in
their own subfolder for that reason.
