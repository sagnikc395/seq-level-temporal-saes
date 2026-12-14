# Stage 2 judge

Use the open-weight `Qwen/Qwen2.5-3B-Instruct` judge, pinned to
`3ca5f5bff0f44b2b436a9aba99b900ab157c9a27`. It is deterministic under greedy
decoding, costs no API credits, and can run with no network after its weights
are staged. Its smaller size is a known quality tradeoff; report its identity
with the scores as required by PLAN.md 7.

On the Unity login node, set `STSAE_PI` to your PI account (or set `STSAE_ROOT`
to the shared project root) before running the commands below.

Prepare the shared venv from Unity's network-enabled CPU partition.

```bash
mkdir -p logs/misc logs/stage2
sbatch scripts/slurm/uv_sync.sbatch --extra cluster --extra eval --extra dev --extra judge
```

The `judge` extra is installed as vLLM 0.34.0 with the CUDA 13.0 PyTorch
backend. The lock file still records vLLM 0.2.5, so the SLURM setup script
installs the compatible vLLM after syncing the other project dependencies.

After that job completes, stage the snapshot with
`sbatch scripts/slurm/stage_judge.sbatch`.

Weights are stored in `$HF_HOME` under `$STSAE_ROOT` on shared scratch. The
generation job writes completions to `$STSAE_RESULTS/stage2/completions/`;
scoring is a separate job that reads those files, so re-grading does not
regenerate text. The per-record prompt hash is implemented in
`stsae.steer.judge`.

Run `bash scripts/slurm/preflight_judge.sh` on the login node before submitting
a scoring job. It verifies the snapshot with Hugging Face
`local_files_only=True` and exits nonzero if the weights are missing, before
submission or any generation run.

## Score all saved Stage 2 completions on Unity

The scoring job asks for one GPU with at least 23 GB of VRAM -- the 3B judge
needs no A100. It checks that the behavior records, activation manifest, and saved
completions agree. It scores in batches of 64 by default, writes per-completion
scores under `scored-completions/`, and rebuilds `arms.csv`. Its SQLite cache is
stored beside the results, so resubmit the same job after an interruption to
reuse completed scores.

The judge needs the Pythia Stage 2 records and the small activation manifest;
it does not read the activation tensor. The default paths are the records,
manifest, and `$STSAE_RESULTS/stage2/completions/`. Override paths when your
Stage 2 inputs are stored elsewhere. Create the SLURM log directory before
submitting:

```bash
mkdir -p logs/stage2
bash scripts/slurm/preflight_judge.sh
sbatch scripts/slurm/score_stage2_judge.sbatch
```

If the selected GPU needs a smaller batch, submit with:

```bash
STSAE_STAGE2_JUDGE_BATCH_SIZE=32 sbatch --export=ALL scripts/slurm/score_stage2_judge.sbatch
```

Path overrides are `STSAE_STAGE2_RECORDS`, `STSAE_STAGE2_MANIFEST`,
`STSAE_STAGE2_COMPLETIONS`, and `STSAE_STAGE2_OUTPUT`. The default manifest
path is `$STSAE_ACTS_ROOT/stage2-entities/entities/manifest.json`.

For one-off scoring of a single completion JSONL file, use the judge CLI:

```bash
uv run python -m stsae.steer.judge \
  --score "$STSAE_RESULTS/stage2/completions/entities/3/0.25.jsonl" \
  --out "$STSAE_RESULTS/stage2/scored/entities/3/0.25.jsonl"
```

The [Colab notebook](../notebooks/stage2_judge.ipynb) scores from behavior
records and saved completions alone; it does not require the activation array
or manifest.

Each scored row records the judge model, pinned revision, and prompt SHA-256.
Responses are cached by the full judge request hash. Re-grade from that cache
without loading the model using the same command with `--replay`; malformed
responses are retried twice and then written with `judge_error`, without score
values.
