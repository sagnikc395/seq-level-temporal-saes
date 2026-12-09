# Stage 2 judge

Use the open-weight `Qwen/Qwen2.5-3B-Instruct` judge, pinned to
`3ca5f5bff0f44b2b436a9aba99b900ab157c9a27`. It is deterministic under greedy
decoding, costs no API credits, and can run with no network after its weights
are staged. Its smaller size is a known quality tradeoff; report its identity
with the scores as required by PLAN.md 7.

Prepare the shared venv from Unity's network-enabled CPU partition.

```bash
mkdir -p logs/misc logs/stage2
sbatch scripts/slurm/uv_sync.sbatch --extra cluster --extra eval --extra dev --extra judge
```

After that job completes, stage the snapshot with
`sbatch scripts/slurm/stage_judge.sbatch`.

Weights are stored in `$HF_HOME` under `$STSAE_ROOT` on shared scratch. The
generation job writes completions to `$STSAE_RESULTS/stage2/completions/`;
scoring is a separate job that reads those files, so re-grading does not
regenerate text. The scoring CLI and per-record prompt-hash field are
implemented in `stsae.steer.judge`.

Run `bash scripts/slurm/preflight_judge.sh` on the login node before submitting
a scoring job. It verifies the snapshot with Hugging Face
`local_files_only=True` and exits nonzero if the weights are missing, before
submission or any generation run.

Set `STSAE_RESULTS` to the shared results directory and score a completion
JSONL file after generation.

```bash
uv run python -m stsae.steer.judge \
  --score "$STSAE_RESULTS/stage2/completions/entities/3/0.25.jsonl" \
  --out "$STSAE_RESULTS/stage2/scored/entities/3/0.25.jsonl"
```

Each scored row records the judge model, pinned revision, and prompt SHA-256.
Responses are cached by the full judge request hash. Re-grade from that cache
without loading the model using the same command with `--replay`; malformed
responses are retried twice and then written with `judge_error`, without score
values.
