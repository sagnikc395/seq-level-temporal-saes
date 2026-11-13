# Stage 2 judge

Use the open-weight `Qwen/Qwen2.5-3B-Instruct` judge, pinned to
`3ca5f5bff0f44b2b436a9aba99b900ab157c9a27`. It is deterministic under greedy
decoding, costs no API credits, and can run with no network after its weights
are staged. Its smaller size is a known quality tradeoff; report its identity
with the scores as required by PLAN.md 7.

Stage the snapshot from Unity's network-enabled CPU partition:

```bash
source env.sh
mkdir -p logs/stage2
sbatch scripts/slurm/stage_judge.sbatch
```

Weights are stored in `$HF_HOME` under `$STSAE_ROOT` on shared scratch. The
generation job writes completions to `$STSAE_RESULTS/stage2/completions/`;
scoring is a separate job that reads those files, so re-grading does not
regenerate text. The scoring CLI and per-record prompt-hash field are part of
#20; they are not implemented yet. The pinned model revision is ready for that
integration.

Run `bash scripts/slurm/preflight_judge.sh` on the login node before submitting
a scoring job. It verifies the snapshot with Hugging Face
`local_files_only=True` and exits nonzero if the weights are missing, before
submission or any generation run.
