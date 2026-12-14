# Stage 2 run

`stsae.steer.run_stage2` runs one behavior end-to-end. It checks the activation
manifest and dataset checksum, fits directions on `fit`, generates and judges
matched `test` prompts, then writes the H2 and H3 CSVs. Arm 7 remains cut.
Arm 6 is a stretch baseline: pass `--baseline-run` with a compatible T-SAE run
to include it. Synthetic records are refused.

Install the run dependencies first:

```bash
uv sync --extra cluster --extra judge --extra dev
```

Extract the model states first. For Pythia layer 8, hidden-state hook 9 is the
state injected by Stage 2 layer 8:

```bash
uv run python -m stsae.measure.extract \
  --behavior entities --hooks 9 --run-id stage2-entities \
  --out-dir runs/acts --batch-size 16 --model-revision "$PYTHIA_REVISION"
```

Stage the pinned judge with `docs/stage2_judge.md`, then run from the login or
compute environment with the pinned model weights available locally. The plan
requires a shared alpha sweep, but the repository does not freeze numeric alpha
values. Choose and record them before scoring; the runner requires at least two
values including 0 and enforces the same grid for every injection arm:

```bash
uv run python -m stsae.steer.run_stage2 \
  --records data/behaviors/multitoken_entity_v2.jsonl \
  --activations runs/acts/stage2-entities/entities/hs9.npy \
  --revision "$PYTHIA_REVISION" --layer 8 \
  --alphas "$STSAE_ALPHA_0" "$STSAE_ALPHA_1" "$STSAE_ALPHA_2" \
  --h3-alpha "$STSAE_H3_ALPHA"
```

The judge scores up to 32 completions per vLLM call by default. Change this
with `--judge-batch-size` if the available GPU needs a smaller batch.

Use the pinned model revision. Each record needs a
`fit`, `select`, or `test` split. The fit split needs at least 100 positive
records. The activation manifest must come from the same dataset and model
revision. To include stretch arm 6, add `--baseline-run <T-SAE-run>`; its
checkpoint must use hidden-state hook 9, the same model revision, and the
Stage 3 sink and scale convention. Keep each `doc_id` in one split. The runner
retains original record fields when it joins generations and judge scores, so
the sweep can resample matched documents and prompts.

`arms.csv` stores the paired arm-3-minus-arm-2 AUC and seed × prompt interval
on arm 3 rows. `regeneration.csv` stores per-lag H3 values plus the later-lag
mean and its held-out-example interval plus direction-shuffled null interval.
Both CSVs record the bootstrap count, and the runner requires at least 10,000
draws. H3 rows repeat values for each lag and shuffle seed. By default,
interrupted runs reuse valid generated rows and judge responses. Use
`--no-resume` to regenerate completions. The runner requires a 40-character
model commit SHA, checks the judge weights before loading the model, and
records the generation model and revision with each saved completion. It runs
generation and H3 before scoring, then moves the generator to CPU so it does
not compete with vLLM for GPU memory. Do not run behavior jobs concurrently:
each run merges its rows into the same Stage 2 CSVs.

To run this experiment on Modal, including the local judge and persistent
resume files, follow [the Modal Stage 2 guide](stage2_modal.md).
To judge saved completions on a Google Colab A100 without rerunning
generation, run [the Stage 2 judge notebook](../notebooks/stage2_judge.ipynb).
