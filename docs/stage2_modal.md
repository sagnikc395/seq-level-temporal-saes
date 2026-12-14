# Stage 2 on Modal

This launcher runs Pythia generation, H3 regeneration, and the pinned Qwen judge
in one Modal GPU function. The Pythia model and judge load sequentially on the
same GPU: the Stage 2 runner moves Pythia to CPU before vLLM loads the judge.
Inputs, Hugging Face weights, completions, judge responses, and CSVs live on a
persistent Modal Volume, so a rerun can resume after an interruption.

## Prepare the Modal Volume

Run these commands from the repository root. Install the Modal CLI and sign in
once with `uv tool install modal` and `modal setup`.

Create a Volume v2 and upload the behavior file, activation array, and its
manifest:

```bash
modal volume create stsae-stage2 --version=2

modal volume put stsae-stage2 \
  data/behaviors/multitoken_entity_v2.jsonl \
  inputs/multitoken_entity_v2.jsonl
modal volume put stsae-stage2 \
  runs/acts/stage2-entities/entities/hs9.npy \
  inputs/acts/stage2-entities/entities/hs9.npy
modal volume put stsae-stage2 \
  runs/acts/stage2-entities/entities/manifest.json \
  inputs/acts/stage2-entities/entities/manifest.json
```

To continue from completions or judge-cache files already on this machine, copy
the current output directory to the Volume once:

```bash
modal volume put stsae-stage2 results/stage2 results/stage2
```

Do not repeat that upload after the remote run starts; the Volume then holds the
newer checkpoint files.

## Run or resume

Set the pinned Pythia revision and use the alpha grid you chose for the
experiment. The values below match the existing completion filenames; change
them if your preregistered settings differ.

```bash
export PYTHIA_REVISION=50f5173d932e8e61f858120bcb800b97af589f46

uv run --with modal modal run scripts/modal_stage2.py \
  --revision "$PYTHIA_REVISION" \
  --alphas 0.0,5.8,11.6,17.3 \
  --h3-alpha 11.6
```

The launcher defaults to layer 8, seeds 0, 1, and 2, and the uploaded paths
above. Pass `--resume false` to regenerate completions instead of reusing
matching cached rows. To include arm 6, pass `--baseline-run` with its path on
the Volume.

Modal may stop a long run at its execution limit. Run the same command again;
the launcher reuses matching completion rows and the judge's request-hash
cache. Generation rows are flushed after each 16 new prompts, and the volume
is committed periodically. If an earlier completion was generated from
re-tokenized text, its prompt IDs will not match the frozen record IDs and
Stage 2 will regenerate that row.

## Collect results

Download the completed result directory back to the repository:

```bash
modal volume get stsae-stage2 results/stage2 results/stage2-modal
```

The Volume also contains `hf/`, which holds the pinned judge and Pythia model
cache. Keep that directory on the Volume for subsequent runs.

The Modal image installs a vLLM build compatible with the repository's locked
PyTorch 2.14 and the current CUDA toolchain. It does not use the `judge` extra
from `uv.lock`, which resolves to vLLM 0.2.5 and is too old for that stack.
