# Stage 2 baseline features (arm 6)

Arm 6 is an optional stretch baseline. The frozen 2026-12-12 amendment uses
the token-local T-SAE feature pool only because no Persistent-SAE checkpoint is
available. `stsae.steer.run_stage2` accepts a T-SAE run with `--baseline-run`,
encodes select examples in that checkpoint's saved scale convention, and uses
`select_feature` to choose the largest positive-minus-negative mean activation
(ties go to the lowest feature index). Test examples are reserved for scoring.
The selected decoder direction is repeated across the K slices and rescaled to
total norm α.

`load_baseline_dictionary` reads `W_dec` from a `dictionary.safetensors` file
and requires its `layer` metadata to match the target layer and its width to
match the target model. Author checkpoints must be exported to this format
before loading.

No trained arm 6 checkpoint or score is included yet. `src/stsae/models/tsae.py`
is this project's reimplementation; the arm 6 CSV row is example data marked
with `git_sha=example`, not a measurement. The [T-SAE authors' repository](https://github.com/AI4LIFE-GROUP/temporal-saes)
describes a released Gemma-2-2B checkpoint, which does not match this project's
Pythia-160M layer-8 target, so it was not used. No Persistent-SAE author
checkpoint is present in this repository. The checkpoint provenance must be
recorded before reporting arm 6 results.
