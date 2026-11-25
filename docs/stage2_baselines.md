# Stage 2 baseline features (arm 6)

Arm 6 selects from the token-local decoder features of T-SAE and Persistent
SAE. Concatenate feature activations and decoder rows in that order, then use
`select_feature` on validation examples: choose the feature with the largest
positive-minus-negative mean activation, breaking ties at the lowest index.
Test examples are reserved for scoring. The selected decoder direction is
repeated across the K slices and rescaled to total norm α.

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
