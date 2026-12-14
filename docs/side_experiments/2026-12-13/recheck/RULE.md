# Are the Conv and baseline scores computed correctly? Pass rule, written before the recomputation

Own encode, decode, FVE, L0, write count, live fraction and cross-entropy, from each run's `dictionary.safetensors`. The repo is used only to
load the training-cache batches (same loader, seed 1234, 64 batches of 16 windows that `evaluate.py` used). Every run under `$RESULTS` whose
`metrics.json` was written by `evaluate` (has `n_positions_G`) at hook 9 is checked.
The pile-10k cross-entropy of the deduped model has no end-of-text token in it, so it is also the first usable deduped cross-entropy figure. It
is pile-10k, not training windows, and is labelled so.

**A. Same windows.** A run passes if |FVE - stored| < 0.001, |L0 - stored| < 0.05, |writes on G - stored| < 0.1 and |live fraction - stored| < 0.005.
**B. Other text.** 300 pile-10k documents (first 256 tokens, one per row; the #15 activation files). Not checked for overlap with training
data. The Conv-minus-BatchTopK FVE gap passes in a cell (model, token budget) if it has the same sign as the stored gap and differs by under 0.02.
**C. Cross-entropy**, on 128 of those documents, two ways: (all) every position after the first is replaced, as `loss_recovered` does; (G) only
positions 15 and later are replaced and scored. The autoencoders are trained on G only. If Conv's loss-recovered deficit against BatchTopK is
more than one third smaller under (G) than under (all) in a cell, the (all) column is reported as partly an artifact of untrained positions.

Everything is reported, including failures. Nothing stored is edited.
