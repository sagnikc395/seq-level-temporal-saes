# Why the deduped model's clean cross-entropy was 5.05 against 3.59

**Cause: `EleutherAI/pythia-160m-deduped` gives the end-of-document token (`<|endoftext|>`) effectively zero probability.**
The windows `evaluate.py` scores are packed with that token between documents. Debugging, not a preregistered result.

## Evidence
The same 8 windows (`stream_windows`, seed 999) through both models:
- The token ids are identical, and the COOK and Mac copies of the weights hash to their Hugging Face blob names.
- Both stored values reproduce: 3.594 (non-deduped) and 5.0515 (deduped).
- Per window, batch of 8, one at a time, reversed batch, eager attention, CPU and a second machine all agree. No compute fault.
- There are 4 end-of-document targets among 2,040 positions, all in windows 0 to 3. The deduped model's mean loss on them is **744.8 nats**;
  the non-deduped model's is 3.6. Everywhere else: 3.598 against 3.594. That is the whole gap (4 x 744.8 / 2040 = 1.46).

This fits reports that the pre-shuffled deduped training data has no end-of-document tokens
([EleutherAI/pythia issue 175](https://github.com/EleutherAI/pythia/issues/175), open); we have not checked the training data ourselves.

## What it affects
- **Deduped CE-loss recovered: do not quote it.** It includes those 4 targets. Recomputing without them needs no training; not done yet.
- **FVE:** the activations are computed correctly, so deduped FVE stands as a number.
- **Comparing FVE across the two models:** in these windows the non-deduped model has very large hook 9 activations at the end-of-document
  token (norm about 179 against about 25), and those 4 positions hold 6.9% of its variance. The deduped model: 0.2%. This is from
  only 4 positions, so measure it on a full shard before quoting it.

## Scripts
`ce_check.py` (both models on both sets of windows), `ce_diag.py` (the five conditions; read order fixed in its docstring) ran on COOK.
`ce_local.py` (exploratory, written after `ce_diag` was read) reads `ce_diag.json`, which `ce_diag.py` writes; it is not committed
because it holds dataset text as token ids.
