# Does injecting a Conv-SAE kernel over four tokens steer better than one repeated vector? Frozen rule

Exploratory. It does not test H2 or H4: no judge, no AxBench arm, no held-out behaviors. The outcome is reported whatever it is.

## Setup
- `EleutherAI/pythia-160m` @ 50f5173. Conv K = 4 dictionary `bt16k-conv4-s0-b500M-nd`; BatchTopK dictionary `bt16k-batchtopk-s0-b500M`.
- Text: `NeelNanda/pile-10k` @ 127bfed, documents of at least 256 tokens, first 256 tokens, one per row. The first 300 are skipped (used for
  #15). The next 2,000 ("bag" slice) define motifs, targets and the activation norm. The next 64 ("score" slice) are the only ones scored.
- Motifs: 200 drawn with seed 0 from Conv atoms whose energy profile `eval/motifs.classify` does not call `onset` and that fire at least 100
  times on the bag slice (so that all of the 100 strongest positions below are real firings). Onset kernels are excluded because their trajectory is close to a repeated vector by construction.
- Injection: at `hidden_states[9]`, original positions P..P+3 with P = 128, the block index from `steer/clamping.py`. Strength is the total
  Frobenius norm g x m, m = median residual norm at that layer on the bag slice, g in {0.5, 1, 2, 4, 8}.
- Arms, all the same total norm: the five from `steer/clamping.build_trajectory` (trajectory, static_tau0, time_averaged, shuffled_tau,
  random_kernel) and `static_batchtopk`: the BatchTopK atom with the highest cosine to the motif's time-averaged kernel, repeated four times.

## Targets and metrics
- For each motif, take its 100 strongest firing positions on the bag slice (SAE index 14 to 250; original position p = index + 1). The bag
  for offset t (0..3) holds the tokens that actually came next after position p + t.
- **Ordered effect (primary):** change in log-probability, against the unsteered model, of the offset-t bag's tokens at position P + t,
  averaged over bag tokens, the 64 documents and t = 0..3.
- **Pooled effect (secondary):** the same with one bag holding all four offsets' tokens, at each of the four positions.
- **Fluency cost:** rise in cross-entropy on the real next tokens at positions P+4 .. P+35.
- Each motif's score per arm is the mean over the five strengths. Per-strength values are reported too.

## Comparisons
trajectory minus each of the other five arms, on both effects and on fluency cost, paired over the 200 motifs, 10,000 bootstrap resamples of
motifs (seed 42), Benjamini-Hochberg over the ten effect comparisons.

- **"The kernel's order steers better than one repeated slice"** only if trajectory minus static_tau0 on the ordered effect is positive, its
  95% interval excludes zero, BH-adjusted p < 0.05, and the interval of the fluency-cost difference is not wholly above zero.
- The same wording and conditions for trajectory minus static_batchtopk ("better than a BatchTopK direction").
- If trajectory does not beat random_kernel on the ordered effect (same three conditions: positive, interval excluding zero, BH-adjusted
  p < 0.05), no steering is shown at all and no comparison is read as a win.

## Known limits, stated in advance
- The targets come from the Conv motif's own firing positions. That favours the Conv arms over `static_batchtopk`, whose atom was not chosen
  to predict those tokens. A loss for BatchTopK here is weak evidence; a loss for the Conv trajectory is stronger.
- A log-probability shift on fixed text is not the quality of generated text.
- One seed, one injection position.
- Log-probability shifts grow with strength, so the average over strengths is dominated by the strongest settings. Per-strength values are
  reported, but the verdict depends mostly on g = 8.
- `random_kernel` draws from all 4,096 atoms, about a quarter of which are dead at 500M (live fraction 0.749). So that arm is partly "another
  motif" and partly "an untrained direction".
- `shuffled_tau` draws the identity order about 1 time in 24, so some of the 200 motifs give exactly zero against trajectory. They stay in,
  and the output counts them (`shuffled_equals_trajectory`).

## Gates before any score (a failure stops the run; nothing is read)
1. Injecting a random vector changes `hidden_states[9]` at P..P+3 by that vector (max error < 1e-3 x its norm) and leaves earlier positions unchanged.
2. Strength zero reproduces the unsteered logits exactly.
3. All arms' trajectories have the same norm (1e-5).
4. Conv FVE on the bag slice (index 14 on) above 0.6.
5. `decode` of a single active code writes `kernels()[m, t]` at offset +t and nothing before it or after offset +3.
