# Two follow-ups to the steering test (`../steer/RULE.md`). Frozen before the first test's result was read

Exploratory; not H2 or H4. Same model, dictionaries (`bt16k-conv4-s0-b500M-nd`, `bt16k-batchtopk-s0-b500M`), text slices, injection layer,
strength grid g in {0.5, 1, 2, 4, 8} x median norm, total-norm matching and gates 1 to 5 as the first test. Both outcomes are reported whatever
they are.

Gate 4 is inherited: the first test asserts it before writing its output, and this job refuses to run without that file. Added gate for part B: generation at strength zero is token-for-token the unsteered generation.

## A. Targets chosen by BatchTopK (removes the first test's bias towards Conv)
- Motifs: 200 BatchTopK atoms drawn with seed 0 from those that fire at least 100 times on the bag slice. Targets per offset t are the tokens
  that came after position p + t for the atom's 100 strongest positions p, exactly as for Conv atoms before.
- Partner: the Conv kernel, among atoms firing at least 100 times on the bag slice, whose time-averaged slice has the highest cosine with the
  BatchTopK atom. Onset kernels are **not** excluded here: the partner is the nearest feature, whatever its shape.
- Arms: `bt_static` (the atom repeated four times), `conv_trajectory`, `conv_static_tau0`, `bt_random` (another BatchTopK atom, repeated).
- Metrics, scoring documents (64), fluency cost, bootstrap over motifs and Benjamini-Hochberg as before; the family is the three comparisons of
  `conv_trajectory` with the other arms on the ordered and pooled effects, plus `bt_static` - `bt_random` on the ordered effect (seven).
- **"A Conv trajectory steers better than the BatchTopK atom on BatchTopK's own targets"** only if conv_trajectory - bt_static on the ordered
  effect is positive, its interval excludes zero, BH p < 0.05, and the fluency-cost interval is not wholly above zero. The reverse sign under the
  same conditions reads "the BatchTopK atom steers better". If bt_static does not beat bt_random (same three conditions), no steering is shown and
  nothing is read.
- Read together with the first test: if each dictionary wins only on the targets it chose, that is a selection effect and is said so.

## B. Generation (the same question on generated text)
- Prompts: 64 documents of the score slice, their first 32 tokens (no padding). Inject at the last four prompt positions (28 to 31), then
  greedy decoding of 32 tokens. The hook acts on positions 28 to 31 only.
- Motifs: the first 100 of the first test's 200 (same sample, same targets). Arms: trajectory, static_tau0, static_batchtopk, random_kernel, and
  `static_profile` (the kernel's time-averaged direction, scaled at each of the four positions to the kernel's slice norms).
- Success: fraction of the 32 generated tokens that are in the motif's pooled target bag (all offsets), minus the same fraction without
  injection. Fluency cost: the unsteered model's mean next-token cross-entropy over the generated tokens, minus the same without injection.
- Each motif's score per arm is the mean over strengths; per-strength values are reported. Comparisons: trajectory minus each other arm, paired,
  bootstrap over motifs, Benjamini-Hochberg over the four success comparisons.
- Win rule and the random-kernel condition as in the first test (success in place of the ordered effect).
- The last injected position sets the first generated token, and many kernels put more energy there. So **"a direction that changes over the
  positions generates better"** is said only if trajectory also beats `static_profile` under the win rule. Beating the even-energy arms alone
  is reported as possibly due to where the energy sits.
- Known limits: the targets come from the Conv motif; greedy decoding only; a token match is not a judged behavior; strong injections can push
  any arm into repetition, which the fluency cost records.
