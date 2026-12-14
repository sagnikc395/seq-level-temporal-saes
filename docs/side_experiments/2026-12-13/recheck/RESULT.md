# Score recheck: result (job 10619). Rule: [RULE.md](RULE.md)

58 evaluated runs, own encode/decode/FVE/L0/writes/live code, from the saved weights.

**A. Same windows: 56 of 58 pass.** Largest difference on a passing run: FVE 2.3e-7, L0 1.1e-5, writes 4.8e-5, live fraction 0. The two that
fail, `batchtopk-s0-b50M-const16` and `-const8b` (diagnostic runs, in no comparison), were scored by `train_variant.sbatch` with
`--n-batches 256`, not 64; that is the likely cause (not rerun with 256).

**B. Other text (pile-10k): passes in all six cells.** Conv - BatchTopK gap, stored -> pile-10k: non-deduped 50M 0.128 -> 0.142, 150M 0.101 ->
0.113, 500M 0.087 -> 0.098; deduped 50M 0.125 -> 0.136, 150M 0.095 -> 0.105, 500M 0.077 -> 0.084. The gap is a little larger on other text.

**C. Cross-entropy: untrained positions do not explain Conv's deficit.** Loss-recovered deficit (BatchTopK - Conv), all positions / G only:
nd 50M .206/.208, 150M .153/.154, 500M .125/.126; dd 50M .261/.262, 150M .179/.178, 500M .134/.134.
On pile-10k at 500M: non-deduped BatchTopK 0.940, Conv 0.814; deduped 0.942, 0.808 (the first usable deduped figures: no end-of-text token).

**Not covered.** The stored `loss_recovered` values (8 training-corpus windows) were not recomputed; C is pile-10k on 128 documents, where the
500M non-deduped deficit is 0.125 against 0.083 stored. BatchTopK k=5 seeds 1 and 2 finished after the job listed the runs. Smoothness not checked.

**Latest run (job 10797, `recheck6.json`, 2026-12-13).** 113 runs, script unchanged. The same two `const` runs fail; every other run passes A.
