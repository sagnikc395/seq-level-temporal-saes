# What do the kernel's extra taps add, when revival is the same? Written before the runs.

**Why.** `RULE_bt5.md`'s comparator (16,384 atoms) stayed mostly dead even at 4M (live 0.09-0.17), so its margin is largely Conv's revival.
BatchTopK with **4,096 atoms, k = 5, `dead_after_tokens` 1M** matches Conv in M, k, firing rate and revival. K (1 against 4),
parameters (x4 in Conv) and writes (x4 in Conv) differ, so it is **not** parameter- or write-matched: it isolates what the three extra taps add at equal fresh codes, and is not a
fair-budget comparison with the baseline. 50M, non-deduped, seeds 0-2, otherwise as `diag-bt-M4096-k5`.

**Read.** Per seed pair, Conv dead1m (0.7797, 0.7780, 0.7789) minus this, on stored FVE and on held-out FVE (`recheck.py` part B).
- "The extra taps add reconstruction at matched revival" only if all three pairs are positive on both; the size is reported.
- "They do not" if all three pairs are within +/-0.003 on both. Otherwise: unclear.
Live fraction and writes are reported for both. Held-out FVE comes from one final rescoring pass (`recheck.py` unchanged), run after all
training ends and before the cutoff.

**Seen before writing:** at 10M, BatchTopK 4,096/k=5 seed 0 is 0.7189 (live 0.32) against Conv 0.7333-0.7373.

**Predicted** (guess): FVE 0.74-0.77, live 0.50-0.70; Conv ahead by 0.01-0.035.
