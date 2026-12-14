# Is K=4 held back by the write budget? Conv with 20 kernels per token. Written before the runs.

**Designed after the kernel-width sweep**, which showed reconstruction falling as k = 20/K shrinks. **This is not the registered budget**
(PREREGISTRATION and PLAN.md match writes per token, k = 20/K). It matches codes per token, which is how HANDOFF.md and the pilot CLAUDE.md read
("nonzero code entries per token match baseline L0"). Descriptive either way; which budget is primary is the user's decision.

**Runs.** Conv K=4, M=4,096, **k=20**, causal, 50M, non-deduped, hook 9, default settings (`dead_after_tokens` 10M, lr 3e-4), seeds 0-2.
Compared, seed by seed, with BatchTopK k=20, 16,384 atoms, default revival (`bt16k-batchtopk-s{0,1,2}-b50M`).

| | Conv | BatchTopK |
|---|---|---|
| parameters (decoder) | 4,096 x 4 x d | 16,384 x d |
| codes per token | 20 | 20 |
| writes per token | about 80 | 20 |

**Read.** On stored FVE and on held-out FVE (one final `recheck.py` pass, script unchanged, after all training ends), Conv minus BatchTopK:
- "Conv is above" only if all three pairs are positive on both.
- "Level" if all three are within +/-0.003 on both.
- "Below" if all three pairs are below -0.003 on both. Otherwise: mixed.
Cross-entropy from the same pass. Live fraction and measured writes reported.

**What it would mean.** Level or below: the kernel adds nothing even with four times the writes. Above: the write budget is what holds Conv back.

**Predicted** (guess): FVE 0.80-0.85, below BatchTopK (0.864).
