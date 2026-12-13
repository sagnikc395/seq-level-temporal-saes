# Conv K=4 with 16,384 kernels: is it the longer kernel or the smaller number of kernels? Written before these runs, after `revive20` training.

**A diagnostic, not a fair comparison: 4x the parameters and 4x the writes of BatchTopK.** Advisor-approved.

Conv K=4, M=16,384, k=20, causal, `dead_after_tokens` 1M, 50M, non-deduped, seeds 0-2, against BatchTopK k=20 at 1M (`bt-k20-dead1m`, stored FVE
0.864-0.868, already seen) and Conv K=4 M=4,096 at the same settings (stored 0.819-0.820, already seen).

**Read**, paired by seed, on stored and held-out FVE (`recheck.py`, script unchanged):
- "Width costs at equal kernel count" only if all three seeds are below BatchTopK on both measures (under -0.003).
- Level or above is **not** a Conv win (4x parameters); it only means the gap came from having fewer kernels.
- Report live fraction and the change from M=4,096.

**Predicted** (guess): FVE 0.83-0.85, below.
