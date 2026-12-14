# Do Conv kernels use their width? Defined before any value was looked at. No training. Descriptive.

For each decoder kernel m with slots tau = 0..K-1, the **self slot** is the slot that writes to the position where the kernel fired (tau = 0 causal,
tau = 1 non-causal K=4).

Energy share of slot t: p_t = ||W[m, t]||^2 / sum_tau ||W[m, tau]||^2.

- **max share** = max_t p_t. **effective slots** = 1 / sum_t p_t^2, from 1 to K.
- **collapsed** = max share > 0.9 (onto any slot, not only the self slot).
- **parallel** = sum_{s<t} p_s p_t |cos(W[m,s], W[m,t])| / sum_{s<t} p_s p_t, so nearly empty slots count for little. Near 1: the slots repeat one
  direction (a smeared static feature). Near 0: they write different things.
- **off share** (secondary) = 1 - p_self. Spread evenly over K slots it is (K-1)/K (0.75 at K=4, 0.5 at K=2).
- **live** = fired at least once on the 128 held-out pile-10k documents (`recheck.py`'s encoder and activations).

Report over live kernels: count, median max share, median effective slots, share collapsed, median parallel, median off share, share with off
share > 0.5, mean energy share per slot.
Same numbers for the random initialization (the repo's smoothed-random-walk formula, seed 0) as a reference. That initialization spreads norm
evenly and its slots are **correlated by construction** (cosine to slot 0 of about 0.71, 0.58, 0.50), so parallel is read against it, not against 0.

**Runs.** Conv K=4, 50M, non-deduped, seeds 0-2 of: k=5 default (`bt16k-conv4-s*`), k=5 at 1M (`diag-convK4-dead1m-s*`), k=20 default
(`diag-convK4-k20-s*`); the non-causal k=5 seed 0. The `revive20` Conv runs get a second pass of the unchanged script when they finish.

**What it can say.** Several effective slots with low parallel: the kernels write different things at different positions. It does not say those
patterns are meaningful, and it says nothing about BatchTopK.
