# Is the remaining off-slot content learned or left over from the random start? Post hoc; written after `tfreq`, before any value here.

Each run's starting decoder is rebuilt from its seed: `train()` calls `torch.manual_seed(seed)` and the only later draw from the global generator
before the weights are set is `ConvSAE._init_weights`'s `randn(M, d, K)`.

Per kernel: **off retained** = cos^2 between the final and starting decoder, over the non-self slots joined into one vector: the share of the
off-slot energy lying along where it started. **full cos** = cosine over all slots. **control** = off retained against a different kernel's start.
Kernels are live ones split into firing-count quartiles exactly as in `posthoc_freq.py`.

**self retained** (report only) = cos^2 between the final and starting firing slot. **full control** = |cos| between each kernel's final state and a
different kernel's start.

**Rebuild check, per run:** median full cos in the run's rarest quartile >= 10 x median full control. A run that fails is reported as "rebuild
failed" and excluded; it is never read as "learned".

**Read** on the top quartile, all seeds of each causal setting: median off retained >= 0.5 = the off-slot content is mostly left over;
<= 0.1 = mostly learned; between = partly each.

**What it can say.** "Learned" only means "not left over from the start". The top quartile's parallel is 0.53-0.59, so learned off-slot content may
repeat the firing slot's direction across tokens (a smeared static feature, not a temporal motif). Read it with parallel.
