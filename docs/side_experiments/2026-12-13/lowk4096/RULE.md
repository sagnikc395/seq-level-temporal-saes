# Is the k=5 Conv lead more than atom count and dead features? Rule fixed 2026-12-13 before the runs.

Same setup as lowk/RULE.md (50M, non-deduped, hook 9, dead 1M, seeds 0-2). New arm: BatchTopK M=4,096 k=5 (label bt4096-k5-dead1m):
Conv's atom count and firing rate, a quarter of its parameters. Compared with convK4-dead1m (Conv K=4, M=4,096, k=5).
**Read** on stored and held-out FVE, paired by seed: if BatchTopK-4096 is within 0.003 of Conv or above it in all three seeds, the k=5 lead
comes from atom count and dead features. If it is below Conv by more than 0.003 in all three, the lead survives that confound (the 4x-writes
confound remains). Otherwise mixed. Can only shrink or confirm an existing lead. **Predicted** (guess): mixed or survives.

**Added before launch (review).** The held-out read is recheck6, run after big4 and this control both finish. Run ids keep the job
template's `bt16k-` prefix although M=4,096.
