# Smoothness of Conv codes against BatchTopK and T-SAE given the same smear. Written before any value of this script.

**Already seen:** the stored `smoothness` values (BatchTopK 0.49-0.55, T-SAE 0.53-0.59, Conv K=2 0.59-0.64, Conv K=4 0.66-0.76, higher at k=20).
That measure favours Conv by construction: each firing is spread over K positions, so neighbours share contributors whatever the content.
**No training.** T-SAE dictionaries are the existing ones.

**Measure** (the repo's, `eval/core.py`): contribution c[t, m] = sum_tau z[m, t-tau] * ||D[m, tau]||; smoothness = mean cosine between c[t] and
c[t+1] over positions 14 and later.

**Smeared baseline.** For each Conv run, its tap profile w[tau] = firing-weighted mean of ||D[m, tau]|| over kernels, counts from the 128 held-out
documents. BatchTopK and T-SAE codes (K=1) are given that one profile: c[t, m] = sum_tau z[m, t-tau] * w[tau].

**Data.** 128 held-out pile-10k documents (`recheck.py`'s encoder), non-deduped, 50M, seeds 0-2.

**Arms.** Conv: K=4 k=5 default; K=4 k=20 default; K=4 k=20 1M; K=2 k=20 1M. Baselines: BatchTopK k=20 default, BatchTopK k=20 1M, T-SAE k=20.

**Self-tests, checked first; any failure voids the run.** (1) Unsmeared smoothness on `recheck.py`'s 64 training-cache batches reproduces every
run's stored `smoothness` within 0.001. (2) A profile of [1, 0, 0, 0] leaves a baseline's smoothness unchanged (within 1e-4 of its own-norm value; the baseline decoders are unit norm).

**Read**, per Conv setting, against the three baselines each smeared with that setting's profile (paired by seed):
- "Smoother beyond the smear": the lowest Conv seed is above the highest smeared value of all three baselines.
- "Mechanical": the highest Conv seed is at or below the highest smeared baseline value.
- Otherwise: mixed.
Raw and smeared values all reported. The k=5 setting is less matched (its baselines carry 4x as many smeared codes) and is labelled so.

**Secondary, also fixed now.** The same three-way reading for Conv against smeared **T-SAE alone**.

**T-SAE's high-level atoms** (descriptive, outside every verdict). The temporal term acts only on atoms [0, 3277) (`tsae.py`: the first
round(0.2 x 16384)). Report unsmeared smoothness on that index range for T-SAE and for both BatchTopK arms (where it is an arbitrary subset of the
same size), with the share of positions with no active atom in the range (those count as cosine 0).

**Pre-run note, synthetic codes, no real data.** Independent random codes score 0.08; spread with a flat [.4, .3, .2, .1] profile they score 0.73.
Real profiles are more concentrated. This is why the smear control is needed. The `profile` in the output is a share of **norm**, not of energy, so
it is not the same quantity as `tmass`'s energy shares.

**What it can say.** Only how alike neighbouring positions' codes are. Higher is not by itself better: it says nothing about meaning.
