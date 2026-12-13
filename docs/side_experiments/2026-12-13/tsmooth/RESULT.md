# Smear-controlled smoothness: result (job 10737). Rule: [RULE.md](RULE.md)

Both self-tests passed. Held-out documents, 50M, seeds 0-2.

| Conv setting | Conv | BatchTopK and T-SAE given the same smear | verdict | against T-SAE alone |
|---|---|---|---|---|
| K=4, k=5 (less matched) | 0.645-0.667 | 0.816-0.866 | mechanical | mechanical |
| K=4, k=20 | 0.730-0.762 | 0.796-0.849 | mechanical | mechanical |
| K=4, k=20, revival 1M | 0.730-0.759 | 0.791-0.845 | mechanical | mechanical |
| K=2, k=20, revival 1M | 0.596-0.636 | 0.715-0.782 | mechanical | mechanical |

**Conv's higher raw smoothness comes from the spreading.** Given the same spread, BatchTopK and T-SAE are smoother than Conv in every seed.

T-SAE high-level atoms (descriptive): unsmeared smoothness 0.39-0.42, against 0.23-0.47 for the same index range in BatchTopK. No clear difference;
the range is seed-noisy. Raw, all atoms: T-SAE 0.53-0.60, BatchTopK 0.50-0.58.
