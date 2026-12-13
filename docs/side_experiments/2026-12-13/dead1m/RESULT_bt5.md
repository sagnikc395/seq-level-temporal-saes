# BatchTopK k=5 with matched revival: result. Rule: [RULE_bt5.md](RULE_bt5.md)

**The rule is met, but this is not yet evidence of a Conv advantage:** the baseline did not revive. The 4,096-feature control
([RULE_bt4096.md](RULE_bt4096.md), not run) is what would settle it.

| Seed | Conv dead1m FVE (stored / held-out) | BatchTopK dead4M (stored / held-out) | difference | BatchTopK live |
|---|---|---|---|---|
| 0 | 0.7797 / 0.7544 | 0.7329 / 0.6994 | +0.047 / +0.055 | 0.09 |
| 1 | 0.7780 / 0.7514 | 0.7381 / 0.7037 | +0.040 / +0.048 | 0.11 |
| 2 | 0.7789 / 0.7543 | 0.7343 / 0.7024 | +0.045 / +0.052 | 0.17 |

All three pairs positive on both, so by the rule **Conv is ahead at 5 codes per position** (cross-entropy on 128 documents agrees: 0.780-0.785
against 0.708-0.723). Read with:
- The baseline stayed mostly dead even with the matched threshold, so it did not get the help Conv got.
- Without Conv's revival change the two nearly tie: held-out 0.704-0.708 (Conv, 10M) against 0.699-0.704 (BatchTopK, 4M).
- Conv writes about 20 entries per token here and BatchTopK about 5, with equal parameters. At equal writes (k=20) BatchTopK is far ahead (0.86
  against 0.78).

**Predictions mostly missed:** FVE below the predicted 0.735 on seeds 0 and 2; live fraction below 0.15 on seeds 0 and 1.

**Revival loss, for the record.** It is the squared error of rebuilding the residual from dead features, so lower means the dead features fit the
residual better. In the last 2,000 steps its ratio to the reconstruction loss is 0.34-0.38 here (about 0.98 for Conv and 0.58 for this
configuration at the 10M threshold). Why the baseline's features still stay unused is not established.
