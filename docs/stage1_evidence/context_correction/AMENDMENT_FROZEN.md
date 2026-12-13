# Additions to PREREGISTRATION.md (frozen by hash before any #15 run; PR to follow)

Per that file's own rule these go in as a PR reviewed by the other two owners.

## A. Section 8 (column registry), new rows

| `results/stage1/context_correction.csv` | `variant` | which correction, or a difference of two at equal weight count | #15 |
| `results/stage1/context_correction.csv` | `lag` | tokens back | #15 |
| `results/stage1/context_correction.csv` | `error_removed` | 1 - SSE_ctx / SSE_base on evaluation documents | #15 |
| `results/stage1/context_correction.csv` | `ci_lo` | 2.5% document-bootstrap bound | #15 |
| `results/stage1/context_correction.csv` | `ci_hi` | 97.5% document-bootstrap bound | #15 |

## B. Section 10 (amendment log), row 1: #15, recorded before any real run

| 2026-12-12 | #15 (context correction) recorded before any #15 run on a real SAE. **Status:** descriptive throughout; point values and 95% intervals only, no presence/absence call at any lag, and it decides none of H1 to H4. **Code:** main `b9d67c5`; `context_correction.py` sha256 `0d04cff04fbaa5616f885117c1d05a938892775d60166a4b5ebc989041e928bf`, `lag_lift.py` sha256 `d640c231d9841cd5c4fd8e93b533023d45557f44db5db7daf3d0e1f38d580a27`; their constants are unchanged (MAX_TAU 8, MIN_MARGINAL 20, R_NULL 20, Q_FDR 0.10; 10 epochs, lr 5e-3, weight decay 1e-3, batch 256, fit seeds 0 and 1, 2000 bootstrap draws). **Pair selection** (fit documents only): symmetric screen q <= 0.10 with at least 10 co-occurrences, one-sided sign test over documents with BH at q = 0.10 and at least 5 documents with a nonzero difference, lift at least 2 times the reverse lift. **SAEs:** the 500M BatchTopK dictionaries (k = 20, M = 16,384, hook 9): non-deduped seed 0, deduped seed 0 beside it; seeds 1 and 2 reported if run, not pooled. **Documents:** `NeelNanda/pile-10k` at revision `127bfedcd5047750df5ccf3a12979a47bfa0bafa`, one document per row, the first 300 documents in dataset order with at least 256 tokens (200 fit, 100 evaluation), truncated to 256 tokens. **Known-answer gate** (decided 2026-12-08, non-deduped): `results/stage1/context_correction.csv:error_removed` for `diagonal` at lag 1 is below 0.01; `results/stage1/context_correction.csv:ci_lo` is above 0; `diagonal - shuffled past` is above 0; and `diagonal` at lag 1 is above `diagonal` at lag 32. The raw value is compared with the paper's 0.89% only if `diagonal, shuffled past` is within 0.001 of zero; otherwise `diagonal - shuffled past` is compared. A failed gate is reported with its numbers. **Reported:** at lags 1, 2, 4, 8, `pairs - diagonal_top` (main), `diagonal+pairs - diagonal+symmetric`, `pairs - random_pairs`. Zero selected pairs at a lag is reported as such. Nothing here is changed after a value is read. | #15; the code (PR 138) computes these and applies none of them. |

**Disclosure, to sit under the row:** a separate side measurement regressed the deduped 500M SAE's residual on earlier **activations** (not SAE codes, no pair selection): a dense past-only map removed about 10% of the k = 20 residual, and about 1.7% once the current position was also given. No lag lift, pair list or context correction has been computed on any real 16k dictionary. The extra gate conditions were written on 2026-12-08, before both numbers; the "within 0.001 of zero" bound is new in this row.

## C. Section 10, row 2: H4 arm 6 without Persistent SAE

| 2026-12-12 | §5, arm 6: the feature pool is T-SAE features only, because no Persistent SAE is trained (owner's decision, 2026-12-12). Recorded before any arm 6 or arm 7 score exists. The selection rule, the rescaling and every threshold are unchanged. `AUC(arm 7) - AUC(arm 6)` is reported as a **deviation from the frozen definition**: a smaller pool lowers or equals arm 6's validation selection score; its effect on steering AUC is not determined, and it plausibly favours arm 7. The report says so beside the number. | Owner's decision. |
