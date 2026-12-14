# #97: fresh reader results, strata, example pairs and near-duplicates

Rules were committed first, in [`../rules_97_98.md`](../rules_97_98.md). No second test read: everything comes from the saved scores and the two data files.

```
HF_HUB_OFFLINE=1 uv run python analysis/workshop_report.py --fresh <fresh structural_v1.jsonl> --archived <archived structural_v1.jsonl> --out docs/stage1_evidence/issue-97
uv run python -m stsae.measure.workshop_paired --metadata docs/workshop_results/test_metadata.json --data-file <fresh> --out /tmp/paired.json && cmp /tmp/paired.json docs/workshop_results/paired.json
```

Neither data file is in git. The script refuses any file whose sha256 differs from `618276561e12…` (fresh, kept on COOK) or `417363101f97…` (archived).

## Results

Fresh test split, 1000 records from 500 documents, 10,000 document resamples. `strata.csv` has the full table.

| Reader | AUROC |
|---|---|
| single, at τ* = 3 | 0.765 |
| shared weights | 0.825 |
| separate weights | 0.807 |

| Contrast | Value | 95% interval |
|---|---|---|
| shared − separate (primary) | +0.0177 | +0.0084 to +0.0270 |
| shared − single | +0.0597 | +0.0452 to +0.0738 |
| separate − single | +0.0420 | +0.0276 to +0.0563 |

Select-split AUROC for τ = 0 to 3: 0.765, 0.769, 0.771, 0.784. τ* = 3 is at the edge of the confirmatory range, and the range was not widened.

Strata are descriptive, with no multiplicity correction.

## Near-duplicates

| Check | Documents | Highest containment | ≥ 0.5 | ≥ 0.2 |
|---|---|---|---|---|
| fresh against archived | 2000 | 0.69 | 3 | 22 |
| fresh test against fresh fit and select | 500 | 0.81 | 1 | 4 |

- **The fresh sample is not free of near-duplicates.** The exact-hash audit in the freeze note could not see them. The highest matches are site boilerplate (a "JavaScript is off" notice, an unsupported-browser notice) and templated articles (two German submarines).
- **The headline does not move.** Dropping the 3 test documents that hit (994 records left): shared − separate +0.0173 [+0.0082, +0.0266], shared − single +0.0592 [+0.0447, +0.0736].
- The known answer holds: the archived file against itself gives 2000 full matches, and 4 archived documents also hit another archived document.
- A copy of half a window scores about 0.49 and would be missed.

## Gate

| Condition | Observed | Result |
|---|---|---|
| Overall contrast reproduces +0.0177 [.0084, .0270] | yes; `paired.json` is byte-identical with the new guard | PASS |
| Stratum counts sum to the test total | 500 + 500 and 264 + 212 + 524 | PASS |
| Intervals resample documents | guard added to `bootstrap()` after the read | PASS |
| Planted shared advantage, and same-noise case | `tests/test_workshop_paired.py` | PASS |
| Record-level resampling is refused | `test_record_level_resampling_is_refused` | PASS |
| Archived against itself finds 2000 | 2000 | PASS |
| A planted copy is flagged | one-token substitution, `tests/test_workshop_report.py` | PASS |
| "Compare every record's 256-token prefix" | replaced by 8-gram containment, because pair members differ by one token and an exact prefix test would miss that | DEVIATION |

`workshop_paired.py` as it ran at the test read has sha256 `19c0f755e4760b00ffe99f25c9e7e7d11c5aae77837e42001c282943cb45a898`; this branch adds the guard and a label check to it.

## Example pairs

`pairs.json` has the tokens from the opener to the readout. Selected by rule; illustrative, not typical. The shared reader ranks the open member above the closed one in 483 of 500 test pairs, so the failure case is rare.

## Added after review (2026-12-08)
Post hoc, not in `rules_97_98.md`: `neardup.json` now also counts near copies inside the original sample that involve a test document. 4 documents have a near copy (two pairs: fit-fit and fit-select); 0 involve the test split.
