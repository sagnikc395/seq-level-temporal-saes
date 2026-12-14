# Rules for #97 and #98, fixed before the runs (2026-12-08)

Committed before any of the checks below is run. Already known when written: the fresh test results in `docs/workshop_results/paired.json` (including the strata), and both values of the `twodir` 0.03 calibration cell.

## Strata (#97)
- Records, documents, point estimate and 95% document-bootstrap interval for shared - separate and shared - single.
- Every row is labelled "descriptive; no multiplicity correction". Agreement in sign is not cited as evidence.
- Delimiter x distance cells are not computed. Both members of a pair must fall in the same stratum (asserted).
- #97 says every stratum is under 150 records. That is wrong: they are 500 and 500 by delimiter, and 264, 212 and 524 by distance.

## Near-duplicates (#97)
- One entry per `doc_id`: the set of distinct token 8-grams from the 256 token ids of both members.
- Containment = |A and B| / min(|A|, |B|). A hit is containment >= 0.5. Also report the maximum and the count >= 0.2.
- Compare (1) all fresh documents with all archived documents, and (2) fresh fit and select documents with fresh test documents.
- On a hit: drop every test document that hits, and report the paired contrasts with and without them.
- Known answer: the archived file against itself gives 2000 same-`doc_id` matches. Must fail: a full archived window with one token substituted is flagged.
- Limit: a copy of half a window gives about 0.49 and is missed.

## Document-level bootstrap guard (#97)
- `bootstrap()` raises if any document in the sample has unequal label counts, before any random draw. The label in each record key must equal the saved label.
- Must fail: one cluster per record raises. Known answer: `paired.json` reproduces byte for byte.

## Example pairs (#97)
- Order test `pair_id` numerically. Success: the lowest where the shared reader scores the label-1 member (still open) above the label-0 member (closed). Failure: the lowest where it does not; a tie is a failure.
- Caption: selected by rule; illustrative, not typical.

## Calibration shards (#98)
- A shard counts if it is `calib.py` output with `reps=16`, `n_fit=0` or absent, the current schema, and its output and (where it exists) job log are committed with a sha256.
- Excluded: `calib_B_twodir_0.03.json` (1 repeat, older schema), `..._s99.json` (2 repeats), `twodir_0_s0` (identical to `avg_0_s0`; the two are one row, "signal at one position, no window gain").
- `avgdir` and `xor` are reported separately. Average within a planted direction first, then across directions.
- The three 2026-11-29 shards enter the headline only if rerunning `avg_0_s0` for repeats 0 and 1 matches the archived file exactly. If not, the headline uses the 2026-11-11 shards and the newer ones get their own column.
- Known answer: the 2026-11-11 shards alone reproduce `calib_summary.json`.
- #98's band for the no-gain cell (-0.016 to -0.027) is scored on the 2026-11-11 shards (-0.0274, already known) and recorded as FAILED as written.

## What the paper may take from calibration
Sign only. The real shared - separate value is above every calibration cell, on the side of the one-direction-everywhere plants. No size, nothing about position-specific structure, no re-scoring of H1, no attenuation factor.
