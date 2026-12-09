# Workshop analysis freeze

Status: approved by the Stage 1 owner on 2026-11-29, after advisor review of the scoring and analysis code. Sagnik and Harish have not signed off, and `PENDING.md` leaves the leads unassigned. No test record has been read. The sha256 of this file is recorded with the test read.

## Data

- Fresh structural minimal pairs, built by `scripts/stage1_cook/workshop_build.py` (seed 20261129) from shard `train/01.jsonl.zst` of `monology/pile-uncopyrighted` at revision 3be90335b66f24456a5d6659d9c8d208c0357119 (shard sha256 09c7fdc7e925b35211d9cc33932ba456f68e4094bae9f0df5dfafd86929d836b).
- File sha256 618276561e12bcbdd49a533238c3ccd3d9d3b06c3a511c22ea14e54c05328c01: 4,000 records, 2,000 pairs, 2,000 source documents. Per delimiter type (parentheses, curly quotes): 1,000 fit, 500 select and 500 test records, split by source document.
- Audit (passed): zero overlap with the 2,000 source documents of the archived sample and with the 6,000-hash blacklist; no document shared between splits; every pair has opposite labels and the same four target token IDs and position; a deterministic scorer on the four token IDs has AUROC exactly 0.5.
- Shard 01 is untouched by inference only (the old builders read from the start of shard 00); the hash audit is the evidence.

## Model and activations

- `EleutherAI/pythia-160m-deduped`, revision 582159a2dfe3e712a8d47ae83dec95ae3bde8e7e, float32.
- Activations for hooks 0 and 9 were extracted (activation run id `workshop-b`). Only hook 9 (the layer-8 output) is fit and scored; hook 0 is not used in this analysis.

## Readers and selection (fixed before the test read)

- One test-read run, run id `workshop-structural-fresh-v1`, ledger under the cluster checkout's `runs/workshop-structural-fresh-v1/`. The ledger is keyed by run id, not by data file; any second read of this data is a deviation and must be logged.
- Single position: offsets tau = 0..3, one probe each. Shared weight (tied) and separate weight (untied) readers over the four positions ending at the readout, K = 4. A matched-control probe (K = 4) is also fit.
- Regularization C by grouped 5-fold cross-validation on the fit split, grouped by source document; ties go to the lower C. Seed 42.
- The best single offset tau* is the offset with the highest AUROC on the select split among tau 0..3. Ties go to the lowest tau. This is the archived analysis's rule; the plan's wording (fit cross-validation) is not used.
- Not included: four-token attention pooling. The claim is limited to the three tested readers.

## Contrasts and uncertainty

- Primary: AUROC(shared) minus AUROC(separate), on the test split. This contrast does not depend on tau*. The stored `S` in the calibration outputs has the opposite sign.
- Secondary: AUROC(shared) minus AUROC(single at tau*) and AUROC(separate) minus AUROC(single at tau*). The single probe reads one of the four positions inside the same window, so these contrasts say "versus the best position within t-3..t", not "versus the best single position anywhere".
- 10,000 paired bootstrap draws over source documents (both pair members and every reader's scores resampled together), percentile 95% interval, seed 42. An interval that spans zero is inconclusive about superiority.
- Strata, from the saved predictions: delimiter type (parentheses, curly quotes) and distance from candidate closer to readout in bins of 8 to 15, 16 to 23 and 24 to 38 tokens. A stratum with fewer than 150 records is reported descriptively. Delimiter type and distance are joined in from the data file; the model revision and data hash are recorded in `workshop_provenance.json` next to the ledger.
- Single-position probes at other offsets and the control probe are scored and saved but not analysed here.

## If tau* is at the edge

The confirmatory range for tau* is 0..3. If tau* = 3, the paper reports that, with the select AUROCs for tau 0..3. The range is not widened after the read, and anything about offsets beyond 3 is exploratory. A window of four tokens does not show where the information sits: the candidate closer is 8 to 38 tokens before the readout, so the paper does not claim that K = 4 captures its location.

## Test scoring

- One pass over the test split, all readers together. Saved per record: record key, cluster, pair, label, split and every reader's score. The archived H1 decision keeps its original .03 rule; this prospective contrast is separate from it.

## What can change this note

Any change after test scores have been seen makes the changed analysis exploratory. A reversal is reported with both estimates, and the claim is narrowed.
