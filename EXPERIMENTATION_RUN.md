# Workshop experiment runbook

**Start November 27, 2026.** Use December 8 as an internal result freeze and reserve the remaining days for writing and submission. The team supplied an approximate two-week horizon. Confirm the workshop's exact deadline, time zone, page limit, and anonymity requirements today. The scientific target is a replication of the structural-state result plus a sensitivity analysis. Probe training on frozen Pythia activations is the critical path. The full SAE grid can wait. [Paper plan](FLOW.md) · [Original registration](PREREGISTRATION.md)

## Tonight on COOK

**First job: fit the existing structural readers on archived fit/selection data.** From the COOK login shell, check that the cluster checkout has the workshop changes and archived inputs. The environment script assumes this exact checkout path. Array element 0 is structural, pipeline B is deduped, and hidden-state index 9 is layer 8 output. The rehearsal logs timing, probe count, and a coefficient digest. It does not yield a new paper result. [Rehearsal entry point](scripts/stage1_cook/rehearsal.py)

```bash
cd "$HOME/stsae_stage1"
git status -sb
git rev-parse HEAD
ls data/behaviors/structural_v1.jsonl runs/acts_dd/s1-structural-v1_20261109_dd/structural/hs9.npy
mkdir -p logs
PIPE=B HOOKS=9 sbatch --array=0 scripts/stage1_cook/rehearsal.sbatch
squeue -u "$USER"
```

**Second job: smoke-test a calibration shard.** In a COOK compute allocation, run the block below. It creates a unique output directory, uses the same archived inputs as the rehearsal, and fits on CPU. The two replicates verify the path and measure runtime. Use the existing archived calibration cells for analysis first. Schedule additional independent shards only where the archived cells leave the estimate imprecise. [Calibration code](docs/stage1_evidence/diagnostics/calib.py) · [Archived calibration](docs/stage1_evidence/diagnostics/calib_out)

```bash
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
mkdir -p runs/workshop
trial=$(mktemp -d runs/workshop/calib-smoke-XXXXXX)
python docs/stage1_evidence/diagnostics/calib.py --pipe B --behavior structural \
  --hook 9 --type twodir --target-gap 0.05 --reps 2 --labels-per-dir 1 \
  --shard 100 --B 500 --out "$trial/twodir.json"
```

Check for two complete entries in `reps`, their convergence flags, achieved oracle gaps, and reported seconds. Use Slurm accounting to record elapsed time, peak memory, and exit state. Inspect the Python log too, since some historical wrappers echo timing after the Python process exits. If the archived JSONL or array is missing, restore the matching archived pair and verify its manifest checksum before launching. In parallel, assign one person to fresh data and one to calibration/analysis. A single operator should prioritize fresh data after submitting the rehearsal.

## Submission experiments

| Priority and date | Run | Deliverable and decision |
|---|---|---|
| 1 · Nov 27–29 | Build fresh minimal pairs, audit disjointness, freeze the analysis | Input JSONL, hash lists, split counts, protocol and pinned model revision. If old document IDs are unavailable, recover them before calling the sample independent. |
| 2 · Nov 29–Dec 2 | Extract deduped Pythia activations once. Train single-position, shared-weight and separate-weight logistic probes. Fit a four-token attention-pooling baseline if the implementation is ready before the freeze. | One held-out prediction per reader per record. Primary estimate is shared minus separate AUROC. Report the two window-minus-single differences as secondary. |
| 3 · Nov 28–Dec 3 | Analyze calibration under nominal zero, .03, and .05, using random shared directions and distinct directions. | Figure of achieved oracle gain and fitted gains by planting condition, with variability across directions. This establishes what the reader comparison can detect. |
| 4 · Dec 3–5 | Examine prespecified distances and delimiter types on the same saved predictions. | Counts, paired intervals, one success pair and one failure pair. Sparse strata remain descriptive. |
| 5 · Dec 5–8 | Rebuild every table from saved scores. If capacity allows, repeat on standard Pythia using the same documents and reader settings. | Final evidence bundle. Label the second model as a robustness check. Drop optional model runs first if the queue slips. |

### Fresh sample and freeze

Use the existing structural builder with a new output root, a recorded seed, and the SHA-256 document IDs from **all** original splits added to its blacklist. Its Python `build_dataset` function accepts `blacklist_paths` and a local `doc_iter`. The CLI exposes neither. Supply the original exclusions along with the structural hashes when overriding the list. Stage the corpus and tokenizer on a host with access, or supply a staged document iterator on COOK. The default loader streams the corpus, while the COOK compute environment runs Hugging Face offline. A seed change alone can revisit the same documents. [Builder](src/stsae/measure/behaviors/structural.py) · [COOK environment](scripts/stage1_cook/env.sh)

Target the original scale of 1,000 pairs per delimiter type, split 50/25/25 by document within type. Record achieved counts and check for zero document overlap between splits and with the old sample. For every pair verify opposite labels, matching target token IDs, and matching positions. With these balanced pairs, a deterministic scorer using only the four token IDs must yield AUROC .5 across complete pairs. A deviation is a join or sampling bug. Save the manifest, data hash, split counts, and source revision before fitting.

The original task places the possible closer at position c, 8–38 tokens before the readout t. Both examples have the same earlier opener. Only the closed example has the closer at c. Thus the edit lies outside every four-token readout. Prespecify bins for t−c of 8–15, 16–23 and 24–38 tokens, and report parentheses and curly quotes separately. A cue-visible comparison would require a new dataset condition. [Pair construction](src/stsae/measure/behaviors/structural.py)

### Extraction, training and scoring

The following command is for a GPU allocation **after** the fresh JSONL exists. Set the two paths to the actual new dataset and a new run root. The JSONL filename is the builder's convention. The new parent directory identifies the replication.

```bash
source "$HOME/stsae_stage1/scripts/stage1_cook/env.sh"
workshop_data=runs/workshop/rep01/data/structural_v1.jsonl
workshop_root=runs/workshop/rep01
python -m stsae.measure.extract --behavior structural --input-file "$workshop_data" \
  --run-id workshop-b --out-dir "$workshop_root/acts" --hooks 0,9 \
  --batch-size 32 --model-name "$MODEL_B_NAME" --model-revision "$MODEL_B_REV" --device cuda
```

**Implementation still needed for the fresh analysis.** Write a narrow workshop driver around the existing manifest loader, feature extraction, and probe fitting routines. The old final-mode command expects four hooks, a registered run ID, dataset hashes, and a single-use test ledger tied to the original freeze. Run the workshop driver in the new namespace. Keep the archived registration and test ledger intact. [Existing orchestration](src/stsae/measure/run_behavior.py) · [Probe fits](src/stsae/measure/probes.py)

- At hook 9, use K=4 and seed 42. Fit singles at offsets 0–3 and select the offset using the existing fit-CV rule. Fit shared and untied readers with the existing regularization search. Save the selected offset, regularization, convergence status, and split IDs. Restrict all fitting and selection to development records. Check that predictions match the original routines on a development fixture before scoring the fresh test.
- For attention pooling, pool exactly the same four hidden states with learned scalar attention weights followed by a logistic readout. Record the implementation revision, initialization seeds, and tuning budget. Freeze the configuration on development data. If it misses the freeze, submit the three-reader comparison and explicitly limit claims about input-dependent weighting. [External baseline code](https://github.com/JoshEngels/SAE-Probes)
- Score the locked readers together once. Save document ID, pair ID, label, split, delimiter type, t−c, model revision and every reader score. Compute AUROC on the same examples for each reader. For each paired difference, resample documents with replacement 10,000 times and keep both pair members and every reader's scores together. Report the point estimate and percentile 95% interval. An interval spanning zero is inconclusive about superiority. Keep the original .03 H1 decision separate from this prospective shared-minus-separate contrast.

### Calibration and interpretation

Start with the archived per-replicate JSON. Compare `avg` against `twodir` at the same nominal gains. Read `attainable`, the achieved nominal gap, and `oracle_select_gap` before interpreting nominal targets. Use `auroc.wt` and `auroc.wu` for the shared and separate readers. The stored `S` uses the opposite sign from our primary shared-minus-separate contrast. Repeated label draws within a direction are dependent. Summarize by direction and shard, and show their counts. The fixed structural direction in `avgdir` is a separate sensitivity analysis. The historical pass rate describes the old gap rule. Its threshold does not define replication success.

### Updating runs and cutting scope

For each job record its ID, code SHA, input SHA, parameters, split, output path, exit status and elapsed time in a run ledger beside the outputs. Resume failed jobs from verified upstream artifacts in a new attempt directory. Log changes with the reason and whether test scores had been seen. A change prompted by test results becomes exploratory and needs fresh data for a new prospective claim.

By December 8, the manuscript should have the archived table, a fresh paired comparison with counts and intervals, a calibration figure, and limitations covering constructed text, model family and finite sample size. If the fresh result reverses, report both estimates and narrow the claim. If fresh data cannot be obtained in time, frame the submission as an exploratory measurement study and disclose the missing replication. Schedule supervised ordered/permuted steering, released SAE comparisons and Conv-SAE training as follow-up work unless these core outputs are already complete. [Extension designs](FLOW.md)
