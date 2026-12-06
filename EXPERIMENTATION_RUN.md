# Workshop experiment runbook

**Start November 27, 2026.** Use December 8 as an internal result freeze and reserve the remaining days for writing and submission. The team supplied an approximate two-week horizon. Confirm the workshop's exact deadline, time zone, page limit, and anonymity requirements today. The scientific target is a replication of the structural-state result plus a sensitivity analysis. Probe training on frozen Pythia activations is the critical path. The full SAE grid can wait. [Paper plan](FLOW.md) · [Original registration](PREREGISTRATION.md)

## Stage 3 cache and smoke on COOK

Use a staged JSONL with one `{"text": ...}` row per document from the train split of a pinned `monology/pile-uncopyrighted` snapshot. The file needs enough text for 150M Pythia tokens, including EOS separators. Record the snapshot commit and the JSONL construction command. Keep the JSONL fixed across retries. The job logs its SHA-256 and records it in each shard. Stage the non-deduped Pythia-160M model and tokenizer at revision `50f5173d932e8e61f858120bcb800b97af589f46` in `${HF_HOME:-$HOME/hf_cache}` before submitting. Budget about 230 GB of writable scratch for the cache.

On the COOK login node, set the paths and snapshot commit, then run the launcher. It prints both Slurm job IDs and queues smoke after the cache succeeds.

```bash
export TEXT=/path/to/pinned-pile-train.jsonl
export PILE_REVISION='replace-with-the-40-character-Pile-snapshot-commit'
export STSAE_ACTS=/path/to/scratch/acts/pythia160m-L8-150M
export STSAE_RESULTS=/path/to/scratch/results
bash scripts/stage1_cook/run_stage3.sh
```

If a cache job hits its time limit, rerun the launcher with the same paths and snapshot commit. It will reuse complete shards and queue smoke after the new cache job. Pass `cache` to submit only extraction, or `smoke` to verify and reuse an existing full cache. The smoke job checks cache identity, shard geometry and hashes before training. Its 1M-token budget uses 244 complete batches (999,424 tokens). Read the FVE verdict in `logs/stage3-<jobid>.out` and the run's metrics in `$STSAE_RESULTS/smoke/<jobid>/*/metrics.json`.

The full grid needs a passing smoke result with **FVE > 0.50** and the recorded [#47 decision](https://github.com/sagnikc395/seq-level-temporal-saes/issues/47).

## Compute allocation for the two-week deadline

**Use the second cluster to overlap work.** COOK already has the historical activation layout and pinned environment. Keep it as the reference for archived calibration and the fresh deduped Pythia result. Start Unity today on the independent work below. The main scheduling risk is getting a disjoint dataset and a verified scoring driver in time. Additional GPUs help once those two inputs are ready.

| Resource | Tonight | After the fresh data freeze |
|---|---|---|
| COOK | Run the archival rehearsal and timing shard below. Recover the original document IDs for the exclusion list. | Extract deduped Pythia once on one GPU. Fit the three original readers on CPU where the scheduler permits. Keep the large arrays beside the fitting jobs. |
| UMass Unity | Prepare the fresh sample and split audit on CPU using a staged corpus. Develop the attention-pooling reader and test the scoring driver on development records while COOK runs. | Once the reader settings and JSONL hash are frozen, use one GPU for standard Pythia on the same examples. Fit the same readers there. Bootstrap and build figures on CPU. This brings the second-model check forward without delaying the primary result. |
| Thinking Machines | Assume the approximately $100 balance is Tinker API credit. Budget **$0 for the submission experiments**. | Reserve the balance. An optional text-only check is described below. |

### Starting on Unity

From the Unity checkout, use the lab's actual PI group and a project directory under its writable work allocation. The repository's root env.sh configures the Unity environment. The COOK environment file hard-codes a different checkout and module. Stage the pinned model and corpus before scheduling offline jobs. Record the Python, Torch, Transformers and scikit-learn versions on both clusters. On a shared development fixture for **the same** model revision, compare feature shapes, record order and predictions within a documented numerical tolerance before attributing a cross-cluster difference to the model. [Unity environment](env.sh) · [Unity quick start](https://docs.unity.rc.umass.edu/documentation/get-started/quickstart/)

From the Unity login node, inspect availability and choose one allocation for the current task. The following are initial resource requests. Size later jobs using observed peak memory and elapsed time. The CPU allocation covers dataset preparation or one fit. Limit each concurrent sklearn fit to one BLAS thread. For extraction, any compatible GPU with sufficient memory is suitable. Use the regular GPU partition for a full extraction if an interrupted attempt would threaten the deadline. [Unity GPU guidance](https://docs.unity.rc.umass.edu/documentation/tools/gpus/)

```bash
unity-slurm-partition-usage
# CPU development session
salloc -p cpu -c 4 --mem=32G -t 02:00:00
# Alternative from the login node for a short GPU smoke test
salloc -p gpu-preempt --gpus=1 -c 4 --mem=32G -t 00:30:00
```

Use the extraction CLI below on either cluster. For Unity's standard-model run, use its own activated environment, model `EleutherAI/pythia-160m`, revision `50f5173d932e8e61f858120bcb800b97af589f46`, and a distinct run ID such as `workshop-a`. Preserve float32 and hooks 0 and 9. For 4,000 records × 256 positions × 768 dimensions × two float32 arrays, allow **5.86 GiB per model** for the arrays alone, plus corpus, weights and working space. Transfer the frozen JSONL, split manifest and checksums between clusters. Return compact prediction tables and run metadata for the paired analysis. [Extractor](src/stsae/measure/extract.py) · [Model pins](scripts/stage1_cook/env.sh)

**Queue fallback.** If COOK has no extraction slot by Nov 30 and Unity has the inputs staged, give Unity's first GPU slot to the deduped primary run. Defer the standard-model run until the primary cache is complete. If Unity setup slips, keep the deduped study on COOK and drop the second-model run first. A second cluster does not provide an independent test sample.

### When the credits would add evidence

Tinker's documented training and sampling interface does not provide the arbitrary residual-stream access on the pinned Pythia model that the extractor and steering code require. The structural labels are known from pair construction, so this paper also has no need for a paid labeler. If the core figures are complete by Dec 5, a useful optional question is whether a hosted model can infer the same open/closed state **from the full text**. On development pairs, freeze the prompt and two answer choices, compare paired accuracy with a last-four-tokens-only prompt, and label the result as a separate behavioral benchmark. The model, tokenizer and readout differ from Pythia. [Tinker API](https://tinker-docs.thinkingmachines.ai/) · [Project compute notes](README.md#tinker-credits--what-they-can-and-cannot-buy-here)

Suggested optional pilot ceiling **$5**, leaving about **$95** available. Estimate cost before batching from the selected model's current prefill and sampled-token rates, both per million tokens. Include both prompt conditions and retries, and check billed usage after the first batch. Omit the hosted experiment if it competes with validating the paper figures. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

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
| 5 · Dec 5–8 | Rebuild every table from saved scores. Integrate the parallel Unity standard-Pythia run if it finished using the frozen documents and reader settings. | Final evidence bundle. Label the second model as a robustness check. Drop optional model runs first if the queue slips. |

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
