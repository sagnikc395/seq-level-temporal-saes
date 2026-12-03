# Stage 1 (H1) results note

Written by Deepesh, 2026-11-11. This is the plain-English explanation that the Stage 1 issue comments link to. Short version: we ran the H1 test as planned, on two model variants, and the answer is **inconclusive**. We also found that the test itself had weaknesses, which we describe below.

## What we asked

Does a reader that sees 4 tokens in a row decode a behavior better than the best reader that sees only 1 token? We tested this on Pythia-160m, layer 8. The "gain" is the 4-token reader's score minus the best 1-token reader's score (a score of 0.5 is chance, 1.0 is perfect). We decided in advance that the gain must be at least **0.03** and statistically solid to count as a pass. Only structural and entities count toward the verdict; language switch is information only.

## What happened

| Behavior | Deduped model | Non-deduped model | Outcome |
|---|---|---|---|
| Structural | +0.018 (range +0.004 to +0.032) | +0.029 (range +0.015 to +0.042) | Positive and not zero, but below the 0.03 bar on both |
| Entities | excluded | excluded | One token alone already scores 0.973 / 0.975, over our 0.97 ceiling, so there is no room to show a gain |
| Language switch | −0.005 | −0.004 | Information only; no room for a gain, since one token already decodes it at 0.95 (see below) |

**H1 is inconclusive on both model variants.** We did not change the bar after seeing results. The two variants use the same test items and differ only in the model, so agreement between them is a robustness check, not an independent replication. Each test set was read once.

## Which model is in `results/stage1/gap.csv`

Two Pythia-160m variants were run, and the repo does not say which one "Pythia-160M" means, so both are recorded here.

- **In `results/stage1/gap.csv`: non-deduped** `EleutherAI/pythia-160m` @ `50f5173d`. It is the default model in `cache_acts.py`, the fixture script and the README, and the 50M epiplexity cache was built from it (its `meta.json` says so). I did not check the Stage 3 150M cache. The CSV has no model column, so only one variant can be in it. All four non-deduped run records name commit `f5f67f1`, which is the `git_sha` in the CSV.
- **Also run: deduped** `EleutherAI/pythia-160m-deduped` @ `582159a2`. This is the model the Persistent SAEs paper uses for its main Pythia experiments: "Pythia-160M-deduped", layer 8 (Section 3, "Setup", [arXiv 2607.17117, HTML v3](https://arxiv.org/html/2607.17117)). Use it if we compare directly with their numbers (#15). Its saved result is `docs/stage1_evidence/raw/gap_B_v1_20261109_dd.json`; the non-deduped one is `gap_A_v1_20261109.json`. Three of the four deduped run records name commit `6151858` and one names `f5f67f1`; the results table above is unchanged by that.
- The verdict is the same for both: inconclusive. The CSV variant was chosen for consistency with the rest of the repo, knowing both numbers (structural G +0.029 non-deduped vs +0.018 deduped, both under the 0.03 bar).
- Open question for the team: confirm that "Pythia-160M" in `PREREGISTRATION.md` means the non-deduped model.

## Control probe scoring below the single probe (#12 check)

The control reads the single position plus K−1 positions from an unrelated document, so it has more inputs and should not score lower. We added a report-only check after the result (`src/stsae/measure/control_check.py`; `gap.py` is unchanged): it flags a behavior when the 97.5% bound of the cluster-bootstrap difference (control − single at τ*) is below 0. Non-deduped model, B = 10000, same seed and cluster draws as the original run; the unchanged `gap.py` was re-run on the saved scores first and reproduced every original G, S, D_L8 and p-value exactly. Output: `docs/stage1_evidence/raw/control_check_A_20261126.json`.

| Behavior | control − single (AUROC) | 95% interval | Flag |
|---|---|---|---|
| Structural | −0.020 | [−0.030, −0.011] | fires |
| Entities | +0.002 | [−0.002, +0.007] | no |
| Language switch | −0.006 | [−0.010, −0.002] | fires |

How to read it: the control is a separately regularised probe with about four times as many inputs and it picked a different regularisation strength, so scoring lower out of sample does not by itself show an error. G is computed against the larger of the two probes inside every resample, so for these behaviors G is measured against the single probe and is unchanged by the flag. The check changes no verdict. The CSV has no column for it (the schema is frozen), so it is reported here and in the saved JSON. The deduped model was not re-run for this check.

## K sweep and layer profile (descriptive)

Added after the result, both descriptive: they carry no verdict and no Holm p-value (`PREREGISTRATION.md` sections 2 and 7.4), and a descriptive number is not promoted to a claim without an amendment row. They are rows of `results/stage1/gap.csv`. Non-deduped model, B = 10000, same seed and cluster draws as the main run.

**K sweep, layer 8** (the BH reader's frozen descriptive family, m = 6, q level 0.05; saved output `docs/stage1_evidence/raw/bh_A_v1_20261109.json`). The CSV carries the uncorrected p in `raw_p` and `n_tests` = 6; the BH q-values stay in that JSON.

| Behavior | K = 2 | K = 4 (primary) | K = 6 | K = 8 |
|---|---|---|---|---|
| Structural G (95% interval) | +0.001 (−0.018, +0.020) | +0.029 (+0.015, +0.042) | +0.048 (+0.034, +0.061) | +0.067 (+0.052, +0.082) |
| Entities G (95% interval) | +0.002 (−0.007, +0.011) | −0.041 (−0.064, −0.019) | −0.045 (−0.068, −0.023) | −0.043 (−0.068, −0.022) |

For structural, G grows with K (+0.048 at K = 6 and +0.067 at K = 8, intervals clear of zero). These are inflated by design: the single-position baseline is limited to offsets 0 to 3 (the pre-registered τ ≤ 3), while a K = 6 or 8 window also sees offsets 4 to 7. On the select split, structural's single probes at offsets 4 to 7 score 0.776 to 0.786 against 0.779 for the chosen τ* = 3, so the baseline would be about 0.007 AUROC higher if it were allowed those offsets; no adjusted G was computed. The pre-registered primary is K = 4 and stays inconclusive; the 0.03 bar belongs to that test and is not applied to these rows, and promoting K = 6 or 8 to a claim would need an amendment row in `PREREGISTRATION.md` section 10. The planted-gain check (below) says this pipeline understates a real gain, which pulls the other way. For entities, the best single probe already scores about 0.97 (at or above the ceiling at layers 4 and 8, 0.966 at layer 11), which leaves little room for a window to add anything.

**Layer profile, K = 4.** The layer numbers are the CSV's: layer 8 is `hidden_states` hook 9 (the output of block 8), and layers 4 and 11 are hooks 4 and 11 (the outputs of blocks 3 and 10), so the three layers are not evenly spaced. (`src/stsae/measure/gap_layers.py`: the layer's saved scores go through `gap.py`'s own bootstrap as its layer-8 sweep, with layer 0 subtracted for entities as `gap.py` does; run with layer 8 it reproduced every committed value exactly first; saved output `docs/stage1_evidence/raw/gap_layers_A_20261126.json`).

| Behavior | Layer 4 | Layer 8 | Layer 11 |
|---|---|---|---|
| Structural G (95% interval) | +0.018 (+0.004, +0.033) | +0.029 (+0.015, +0.042) | +0.032 (+0.018, +0.046) |
| Entities G (95% interval) | −0.037 (−0.057, −0.019) | −0.041 (−0.064, −0.019) | −0.032 (−0.061, −0.007) |

Each layer uses its own best single position (τ* = 3 for structural, 0 for entities) chosen on the select split. Entities' G is negative mostly because G subtracts the layer-0 gap (+0.031 to +0.038): the layer-8 window-minus-baseline term alone is about zero at layers 4, 8 and 11 (+0.0003, −0.003, +0.005; column `D_L8`), so the window probe does not hurt, the layer-0 baseline is simply higher. The "regularization at the edge" flag is raised at every layer because the layer-0 sanity probes sit at the edge.

## What we found about the test itself

After the run, a review by a separate reviewer session looked at whether the test could have answered the question at all:

- **Language switch has no room to show a gain.** The label is an exclusive-or of the language before and after the switch, and each language alone carries no label information. But the model has already worked it out at the switch position: the best single-token probe scores 0.949 and 0.953, so there is nothing left for a window to add.
- **Structural looks like "the same signal repeated", not "different information at different positions".** A reader that simply averages the 4 tokens does at least as well as one that treats them separately, and later positions are about as informative as earlier ones. We checked this on the training data only: the direction that separates the classes is almost identical at every position.
- **We never showed the test can detect a gain when one exists.** We had negative checks (chance-level readers score 0.5), but no check where we plant a known gain and see whether we find it. By our analytic estimate the pass rule only passes about half the time at a true gain exactly equal to the bar (before the calibration below), and the 0.03 bar was not derived from what Stage 2 or 3 need.
- **A "regularization at the edge" warning** comes from the layer-0 sanity probes, not from the layer-8 numbers that decide the result. At layer 8 every probe used in the result chose an interior setting.

## Checks we ran afterwards

- We recomputed every reported gain independently from the saved scores. They match exactly; our own confidence ranges agree within ±0.001.
- We measured how much each position's class direction differs (training data only). Structural and the persistence control use one direction everywhere; entities uses different directions at different positions.
- **Planted-gain calibration** (exploratory; deduped model, layer 8, label noise only). We planted a known gain in real activations and ran the unmodified pipeline. With no gain planted, it still reports a gain of about -0.016 to -0.027, so it understates a real gain. Under the frozen pass rule (Holm over two tests, so p < 0.025) a planted gain of 0.03 passes 0% to 21% of the time (best case: the planted signal is the structural class direction); at 0.05, 10% to 77%. A planted exclusive-or label across raw activations is read as nothing (0% pass); that is a different object from language switch, where layer 8 has already computed the switch.
- **Learning curve** (same setup, structural-class direction): with 500, 1,000 and 2,000 training records the no-gain reading is -0.008, -0.011 and -0.016, and at a planted 0.05 the pass rate is 91%, 81% and 77% (the 2,000 point is from the earlier calibration run, not the learning-curve jobs). We see no sign that the under-reading shrinks with more data between 500 and 2,000 records. We have not identified why, so we do not state a cause.

All of these are exploratory. None of them changes the verdict or the 0.03 bar.

## What we are not claiming

Not "H1 is refuted" and not "no multi-position information exists". The honest summary is: neither supported nor refuted, and the calibration shows the test is weak at this bar.

## What we suggest next (for discussion)

- Treat H1 as input to Stage 2 and Stage 3 rather than a gate. `PREREGISTRATION.md` already says Stages 2 and 3 still run when H1 is inconclusive, and that the epiplexity comparison gates only #30 and #34.
- Choose Stage 2 behaviors with a rule we agree on before any data, using the per-position direction check, not by waiting for an H1 redo.
- The planted-gain check shows the current test is weak at the 0.03 bar, so a plain rerun is not justified. An H1 redo needs a different reader or statistic that passes the planted-gain check first, a bar justified by that check, and a behavior designed for order-dependent information. Until it does, a redo is exploratory (`PREREGISTRATION.md`, amendment log).

## For the record

- Code and settings: commit `f5f67f1`, merged to `main` in PR #57. Locked settings: `FREEZE.yaml` (non-deduped) and `FREEZE.deduped.yaml` (deduped). Models pinned by commit hash.
- Deduped model: `EleutherAI/pythia-160m-deduped` @ `582159a2`. Non-deduped: `EleutherAI/pythia-160m` @ `50f5173d`.
- Result files and logs are kept on the COOK cluster and in Deepesh's local notes; ask if you want a copy.

## AxBench control (#10), read once on 2026-11-30

The control set is 2,970 texts about topics (16 control concepts against 16 donor concepts from the same generator, matched on length). We expect no gap on it, so a window reader that beats the best single position here is something we would read as bias in our gap measurement. The rule for reading it was written into `PREREGISTRATION.md` section 10 on 2026-11-30 in two rows: the criterion before any activation of this set existed, and the layer-0 rule after the activations were extracted and before any probe was fit (details below). The test split was read once (non-deduped model, hook 9, K = 4, B = 10,000 and the same bootstrap seed as the main run; the clusters are this set's own, one per instruction). Raw output and logs: `docs/stage1_evidence/raw/axbench_control_v3_20261130.json` and `axbench_cook_logs_v3_20261130.txt` (the JSON's `cluster_unit` reads "record doc_id", a label `gap.py` hard-codes for this rule; the clusters are the instruction hashes).

| Quantity | Value | 95% interval |
|---|---|---|
| G (governing: D_L8 − D_L0) | −0.058 | −0.111 to −0.001 |
| D_L8 alone (descriptive) | +0.013 | −0.013 to +0.038 |
| D_L0 (subtracted in G) | +0.071 | +0.018 to +0.120 |
| best single position on the select split | 0.723 | |

The pre-registered reading is **clean**: the upper bound of G (−0.001) is below 0.03, and the best single position (0.723) is between the floor and the ceiling.

The concept filter (`EXCLUDE_WORDS`, which drops concepts defined by one token or one form, such as a pronoun or a number) was extended twice by reading the concept descriptions of the previous draw, before any activation or probe score existed. v2 added pronoun, verb, noun, adjective, numerical, timestamp and padding (after v1's "pronoun I", "female pronouns", "verb be", "numerical values and timestamps" and "padding"); v3 added preposition, conjunction, article, adverb, font, typograph and emphasis (after v2's "prepositions related to location" and "font weight and typographical emphasis"). That is selection by reading, not by results. v3 is the frozen set; four kept concepts are still arguable (265 "the beginning of a document", 403 "naming and categorization", 94 and 157, time expressions). The v1 and v2 build scripts are kept as history in `scripts/stage1_cook/`; they do not rebuild those versions under the current list.

**The layer-0 rule decides the reading, and it was written after extraction.** The first row said the control is scored with the unchanged `gap.py`. `gap.py` sets the layer-0 term to zero for every behavior not named `entities`, so under the first row's wording G would equal D_L8 (+0.013, upper bound +0.038), and the reading would be inconclusive, not clean. The second row switched to the entities rule (G = D_L8 − D_L0) because the structural rule needs the window tokens to be the same in both classes, and here they are different texts. It was committed (`3ef52d7`, 16:02 on 2026-11-30) about an hour after the extraction job finished (3984, 15:03 to 15:07) and before any probe on this set was fit. The job logs, which are not set by the committer, show it: the first prep job (3994) logged `git_head=3ef52d7` at 16:02:48 and stopped at the reproduction check on the saved structural result, and the second (3996) passed it. We think the rule is the right one, but it was chosen after the activations existed and it flips the reading, so the other owners should decide whether it counts. D_L8 alone is in the table so the effect of the choice is visible.

What else limits the reading:

- G is negative mostly because of the layer-0 term: at the embedding layer a four-token window already beats the best single token by 0.071, because the two classes are different texts, and the rule subtracts that. A clean reading under this rule says the layer-8 gain is no larger than the layer-0 gain on this set. The structural G has no layer-0 term, so this is a weak check on the structural estimator.
- The secondary gap S (untied window minus tied window at layer 8) is negative: −0.041, interval −0.063 to −0.018. So the tied K = 4 reader, which shares one weight vector across the four positions, beats the untied reader that G uses. With the tied reader the layer-8 gap over max(single, control) would be about +0.053 (D_L8 − S; a point estimate, descriptive, not pre-registered and not layer-0 subtracted). G's reader is therefore not the strongest window reader on this set, and pooling over positions does gain on a property of the whole text.
- At layer 0, three of the four single-position probes (tau 0 to 2) and both K = 4 window probes ended at the edge of the regularisation grid, so D_L0 may be imprecise (flags in the logs file).
- The intervals resample instructions, not concepts. With 16 control and 16 donor concepts, the variation from which concepts were drawn is not in them.

What follows for H1: under the pre-registered rule the control is not contaminated, so the rule attaches no caveat to the structural G. That is a narrow statement. The structural G (+0.029) is a layer-8 gap with no layer-0 term, and the control's unsubtracted layer-8 gap has an upper bound of +0.038, which contains it. So on its own the control does not show that a gap of that size is above what a set with no temporal structure produces. It also does not turn the inconclusive H1 into a result, as the amendment row says. Nothing here changes `gap.py`, a threshold or `results/stage1/gap.csv`.

Status of the rule: both amendment rows were written by the Stage 1 owner and committed before the test split was read (`TEST_READ` 21:28 UTC, i.e. 16:28 local), in the order `6662cc6` (criterion) then `3ef52d7` (layer-0 rule). The scoring commit is `0b7cb8e`; the final run's `metrics.json` records `219e3d7` as `git_commit` because that field is inherited from the extraction manifest. The other two owners have not yet reviewed either row, which section 10 asks for, so whether this counts as confirmatory or exploratory is the team's call. B and the bootstrap seed were passed on the command line to `control_arm.py` (the second row says they are read from `FREEZE.axbench.yaml`; the values are identical, `run_behavior` reads only the probe seed 42 from that file). The reproduction check was relaxed to ignore `holm_p` (`0b7cb8e`), which `analyze_gap` sets across the family, after job 3994 failed on it and before any AxBench probe was fit. Please do not squash the PR: the commit order is the evidence of the timing. The saved test metadata has sha256 `94dd53ef7c1cc5aded4395993ad0c1aee55992340cfe6f93e33797eab70b6ab1`; the run artifacts' shas are in the logs file. The control is not in `gap.csv` or section 8 yet; that needs a follow-up ticket.
