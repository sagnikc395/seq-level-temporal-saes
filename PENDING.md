# Final report and remaining experiments

## Decision for submission

Use a **Stage 1 measurement report** if the course or venue accepts that scope.
It can be submitted with H1 reported as inconclusive. The strongest result
already measured is the fresh comparison of shared and separate linear readers.
It can be the headline once its evidence and limitations are signed off.
A new Pythia or SAE training job is unnecessary for either of these Stage 1
deliverables.

The [December 8 internal freeze](https://github.com/sagnikc395/seq-level-temporal-saes/pull/132)
used [`6c2e039`](https://github.com/sagnikc395/seq-level-temporal-saes/tree/6c2e0392ea325e404025986bcf970ed9b0c9a13e)
as its evidence snapshot. It admitted archived H1 and kept the fresh comparison
in internal review. The final scope still depends on [#102](https://github.com/sagnikc395/seq-level-temporal-saes/issues/102)
and must be recorded in [#106](https://github.com/sagnikc395/seq-level-temporal-saes/issues/106).
December 8 was the internal freeze date. The final submission deadline is
unconfirmed in the repo.

## What the report can conclude

| Question | Result and limits |
| --- | --- |
| Does the registered four-token, control-adjusted gap support H1? | **Inconclusive.** At `K=4`, structural `G` is +0.0287 on standard Pythia-160M and +0.0181 on deduped Pythia-160M, both below the registered 0.03 threshold. The variants share test items. Entities hit the single-reader ceiling, and language switch was descriptive. [Registration](PREREGISTRATION.md) · [Archived results](docs/stage1_results.md) |
| Which reader did better on the fresh structural task? | On deduped Pythia-160M at hook 9, shared minus separate AUROC is **+0.0177 [0.0084, 0.0270]** on **1,000 held-out records from 500 documents**. The paired 95% interval excludes zero for this specific reader comparison. The secondary shared-minus-single contrast is +0.0597 [0.0452, 0.0738], using the best single position within the four-token window. The 0.03 H1 threshold applies to the older control-adjusted `G`. [Saved contrasts](docs/workshop_results/paired.json) · [Fresh analysis plan](docs/workshop_analysis_freeze.md) |
| Are the intervention or learned-dictionary hypotheses resolved? | Real matched generation and judging and the real-data SAE sweep are still pending in the recorded evidence. The Unity pilot launcher is available for a training progress demonstration. A passing smoke would establish reconstruction and write-budget checks for that run. [Stage 2 #21](https://github.com/sagnikc395/seq-level-temporal-saes/issues/21) · [Stage 3 #30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30) · [Unity pilot](README.md#pythia-pilot-with-repository-only-write-access) |

## Submission checklist

1. [ ] **Confirm the target and deadline.** Sagnik records whether this is the course
   report, a workshop paper, or both, with the authoritative instructions,
   deadline and time zone, required deliverables and experiments, format and
   page limits, anonymity requirements, and portal access. The current ACL
   review layout is a working draft. If the course explicitly requires Stage 2
   or 3 results, confirm what progress evidence the instructor will accept
   before expanding the run plan. [#102](https://github.com/sagnikc395/seq-level-temporal-saes/issues/102) · [#106](https://github.com/sagnikc395/seq-level-temporal-saes/issues/106)
2. [ ] **Decide whether to admit the fresh result.** The scores and paired analysis
   are on `main` through PR #126. Deepesh's strata, tokenized examples, and
   near-duplicate audit are already written on the replication branch through
   PR #127. Review and land the report-relevant outputs on `main` and record
   Sagnik and Harish's sign-offs. Disclose that COOK records place the plan
   before the test read and the git commit came after it. Also disclose the
   near-duplicate hits and the sensitivity excluding three flagged test
   documents: +0.0173 [0.0082, 0.0266]. Show the descriptive strata with
   counts. Use saved scores for verification and keep the existing test read
   closed. If this review misses the actual deadline, finalize the archived
   Stage 1 report and remove the fresh claim from the abstract and main results.
   [Run evidence](docs/stage1_evidence/issue-96/RESULT.md) · [Branch audit](https://github.com/sagnikc395/seq-level-temporal-saes/blob/d57c3d69d04141f115eb253761d679d4ea3e0e10/docs/stage1_evidence/issue-97/RESULT.md) · [#96](https://github.com/sagnikc395/seq-level-temporal-saes/issues/96) · [#97](https://github.com/sagnikc395/seq-level-temporal-saes/issues/97) · [#99](https://github.com/sagnikc395/seq-level-temporal-saes/issues/99)
3. [ ] **Finish the manuscript and audit the claims.** Harish completes Methods,
   appendix, availability, and the conclusion. Include the tokenized pair
   construction, fit/select/test split by document, one test read, reader
   equations and weight counts (768 single/shared, 3,072 separate), and offset
   selection by select-split AUROC among `τ=0…3`. Trace each reported claim
   to an artifact and replay command. Explain the constructed task, finite
   sample, one fresh backbone and hook, and the original entities condition
   on H2/H4. Keep the original H1 verdict in the abstract and conclusion.
   [#37](https://github.com/sagnikc395/seq-level-temporal-saes/issues/37) · [#109](https://github.com/sagnikc395/seq-level-temporal-saes/issues/109) · [#110](https://github.com/sagnikc395/seq-level-temporal-saes/issues/110)
4. [ ] **Independently regenerate and verify the final PDF.** A second person
   replays the admitted calculations from a clean checkout, runs the standing
   checks at the final revision, and checks the abstract, figures and tables,
   references, and page limits. Verify licenses, access to the linked artifacts,
   and anonymity of the PDF metadata and supplements where required. Resolve
   any replay dependency on the frozen JSONL or COOK logs before making that
   artifact part of the submission. [#111](https://github.com/sagnikc395/seq-level-temporal-saes/issues/111) · [#112](https://github.com/sagnikc395/seq-level-temporal-saes/issues/112)
5. [ ] **Sign off and submit.** Confirm written approval from all authors, author
   order and affiliations, and required forms. Upload, download and verify the
   submitted PDF, then save the receipt and the exact evidence bundle off
   scratch. [#107](https://github.com/sagnikc395/seq-level-temporal-saes/issues/107)

Confirm the proposed lead and reviewer pairs before sign-off: Deepesh and
Harish for data and scoring, Deepesh and Sagnik for figures, Harish and Sagnik
for the manuscript, and Sagnik and Deepesh for submission.
[#96](https://github.com/sagnikc395/seq-level-temporal-saes/issues/96)

The current draft compiles with typesetting warnings and its 132 Stage 1
values regenerate byte for byte. The independent final check is still pending.

```bash
uv run python analysis/make_tables.py --stage 1 --results results --out /tmp/stsae-stage1-tables
uv run python analysis/workshop_numbers.py --out /tmp/stsae-stage1_numbers.tex
cmp /tmp/stsae-stage1_numbers.tex paper/stage1_numbers.tex
make -C paper
```

## If a conclusive H1 verdict is required

Plan a **new prospective Stage 1 study**. First use development data and
planted-gain calibration to choose a reader or statistic with adequate
sensitivity around the target effect and a behavior with room above the
single-position baseline. Set the sample size for the intended precision.
Freeze the behavior, test rule, effect threshold and exclusions before
scoring a new document-disjoint holdout. Read that holdout once and report
the outcome under the new plan. The original H1 verdict stays as recorded.
The saved larger-window and layer sweeps are descriptive, and SAE smoke
training measures reconstruction. [Registered verdict rule](PREREGISTRATION.md) · [Sensitivity and rationale for an H1 redo](docs/stage1_results.md#what-we-suggest-next-for-discussion)

## Deferred work

| Work | What remains |
| --- | --- |
| Calibration and AxBench | Keep the calibration figure out of the frozen bundle. The newer results are branch-only, the no-gain gate missed, and the uniform-weight anchor is pending. AxBench PR #94 has merged. Finish the one-read ledger and review the post-extraction layer-0 rule and its impact before citing the control. [#98](https://github.com/sagnikc395/seq-level-temporal-saes/issues/98) · [#115](https://github.com/sagnikc395/seq-level-temporal-saes/issues/115) · [#108](https://github.com/sagnikc395/seq-level-temporal-saes/issues/108) |
| Extra Stage 1 experiments | Standard Pythia on the fresh items is an optional robustness check on shared test items. Extra layers, rhyme, cross-delimiter transfer, and context correction are follow-up. [#100](https://github.com/sagnikc395/seq-level-temporal-saes/issues/100) · [#101](https://github.com/sagnikc395/seq-level-temporal-saes/issues/101) · [#104](https://github.com/sagnikc395/seq-level-temporal-saes/issues/104) · [#10](https://github.com/sagnikc395/seq-level-temporal-saes/issues/10) · [#116](https://github.com/sagnikc395/seq-level-temporal-saes/issues/116) · [#15](https://github.com/sagnikc395/seq-level-temporal-saes/issues/15) |
| Stage 2 and 3 | Stage 2 needs norm-matched generations, real judge scores, the strength sweep and regeneration analysis. Stage 3 needs the verified cache, full-cache smoke, real K=1 pair, matched sweep and evaluation. Capture first-checkpoint diagnostics and export kernels from a verified run. The epiplexity result is a compute decision for the sweep and the optional Gemma repeat. [#21](https://github.com/sagnikc395/seq-level-temporal-saes/issues/21) · [#24](https://github.com/sagnikc395/seq-level-temporal-saes/issues/24) · [#29](https://github.com/sagnikc395/seq-level-temporal-saes/issues/29) · [#30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30) · [#31](https://github.com/sagnikc395/seq-level-temporal-saes/issues/31) · [#33](https://github.com/sagnikc395/seq-level-temporal-saes/issues/33) · [#34](https://github.com/sagnikc395/seq-level-temporal-saes/issues/34) |
| Unity slot | **Decided 2026-12-09: no second model.** Row 3 of #104's table. See the decision record below. [#104](https://github.com/sagnikc395/seq-level-temporal-saes/issues/104) · [#100](https://github.com/sagnikc395/seq-level-temporal-saes/issues/100) · [#110](https://github.com/sagnikc395/seq-level-temporal-saes/issues/110) |
| Backup and ledger | The compact Stage 1 restore is verified. Backfill missing COOK accounting and uncommitted artifacts for #105, and complete #54 for real Stage 3 outputs. Preserve and independently verify the artifacts cited by this report before submission. [Restore record](docs/stage1_evidence/issue-105/RESULT.md) · [#105](https://github.com/sagnikc395/seq-level-temporal-saes/issues/105) · [#54](https://github.com/sagnikc395/seq-level-temporal-saes/issues/54) |

## Unity slot decision (#104)

**Decided 2026-12-09, before any second-model activation exists: do not run the
optional standard-Pythia check. Row 3 of #104's table — a stated single-model
limitation.** This is reversible until an extraction starts; it is recorded
here because #104 fixes the rule before the number, not after.

| Field | Value |
| --- | --- |
| Cluster | COOK, the same cluster that produced the fresh structural replication. No work is placed on Unity, whose root `env.sh` still lacks the three BLAS thread pins (#117 fixes that; `rehearsal.py:14` asserts on it). |
| Model used | `EleutherAI/pythia-160m-deduped` @ `582159a2dfe3e712a8d47ae83dec95ae3bde8e7e`, hook 9, float32 (`docs/workshop_analysis_freeze.md`). |
| Model declined | `EleutherAI/pythia-160m` @ `50f5173d932e8e61f858120bcb800b97af589f46`, the non-deduped variant behind the archived `results/stage1/gap.csv` rows. |

**Reason.** #104's own gate spends the slot only "if the GPU is idle and #96
through #99 are done". They are not: the replication's co-author sign-offs and
strata review are open (#96, #97), the calibration summary missed its no-gain
gate (#98), and the main figure is deferred from the bundle (#99). The slot is
also contended — Stage 3 has a concrete, higher-value use for idle COOK time in
the 150M cache and the FVE > 0.5 smoke gate (#30), which gate a claim the paper
does not yet have at all. A deduplication robustness line on shared test items
is worth less than the first learned-dictionary number.

**Limitation text that follows, for #110 and the manuscript.** The confirmatory
read uses one model family, one variant and one hook: deduped Pythia-160M at
`hidden_states[9]`. No deduplication robustness check was run, so the result is
not known to transfer to the non-deduped variant that the static EleutherAI
SAEs target, and the two residual streams are not aligned. The archived
`gap.csv` rows come from the non-deduped variant and are reported separately;
the two readings are never pooled, because both variants share test items and
neither is an independent replication of the other
(`docs/stage1_evidence/README.md`).

**What would reopen this.** If COOK sits idle after #96–#99 land, row 1 is
still the right choice: both variants sequentially on COOK, with #100's
`coef_sha256` parity line against `rehearsal.py` job 3799 produced first. Row 2
— the two variants on different clusters — stays ruled out, with or without a
free slot.
