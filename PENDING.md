# Pending work for submission

## December 8 internal results freeze

The evidence snapshot is [`6c2e039`](https://github.com/sagnikc395/seq-level-temporal-saes/tree/6c2e0392ea325e404025986bcf970ed9b0c9a13e)
on `main`. Keep the internal bundle to Stage 1. Use the archived H1 result
in the submission draft. Keep the fresh comparison in internal review until
its evidence gates are cleared. Defer the calibration figure and omit causal
steering and learned-dictionary claims. The submission requirements in
[#102](https://github.com/sagnikc395/seq-level-temporal-saes/issues/102) still
gate the final scope decision in
[#106](https://github.com/sagnikc395/seq-level-temporal-saes/issues/106).

| Evidence | Status at the freeze | Committed input and replay |
|---|---|---|
| Archived H1 at K = 4 | Include. The registered result is inconclusive at the 0.03 bar. The two model variants share test items. | [`gap.csv`](results/stage1/gap.csv), [archived reading](docs/stage1_results.md), [saved two-variant recomputation](docs/stage1_evidence/diagnostics/recompute_output.txt). Run `uv run python analysis/make_tables.py --stage 1 --results results --out /tmp/stsae-stage1-tables`. |
| Fresh structural readout | Internal review. Shared minus separate is +0.0177 [0.0084, 0.0270] on 1,000 records from 500 documents. This contrast answers a different question from H1. The selected single position is best within the four-token window. | [Paired results](docs/workshop_results/paired.json), [saved scores](docs/workshop_results/test_metadata.json). Run `uv run python analysis/workshop_numbers.py --out /tmp/stsae-stage1_numbers.tex` and compare with `paper/stage1_numbers.tex`. That regenerates the table and strata from saved outputs. Rerunning the stratum bootstrap also needs the frozen JSONL. |
| Manuscript draft | Official ACL review layout, introduction, hypothesis table, related work and Stage 1 draft are on `main`. The PDF is for internal review while its fresh claims and limitations are audited. | [Manuscript source](paper/manuscript.tex). Run `make -C paper` after checking the generated Stage 1 values. |

The fresh run landed in [PR #126](https://github.com/sagnikc395/seq-level-temporal-saes/pull/126).
The overall bootstrap reproduced the committed point estimates, intervals and counts from the saved scores. The generated Stage 1 macros matched the checked-in values byte for byte. The Stage 2 and Stage 3 example rows were rejected from the evidence review. The COOK
record places the plan before the test read. The plan was committed after
the read, and the remaining co-author sign-offs and strata review stay on
[#96](https://github.com/sagnikc395/seq-level-temporal-saes/issues/96) and
[#97](https://github.com/sagnikc395/seq-level-temporal-saes/issues/97).
Follow-up [PR #127](https://github.com/sagnikc395/seq-level-temporal-saes/pull/127)
merged into the replication branch. Its revised analysis and tables are
outside the `main` evidence snapshot.

### Deferred evidence

| Item | Reason and follow-up |
|---|---|
| Calibration figure | Defer from both the main text and supporting materials. The newer summary and figure are on the replication branch, the no-gain gate missed its issue gate, and the uniform-weight anchor is pending. [#98](https://github.com/sagnikc395/seq-level-temporal-saes/issues/98) · [#99](https://github.com/sagnikc395/seq-level-temporal-saes/issues/99) · [#115](https://github.com/sagnikc395/seq-level-temporal-saes/issues/115) |
| AxBench negative control | PR #94 is merged and the two committed result JSON hashes match the COOK log. Hold admission until the one-read ledger, checksum, merge checks and confirmatory-family review are recorded. [#108](https://github.com/sagnikc395/seq-level-temporal-saes/issues/108) |
| Stronger equal-parameter framing and limitations audit | Review finite-sample effects, the constructed task, one model family and hook for the fresh analysis, and the distinction between the archived `G` and fresh reader contrast. The original H2/H4 interpretation remains conditional on entity identity. [#110](https://github.com/sagnikc395/seq-level-temporal-saes/issues/110) · [#120](https://github.com/sagnikc395/seq-level-temporal-saes/issues/120) |
| Fresh standard-Pythia check and extra layers | Defer the optional GPU runs from this snapshot. The fresh study uses deduped Pythia-160M at hook 9. If the standard variant runs later, use the same cluster for both variants and treat their shared items as a model robustness check. [#100](https://github.com/sagnikc395/seq-level-temporal-saes/issues/100) · [#101](https://github.com/sagnikc395/seq-level-temporal-saes/issues/101) · [#104](https://github.com/sagnikc395/seq-level-temporal-saes/issues/104) |
| Other Stage 1 extensions | Rhyme planning, real lag lift and matched context correction remain follow-up work. Cross-delimiter transfer and the closer-probability check are exploratory. Attention pooling is outside the [fresh analysis plan](docs/workshop_analysis_freeze.md). [#10](https://github.com/sagnikc395/seq-level-temporal-saes/issues/10) · [#14](https://github.com/sagnikc395/seq-level-temporal-saes/issues/14) · [#15](https://github.com/sagnikc395/seq-level-temporal-saes/issues/15) · [#116](https://github.com/sagnikc395/seq-level-temporal-saes/issues/116) · [#122](https://github.com/sagnikc395/seq-level-temporal-saes/issues/122) |
| Stage 2 steering | The committed AUC and regeneration CSVs contain `git_sha=example`. Real generation, the judge run, matched norms and the kernel arm still gate results. [#21](https://github.com/sagnikc395/seq-level-temporal-saes/issues/21) · [#22](https://github.com/sagnikc395/seq-level-temporal-saes/issues/22) · [#24](https://github.com/sagnikc395/seq-level-temporal-saes/issues/24) · [#38](https://github.com/sagnikc395/seq-level-temporal-saes/issues/38) |
| Stage 3 learned dictionaries | `core.csv` contains `git_sha=example`. The threshold and fixture identity gates are implemented. The cache, 1M-token smoke gate, full-size identity check, matched sweep and measured evaluation are still required. See the linked tickets below. [#29](https://github.com/sagnikc395/seq-level-temporal-saes/issues/29) · [#30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30) · [#31](https://github.com/sagnikc395/seq-level-temporal-saes/issues/31) · [#39](https://github.com/sagnikc395/seq-level-temporal-saes/issues/39) |

## Run inventory

| Run | Evidence on `main` |
|---|---|
| Archived H1, standard and deduped Pythia-160M, layer 8 | [Verdict and model pins](docs/stage1_results.md), [saved outputs](docs/stage1_evidence/README.md). |
| K sweep and layer profile | Existing scores were rescored. [Stage 1 gap CSV](results/stage1/gap.csv) and [layer rescore](docs/stage1_evidence/raw/gap_layers_A_20261126.json). |
| Epiplexity, natural and shuffled, five seed pairs | [Real rows](results/stage1/epiplexity.csv), mean ρ = 0.129 [0.091, 0.167], compute decision `go`. C1 failed its calibration criterion. [PR #126](https://github.com/sagnikc395/seq-level-temporal-saes/pull/126) recorded the borderline rule, and [#47](https://github.com/sagnikc395/seq-level-temporal-saes/issues/47) still tracks co-owner review. |
| AxBench negative control, COOK, November 30 | [Control result](docs/stage1_evidence/raw/axbench_control_v3_20261130.json) and [job logs and ledger](docs/stage1_evidence/raw/axbench_cook_logs_v3_20261130.txt). |
| Fresh deduped structural run, COOK, November 29 | [Analysis plan](docs/workshop_analysis_freeze.md), [run evidence and deviations](docs/stage1_evidence/issue-96/RESULT.md), [model and input pins](docs/workshop_results/workshop_provenance.json). |
| Planted-gain calibration | [Pilot summary](docs/workshop_results/calibration_cells.csv) and [archived outputs](docs/stage1_evidence/diagnostics/calib_out/). Read the failed-gate and branch status above before reuse. |

The epiplexity `go` applies to the 150M-token sweep [#30](https://github.com/sagnikc395/seq-level-temporal-saes/issues/30)
and Gemma repeat [#34](https://github.com/sagnikc395/seq-level-temporal-saes/issues/34).
Before those runs, check the [Unity setup](EXPERIMENTATION_RUN.md#starting-on-unity)
and the FVE > 0.5 smoke gate [#53](https://github.com/sagnikc395/seq-level-temporal-saes/issues/53).
Run the temporal-use diagnostics on the first checkpoint and export kernels
only from a verified run. [#32](https://github.com/sagnikc395/seq-level-temporal-saes/issues/32)
· [#33](https://github.com/sagnikc395/seq-level-temporal-saes/issues/33)

## Submission requirements and open actions

| Requirement from #102 | Recorded status |
|---|---|
| Template | [Official ACL style](https://github.com/acl-org/acl-style-files) confirmed. The build uses review mode. |
| Submission target and source instructions | Pending the workshop call or course instructions and whether this is a workshop paper, course report, or both. |
| Deadlines, time zones, required deliverables, page and appendix limits, anonymity rules, portal and account owner | Pending the exact venue or course instructions. December 8 is the internal freeze date. |
| Additional course requirements for Stage 2 or 3 | Pending. The example CSVs are excluded from the internal evidence snapshot. |

- [ ] Record the remaining #102 decisions above. Confirm leads and reviewers for measurement, calibration, manuscript and submission before sign-off. GitHub assignments identify the current ticket leads. [#102](https://github.com/sagnikc395/seq-level-temporal-saes/issues/102)
- [ ] Complete the paired-results and strata review, methods and appendix, and audited claims and limitations. Include reader equations, tokenized pairs, data availability, and explicit wording about the plan's provenance. [#96](https://github.com/sagnikc395/seq-level-temporal-saes/issues/96) · [#97](https://github.com/sagnikc395/seq-level-temporal-saes/issues/97) · [#109](https://github.com/sagnikc395/seq-level-temporal-saes/issues/109) · [#110](https://github.com/sagnikc395/seq-level-temporal-saes/issues/110)
- [ ] Finish the run-attempt ledger, back up compact evidence off scratch and verify restoration. [#54](https://github.com/sagnikc395/seq-level-temporal-saes/issues/54) · [#105](https://github.com/sagnikc395/seq-level-temporal-saes/issues/105)
- [ ] Have a second person regenerate the admitted results from a clean checkout and inspect the final PDF. Check captions, citations, fonts, cross-references, page limits, and the abstract against the verified results. [#111](https://github.com/sagnikc395/seq-level-temporal-saes/issues/111)
- [ ] Verify licensing, anonymity and reviewer-side artifact access, including PDF metadata and supplementary material. [#112](https://github.com/sagnikc395/seq-level-temporal-saes/issues/112)
- [ ] Obtain all author approvals and required forms before submission. Verify the uploaded file by downloading it from the portal, then save the receipt and frozen bundle off scratch. [#107](https://github.com/sagnikc395/seq-level-temporal-saes/issues/107)
