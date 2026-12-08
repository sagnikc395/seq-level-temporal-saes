# #99: main table, calibration figure, strata table and pair illustration

| Output | File | Command |
|---|---|---|
| Main results table | `main_table.csv` | `uv run python analysis/workshop_tables.py` |
| Calibration figure | `calibration.png` | same |
| Strata table (descriptive) | `../issue-97/strata.csv` | `analysis/workshop_report.py` (see #97) |
| Example pairs | `pairs.md` | `analysis/workshop_tables.py`, from `../issue-97/pairs.json` |

Model revisions: `pythia-160m` @ `50f5173d` (original standard, AxBench control) and `pythia-160m-deduped` @ `582159a2` (original deduped, fresh). Archived `S` is converted to shared − separate in one function, `shared_minus_separate`, which refuses a value whose sign disagrees with the AUROCs.

Empty cells were not computed. In particular the fresh sample has no control-adjusted G: the control probe was scored but the freeze note excluded it from the analysis. The AxBench file stores no four-position AUROCs, so its shared − separate comes from the stored `S` and its sign cannot be cross-checked there.

**The AxBench control also favours shared weights** (+0.041 [+0.018, +0.063]), on texts chosen to have no temporal structure. A positive shared − separate therefore does not show ordered or temporal structure.

## Gate

| Condition | Observed | Result |
|---|---|---|
| Two regenerations give identical values and figure | all five outputs byte-identical | PASS |
| Fresh row equals +0.0177 [.0084, .0270] | yes | PASS |
| Archived structural G reads +0.0287 and +0.0181 | yes | PASS |
| Un-flipped `S` is refused; fixture runs are refused | `tests/test_workshop_tables.py` | PASS |
| Drive command names `analysis/figures/workshop_calibration.py` | the figure is made by `analysis/workshop_tables.py`; the old script is kept as it was | DEVIATION |
| Independent regeneration by a second person | not part of this gate (#111) | — |
