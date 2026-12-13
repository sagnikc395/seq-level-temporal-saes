# Headroom measurement: frozen decision rule (written 2026-12-12 before any Q has been read)

These are the assistant's defaults so work could proceed ("run jobs freely"); the user has not confirmed them and may overrule them **before any Q is read**. After that they are not changed; if they must change, the reason is logged here. See HEADROOM_SPEC.md for the measurement; `headroom.py` and `headroom_run.py` are the code (sha256 recorded in every output JSON).

- Primary quantity: `Q = dFVE_causal - dFVE_shuffle_past` on the deduped 500M seed-0 BatchTopK residual (`bt16k-batchtopk-s0-b500M-dd`), with its 95% shard-bootstrap interval.
- Precision: interval half-width at most 0.002; otherwise enlarge the test set and rerun before deciding.
- Harness gates, read before anything else: (1) the SAE FVE on G' within 0.005 of the stored `metrics.json` FVE; (2) |dFVE_other_window| <= 0.002. If either fails nothing else is read.
- Outcomes: **no headroom** if the upper bound of Q < 0.005; **headroom** if the lower bound of Q >= 0.02; otherwise **ambiguous**. Seeds 1 and 2 must give the same outcome or the verdict is ambiguous.
- The calibration arm and bridge (non-deduped 50M k=5 pair and k=20) are read against Q, not as separate verdicts.
- Timing run: 2 fit, 1 select, 1 test shard. Read **only** the harness gates and the timings; with one test shard the bootstrap interval is degenerate and Q is not looked at.
