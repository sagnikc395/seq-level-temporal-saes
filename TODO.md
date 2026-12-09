# TODO — my own action items

Not a ticket list; `TICKETS.md` is that. This is what is waiting on *me*
(sagnikc395) and cannot be done by an agent. Written 2026-12-07, after
PR [#125](https://github.com/sagnikc395/seq-level-temporal-saes/pull/125)
(#31 + #34 code) went up.

## 1. Decide the Dec 8 freeze scope (#106, #102) — do this first

`PENDING.md` says the planned bundle is Stage 1 only, "no Stage 2 or Stage 3
claims". If that holds, #125 *is* the Stage 3 deliverable — code plus fixture
gates — and no GPU time is needed before the freeze. If Stage 3 claims are in
scope, the grid has to start within a day and items 3 and 4 become urgent.
Everything below is cheaper once this is answered.

## 2. Say yes/no to two one-line CI fixes

Both are in other owners' lanes, so I have deliberately not made either. Say
"do both" and they go in a separate small PR, keeping #125 reviewable alone.

- `.github/workflows/gates.yml`: `timeout-minutes: 30` -> `45`. The full suite
  needs 25-27 min on CI (last green `main` run: 25m06s), so the cap cancels
  runs at exactly 30m. It already cancelled the #95 and #124 merges to `main`;
  no PR in the repo can show green until it is raised.
- `tests/test_gap.py:148`: `seed=seed + hash(layer) % 10000` -> a stable
  offset. `hash()` on a `str` is salted per process, so the synthetic dataset
  differs every run and `test_g9_determinism` flakes. Reproduced locally:
  `PYTHONHASHSEED=3` fails, 1/2/4/5/6/7/8 pass. Pre-existing — the #31 branch
  touches nothing under `src/stsae/measure/` or `tests/test_gap.py`.

## 3. Get #47 answered by Deepesh

[#47](https://github.com/sagnikc395/seq-level-temporal-saes/issues/47)'s own
deliverable says the epiplexity go/no-go gates #30 and #34 specifically, and
[#16](https://github.com/sagnikc395/seq-level-temporal-saes/issues/16) is a
`go` with calibration check C1 recorded as failed — the borderline case #47
exists to pre-decide. Commented on both; a comment is not a decision. One
paragraph is enough: the go/no-go's scope, and whether C1's failure changes the
`go`. **I am not submitting the grid until it lands.** If item 1 drops Stage 3
claims from the freeze, this stops being urgent and becomes a writeup note.

## 4. Fill in the Unity details — only I can do this

`env.sh:6` is still `STSAE_PI="pi_CHANGEME"` and `preflight.sh` refuses to
submit anything while it is. From a login node, confirm the three guesses in
`scripts/slurm/_ladder.sh`:

```bash
sacctmgr show assoc user=$USER format=account,partition   # the real PI account
sinfo -o "%20P %10l %N" | sort -u                         # do the partitions exist
sinfo -o "%20N %40f" | sort -u                            # is "a100|vram40" a real constraint
source env.sh && bash scripts/slurm/pipeline.sh --dry-run
```

Worth doing regardless of item 1: ten minutes now, versus finding a bad
partition name at 2am on the 8th.

## 5. Get a human reviewer on PR #125

Harish or Deepesh, per the branch-and-PR convention. The PR is complete on its
own terms: local suite 560 passed / 47 skipped, all four gate commands quoted in
the body, ponytail pre-review run with all six findings resolved in `e41b45d`.
Its red CI is item 2's cap, not the branch.

Also flagged there and unresolved: GitHub assigns #30/#31 to @Sykarius and
#33/#34 to @deepeshparpani, while `TICKETS.md` §Stage 3 lists all of Stage 3 as
mine. I worked them per `TICKETS.md`. Someone should fix one side or the other.

## 6. Tinker credits — no action needed

Default is $0 spent for Stage 3 and the balance reserved, which is the right
call: Tinker's training/sampling API exposes no arbitrary residual-stream
reads, so it cannot replace `cache_acts`, `measure/extract.py` or the steering
hooks (`EXPERIMENTATION_RUN.md:35` already says this). The only two places it
would add evidence, neither of them load-bearing:

- the optional text-only behavioral benchmark (full text vs last-four-tokens
  prompt), ~$5 ceiling, and it must be labelled a separate benchmark;
- a fallback Stage 2 judge run from a login node — but #48 already pinned a
  local vLLM judge.

## Not started, out of scope unless asked

#54 / #105 (results backup, run ledger), #53 (compute budget sheet), the
Tinker text-only pilot, and the actual GPU runs for #30 / #34 (blocked on item
3 and Unity time). `scripts/slurm/40_gemma.sbatch` is the cut-first stretch row
if the queue is tight — cut it before a Pythia seed.
