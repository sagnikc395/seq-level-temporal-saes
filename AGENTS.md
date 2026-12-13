# Repository Guidelines

## Project Structure

The `src/stsae/` package contains measurement (`measure/`), steering
(`steer/`), and sparse autoencoder models, training, and evaluation
(`models/`, `train/`, `eval/`). Experiment settings live in `configs/`.
Cluster launchers live in `scripts/slurm/`, and `analysis/` builds tables and
figures. Tests and fixtures live in `tests/` and `tests/fixtures/`.
Use `data/behaviors/example_handwritten.jsonl` for the behavior format and
`tests/fixtures/results/dummy-*/` for example runs. Consult `README.md` for the runbook,
`PLAN.md` for design decisions, and `TICKETS.md` for issue ownership.

## Development Commands

- `uv sync --locked --extra dev --extra eval --extra cluster` installs the CI
  dependencies. The project supports Python 3.11 and 3.12.
- `uv run python scripts/make_fixture.py --synthetic` generates the CPU
  activation fixture at `tests/fixtures/tiny_acts.npz`.
- `uv run pytest -q` runs the full suite.
- `uv run python analysis/make_tables.py --stage 3 --results results --out /tmp/tables`
  builds tables from committed example CSVs. CI checks all three stages.
- On Unity, submit jobs with `sbatch` from the repository root. For the shared
  grid, follow the README setup and start with
  `bash scripts/slurm/pipeline.sh --dry-run`.

## Coding Style

Use four spaces, `snake_case` for modules and functions, and `PascalCase` for
classes. Follow nearby type hints and annotate tensor shapes where helpful.
Use the conversions in `stsae.positions` for token and SAE indices. The
repository has no configured formatter or linter.

## Testing Guidelines

Place pytest tests in `tests/test_<module>.py` and name functions `test_*`.
Use synthetic fixtures for CPU checks and include a known-answer case and a
case that exercises rejection or failure for new ticket gates. Keep
`test_causality.py` and `test_k1_identity.py` passing and preserve the
independent BatchTopK reference. Preserve matched experimental controls.
CI uses these behavioral gates and has no configured coverage threshold.

## Commits and Pull Requests

Write short, action-oriented subjects. Follow the existing scoped style when
useful, for example `feat(stage3): enforce the write budget (#27)`.
Link the issue in the PR and summarize the change and checks run. Follow the PR
template by adding a `CHANGELOG.md` entry with the merge date, issue number,
one-sentence summary, and owner.

## Ponytail Pre-Review

Before handing off a change or requesting PR review, apply
[the vendored Ponytail review skill](.claude/skills/ponytail-review/SKILL.md)
to the full diff against the target branch, including local changes intended
for the handoff. Trace affected callers and tests. Run `/ponytail-review` with
that scope if available. Otherwise, read the vendored skill and follow it
directly. Address or explain each **Must fix** finding before requesting
review. Preserve experimental controls and report which checks ran.
