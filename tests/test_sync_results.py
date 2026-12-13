"""Gates for scripts/sync_results.sh (#54).

known answer: a complete run round-trips -- sync it off scratch, delete it from
scratch, restore it from the durable copy, and ``make_tables.py`` produces a
byte-identical table.

must fail: a run missing any of the three frozen files is reported and skipped,
never copied as a partial run, and the step exits non-zero so a chained slurm
job fails visibly.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FIXTURE_RESULTS

REPO = Path(__file__).resolve().parents[1]
SYNC = REPO / "scripts" / "sync_results.sh"
FROZEN = ("config.yaml", "metrics.json", "dictionary.safetensors")
DUMMY = "dummy-conv-K4-M128-k5-s0"


def run_sync(results: Path, durable: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SYNC), "--results", str(results), "--durable", str(durable), *extra],
        capture_output=True, text=True,
    )


def make_tables(results: Path, out: Path) -> str:
    """The run table from results/<run_id>/metrics.json -- what the purge would cost."""
    proc = subprocess.run(
        [sys.executable, str(REPO / "analysis" / "make_tables.py"),
         "--results", str(results), "--out", str(out)],
        capture_output=True, text=True, cwd=REPO,
    )
    assert proc.returncode == 0, proc.stderr
    return (out / "table1_core.tex").read_text()


@pytest.fixture()
def scratch(tmp_path: Path) -> Path:
    """A stand-in for $STSAE_RESULTS holding one complete committed run."""
    results = tmp_path / "scratch"
    (results / DUMMY).mkdir(parents=True)
    for f in FROZEN:
        shutil.copy2(FIXTURE_RESULTS / DUMMY / f, results / DUMMY / f)
    return results


def test_known_answer_restore_from_durable_reproduces_the_table(scratch: Path, tmp_path: Path):
    durable = tmp_path / "durable"
    before = make_tables(scratch, tmp_path / "t_before")

    proc = run_sync(scratch, durable)
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in (durable / DUMMY).iterdir()) == sorted(FROZEN)

    # The purge.
    shutil.rmtree(scratch / DUMMY)
    gone = subprocess.run(
        [sys.executable, str(REPO / "analysis" / "make_tables.py"),
         "--results", str(scratch), "--out", str(tmp_path / "t_gone")],
        capture_output=True, text=True, cwd=REPO,
    )
    assert gone.returncode != 0, "a purged results/ must not still produce a table"

    # The restore.
    shutil.copytree(durable / DUMMY, scratch / DUMMY)
    after = make_tables(scratch, tmp_path / "t_after")
    assert after == before, "restored run must reproduce the table byte for byte"


def test_ckpt_does_not_travel(scratch: Path, tmp_path: Path):
    """ckpt/ is large and reproducible from config.yaml plus the cache."""
    ckpt = scratch / DUMMY / "ckpt"
    ckpt.mkdir()
    (ckpt / "step_100.pt").write_bytes(b"not a real checkpoint")
    durable = tmp_path / "durable"

    assert run_sync(scratch, durable).returncode == 0
    assert not (durable / DUMMY / "ckpt").exists()


@pytest.mark.parametrize("missing", FROZEN)
def test_must_fail_partial_run_is_reported_not_copied(scratch: Path, tmp_path: Path, missing: str):
    (scratch / DUMMY / missing).unlink()
    durable = tmp_path / "durable"

    proc = run_sync(scratch, durable)

    assert proc.returncode != 0, "an incomplete run must fail the step"
    assert missing in proc.stderr and DUMMY in proc.stderr
    assert not (durable / DUMMY).exists(), "a partial run must not be copied at all"


def test_dry_run_touches_nothing(scratch: Path, tmp_path: Path):
    durable = tmp_path / "durable"
    proc = run_sync(scratch, durable, "--dry-run")
    assert proc.returncode == 0, proc.stderr
    assert DUMMY in proc.stdout
    assert not durable.exists()


def test_sync_batch_job_uses_shared_paths_without_a_venv(
    scratch: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    shared_root = tmp_path / "shared"
    shared_root.mkdir()
    scratch.rename(shared_root / "results")
    durable = tmp_path / "durable"
    monkeypatch.setenv("SLURM_SUBMIT_DIR", str(REPO))
    monkeypatch.setenv("STSAE_ROOT", str(shared_root))
    monkeypatch.setenv("STSAE_DURABLE", str(durable))
    monkeypatch.delenv("STSAE_RESULTS", raising=False)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(shared_root / "missing-venv"))

    proc = subprocess.run(
        ["bash", "scripts/slurm/35_sync.sbatch"], cwd=REPO, capture_output=True, text=True,
    )

    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in (durable / DUMMY).iterdir()) == sorted(FROZEN)
