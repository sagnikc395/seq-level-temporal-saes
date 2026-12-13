"""``results/stage3/core.csv`` (#31) and the second-model config (#34).

Each case is a known answer plus the must-fail it exists to catch: a row that is
written from measured numbers, and a row that must not be written at all.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import pytest
from conftest import FIXTURE_RESULTS
import torch
import yaml
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

from make_tables import read_stage_csv, table_stage3_contrast  # noqa: E402
from stsae.eval.core_csv import seed_ci, write_core_csv  # noqa: E402

MEASURED = {
    "fve": 0.70, "frac_alive": 0.9, "trace_l0": 5.0, "effective_l0": 20.0,
    "measured_writes_mean": 19.8, "motif_frac_onset": 0.4,
    "loss_recovered": 0.8, "ce_clean": 3.0, "ce_zero": 8.0,
    "git_sha": "abc1234",
}


def _run(root: Path, name: str, *, arm="conv", kw=4, n_atoms=4096, k=5, seed=0,
         threshold=True, **metrics) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({
        "arm": arm, "seed": seed,
        "model": {"kernel_width": kw, "n_atoms": n_atoms, "k": k, "causal": True},
    }))
    tensors = {"W_enc": torch.zeros(n_atoms, 4, kw), "W_dec": torch.zeros(n_atoms, kw, 4),
               "b_enc": torch.zeros(n_atoms), "b_dec": torch.zeros(4)}
    if threshold:
        tensors["threshold"] = torch.zeros(())
    save_file(tensors, str(run_dir / "dictionary.safetensors"))
    (run_dir / "metrics.json").write_text(json.dumps(
        {"run_id": name, **MEASURED, "seed": seed, **metrics}))
    return run_dir


def test_seed_ci_is_the_t_interval_and_blank_below_two_seeds():
    # Known answer: mean 0.2, sd 0.1, n = 3 -> 0.2 +/- 4.303 * 0.1/sqrt(3).
    lo, hi = seed_ci([0.1, 0.2, 0.3])
    half = 4.303 * 0.1 / 3**0.5
    assert lo == pytest.approx(0.2 - half) and hi == pytest.approx(0.2 + half)
    assert seed_ci([0.2]) == (None, None)


def test_rows_carry_measured_numbers_seed_ci_and_the_bh_family_size(tmp_path):
    for seed, fve in enumerate((0.68, 0.70, 0.72)):
        _run(tmp_path, f"conv-K4-M4096-k5-s{seed}", seed=seed, fve=fve)
    _run(tmp_path, "conv-K2-M8192-k10-s0", kw=2, n_atoms=8192, k=10)
    _run(tmp_path, "batchtopk-K1-M16384-k20-s0", arm="batchtopk", kw=1, n_atoms=16384, k=20)

    write_core_csv(tmp_path)
    rows = read_stage_csv(tmp_path, "stage3/core.csv")   # the frozen column set, by name
    assert len(rows) == 5

    primary = [r for r in rows if r["arm"] == "conv" and r["kernel_width"] == "4"]
    lo, hi = seed_ci([0.68, 0.70, 0.72])
    assert [float(r["ci_lo"]) for r in primary] == pytest.approx([lo] * 3)
    assert [float(r["ci_hi"]) for r in primary] == pytest.approx([hi] * 3)
    # Primary rows are not BH-corrected; the secondary family is (conv,2),(batchtopk,1).
    assert {r["n_tests"] for r in primary} == {""}
    assert {r["n_tests"] for r in rows if r not in primary} == {"2"}
    assert {r["git_sha"] for r in rows} == {"abc1234"}


@pytest.mark.parametrize(("name", "kwargs", "because"), [
    ("conv-K4-M4096-k5-s9", {"threshold": False}, "threshold"),
    ("conv-K4-M4096-k5-s8", {"measured_writes_mean": None}, "measured_writes_mean"),
    ("conv-K4-M4096-k5-s7", {"ce_zero": None}, "ce_zero"),
    ("conv-K4-M4096-k5-s6", {"git_sha": "unknown"}, "unprovenanced"),
])
def test_unusable_runs_are_skipped_loudly(tmp_path, capsys, name, kwargs, because):
    keep = _run(tmp_path, "conv-K4-M4096-k5-s0")
    threshold = kwargs.pop("threshold", True)
    bad = _run(tmp_path, name, seed=int(name[-1]), threshold=threshold, **kwargs)
    if "ce_zero" in kwargs and kwargs["ce_zero"] is None:
        metrics = json.loads((bad / "metrics.json").read_text())
        del metrics["ce_zero"]
        (bad / "metrics.json").write_text(json.dumps(metrics))

    write_core_csv(tmp_path)
    out = capsys.readouterr().out
    assert f"[skip] {name}" in out and because in out
    with (tmp_path / "stage3" / "core.csv").open(newline="") as stream:
        written = {row["run_id"] for row in csv.DictReader(stream)}
    assert written == {keep.name}


def test_nothing_measured_raises_instead_of_writing_an_empty_table(tmp_path):
    for name in ("dummy-conv-K4-M128-k5-s0", "dummy-batchtopk-K1-M512-k20-s0"):
        shutil.copytree(FIXTURE_RESULTS / name, tmp_path / name)
    with pytest.raises(ValueError, match="nothing to write"):
        write_core_csv(tmp_path)
    assert not (tmp_path / "stage3" / "core.csv").exists()


def test_contrast_pairs_within_seed_and_ignores_off_budget_rows(tmp_path):
    # Known answer: conv beats the baseline by exactly +0.05 at every seed, so
    # the paired interval is a point and excludes 0.
    for seed in range(3):
        _run(tmp_path, f"conv-K4-M4096-k5-s{seed}", seed=seed, fve=0.75, loss_recovered=0.85)
        _run(tmp_path, f"batchtopk-K1-M16384-k20-s{seed}", arm="batchtopk", kw=1,
             n_atoms=16384, k=20, seed=seed, fve=0.70, loss_recovered=0.80)
    # An off-budget pareto row at the same (arm, K, seed): 4 writes, not 20. It
    # must not enter the matched comparison.
    _run(tmp_path, "conv-K4-M4096-k1-s0-pareto", k=1, fve=0.10,
         measured_writes_mean=4.0, loss_recovered=0.10)

    write_core_csv(tmp_path)
    rows = read_stage_csv(tmp_path, "stage3/core.csv")
    tex = table_stage3_contrast(rows)
    assert "+0.050" in tex and "+0.050, +0.050" in tex
    assert tex.count("yes") == 1 and "+0.650" not in tex   # the pareto row is absent


def test_gemma_config_inherits_the_accounting_and_asserts_its_own_d(tmp_path):
    from stsae.data.activations import build_loader
    from stsae.train.config import load_config

    cfg = load_config("configs/gemma.yaml")
    base = load_config("configs/base.yaml")
    assert cfg["accounting"] == base["accounting"]          # inherited, not copied
    assert cfg["data"]["expect_d_model"] == 2304 and cfg["data"]["layer"] == 12
    assert cfg["data"]["scale_c"] is None                   # never Pythia's c

    # Must fail: this config pointed at a d=768 source raises at load.
    path = tmp_path / "acts.pt"
    torch.save(torch.randn(2, 16, 768), path)
    tensor_cfg = {"data": {"kind": "tensor", "path": str(path), "expect_d_model": 2304}}
    with pytest.raises(ValueError, match="different models"):
        build_loader(tensor_cfg, device="cpu")
    tensor_cfg["data"]["expect_d_model"] = 768
    assert build_loader(tensor_cfg, device="cpu").d_model == 768


def test_the_table_is_always_whole_and_survives_one_broken_run(tmp_path, capsys):
    """Re-measuring one run must not drop the others, and a half-written run
    directory costs its own row, not the table."""
    for seed in range(3):
        _run(tmp_path, f"conv-K4-M4096-k5-s{seed}", seed=seed, fve=0.70 + 0.01 * seed)
    broken = _run(tmp_path, "conv-K4-M4096-k5-s5", seed=5)
    (broken / "dictionary.safetensors").write_bytes(b"not a safetensors file")

    write_core_csv(tmp_path)
    out = capsys.readouterr().out
    assert "[skip] conv-K4-M4096-k5-s5: unreadable run" in out
    rows = read_stage_csv(tmp_path, "stage3/core.csv")
    assert sorted(r["seed"] for r in rows) == ["0", "1", "2"]


def test_a_row_that_cannot_be_keyed_is_rejected_by_name(tmp_path):
    _run(tmp_path, "conv-K4-M4096-k5-s0")
    write_core_csv(tmp_path)
    path = tmp_path / "stage3" / "core.csv"
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = list(reader.fieldnames or []), [dict(r) for r in reader]
    rows[0]["kernel_width"] = ""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(SystemExit, match="conv-K4-M4096-k5-s0 has an empty kernel_width"):
        table_stage3_contrast(read_stage_csv(tmp_path, "stage3/core.csv"))
