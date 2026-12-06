import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stsae.data.activations import CacheMeta, shard_path


@pytest.fixture
def cook(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "stage1_cook"))
    import cache_acts_jsonl
    import stage3_smoke

    return cache_acts_jsonl, stage3_smoke


def test_stage3_cache_resumes_and_verifies(cook, tmp_path, monkeypatch):
    builder, smoke = cook
    monkeypatch.setattr(smoke, "WINDOW_LEN", 4)
    monkeypatch.setattr(smoke, "CACHE_WINDOWS", 3)
    src = tmp_path / "pile.jsonl"
    src.write_text('{"text": "original"}\n')
    args = SimpleNamespace(
        model=builder.MODEL, revision=builder.REVISION, layer=8, window_len=4,
        tokens=12, windows_per_shard=2, batch=2, text=str(src), stage3_dataset_revision="a" * 40,
    )
    windows = [np.full(4, i, dtype=np.int32) for i in (1, 2, 3)]

    def extract(ids):
        h = ids.float().unsqueeze(-1).expand(-1, -1, 768).clone()
        h[:, 0] = 1000
        return h

    def interrupt(ids):
        if ids[0, 0] == 3:
            raise RuntimeError("interrupted")
        return extract(ids)

    with pytest.raises(RuntimeError, match="interrupted"):
        builder.cache_stage3(args, tmp_path, iter(windows), interrupt, 768)
    assert shard_path(tmp_path, 0).exists()
    assert not (tmp_path / "meta.json").exists()

    def remaining_shard(ids):
        assert ids[:, 0].tolist() == [3]
        return extract(ids)

    src.write_text('{"text": "different"}\n')
    with pytest.raises(ValueError, match="incompatible shard"):
        builder.cache_stage3(args, tmp_path, iter(windows), remaining_shard, 768)
    src.write_text('{"text": "original"}\n')
    builder.cache_stage3(args, tmp_path, iter(windows), remaining_shard, 768)
    assert CacheMeta.load(tmp_path).scale == pytest.approx(0.5)
    assert smoke.verify_stage3_cache(tmp_path, "a" * 40)["model_name"] == builder.MODEL

    with pytest.raises(ValueError, match="provenance mismatch"):
        smoke.verify_stage3_cache(tmp_path, "b" * 40)
    shard = shard_path(tmp_path, 1)
    with shard.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"x")
    with pytest.raises(ValueError, match="sha256"):
        smoke.verify_stage3_cache(tmp_path, "a" * 40)


@pytest.mark.parametrize("fve,expected", [(0.5, False), (0.50001, True), (float("nan"), False)])
def test_stage3_smoke_gates_on_current_run(cook, tmp_path, monkeypatch, fve, expected):
    _, smoke = cook
    old = tmp_path / "old-smoke"
    old.mkdir()
    (old / "metrics.json").write_text('{"fve": 0.99}')
    results = tmp_path / "this-smoke"
    monkeypatch.setattr(sys, "argv", ["stage3_smoke.py", str(tmp_path), "a" * 40, str(results)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(smoke, "verify_stage3_cache", lambda *_: {})

    def train_stub(cfg, results_root, resume):
        assert cfg["device"] == "cuda" and cfg["data"]["drop_sink"]
        assert cfg["train"]["total_tokens"] == 1_000_000
        assert results_root == results and not resume
        run = results_root / "current"
        run.mkdir()
        (run / "metrics.json").write_text(json.dumps({"fve": fve}))
        return run

    monkeypatch.setattr(smoke, "train", train_stub)
    if expected:
        smoke.main()
    else:
        with pytest.raises(SystemExit) as error:
            smoke.main()
        assert error.value.code == 1


@pytest.mark.parametrize("mode", ["all", "cache", "smoke", "failed-cache"])
def test_cook_launcher_submits_expected_jobs(tmp_path, monkeypatch, mode):
    checkout = tmp_path / "checkout"
    script_dir = checkout / "scripts" / "stage1_cook"
    script_dir.mkdir(parents=True)
    launcher = script_dir / "run_stage3.sh"
    source = Path(__file__).resolve().parents[1] / "scripts" / "stage1_cook"
    shutil.copyfile(source / launcher.name, launcher)
    shutil.copyfile(source / "stage3.sbatch", script_dir / "stage3.sbatch")
    (checkout / "pile.jsonl").write_text('{"text": "staged"}\n')
    acts = tmp_path / "acts"
    acts.mkdir()
    if mode == "smoke":
        (acts / "meta.json").write_text("{}")
    sbatch = tmp_path / "sbatch"
    sbatch.write_text(
        '#!/bin/bash\n'
        'test -f scripts/stage1_cook/stage3.sbatch || exit 4\n'
        'test -n "$STSAE_ACTS" && test -n "$PILE_REVISION" || exit 5\n'
        'printf "%s\\n" "$*" >> submissions\n'
        'case "${@: -1}" in\n'
        '  cache) test -z "$FAIL_CACHE" || exit 6; printf "312;cook\\n" ;;\n'
        '  smoke) test -n "$STSAE_RESULTS" || exit 7; printf "313;cook\\n" ;;\n'
        'esac\n'
    )
    sbatch.chmod(0o755)
    monkeypatch.setenv("STSAE_ACTS", str(acts))
    monkeypatch.setenv("PILE_REVISION", "a" * 40)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("FAIL_CACHE", "1" if mode == "failed-cache" else "")
    monkeypatch.delenv("TEXT", raising=False)
    monkeypatch.delenv("STSAE_RESULTS", raising=False)
    if mode != "smoke":
        monkeypatch.setenv("TEXT", "pile.jsonl")
    if mode != "cache":
        monkeypatch.setenv("STSAE_RESULTS", str(tmp_path / "results"))

    args = [] if mode in {"all", "failed-cache"} else [mode]
    run = subprocess.run(["bash", str(launcher), *args], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == (6 if mode == "failed-cache" else 0), run.stderr
    calls = (checkout / "submissions").read_text().splitlines()
    options = "--parsable --export=ALL"
    job = "scripts/stage1_cook/stage3.sbatch"
    expected = []
    if mode != "smoke":
        expected.append(f"{options} {job} cache")
    if mode == "all":
        expected.append(f"{options} --dependency=afterok:312 --kill-on-invalid-dep=yes {job} smoke")
    if mode == "smoke":
        expected.append(f"{options} {job} smoke")
    assert calls == expected
