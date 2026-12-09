"""A failed repository-local setup must never reach sbatch."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("setup_fails", [False, True])
def test_pilot_submission_requires_successful_setup(tmp_path, setup_fails):
    scripts = tmp_path / "scripts" / "slurm"
    scripts.mkdir(parents=True)
    script = scripts / "91_pythia_pilot.sbatch"
    shutil.copyfile(Path(__file__).resolve().parents[1] / script.relative_to(tmp_path), script)
    data = tmp_path / "data"
    data.mkdir()
    text = data / "pile-pilot.jsonl"
    text.write_text('{"text": "staged data"}\n')
    (data / "pile-pilot.revision").write_text("a" * 40 + "\n")
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "uv").write_text(
        '#!/bin/bash\n'
        '[[ " $* " == *" --extra pythia-pilot "* ]] || exit 3\n'
        '[[ "$UV_PROJECT_ENVIRONMENT" == "$PWD"/.cache/pythia-pilot.* ]] || exit 3\n'
        'echo "test install"\n'
        'if [[ "$SETUP_FAILS" == yes ]]; then exit 1; fi\n'
        'mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"\n'
        'printf "#!/bin/bash\nexit 0\n" > "$UV_PROJECT_ENVIRONMENT/bin/python"\n'
        'chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python"\n'
    )
    (tools / "sbatch").write_text(
        '#!/bin/bash\n'
        '[[ -x "$PILOT_VENV/bin/python" ]] || exit 3\n'
        'printf "%s\n" "$@" > submitted\n'
        'echo "123;unity"\n'
    )
    for tool in tools.iterdir():
        tool.chmod(0o755)
    env = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}", PILOT_ACTS="", PILOT_VENV="", PILOT_TEXT="",
               SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID="42", SLURM_JOB_ACCOUNT="test",
               SETUP_FAILS="yes" if setup_fails else "no")

    result = subprocess.run(["bash", script], cwd=tmp_path,
                            env=env, capture_output=True, text=True)

    assert "test install" in result.stdout
    assert result.returncode == int(setup_fails)
    submitted = tmp_path / "submitted"
    assert submitted.exists() is not setup_fails
    if not setup_fails:
        options = submitted.read_text().splitlines()
        assert "--account=test" in options
        assert "--dependency=afterok:42" in options
        assert "--partition=gpu-preempt" in options
        assert options[-1] == "--train"
        assert "stsae-pythia-pilot-123.out" in result.stdout
