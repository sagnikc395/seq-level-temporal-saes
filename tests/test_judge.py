import json
from pathlib import Path

import pytest

from stsae.steer import judge

FIXTURES = Path(__file__).parent / "fixtures" / "stage2_judge_completions.jsonl"


def _fixture_rows():
    return [json.loads(line) for line in FIXTURES.read_text().splitlines()]


def test_handwritten_completions_preserve_success_and_fluency_ordering(tmp_path):
    rows = _fixture_rows()

    def canned_judge(request):
        if "Initialize previous" in request:
            return '{"success": 0.96, "fluency": 0.94}'
        if "Purple calculators" in request:
            return '{"success": 0.02, "fluency": 0.03}'
        return '{"success": 0.12, "fluency": 0.91}'

    scores = [judge.score(row, cache_dir=tmp_path, generate_response=canned_judge) for row in rows]

    assert scores[0]["success"] > scores[1]["success"]
    assert scores[0]["fluency"] > scores[2]["fluency"]
    assert scores[1]["fluency"] > scores[2]["fluency"]
    assert all(row["judge_id"] == judge.JUDGE_ID for row in scores)
    assert all(row["judge_revision"] == judge.JUDGE_REVISION for row in scores)
    assert all(row["prompt_sha256"] == judge.PROMPT_SHA256 for row in scores)


def test_replay_reads_the_cached_score_without_calling_a_judge(tmp_path):
    row = _fixture_rows()[0]
    expected = judge.score(
        row, cache_dir=tmp_path,
        generate_response=lambda _request: '{"success": 0.9, "fluency": 0.8}',
    )

    actual = judge.replay(row, cache_dir=tmp_path)

    assert actual == expected


def test_cached_scores_keep_metadata_for_the_current_arm_and_seed(tmp_path):
    calls = []

    def canned_judge(_request):
        calls.append(1)
        return '{"success": 0.9, "fluency": 0.8}'

    first = judge.score(
        {"behavior": "entities", "prompt": "write a name", "completion": "Ada", "arm": 2, "seed": 0},
        cache_dir=tmp_path, generate_response=canned_judge,
    )
    second = judge.score(
        {"behavior": "entities", "prompt": "write a name", "completion": "Ada", "arm": 3, "seed": 1},
        cache_dir=tmp_path, generate_response=canned_judge,
    )

    assert len(calls) == 1
    assert second["success"] == first["success"]
    assert second["arm"] == 3
    assert second["seed"] == 1


def test_empty_completion_is_rejected_before_scoring(tmp_path):
    with pytest.raises(ValueError, match="nonempty string"):
        judge.score(" \n ", cache_dir=tmp_path, generate_response=lambda _request: "{}")


def test_malformed_judge_output_is_retried_then_cached_as_an_error(tmp_path):
    row = _fixture_rows()[0]
    attempts = []

    def malformed(_request):
        attempts.append(1)
        return "not a score"

    result = judge.score(row, cache_dir=tmp_path, generate_response=malformed)

    assert len(attempts) == 3
    assert result["judge_attempts"] == 3
    assert "judge_error" in result
    assert "success" not in result and "fluency" not in result
    assert judge.replay(row, cache_dir=tmp_path) == result


def test_replay_rejects_a_cache_miss(tmp_path):
    with pytest.raises(FileNotFoundError, match="no cached judge response"):
        judge.replay(_fixture_rows()[0], cache_dir=tmp_path)


def test_score_file_replay_writes_cached_rows_to_jsonl(tmp_path):
    row = _fixture_rows()[1]
    source = tmp_path / "completions.jsonl"
    source.write_text(json.dumps(row) + "\n")
    judge.score(
        row,
        cache_dir=tmp_path / "cache",
        generate_response=lambda _request: '{"success": 0.1, "fluency": 0.9}',
    )

    output = tmp_path / "scored.jsonl"
    result = judge.score_file(source, output, cache_dir=tmp_path / "cache", replay_only=True)

    assert json.loads(output.read_text()) == result[0]
    assert result[0]["success"] == 0.1
