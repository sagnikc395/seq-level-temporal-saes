"""Gate for issue #2: the behavior-record schema and its validator."""

from __future__ import annotations

from pathlib import Path

import pytest

from stsae.data.behaviors import read_jsonl, validate, write_jsonl

EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "behaviors" / "example_handwritten.jsonl"


@pytest.fixture(scope="module")
def examples():
    return read_jsonl(EXAMPLES)


# --- known answer ------------------------------------------------------------------------------


def test_handwritten_examples_validate(examples):
    assert len(examples) == 20
    assert sum(r["label"] for r in examples) == 10
    assert {r["behavior"] for r in examples} == {"multitoken_entity"}
    assert len({r["doc_id"] for r in examples}) == 20


def test_span_decodes_to_claimed_substring(examples):
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    except OSError as e:  # no cached tokenizer and no network
        pytest.skip(f"Pythia tokenizer unavailable: {e}")
    for r in examples:
        s, e = r["span"]
        assert tok.decode(r["token_ids"]) == r["text"]
        assert tok.decode(r["token_ids"][s:e]) == r["span_text"]


def test_write_then_read_roundtrip(examples, tmp_path):
    p = tmp_path / "x.jsonl"
    assert write_jsonl(p, examples) == 20
    assert read_jsonl(p) == examples


# --- must fail ----------------------------------------------------------------------------------


def _ok() -> dict:
    return {"text": "a b", "token_ids": [1, 2], "span": [0, 2], "label": True, "behavior": "x", "doc_id": "d"}


def test_rejects_empty_or_inverted_span():
    for span in ([1, 1], [2, 1]):
        with pytest.raises(ValueError, match="span"):
            validate({**_ok(), "span": span})


def test_rejects_span_outside_token_ids():
    for span in ([0, 3], [-1, 1]):
        with pytest.raises(ValueError, match="span"):
            validate({**_ok(), "span": span})


def test_rejects_missing_behavior():
    rec = _ok()
    del rec["behavior"]
    with pytest.raises(ValueError, match="behavior"):
        validate(rec)


def test_read_jsonl_names_bad_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    write_jsonl(p, [_ok()])
    with p.open("a") as f:
        f.write('{"text": "a", "token_ids": [1], "span": [0, 1], "label": 1, "behavior": "x", "doc_id": "d"}\n')
    with pytest.raises(ValueError, match="bad.jsonl:2.*label"):
        read_jsonl(p)
