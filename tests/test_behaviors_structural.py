"""Tests for structural commitments behavior dataset builder (ticket #8).

Verification gates:
- opener and closer are verified single Pythia token IDs
- bracket/quote filter correctly excludes quotes and brackets while permitting contractions
- substitution logic modifies ONLY position c between positive and negative
- window ending at t is identical across each pair
- command: uv run pytest tests/test_behaviors_structural.py -q
"""

from __future__ import annotations

import json
import random
from pathlib import Path
import pytest
from transformers import AutoTokenizer

from stsae.measure.behaviors.structural import (
    BASE_C_MAX_DIST,
    BASE_C_MIN_DIST,
    BASE_O_MAX_DIST,
    BASE_O_MIN_DIST,
    BASE_T_MAX,
    BASE_T_MIN,
    WINDOW_LEN,
    build_dataset,
    find_structural_pair,
    get_excluded_token_ids,
    is_contraction,
    is_plain_word,
    load_blacklists,
    mined_split,
    synthetic_split,
    verify_tokens,
)


def test_build_requires_readable_blacklists(tmp_path):
    existing = tmp_path / "existing.hashes"
    existing.write_text("abc\n\nabc\ndef\n", encoding="utf-8")
    assert load_blacklists([str(existing)]) == {"abc", "def"}

    missing = tmp_path / "missing.hashes"
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="missing.hashes"):
        build_dataset(blacklist_paths=[str(existing), str(missing)], output_dir=str(out))
    assert not out.exists()


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")


def test_token_verification(tokenizer):
    """Opener and closer tokens must be exact single Pythia token IDs."""
    pairs = verify_tokens(tokenizer)
    assert "paren" in pairs
    assert "curly_quote" in pairs

    op_p, cl_p = pairs["paren"]
    assert op_p == 313  # ' ('
    assert cl_p == 10   # ')'

    op_q, cl_q = pairs["curly_quote"]
    assert op_q == 773  # ' “'
    assert cl_q == 668  # '”'


def test_is_contraction():
    """Contractions such as 's, 't, 're, 've are allowed; standalone quotes are not."""
    assert is_contraction("'s") is True
    assert is_contraction("’s") is True
    assert is_contraction("'re") is True
    assert is_contraction("’ve") is True
    assert is_contraction("'ll") is True
    assert is_contraction("'d") is True
    assert is_contraction("'m") is True

    assert is_contraction("'") is False
    assert is_contraction("’") is False
    assert is_contraction("‘") is False
    assert is_contraction('"') is False
    assert is_contraction("word") is False


def test_excluded_token_ids(tokenizer):
    """Bracket and quote tokens must be excluded; standard contractions allowed."""
    excluded = get_excluded_token_ids(tokenizer)
    
    # Standalone paren / quotes must be excluded
    for char in ["(", ")", "[", "]", "{", "}", '"', "“", "”", "'"]:
        tids = tokenizer.encode(char)
        for tid in tids:
            assert tid in excluded, f"Character {char!r} (tid {tid}) should be excluded"

    # Regular alphanumeric words must not be excluded
    for word in ["apple", "building", "university", "history", "computer"]:
        tid = tokenizer.encode(f" {word}")[0]
        assert tid not in excluded, f"Word {word!r} should not be excluded"


def test_is_plain_word(tokenizer):
    """Tokens representing alphanumeric words are accepted; punctuation/spaces rejected."""
    w_tid = tokenizer.encode(" city")[0]
    assert is_plain_word(w_tid, tokenizer) is True

    p_tid = tokenizer.encode(".")[0]
    assert is_plain_word(p_tid, tokenizer) is False

    s_tid = tokenizer.encode("   ")[0]
    assert is_plain_word(s_tid, tokenizer) is False


def test_find_structural_pair_mock(tokenizer):
    """Test pair finding and index invariant rules on clean mock token sequence."""
    excluded = get_excluded_token_ids(tokenizer)
    
    # Sequence of 256 simple plain word tokens
    word_tid = tokenizer.encode(" house")[0]
    tokens = [word_tid] * WINDOW_LEN

    rng = random.Random(12345)
    pair = find_structural_pair(tokens, tokenizer, rng, excluded)
    assert pair is not None

    t = pair["t"]
    c = pair["c"]
    o = pair["o"]

    assert BASE_T_MIN <= t <= BASE_T_MAX
    assert 16 <= o < c <= t - 8
    assert BASE_O_MIN_DIST <= c - o <= BASE_O_MAX_DIST
    assert BASE_C_MIN_DIST <= t - c <= BASE_C_MAX_DIST


def test_stub_functions():
    """mined_split raises NotImplementedError as required by spec."""
    with pytest.raises(NotImplementedError) as exc_info:
        mined_split()
    assert "not implemented" in str(exc_info.value).lower()


def test_dataset_jsonl_if_exists(tokenizer):
    """Validate data/behaviors/structural_v1.jsonl if already built."""
    jsonl_path = Path("data/behaviors/structural_v1.jsonl")
    if not jsonl_path.exists():
        pytest.skip("structural_v1.jsonl not yet built")

    records = []
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    assert len(records) == 4000
    pos_records = [r for r in records if r["label"] is True]
    neg_records = [r for r in records if r["label"] is False]
    assert len(pos_records) == 2000
    assert len(neg_records) == 2000

    pairs_by_id = {}
    for r in records:
        pairs_by_id.setdefault(r["pair_id"], []).append(r)

    assert len(pairs_by_id) == 2000

    for pid, pair_exs in pairs_by_id.items():
        assert len(pair_exs) == 2
        p_r = pair_exs[0] if pair_exs[0]["label"] else pair_exs[1]
        n_r = pair_exs[1] if pair_exs[0]["label"] else pair_exs[0]

        assert p_r["doc_id"] == n_r["doc_id"]
        assert p_r["split"] == n_r["split"]
        assert p_r["sub_behavior"] == n_r["sub_behavior"]
        assert p_r["t"] == n_r["t"]
        assert p_r["o"] == n_r["o"]
        assert p_r["c"] == n_r["c"]
        assert p_r["opener_token_id"] == n_r["opener_token_id"]
        assert p_r["closer_token_id"] == n_r["closer_token_id"]

        # Tokens differ ONLY at c
        p_tok = p_r["token_ids"]
        n_tok = n_r["token_ids"]
        assert len(p_tok) == 256 and len(n_tok) == 256
        assert p_tok[p_r["c"]] != n_tok[n_r["c"]]
        for i in range(256):
            if i != p_r["c"]:
                assert p_tok[i] == n_tok[i]

        # Window ending at t is identical
        t = p_r["t"]
        assert p_tok[t - 3 : t + 1] == n_tok[t - 3 : t + 1]
