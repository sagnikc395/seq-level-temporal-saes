"""Tests for multi-token entity behavior dataset builder (ticket #7).

Verification gates:
- known answer: on hand-checked examples, every emitted span decodes to the entity string it claims
- must fail: single-token entities and boundary-crossing spans are absent from output
- command: uv run pytest tests/test_behaviors_entities.py -q
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import spacy
from transformers import AutoTokenizer

from stsae.measure.behaviors.entities import (
    DROPPED_LABELS,
    KEPT_LABELS,
    MIN_POS,
    WINDOW_LEN,
    assign_doc_split,
    compute_doc_hash,
    get_all_entity_tokens,
    mine_entity_spans,
)


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")


@pytest.fixture(scope="session")
def nlp_sm():
    return spacy.load("en_core_web_sm")


def test_span_alignment_and_decoding(tokenizer, nlp_sm):
    """Known answer test: extracted span slices decode back to claimed entity text."""
    text = "The former mayor of New York City visited the United Nations headquarters."
    spans, counts = mine_entity_spans(text, tokenizer, nlp_sm, window_len=WINDOW_LEN)
    
    assert len(spans) >= 2
    claims = {s.text: s for s in spans}
    
    assert "New York City" in claims
    nyc = claims["New York City"]
    assert nyc.span_len >= 2
    assert nyc.decoded.endswith("New York City")


def test_single_token_entities_dropped(tokenizer, nlp_sm):
    """Single-token entities must be dropped and absent from output."""
    # 'France' and 'Paris' are single-token in Pythia tokenizer
    text = "The capital of France is Paris."
    spans, counts = mine_entity_spans(text, tokenizer, nlp_sm, window_len=WINDOW_LEN)
    
    for s in spans:
        assert s.span_len >= 2
        assert s.span_len <= 6
    assert counts["dropped_single"] >= 1


def test_boundary_crossing_spans_dropped(tokenizer, nlp_sm):
    """Entities crossing the 256-token window boundary must be dropped."""
    # Pad text to ~253 tokens, then place an entity crossing position 256
    padding = "Word " * 253
    crossing_text = padding + "New York City is a major metropolis in the world."
    spans, counts = mine_entity_spans(crossing_text, tokenizer, nlp_sm, window_len=WINDOW_LEN)
    
    for s in spans:
        assert s.token_span[1] <= WINDOW_LEN


def test_unwanted_labels_dropped(tokenizer, nlp_sm):
    """Labels like DATE, TIME, CARDINAL, etc. must be dropped from kept entities."""
    text = "On January 1, 2025, exactly 400 people gathered in San Francisco."
    spans, counts = mine_entity_spans(text, tokenizer, nlp_sm, window_len=WINDOW_LEN)
    
    for s in spans:
        assert s.label in KEPT_LABELS
        assert s.label not in DROPPED_LABELS


def test_document_split_determinism():
    """Document splits must be deterministic by hash and 50/25/25."""
    h1 = "00000000" + "a" * 56
    h2 = "80000000" + "b" * 56
    h3 = "c0000000" + "c" * 56
    
    assert assign_doc_split(h1) == "fit"
    assert assign_doc_split(h2) == "select"
    assert assign_doc_split(h3) == "test"


def test_dataset_jsonl_if_exists(tokenizer):
    """If data/behaviors/multitoken_entity.jsonl exists, validate its schema and invariants."""
    jsonl_path = Path("data/behaviors/multitoken_entity.jsonl")
    if not jsonl_path.exists():
        pytest.skip("Dataset file data/behaviors/multitoken_entity.jsonl not yet built")
        
    records = []
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                
    assert len(records) >= 4000  # at least 2,000 positives + 2,000 negatives
    assert len(records) % 2 == 0
    
    pos_records = [r for r in records if r["label"] is True]
    neg_records = [r for r in records if r["label"] is False]
    assert len(pos_records) == len(neg_records)
    
    # Required fields from #2 and #7
    req_fields = {
        "text", "token_ids", "span", "label", "behavior", "doc_id",
        "pair_id", "split", "target_token_ids", "t", "target_token_id"
    }
    
    token_id_counts = {}
    for pos, neg in zip(pos_records, neg_records):
        assert pos["pair_id"] == neg["pair_id"]
        assert pos["split"] == neg["split"]
        assert pos["target_token_id"] == neg["target_token_id"]
        assert pos["target_token_id"] == pos["token_ids"][pos["t"]]
        assert neg["target_token_id"] == neg["token_ids"][neg["t"]]
        
        # Check required fields
        for field in req_fields:
            assert field in pos
            assert field in neg
            
        # Positives check
        assert pos["span"][1] > pos["span"][0]
        assert pos["entity_len"] == pos["span"][1] - pos["span"][0]
        assert 2 <= pos["entity_len"] <= 6
        assert pos["pos_in_entity"] >= 2
        assert pos["t"] >= MIN_POS
        assert pos["t"] < WINDOW_LEN
        
        # Negatives check
        assert neg["t"] >= MIN_POS
        assert neg["t"] < WINDOW_LEN
        assert neg["span"][1] > neg["span"][0]
        
        # Token ID count for 2% cap
        tid = pos["target_token_id"]
        token_id_counts[tid] = token_id_counts.get(tid, 0) + 1
        
    # No single token ID supplies > 2% of positives
    max_allowed = int(0.02 * len(pos_records)) + 1
    for tid, count in token_id_counts.items():
        assert count <= max_allowed, f"Token ID {tid} appeared {count} times (max allowed: {max_allowed})"


def test_v2_character_normalization():
    """Verify all character-space normalization rules for v2."""
    from stsae.measure.behaviors.entities import normalize_character_span

    # 1. Determiner strip
    res, drop = normalize_character_span("the United States of America", 0, 28)
    assert drop is None
    assert res[2] == "United States of America"
    assert res[0] == 4

    # 2. Possessive strip
    res, drop = normalize_character_span("New York City's", 0, 15)
    assert drop is None
    assert res[2] == "New York City"
    assert res[1] == 13

    # 3. Newline drop
    res, drop = normalize_character_span("Jane\nDoe", 0, 8)
    assert drop == "drop_newline_tab_unprintable"

    # 4. First alpha lowercase drop
    res, drop = normalize_character_span("city of Boston", 0, 14)
    assert drop == "drop_first_alpha_lowercase"

    # 5. Period followed by letter with no space drop
    res, drop = normalize_character_span("DNA.The", 0, 7)
    assert drop == "drop_period_letter_no_space"


def test_v2_dataset_jsonl_and_sample():
    """Validate multitoken_entity_v2.jsonl and sample300.txt files and assertions."""
    import re
    from collections import Counter

    jsonl_path = Path("data/behaviors/multitoken_entity_v2.jsonl")
    if not jsonl_path.exists():
        pytest.skip("multitoken_entity_v2.jsonl does not exist")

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

    pos_multiset = Counter()
    neg_multiset = Counter()

    for pos, neg in zip(pos_records, neg_records):
        assert pos["pair_id"] == neg["pair_id"]
        assert pos["split"] == neg["split"]
        assert pos["target_token_id"] == neg["target_token_id"]
        assert pos["token_ids"][pos["t"]] == pos["target_token_id"]
        assert neg["token_ids"][neg["t"]] == neg["target_token_id"]

        ent_t = pos["entity_text"]
        assert not re.match(r"^(the|a|an)\b", ent_t, re.IGNORECASE)
        assert not ent_t.endswith(("'s", "'S", "’s", "’S", "'", "’"))
        assert "\n" not in ent_t and "\t" not in ent_t
        assert ent_t[0].isupper() or ent_t[0].isdigit()
        assert pos["pos_in_entity"] >= 2
        assert pos["span"][0] <= pos["t"] < pos["span"][1]

        pos_multiset[pos["target_token_id"]] += 1
        neg_multiset[neg["target_token_id"]] += 1

    assert pos_multiset == neg_multiset

    # Check sample300
    sample_path = Path("data/behaviors/multitoken_entity_v2_sample300.txt")
    assert sample_path.exists()
    with open(sample_path) as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("=")]
    # Header lines are 3, so sample lines should be 300
    sample_data_lines = [l for l in lines if l[0].isdigit() or (len(l) > 2 and l[2].isdigit())]
    assert len(sample_data_lines) == 300


