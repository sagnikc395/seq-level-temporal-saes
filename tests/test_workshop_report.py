"""#97 near-duplicate check and pair selection.

known answer: identical documents have containment 1; a full window with one token substituted is flagged.
must fail: unrelated documents are not flagged; a data file with the wrong sha256 is refused.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.workshop_report import HIT, compare, documents, example_pairs, neardup, read


def _rec(doc, ids):
    return {"doc_id": doc, "token_ids": ids}


def test_one_substituted_token_is_flagged_and_unrelated_is_not():
    window = list(range(256))
    planted = window[:128] + [10_000] + window[129:]
    archived = documents([_rec("a", window)])
    (c, left, right), (c2, *_) = compare(documents([_rec("new_hash", planted), _rec("other", list(range(500, 756)))]), archived)
    assert (left, right) == ("new_hash", "a") and c >= HIT and c2 == 0.0
    assert compare(archived, archived)[0][0] == 1.0


def test_wrong_file_is_refused(tmp_path):
    f = tmp_path / "x.jsonl"; f.write_text("{}\n")
    with pytest.raises(ValueError, match="not the recorded"):
        read(f, "0" * 64)


def test_pair_rule_takes_lowest_numeric_id_and_a_tie_is_a_failure():
    def rec(p, label):
        return {"pair_id": p, "label": label, "sub_behavior": "paren", "o": 1, "c": 2, "t": 3, "doc_id": "d", "token_ids": [0, 1, 2, 3]}
    scores = {"struct_10_1": 0.9, "struct_10_0": 0.1, "struct_2_1": 0.5, "struct_2_0": 0.5, "struct_9_1": 0.8, "struct_9_0": 0.2}
    meta = {"record_key": list(scores), "scores": {"hook9": {"window_tied_K_4": list(scores.values())}}}
    out = example_pairs([rec(p, lab) for p in (2, 9, 10) for lab in (0, 1)], meta)
    assert out["success"]["pair_id"] == 9 and out["failure"]["pair_id"] == 2


def test_near_copies_inside_the_original_sample_are_counted_against_the_test_split():
    window = list(range(256))
    def rec(doc, ids, split):
        return {**_rec(doc, ids), "split": split, "text": doc}
    fresh = [rec("f", list(range(900, 1156)), "test"), rec("g", list(range(2000, 2256)), "fit")]
    def self_check(split_of_copy):
        return neardup(fresh, [rec("a", window, "fit"), rec("b", window, split_of_copy), rec("c", list(range(500, 756)), "test")])["known_answer_archived_vs_itself"]
    assert (self_check("test")["documents_with_a_cross_hit"], self_check("test")["cross_hit_documents_involving_test"]) == (2, 2)
    assert (self_check("select")["documents_with_a_cross_hit"], self_check("select")["cross_hit_documents_involving_test"]) == (2, 0)   # an unrelated test document is not a hit
