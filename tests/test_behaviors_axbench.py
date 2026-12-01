"""AxBench negative-control builder (#10, second half), on a synthetic table: no download.

known answer: every record has the same readout position t = trunc_len - 1 and exactly 256 token ids; splits are disjoint by instruction; each pair is within the
length tolerance; the AUROC of the untruncated length is inside 0.5 +- 0.05 overall and per split.
must fail: a control concept whose texts are much longer than any donor text is excluded and reported (not silently kept); a build where nothing can be matched raises;
concepts whose description contains a keyword from the frozen list are never drawn.
"""
import json
import random

import pytest

pd = pytest.importorskip("pandas")  # the `eval` extra; the builder itself only reads a frame

from stsae.measure.behaviors import axbench_control as ax


class FakeTok:
    def encode(self, text):
        return [(hash(w) % 40000) + 1 for w in text.split()]


def _frame(n_concepts=40, per=40, seed=0, long_concepts=()):
    rng = random.Random(seed)
    rows = []
    for c in range(n_concepts):
        for k in range(per):
            n = rng.randint(80, 140) + (400 if c in long_concepts else 0)
            rows.append({"input": f"instruction {rng.randint(0, 150)}", "output": " ".join(f"w{c}_{k}_{j}" for j in range(n)), "output_concept": f"gist about topic {c}" if c != 3 else "names of people",
                         "concept_genre": "text", "category": "positive", "concept_id": c})
    return pd.DataFrame(rows)


def test_keyword_filter_drops_listed_descriptions():
    ids = ax.eligible_concepts(_frame())
    assert 3 not in ids and len(ids) == 39


def test_token_identity_concepts_are_excluded():
    """v2 rule: a description defined by token identity or form (pronoun, verb, numerical, padding, a quoted literal) is never drawn."""
    df = _frame(n_concepts=8, per=2)
    df["output_concept"] = ["the pronoun I", "instances of the verb be", "numerical values", "padding in contexts", 'the word "write"', "references to hypocrisy", "timestamps", "discussions of risk"][0:1] * 0 + [
        d for d in ["the pronoun I", "instances of the verb be", "numerical values", "padding in contexts", 'the word "write"', "references to hypocrisy", "timestamps", "discussions of risk"] for _ in range(2)]
    assert ax.eligible_concepts(df) == [5, 7]
    df2 = _frame(n_concepts=3, per=2)
    df2["output_concept"] = [d for d in ["prepositions related to location", "font weight and typographic emphasis", "references to courts and judicial proceedings"] for _ in range(2)]
    assert ax.eligible_concepts(df2) == [2]


def test_known_answer_layout_splits_and_length_balance(tmp_path):
    audit = ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)
    recs = [json.loads(l) for l in (tmp_path / "ax.jsonl").read_text().splitlines()]
    assert {r["t"] for r in recs} == {63} and all(len(r["token_ids"]) == 256 and r["span"] == [63, 64] for r in recs)
    by = {}
    for r in recs:
        by.setdefault(r["instr_hash"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by.values()) and audit["instructions_in_more_than_one_split"] == 0
    assert abs(audit["length_auroc"] - 0.5) <= ax.LENGTH_BAND and all(abs(v - 0.5) <= ax.LENGTH_BAND for v in audit["length_auroc_by_split"].values())
    pairs = {}
    for r in recs:
        pairs.setdefault(r["pair_id"], []).append(r)
    for ps in pairs.values():
        a, b = sorted(ps, key=lambda r: -r["label"])
        assert a["label"] is True and b["label"] is False and abs(a["n_tokens_full"] - b["n_tokens_full"]) <= ax.LENGTH_TOL * a["n_tokens_full"] + 1
    assert set(audit["per_split"]) == {"fit", "select", "test"}


def test_too_long_control_concept_is_excluded_and_reported(tmp_path):
    ids = ax.eligible_concepts(_frame())
    chosen = random.Random("1:concepts").sample(ids, 16)
    long_c = sorted(chosen[:8])[0]                                   # a control concept in the draw
    audit = ax.build_dataset(_frame(long_concepts=(long_c,)), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)
    assert long_c in audit["excluded_concepts"] and audit["excluded_concepts"][long_c] < ax.MIN_MATCH_SHARE
    assert long_c not in {json.loads(l)["concept_id"] for l in (tmp_path / "ax.jsonl").read_text().splitlines() if json.loads(l)["label"]}


def test_nothing_matchable_raises(tmp_path):
    """must fail: every control concept is far longer than every donor text, so no pair exists and the build raises instead of writing an empty dataset."""
    ids = ax.eligible_concepts(_frame())
    chosen = random.Random("1:concepts").sample(ids, 16)
    with pytest.raises(ValueError, match="no records"):
        ax.build_dataset(_frame(long_concepts=tuple(chosen[:8])), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)


def test_a_failed_length_check_raises_and_leaves_no_dataset_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ax, "LENGTH_BAND", 1e-9)                         # any real draw is further than this from 0.5
    with pytest.raises(ValueError, match="length check failed"):
        ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)
    assert not (tmp_path / "ax.jsonl").exists()                          # no valid-looking file for a retry to trip over
    assert (tmp_path / "ax.audit.failed.json").exists()
    monkeypatch.undo()
    ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)   # the retry works


def test_audit_sha_is_the_sha_of_the_written_file(tmp_path):
    import hashlib

    audit = ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)
    assert audit["jsonl_sha256"] == hashlib.sha256((tmp_path / "ax.jsonl").read_bytes()).hexdigest()


def test_refuses_to_overwrite(tmp_path):
    ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, seed=1)
    with pytest.raises(FileExistsError):
        ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, seed=1)


def test_records_pass_the_frozen_schema_and_start_inside_G(tmp_path):
    """The Stage 1 loader's own validator accepts the file, and the readout position is p = 63, inside G (#2, #41)."""
    from stsae.data.behaviors import filter_spans_in_G, read_jsonl

    ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)
    recs = read_jsonl(tmp_path / "ax.jsonl")
    kept, dropped = filter_spans_in_G(recs, "axbench")
    assert dropped == [] and len(kept) == len(recs) and {r["behavior"] for r in recs} == {"axbench"}


def test_run_behavior_loader_reads_the_axbench_file_with_instruction_clusters(tmp_path):
    """known answer: cluster = the instruction hash (doc_id), pair and record keys come from the file, nothing is dropped (t = 63 >= 15).
    must fail: with the documented counts of the frozen v3 build, a synthetic file is refused; a record without doc_id is refused."""
    from stsae.measure.run_behavior import load_behavior_dataset

    ax.build_dataset(_frame(), tmp_path / "ax.jsonl", FakeTok(), n_control=8, n_donor=8, trunc_len=64, seed=1)
    recs = [json.loads(l) for l in (tmp_path / "ax.jsonl").read_text().splitlines()]
    res = load_behavior_dataset("axbench", tmp_path / "ax.jsonl", check_documented_counts=False)
    assert res.drop_stats["dropped_records"] == 0 and set(res.t) == {63}
    assert list(res.cluster) == [r["doc_id"] for r in recs] and list(res.record_key) == [r["record_key"] for r in recs]
    with pytest.raises(ValueError, match="Count mismatch"):
        load_behavior_dataset("axbench", tmp_path / "ax.jsonl", check_documented_counts=True)
    (tmp_path / "bad.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "doc_id"}) + "\n" for r in recs))
    with pytest.raises(KeyError, match="doc_id"):
        load_behavior_dataset("axbench", tmp_path / "bad.jsonl", check_documented_counts=False)
