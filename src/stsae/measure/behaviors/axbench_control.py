"""AxBench concepts -- the negative control where we expect no gap (PLAN.md 3.1, issue #10).

Source: ``pyvene/axbench-concept500`` (Wu et al. 2025, CC-BY-4.0), files ``2b/l10/{train,test}/data.parquet`` at a pinned commit.
Only the concept POSITIVES of the ``text`` genre are used.  The dataset's own negatives are not: the shared negatives were written by a different model than
the positives, so a probe could separate them by writing style.  Instead the negatives are positives of OTHER concepts (donor concepts), written by the
same generator, matched to the control positives on length.

One pooled behavior, ``axbench``.  A record is positive (label True) if its text expresses one of the ``n_control`` control concepts, negative if it expresses
one of the ``n_donor`` donor concepts.  Every record has the same readout position ``t = trunc_len - 1``: the text is cut to its first ``trunc_len`` tokens
and padded with end-of-text to 256 tokens (the extractor's fixed length).  The label is a property of the whole text, so a model that reads causally can
gather it into position ``t``; nothing ties it to the order of the last four positions, which is why a null gap is the expected result.

Selection is fixed before any activations exist: the concept descriptions are filtered by a keyword list (``EXCLUDE_WORDS``), then ``n_control + n_donor``
concepts are drawn with a seeded RNG, the first ``n_control`` being controls.  Splits are made by instruction text (records sharing an instruction share a
split) in the ratio 50/25/25, and the length matching is done INSIDE each split so that every split is length balanced.  Cluster (``doc_id``) = the
instruction hash, the unit the bootstrap resamples.

Length check (the issue's gate): within the final dataset, the AUROC of the untruncated token count used as a score must lie in ``0.5 +- LENGTH_BAND``; a
concept with fewer than ``MIN_MATCH_SHARE`` of its positives matched within ``LENGTH_TOL`` is excluded and reported; the build raises if the check fails.

shortcut: no neutral prefix before the text (``t = trunc_len - 1 >= 15`` already clears the burn-in); upgrade: add a fixed prefix if a later rung needs t < 15.
shortcut: the keyword filter is on the concept description only; upgrade: read a sample of excluded and kept concepts by hand and record the audit.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SEQ_LEN = 256
EOS_ID = 0                                   # <|endoftext|> for the Pythia tokenizer
GENRE = "text"
LENGTH_TOL = 0.10                            # donor length within 10% of the positive's
MIN_MATCH_SHARE = 0.60                       # a concept with fewer matched positives is excluded
LENGTH_BAND = 0.05                           # |AUROC(length) - 0.5| must be below this
SPLITS = (("fit", 0.50), ("select", 0.25), ("test", 0.25))
# Concepts about specific strings or layout are excluded before any draw (frozen with this file).
EXCLUDE_WORDS = ("name", "phrase", "word", "term", "sequence", "number", "digit", "date", "year", "list", "quote", "quotation", "bracket", "parenthes", "code",
                 "format", "repeat", "repetition", "rhyme", "syntax", "structure", "punctuation", "symbol", "letter", "character", "capital", "abbreviation",
                 "forms of", "variation", "version",
                 # v2 (added before any extraction, after v1's draw was read): concepts defined by token identity or form, not by the content of the whole text
                 "pronoun", "verb", "noun", "adjective", "numerical", "timestamp", "padding",
                 # v3: the same rule applied to the parts of speech and typographic form the v2 list missed (read from v2's draw, before any extraction)
                 "preposition", "conjunction", "article", "adverb", "font", "typograph", "emphasis")
# any description containing a quoted literal (straight or curly quotes) is also excluded
_EXCLUDE_RE = re.compile("|".join(re.escape(w) for w in EXCLUDE_WORDS) + "|[\"\u201c\u201d]", re.IGNORECASE)


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def eligible_concepts(df) -> list[int]:
    """Concept ids (text genre) whose description passes the keyword filter, sorted."""
    pos = df[(df["category"] == "positive") & (df["concept_genre"] == GENRE)]
    desc = pos.drop_duplicates("concept_id").set_index("concept_id")["output_concept"]
    return sorted(int(c) for c, d in desc.items() if not _EXCLUDE_RE.search(str(d)))


def assign_splits(instr_hashes: list[str], seed: int) -> dict[str, str]:
    """Instruction hash -> split, by a seeded shuffle of the distinct hashes cut at 50/25/25 of their count."""
    uniq = sorted(set(instr_hashes))
    random.Random(f"{seed}:split").shuffle(uniq)
    n = len(uniq)
    cut1, cut2 = round(n * SPLITS[0][1]), round(n * (SPLITS[0][1] + SPLITS[1][1]))
    return {h: ("fit" if i < cut1 else "select" if i < cut2 else "test") for i, h in enumerate(uniq)}


def match_lengths(pos: list[tuple[Any, int]], don: list[tuple[Any, int]], tol: float, rng: random.Random) -> list[tuple[Any, Any]]:
    """Greedy, seeded: each positive takes the unused donor of nearest length within ``tol`` of its own (relative); returns (positive, donor) pairs."""
    order = list(range(len(pos)))
    rng.shuffle(order)
    pool = sorted(((n, i) for i, (_, n) in enumerate(don)))
    lens = [n for n, _ in pool]
    used = [False] * len(pool)
    pairs = []
    for pi in order:
        key, n = pos[pi]
        lo, hi = bisect_left(lens, n * (1 - tol)), bisect_left(lens, n * (1 + tol) + 1e-9)
        best, best_d = None, None
        for j in range(lo, min(hi, len(pool))):
            if used[j]:
                continue
            d = abs(lens[j] - n)
            if best is None or d < best_d:
                best, best_d = j, d
        if best is not None:
            used[best] = True
            pairs.append((key, don[pool[best][1]][0]))
    return pairs


def build_dataset(df, out_path: str | Path, tok, *, n_control: int = 16, n_donor: int = 16, trunc_len: int = 64, seed: int = 0,
                  hf_commit: str = "unknown", tokenizer_id: str = "unknown") -> dict:
    """``df``: concatenated AxBench train and test frames.  Writes ``out_path`` (jsonl) and returns the audit dict (also written beside it as ``.audit.json``)."""
    pos = df[(df["category"] == "positive") & (df["concept_genre"] == GENRE)].drop_duplicates("output").copy()
    ids = [c for c in eligible_concepts(df)]
    if len(ids) < n_control + n_donor:
        raise ValueError(f"only {len(ids)} eligible concepts")
    chosen = random.Random(f"{seed}:concepts").sample(ids, n_control + n_donor)
    control, donor = sorted(chosen[:n_control]), sorted(chosen[n_control:])
    pos = pos[pos["concept_id"].isin(chosen)].copy()
    pos["instr_hash"] = [_h(s) for s in pos["input"]]
    toks = {i: tok.encode(t) for i, t in zip(pos.index, pos["output"])}
    pos["n_full"] = [len(toks[i]) for i in pos.index]
    audit: dict[str, Any] = {"seed": seed, "hf_commit": hf_commit, "tokenizer": tokenizer_id, "trunc_len": trunc_len, "control_concepts": control, "donor_concepts": donor,
                             "concept_descriptions": {int(c): str(d) for c, d in pos.drop_duplicates("concept_id").set_index("concept_id")["output_concept"].items()}}
    short = pos["n_full"] < trunc_len
    audit["dropped_shorter_than_trunc"] = {"control": int(short[pos["concept_id"].isin(control)].sum()), "donor": int(short[pos["concept_id"].isin(donor)].sum()),
                                           "control_share": float(short[pos["concept_id"].isin(control)].mean()), "donor_share": float(short[pos["concept_id"].isin(donor)].mean())}
    audit["dropped_shorter_by_concept"] = {int(c): {"dropped": int(short[pos["concept_id"] == c].sum()), "of": int((pos["concept_id"] == c).sum())} for c in chosen}
    pos = pos[~short]
    split_of = assign_splits(list(pos["instr_hash"]), seed)
    pos["split"] = [split_of[h] for h in pos["instr_hash"]]

    excluded: dict[int, float] = {}
    pairs_by_split: dict[str, list] = {}
    for _ in range(len(control) + 1):                                    # drop failing concepts, rematch, until stable
        pairs_by_split, matched_by_concept = {}, defaultdict(int)
        for sp, _f in SPLITS:
            c = pos[(pos["split"] == sp) & pos["concept_id"].isin([x for x in control if x not in excluded])]
            d = pos[(pos["split"] == sp) & pos["concept_id"].isin(donor)]
            pr = match_lengths([(i, n) for i, n in zip(c.index, c["n_full"])], [(i, n) for i, n in zip(d.index, d["n_full"])], LENGTH_TOL, random.Random(f"{seed}:match:{sp}"))
            pairs_by_split[sp] = pr
            for pi, _di in pr:
                matched_by_concept[int(pos.loc[pi, "concept_id"])] += 1
        bad = {}
        for cid in control:
            if cid in excluded:
                continue
            total = int((pos["concept_id"] == cid).sum())
            share = matched_by_concept[cid] / total if total else 0.0
            if share < MIN_MATCH_SHARE:
                bad[cid] = share
        if not bad:
            break
        excluded.update(bad)
    audit["excluded_concepts"] = {int(k): float(v) for k, v in excluded.items()}

    records, pid = [], 0
    for sp, _f in SPLITS:
        for pi, di in sorted(pairs_by_split[sp], key=lambda x: (str(pos.loc[x[0], "instr_hash"]), x[0])):
            pid += 1
            for idx, label in ((pi, True), (di, False)):
                row = pos.loc[idx]
                ids_ = toks[idx][:trunc_len] + [EOS_ID] * (SEQ_LEN - trunc_len)
                records.append({"text": row["output"], "token_ids": ids_, "span": [trunc_len - 1, trunc_len], "label": label, "behavior": "axbench",
                                "doc_id": f"ax_{row['instr_hash']}", "t": trunc_len - 1, "split": sp, "pair_id": pid, "record_key": f"axbench_{pid}_{int(label)}",
                                "concept_id": int(row["concept_id"]), "concept": str(row["output_concept"]), "role": "control" if label else "donor",
                                "instr_hash": row["instr_hash"], "n_tokens_full": int(row["n_full"]), "trunc_len": trunc_len, "hf_commit": hf_commit})
    if not records:
        raise ValueError("no records after matching")
    from stsae.measure.gap import fast_auroc
    y = np.array([int(r["label"]) for r in records])
    n_full = np.array([r["n_tokens_full"] for r in records], dtype=float)
    auc = fast_auroc(y, n_full)
    audit["length_auroc"] = float(auc)
    audit["length_auroc_by_split"] = {sp: float(fast_auroc(y[[r["split"] == sp for r in records]], n_full[[r["split"] == sp for r in records]])) for sp, _ in SPLITS}
    audit["records"] = len(records)
    audit["per_split"] = {sp: {"records": sum(r["split"] == sp for r in records), "clusters": len({r["doc_id"] for r in records if r["split"] == sp})} for sp, _ in SPLITS}
    per_concept = defaultdict(lambda: defaultdict(int))
    for r in records:
        per_concept[str(r["concept_id"])][r["split"]] += 1
    audit["per_concept_split_counts"] = {k: dict(v) for k, v in per_concept.items()}
    inst_splits = defaultdict(set)
    for r in records:
        inst_splits[r["instr_hash"]].add(r["split"])
    audit["instructions_in_more_than_one_split"] = sum(len(v) > 1 for v in inst_splits.values())
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"{out} exists; never overwrite")
    body = "".join(json.dumps(r) + "\n" for r in records)
    audit["jsonl_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    if abs(auc - 0.5) > LENGTH_BAND or any(abs(v - 0.5) > LENGTH_BAND for v in audit["length_auroc_by_split"].values()):
        failed = out.with_suffix(".audit.failed.json")                  # the dataset itself is not written, so a retry is not blocked by a bad file
        failed.write_text(json.dumps(audit, indent=1))
        raise ValueError(f"length check failed: AUROC of untruncated length {auc:.3f} (by split {audit['length_auroc_by_split']}) is outside 0.5 +- {LENGTH_BAND}; see {failed}")
    out.write_text(body)
    out.with_suffix(".audit.json").write_text(json.dumps(audit, indent=1))
    return audit
