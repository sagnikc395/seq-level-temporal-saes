"""#97 outputs under the rules in docs/stage1_evidence/rules_97_98.md. No model, no new test read: saved scores and the two data files only.

strata.csv  overall and one-way strata from docs/workshop_results/paired.json, with the select AUROCs by tau
neardup.json  token 8-gram containment: fresh vs archived documents, and fresh fit+select vs fresh test
pairs.json  one success and one failure test pair, chosen by rule from the saved shared-reader scores

Usage: python analysis/workshop_report.py --fresh F.jsonl --archived A.jsonl --out docs/stage1_evidence/issue-97
"""
import argparse, collections, csv, hashlib, json
from pathlib import Path

import numpy as np

from stsae.measure.workshop_paired import bootstrap, readers_from_metadata

ROOT = Path(__file__).resolve().parents[1]
N, HIT, WATCH = 8, 0.5, 0.2
FRESH_SHA = "618276561e12bcbdd49a533238c3ccd3d9d3b06c3a511c22ea14e54c05328c01"
ARCHIVED_SHA = "417363101f97dec255caadee35af9e07f65deb9c4322a0ef11fd5890b4bea4c1"
BINS = ((8, 15), (16, 23), (24, 38))


def read(path: Path, sha: str) -> list[dict]:
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha:
        raise ValueError(f"{path}: sha256 {got} is not the recorded {sha}")
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def documents(records: list[dict]) -> dict[str, set]:
    """doc_id -> distinct token 8-grams over every record of that document."""
    docs: dict[str, set] = collections.defaultdict(set)
    for r in records:
        ids = r["token_ids"]
        docs[r["doc_id"]].update(tuple(ids[i:i + N]) for i in range(len(ids) - N + 1))
    return docs


def compare(left: dict[str, set], right: dict[str, set]) -> list[tuple[float, str, str]]:
    """For each left document, its largest containment against any right document: (containment, left_id, right_id)."""
    index: dict[tuple, list[str]] = collections.defaultdict(list)
    for d, grams in right.items():
        for g in grams:
            index[g].append(d)
    out = []
    for d, grams in left.items():
        shared = collections.Counter(x for g in grams for x in index.get(g, ()))
        best = max(((n / min(len(grams), len(right[x])), x) for x, n in shared.items()), default=(0.0, ""))
        out.append((best[0], d, best[1]))
    return sorted(out, reverse=True)


def summary(rows, text_l, text_r) -> dict:
    return {"documents_compared": len(rows), "max_containment": rows[0][0],
            "hits_at_least_0.5": sum(c >= HIT for c, _, _ in rows), "at_least_0.2": sum(c >= WATCH for c, _, _ in rows),
            "hit_doc_ids": [d for c, d, _ in rows if c >= HIT],
            "top5": [{"containment": round(c, 4), "left_doc": d[:12], "right_doc": x[:12],
                      "left_text": text_l[d][:100], "right_text": text_r.get(x, "")[:100]} for c, d, x in rows[:5]]}


def neardup(fresh: list[dict], archived: list[dict]) -> dict:
    f, a = documents(fresh), documents(archived)
    tf = {r["doc_id"]: r["text"] for r in fresh}
    ta = {r["doc_id"]: r["text"] for r in archived}
    test_ids = {r["doc_id"] for r in fresh if r["split"] == "test"}
    train = {d: g for d, g in f.items() if d not in test_ids}
    test = {d: g for d, g in f.items() if d in test_ids}
    index: dict[tuple, list[str]] = collections.defaultdict(list)
    for d, grams in a.items():
        for g in grams:
            index[g].append(d)
    arch_test = {r["doc_id"] for r in archived if r["split"] == "test"}
    self_matches, cross_hits, cross_test = 0, 0, 0
    for d, grams in a.items():
        shared = collections.Counter(x for g in grams for x in index[g])
        self_matches += shared[d] == len(grams)
        near = [x for x, n in shared.items() if x != d and n / min(len(grams), len(a[x])) >= HIT]
        cross_hits += bool(near)
        cross_test += bool(near) and (d in arch_test or any(x in arch_test for x in near))
    return {"n": N, "hit_threshold": HIT,
            "known_answer_archived_vs_itself": {"same_doc_full_matches": self_matches, "documents": len(a), "documents_with_a_cross_hit": cross_hits,
                                                "cross_hit_documents_involving_test": cross_test},
            "fresh_vs_archived": summary(compare(f, a), tf, ta),
            "fresh_test_vs_fresh_fit_select": summary(compare(test, train), tf, tf)}


def without_hits(fresh: list[dict], meta: dict, hit_docs: set, B: int = 10_000, seed: int = 42) -> dict:
    """The pre-recorded action on a hit: the paired contrasts with the hit test documents removed."""
    doc_of = {f"struct_{r['pair_id']}_{int(bool(r['label']))}": r["doc_id"] for r in fresh}
    keep = np.asarray([i for i, k in enumerate(meta["record_key"]) if doc_of[k] not in hit_docs])
    res = bootstrap(np.asarray(meta["y"]), readers_from_metadata(meta), np.asarray(meta["cluster"]), keep, B, seed)
    res["test_documents_dropped"] = len({doc_of[k] for k in meta["record_key"] if doc_of[k] in hit_docs})
    return res


def strata_rows(paired: dict, meta: dict) -> list[dict]:
    rows = []
    for name, s in [("overall", paired["overall"]), *paired["strata"].items()]:
        row = {"stratum": name, "records": s["n_records"], "documents": s["n_documents"],
               "status": "pre-specified primary" if name == "overall" else "descriptive; no multiplicity correction"}
        for reader in ("single", "shared", "separate"):
            row[f"auroc_{reader}"] = round(s[f"auroc_{reader}"]["point"], 4)
        for key in ("shared_minus_separate", "shared_minus_single", "separate_minus_single"):
            row[key] = round(s[key]["point"], 4)
            row[f"{key}_lo"], row[f"{key}_hi"] = round(s[key]["ci_lo"], 4), round(s[key]["ci_hi"], 4)
        rows.append(row)
    for prefix in ("delimiter=", "distance="):
        total = sum(r["records"] for r in rows if r["stratum"].startswith(prefix))
        assert total == rows[0]["records"], f"{prefix} strata hold {total} records, test split has {rows[0]['records']}"
    assert meta["tau_star"]["hook9"] == paired["tau_star"]
    return rows


def check_pairs_share_stratum(fresh: list[dict]) -> None:
    seen: dict = {}
    for r in fresh:
        key = (r["sub_behavior"], next((b for b in BINS if b[0] <= r["t"] - r["c"] <= b[1]), None))
        assert seen.setdefault(r["pair_id"], key) == key, f"pair {r['pair_id']} spans two strata"


def example_pairs(fresh: list[dict], meta: dict) -> dict:
    score = dict(zip(meta["record_key"], meta["scores"]["hook9"]["window_tied_K_4"]))
    rec = {f"struct_{r['pair_id']}_{int(bool(r['label']))}": r for r in fresh}
    pids = sorted({int(k.split("_")[1]) for k in score})
    pick = {"success": next(p for p in pids if score[f"struct_{p}_1"] > score[f"struct_{p}_0"]),
            "failure": next(p for p in pids if not score[f"struct_{p}_1"] > score[f"struct_{p}_0"])}
    out = {"rule": "lowest test pair_id; success when the shared reader scores label 1 above label 0", "caption": "selected by rule; illustrative, not typical",
           "test_pairs": len(pids), "pairs_ranked_correctly": sum(score[f"struct_{p}_1"] > score[f"struct_{p}_0"] for p in pids)}
    for name, p in pick.items():
        one, zero = rec[f"struct_{p}_1"], rec[f"struct_{p}_0"]
        out[name] = {"pair_id": p, "sub_behavior": one["sub_behavior"], "opener_o": one["o"], "edit_c": one["c"], "readout_t": one["t"], "doc_id": one["doc_id"][:12],
                     "open_label1": {"score": score[f"struct_{p}_1"], "token_ids": one["token_ids"][one["o"]:one["t"] + 1]},
                     "closed_label0": {"score": score[f"struct_{p}_0"], "token_ids": zero["token_ids"][zero["o"]:zero["t"] + 1]}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", required=True); ap.add_argument("--archived", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fresh, archived = read(a.fresh, FRESH_SHA), read(a.archived, ARCHIVED_SHA)
    paired = json.loads((ROOT / "docs/workshop_results/paired.json").read_text())
    meta = json.loads((ROOT / "docs/workshop_results/test_metadata.json").read_text())
    check_pairs_share_stratum(fresh)
    rows = strata_rows(paired, meta)
    with (out / "strata.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    sel = meta["select_aurocs_by_tau"]["hook9"]
    (out / "select_aurocs_by_tau.json").write_text(json.dumps({"split": "select", "tau_star": paired["tau_star"], "confirmatory_range": [0, 3], "auroc": sel}, indent=1) + "\n")
    nd = neardup(fresh, archived)
    hit_docs = set(nd["fresh_vs_archived"]["hit_doc_ids"]) | set(nd["fresh_test_vs_fresh_fit_select"]["hit_doc_ids"])
    nd["paired_without_hit_test_documents"] = without_hits(fresh, meta, hit_docs)
    (out / "neardup.json").write_text(json.dumps(nd, indent=1) + "\n")
    pairs = example_pairs(fresh, meta)
    from transformers import AutoTokenizer   # local cache only, nothing is downloaded
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m-deduped", revision="582159a2dfe3e712a8d47ae83dec95ae3bde8e7e", local_files_only=True)
    for name in ("success", "failure"):
        for member in ("open_label1", "closed_label0"):
            pairs[name][member]["tokens"] = [tok.decode([i]) for i in pairs[name][member]["token_ids"]]
    (out / "pairs.json").write_text(json.dumps(pairs, indent=1, ensure_ascii=False) + "\n")
    print("select AUROC by tau", sel)
    for k in ("known_answer_archived_vs_itself",):
        print(k, nd[k])
    for k in ("fresh_vs_archived", "fresh_test_vs_fresh_fit_select"):
        print(k, {x: nd[k][x] for x in ("documents_compared", "max_containment", "hits_at_least_0.5", "at_least_0.2")})
    w = nd["paired_without_hit_test_documents"]
    print("without hit documents: dropped", w["test_documents_dropped"], "records", w["n_records"],
          {k: (round(w[k]["point"], 4), round(w[k]["ci_lo"], 4), round(w[k]["ci_hi"], 4)) for k in ("shared_minus_separate", "shared_minus_single", "separate_minus_single")})
    for r in rows:
        print(f"{r['stratum']:24s} n={r['records']:4d} shsep {r['shared_minus_separate']:+.4f} [{r['shared_minus_separate_lo']:+.4f}, {r['shared_minus_separate_hi']:+.4f}]")


if __name__ == "__main__":
    main()
