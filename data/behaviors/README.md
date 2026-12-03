# Behavior datasets

One file per behavior, `data/behaviors/<behavior>.jsonl`, one JSON object per
line, in the schema frozen by `src/stsae/data/behaviors.py` (issue #2):

```json
{"text": "...", "token_ids": [...], "span": [start, end], "label": true,
 "behavior": "multitoken_entity", "doc_id": "pile:0001"}
```

| field | type | meaning |
|---|---|---|
| `text` | str | the document text; `token_ids` is its Pythia-160M tokenization |
| `token_ids` | list[int] | token ids of `text` |
| `span` | `[start, end]` | half-open token range, `0 <= start < end <= len(token_ids)` |
| `label` | bool | positive (the behavior is present in `span`) or matched negative |
| `behavior` | str | the behavior name; same as the file stem |
| `doc_id` | str | source document, used for grouping and dedup |

Extra keys are allowed and passed through (builders add `pair_id`, `split`,
entity metadata, ...). `read_jsonl` validates every line and names the bad one;
`write_jsonl` validates before writing. Gate: `uv run pytest tests/test_behaviors.py -q`.

Generated files are gitignored. `example_handwritten.jsonl` is committed (20
records, 10 positive / 10 negative, plus a `span_text` key holding what the
span decodes to), so every stage has something to develop and test against
before any pipeline run exists.

Builders live in `src/stsae/measure/behaviors/` — issues #7–#10.

## Why AxBench is the control (`axbench_concept_v3.jsonl`, #10)

The AxBench concepts are the arm where we expect **no** information gap, so that
a positive gap elsewhere is not just the probe's extra inputs. Each concept is a
property of the whole text, so a causal model can gather it into the one readout
position (`t = 63`); nothing ties it to the order of the last four tokens. A
window reader beating a single-position reader on it is something we would
read as bias in the gap measurement. Positives are 16 control concepts from
`pyvene/axbench-concept500` (commit `ad8a5d60c4616b599c24dd6689f05f696ec610f3`,
`text` genre); negatives are texts of 16 other concepts written by the same
generator and matched to the positives on length (within 10%), not the
dataset's own negatives. The builder raises if the AUROC of the untruncated
length, used as a score, is outside 0.5 +/- 0.05 overall or in any split;
concepts with under 60% of their positives matched are excluded and reported.
Concept descriptions containing a word in `EXCLUDE_WORDS` are never drawn; the
list was extended twice after reading an earlier draw's descriptions and before
any activations existed, and the lists are in the module. The frozen build
(seed 20261129, `v3`) has 2,970 records, length AUROC 0.499, and sha256
`7dfc9e0a61b035d6fc594e1b54ebee4de9e92ceb5e9c2a9617e9e0e353313590`. Rebuild with
`stsae.measure.behaviors.axbench_control.build_dataset` on the parquet files and
compare the sha before using it.
