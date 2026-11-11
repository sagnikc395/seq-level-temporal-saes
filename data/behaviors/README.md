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
