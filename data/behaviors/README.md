# Behavior datasets

One file per behavior, `<behavior>.jsonl`, in the schema frozen by
`src/stsae/data/behaviors.py` (issue #2):

```json
{"text": "...", "token_ids": [...], "span": [start, end], "label": true,
 "behavior": "multitoken_entity", "doc_id": "pile:0001"}
```

Generated files are gitignored. `example_handwritten.jsonl` is committed, so
every stage has something to develop and test against before any pipeline run
exists.

Builders live in `src/stsae/measure/behaviors/` — issues #7–#10.
