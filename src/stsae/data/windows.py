"""Pile -> contiguous ``L``-token windows.

Convolution needs contiguous sequences, so the unit of everything downstream is
a *window*, never a token.  Windows are packed end-to-end from the token stream
with a document separator, and never span a shard boundary.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np

DEFAULT_DATASET = "monology/pile-uncopyrighted"


def pack_windows(token_ids: Iterator[list[int]], window_len: int, eos_id: int) -> Iterator[np.ndarray]:
    """Concatenate documents (EOS-separated) and emit full windows only."""
    if window_len < 1:
        raise ValueError("window_len must be positive")
    buf: list[int] = []
    for doc in token_ids:
        buf.extend(doc)
        buf.append(eos_id)
        consumed = len(buf) // window_len * window_len
        for start in range(0, consumed, window_len):
            yield np.asarray(buf[start : start + window_len], dtype=np.int32)
        del buf[:consumed]


def stream_windows(
    model_name: str,
    window_len: int = 256,
    max_windows: int | None = None,
    dataset: str = DEFAULT_DATASET,
    dataset_config: str = "",
    split: str = "train",
    text_key: str = "text",
    seed: int = 0,
    model_revision: str | None = None,
    dataset_revision: str | None = None,
    text_path: str | None = None,
):
    """Yield ``[window_len]`` int32 token windows from a dataset or staged JSONL."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    def rows() -> Iterator[dict]:
        if text_path is not None:
            with open(text_path, encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        yield json.loads(line)
            return

        from datasets import load_dataset  # cluster-only dependency

        ds = load_dataset(dataset, name=dataset_config or None, split=split, streaming=True,
                          revision=dataset_revision)
        yield from ds.shuffle(seed=seed, buffer_size=10_000)

    def docs() -> Iterator[list[int]]:
        for row in rows():
            text = row.get(text_key)
            if text:
                yield tok(text, add_special_tokens=False)["input_ids"]

    for i, window in enumerate(pack_windows(docs(), window_len, eos_id)):
        if max_windows is not None and i >= max_windows:
            return
        yield window


def doc_ids(token_ids: np.ndarray, eos_id: int) -> np.ndarray:
    """Document index per token over the whole packed stream (windows in order).

    An EOS terminates the document it belongs to, so the index is the number of
    EOS tokens *strictly before* the position.  Stage 1 splits probes by this to
    keep train and test document-disjoint (CONTRIBUTOR_TASKS.md #11).
    """
    is_eos = (token_ids.reshape(-1) == eos_id).astype(np.int32)
    return (np.cumsum(is_eos) - is_eos).reshape(token_ids.shape).astype(np.int32)
