"""Stream complete Pile documents for a small Pythia activation cache."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def stage_rows(rows, tokenize, out: Path, token_target: int) -> int:
    tokens = 0
    with out.open("x", encoding="utf-8") as target:
        for line in rows:
            text = json.loads(line)["text"]
            if not text:
                continue
            target.write(line.rstrip("\n") + "\n")
            tokens += len(tokenize(text)) + 1  # pack_windows adds an EOS per document.
            if tokens >= token_target:
                return tokens
    raise ValueError(f"Input ended after {tokens:,} tokens, below the {token_target:,} token target")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for tool in ("curl", "zstd"):
        if shutil.which(tool) is None:
            parser.exit(1, f"Automatic Pile staging requires {tool} on PATH. Supply PILOT_TEXT to use staged data.\n")

    from transformers import AutoTokenizer

    model = "EleutherAI/pythia-160m"
    tokenizer = AutoTokenizer.from_pretrained(model, revision=args.model_revision, local_files_only=True)
    url = (
        "https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/"
        f"{args.dataset_revision}/train/00.jsonl.zst"
    )
    partial = args.out.with_suffix(".partial")
    print(f"Streaming pilot input from {url}", flush=True)
    with subprocess.Popen(
        ["curl", "--fail", "--silent", "--show-error", "--location", "--connect-timeout", "30", url],
        stdout=subprocess.PIPE,
    ) as download:
        try:
            with subprocess.Popen(
                ["zstd", "-dc"], stdin=download.stdout, stdout=subprocess.PIPE, encoding="utf-8",
            ) as unpack:
                download.stdout.close()
                try:
                    tokens = stage_rows(
                        unpack.stdout,
                        lambda text: tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"],
                        partial,
                        2_000_000,
                    )
                finally:
                    unpack.terminate()
        finally:
            download.terminate()
    partial.replace(args.out)
    print(f"Staged {tokens:,} Pythia tokens in {args.out}", flush=True)


if __name__ == "__main__":
    main()
