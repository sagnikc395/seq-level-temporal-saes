"""Refuse incomplete attempt records before treating a ledger as complete."""

import argparse
import csv
import re
from pathlib import Path


REQUIRED = (
    "run", "job_id", "code_hash", "input_hash", "parameters", "model_pin",
    "split", "output_path", "exit_status", "elapsed_seconds", "source",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    with args.ledger.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing_columns = set(REQUIRED) - set(reader.fieldnames or ())
        if missing_columns:
            parser.exit(1, f"Missing ledger columns: {', '.join(sorted(missing_columns))}\n")
        rows = list(reader)

    if not rows:
        parser.exit(1, "Ledger has no attempt records\n")

    errors = []
    for line, row in enumerate(rows, start=2):
        missing = [field for field in REQUIRED if not (row[field] or "").strip()]
        if missing:
            errors.append(f"line {line} ({row['run']}): missing {', '.join(missing)}")
            continue
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", row["code_hash"]):
            errors.append(f"line {line} ({row['run']}): invalid code hash")
        if not re.fullmatch(r"[0-9a-f]{64}", row["input_hash"]):
            errors.append(f"line {line} ({row['run']}): invalid input SHA-256")
        if not re.fullmatch(r"\d+(?:\.\d+)?", row["elapsed_seconds"]):
            errors.append(f"line {line} ({row['run']}): invalid elapsed seconds")

    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(f"Verified {len(rows)} complete attempt records")


if __name__ == "__main__":
    main()
