"""Check the preregistered Stage 1/2/3 headline K contract (#46)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from stsae.steer.kernel_arm import assert_kernel_window_k

PRIMARY_K = 4


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _ks(rows: list[dict[str, str]]) -> list[int]:
    return sorted({int(float(row["K"])) for row in rows})


def check(results: Path, behavior: str, kernel_id: str) -> tuple[int, int, int]:
    """Return Stage 1, Stage 3, Stage 2 K values or reject a mismatch."""
    stage1 = [
        row for row in _rows(results / "stage1/gap.csv")
        if row["behavior"] == behavior and int(float(row["layer"])) == 8
        and int(float(row["K"])) == PRIMARY_K
    ]
    stage2 = [
        row for row in _rows(results / "stage2/arms.csv")
        if row["behavior"] == behavior and int(float(row["arm"])) in {3, 7}
    ]
    meta_path = results / "stage3/kernels" / kernel_id / "meta.json"
    kernel_k = int(json.loads(meta_path.read_text())["K"])
    stage1_ks, stage2_ks = _ks(stage1), _ks(stage2)
    values = (stage1_ks, [kernel_k], stage2_ks)
    if any(len(ks) != 1 for ks in values) or len({ks[0] for ks in values if len(ks) == 1}) != 1:
        show = lambda ks: ks[0] if len(ks) == 1 else ks
        raise ValueError(
            f"K mismatch for {behavior}: stage1 gap={show(stage1_ks)}, "
            f"stage3 kernel={kernel_k}, stage2 arms={show(stage2_ks)}"
        )
    stage1_k, stage2_k = stage1_ks[0], stage2_ks[0]
    assert_kernel_window_k(behavior, stage2_k, kernel_k)
    return stage1_k, kernel_k, stage2_k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--behavior", required=True)
    parser.add_argument("--kernel-id", required=True, help="directory under results/stage3/kernels/")
    args = parser.parse_args()
    k1, k3, k2 = check(args.results, args.behavior, args.kernel_id)
    print(f"K alignment OK for {args.behavior}: stage1={k1}, stage3={k3}, stage2={k2}")


if __name__ == "__main__":
    main()
