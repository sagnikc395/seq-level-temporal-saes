# Issue 105 run ledger and restore

**Restore passed. Historical backfill remains open.** The GitHub repository
provides an off-scratch copy of the compact artifacts already committed.
The two manifests pin byte hashes for 109 files across two snapshots.
Recovery from a fresh GitHub clone verified every hash and reproduced the
fresh shared-minus-separate contrast, **+0.0177 [0.0084, 0.0270]**.

| Snapshot | Manifest | Contents |
|---|---|---|
| [Main at `6c2e039`](https://github.com/sagnikc395/seq-level-temporal-saes/tree/6c2e0392ea325e404025986bcf970ed9b0c9a13e) | [`backup.sha256`](backup.sha256) | 85 files including archived H1 and rescore summaries, fresh per-record scores, result tables, experiment pins, calibration shards, committed logs, and replay code |
| [Analysis branch at `d57c3d6`](https://github.com/sagnikc395/seq-level-temporal-saes/tree/d57c3d69d04141f115eb253761d679d4ea3e0e10) | [`backup-analysis.sha256`](backup-analysis.sha256) | 24 changed analysis files including new calibration shard logs, summaries and figure, and updated paired-result tables |

Restore the snapshots into separate directories. They have different
versions of some analysis files. Recovery does not alter which results
qualify for the submission freeze.

## Restore

Run from the repository root on a machine with GitHub access. The example
restores the main snapshot. Use the analysis SHA and manifest in the table
for the second snapshot.

```bash
snapshot=6c2e0392ea325e404025986bcf970ed9b0c9a13e
manifest="$PWD/docs/stage1_evidence/issue-105/backup.sha256"
recovery=$(mktemp -d)
git init -q "$recovery/git"
git -C "$recovery/git" fetch --depth 1 \
  git@github.com:sagnikc395/seq-level-temporal-saes.git "$snapshot"
mkdir "$recovery/restored"
(
  set -e
  set -o pipefail
  set --
  while read -r digest path; do
    set -- "$@" "$path"
  done < "$manifest"
  git -C "$recovery/git" archive "$snapshot" -- "$@" |
    tar -x -C "$recovery/restored"
  cd "$recovery/restored"
  shasum -a 256 -c "$manifest"
  uv run --no-project python analysis/workshop_numbers.py --out restored_numbers.tex
  cmp restored_numbers.tex paper/stage1_numbers.tex
)
```

The analysis manifest verifies the second snapshot's changed files. Run
the numerical replay on the complete main restore. The recorded check
matched all 132 value macros byte for byte and rejected a changed
`paired.json`. See the [restore transcript](restore.txt). The replay
regenerates the manuscript values from the saved paired analysis.

## Historical coverage

[The ledger](run-ledger.csv) records the 62 recovered attempts and aggregate
records across all six run families. It includes known retries and the
failed AxBench prep job 3994. Where a committed artifact identifies only a
shard or aggregate, the row records that limitation. Empty fields require
source evidence. Log file spans and application wall times are labeled in
the notes. For a requeued Slurm job, retain the job ID on every row and
distinguish attempts in the run label using the scheduler restart count.

`python3 docs/stage1_evidence/issue-105/validate_ledger.py docs/stage1_evidence/issue-105/run-ledger.csv`
reports incomplete records and exits nonzero. A complete synthetic record
passed. Removing either its code hash or output path caused rejection.

| Run family | Still needed from the original execution |
|---|---|
| Archived H1 and K/layer rescores | Per-job accounting, per-behavior run manifests and saved prediction inputs. The aggregate JSON cannot identify all attempts or connect each deduped behavior to a code revision. |
| Epiplexity seed pairs | COOK logs for jobs 3179–3188, the job-to-seed/order mapping, output directories, scheduler status and elapsed time, and the input cache digest. The filtered-log hashes and paired results are committed. |
| AxBench | Scheduler status and elapsed times, the build job record, and the original test predictions. The checked-in result and metrics hashes match the COOK log. |
| Fresh structural replication | Scheduler records, any unlisted failed or requeued jobs, and the frozen JSONL and audit in an approved off-scratch location. The saved scores and model pin support the restored manuscript replay. |
| Calibration | Scheduler records and code/input pins for the older shards and any failed or requeued attempts. The analysis branch supplies three newer job logs and a fourth replay result. |

The remaining source is the COOK job accounting export and the uncommitted
run directories. Recover `JobIDRaw`, state, exit code and elapsed time
with `sacct -D`, then match each attempt to its input digest, code revision,
parameters and output manifest. Preserve frozen JSONL and uncommitted
predictions, audits and logs in the approved durable destination, subject
to the [reviewer access and licensing check](https://github.com/sagnikc395/seq-level-temporal-saes/issues/112).
The restore excludes activation shards. Unity's pipeline backup remains on
[#54](https://github.com/sagnikc395/seq-level-temporal-saes/issues/54).
