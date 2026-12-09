"""Activation extraction from frozen behavior datasets into float32 array files.

Ticket: Stage 1 extractor (Part 1).
Reads frozen behavior jsonl files, validates sha256 checksums, asserts 256 token_ids,
and extracts hidden states in fp32 to memory-mapped npy files with manifest.json.
hs[0] is strictly extracted from embedding lookup without running transformer layers;
other hooks are extracted from model output_hidden_states in a single forward pass.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from stsae.config import DEFAULT_BEHAVIOR_FILENAMES as DEFAULT_BEHAVIOR_FILENAMES
from stsae.data._hashing import compute_file_sha256 as compute_file_sha256

FROZEN_DATASET_SHA256: dict[str, str | None] = {
    "entities": "0b8f094db0c6e52288db67c0b6b33552e08581e1d77770e15c76a14fc5af524b",
    "structural": "417363101f97dec255caadee35af9e07f65deb9c4322a0ef11fd5890b4bea4c1",
    "langswitch": "ad5804e6d780ec8595ddca5140e71a03e6a73fb113179cddccdfc727da4ac083",
    "persistence": "d9f820148d1e96e827bb003bcbd1532c222f7f3fd975238b6186a9636fe8fced",
    "axbench": "7dfc9e0a61b035d6fc594e1b54ebee4de9e92ceb5e9c2a9617e9e0e353313590",
}

EXPECTED_SEQUENCE_LENGTH = 256
ALLOWED_BEHAVIORS = ("entities", "structural", "langswitch", "persistence", "axbench")

# Dataset provenance table for Stage 1 frozen behaviors.
# Missing or unpinned fields must be "UNKNOWN" or "unpinned (streamed)".
DATASET_PROVENANCE_TABLE: dict[str, dict[str, str]] = {
    "entities": {
        "source_repo": "monology/pile-uncopyrighted",
        "config": "default",
        "split": "train",
        "revision": "unpinned (streamed)",
        "built_utc": "2026-11-05",
        "jsonl_sha256": "0b8f094db0c6e52288db67c0b6b33552e08581e1d77770e15c76a14fc5af524b",
    },
    "structural": {
        "source_repo": "monology/pile-uncopyrighted",
        "config": "default",
        "split": "train",
        "revision": "unpinned (streamed)",
        "built_utc": "2026-11-06",
        "jsonl_sha256": "417363101f97dec255caadee35af9e07f65deb9c4322a0ef11fd5890b4bea4c1",
    },
    "langswitch": {
        "source_repo": "wikimedia/wikipedia",
        "config": "20231101.en,20231101.fr",
        "split": "train",
        "revision": "unpinned (streamed)",
        "built_utc": "2026-11-05",
        "jsonl_sha256": "ad5804e6d780ec8595ddca5140e71a03e6a73fb113179cddccdfc727da4ac083",
    },
    "persistence": {
        "source_repo": "monology/pile-uncopyrighted",
        "config": "default",
        "split": "train",
        "revision": "3be90335b66f24456a5d6659d9c8d208c0357119",
        "built_utc": "2026-11-09",
        "jsonl_sha256": "3735b399d1fa67b165cb3d8b706870e1410cc0ed7d7e36c55ae85bc5ce963657",
    },
}

# The control set is kept apart from the table above: the locked FREEZE files name exactly the four
# confirmatory/descriptive behaviors there, and run_behavior's final mode compares them to this table (#10).
CONTROL_PROVENANCE_TABLE: dict[str, dict[str, str]] = {
    "axbench": {
        "source_repo": "pyvene/axbench-concept500",
        "config": "2b/l10 (train + test parquet)",
        "split": "text genre, concept positives",
        "revision": "ad8a5d60c4616b599c24dd6689f05f696ec610f3",
        "built_utc": "2026-11-29",
        "jsonl_sha256": "7dfc9e0a61b035d6fc594e1b54ebee4de9e92ceb5e9c2a9617e9e0e353313590",
    },
}

REQUIRED_PROVENANCE_KEYS = (
    "source_repo",
    "config",
    "split",
    "revision",
    "built_utc",
    "jsonl_sha256",
)


def is_40_hex(val: str | None) -> bool:
    """Return True iff val is a 40-character hexadecimal string."""
    if not isinstance(val, str) or len(val) != 40:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in val)


def get_dataset_provenance(behavior: str) -> dict[str, str]:
    """Retrieve dataset provenance dictionary for a behavior.

    If any field is missing or unknown, writes the literal string 'UNKNOWN'.
    """
    prov = DATASET_PROVENANCE_TABLE.get(behavior) or CONTROL_PROVENANCE_TABLE.get(behavior, {})
    res: dict[str, str] = {}
    for k in REQUIRED_PROVENANCE_KEYS:
        val = prov.get(k)
        if val is None or not str(val).strip():
            res[k] = "UNKNOWN"
        else:
            res[k] = str(val)
    return res


def get_git_info(repo_root: Path | None = None) -> tuple[str, bool]:
    """Return (git rev-parse HEAD, is git status --porcelain clean for src/ and configs/).

    Fails closed: any error or exception returns ('unknown', False).
    """
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown", False

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "src", "configs"], cwd=root, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        is_clean = len(status) == 0
    except Exception:
        return rev, False

    return rev, is_clean


def parse_hooks_argument(hooks_str: str | None) -> list[int]:
    """Parse comma-separated list of hidden_states hook indices (required, no default)."""
    if hooks_str is None or not hooks_str.strip():
        raise ValueError("--hooks argument is required and cannot be empty (e.g. --hooks '0,9')")
    hooks = []
    for item in hooks_str.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            h = int(item)
            if h < 0:
                raise ValueError(f"Hook index must be non-negative, got {h}")
            hooks.append(h)
        except ValueError as e:
            raise ValueError(f"Invalid hook index '{item}': must be integer") from e
    if not hooks:
        raise ValueError("At least one hook index must be provided in --hooks")
    return sorted(list(set(hooks)))


class ModelWrapper:
    """Wrapper for Pythia/GPTNeoX causal LM enforcing float32 and embedding lookup."""

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        model_name: str = "EleutherAI/pythia-160m",
        model_revision: str | None = None,
        device: str | None = None,
        torch_dtype: torch.dtype = torch.float32,
    ) -> None:
        if torch_dtype not in (torch.float32, torch.float):
            raise ValueError(
                f"Prohibited dtype {torch_dtype}. Only float32 is supported; bf16/fp16 is strictly disallowed."
            )

        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.model_name = model_name

        if model is not None:
            self.model = model.to(self.device)
            # Enforce float32 weights
            for p in self.model.parameters():
                if p.dtype not in (torch.float32, torch.float):
                    raise ValueError(f"Model parameters must be float32, found {p.dtype}")

            if model_revision == "random-init-test":
                self.model_revision = "random-init-test"
            elif model_revision is not None:
                if not is_40_hex(model_revision):
                    raise ValueError(f"model_revision must be a 40-hex commit sha or 'random-init-test', got '{model_revision}'")
                commit_hash = getattr(self.model.config, "_commit_hash", None)
                if commit_hash is not None and commit_hash != model_revision:
                    raise ValueError(
                        f"Model commit hash mismatch: expected {model_revision}, got {commit_hash}"
                    )
                self.model_revision = model_revision
            else:
                self.model_revision = "random-init-test"
        else:
            # Real run path: model_revision is strictly required and must be a 40-hex sha
            if model_revision is None:
                raise ValueError("--model-revision is required for real runs (must be a 40-hex commit sha)")
            if model_revision == "main":
                raise ValueError("Model revision 'main' is disallowed; fallback to 'main' has been deleted.")
            if not is_40_hex(model_revision):
                raise ValueError(
                    f"--model-revision must be a 40-hex commit sha, got '{model_revision}'. Fallback to 'main' is deleted."
                )

            from transformers import AutoModelForCausalLM
            print(f"Loading {model_name} (revision={model_revision}) in float32 on device: {self.device}...", flush=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                revision=model_revision,
                torch_dtype=torch.float32,
            ).to(self.device)

            commit_hash = getattr(self.model.config, "_commit_hash", None)
            if not commit_hash or commit_hash != model_revision:
                raise ValueError(
                    f"Model config commit hash mismatch: expected {model_revision}, got {commit_hash}"
                )
            self.model_revision = str(commit_hash)

        self.model.eval()

    def get_hidden_size(self) -> int:
        """Return hidden dimension d."""
        if hasattr(self.model.config, "hidden_size"):
            return int(self.model.config.hidden_size)
        return int(self.model.get_input_embeddings().embedding_dim)

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Layer-0 activations: embedding lookup only, no transformer layers run.

        For GPT-NeoX (Pythia) hidden_states[0] is exactly embed_in(input_ids)
        (no learned absolute position embeddings; rotary is applied inside attention).
        """
        input_ids = input_ids.to(self.device)
        with torch.no_grad():
            emb = self.model.get_input_embeddings()(input_ids)
        return emb.detach().cpu().to(torch.float32)

    def forward_hidden_states(self, input_ids: torch.Tensor, hook_indices: list[int]) -> dict[int, torch.Tensor]:
        """Run single forward pass with output_hidden_states=True."""
        input_ids = input_ids.to(self.device)
        non_zero_hooks = [h for h in hook_indices if h != 0]

        res: dict[int, torch.Tensor] = {}
        if 0 in hook_indices:
            res[0] = self.embed_tokens(input_ids)

        if non_zero_hooks:
            with torch.no_grad():
                out = self.model(input_ids, output_hidden_states=True)
            hidden_states = out.hidden_states
            for h in non_zero_hooks:
                if h >= len(hidden_states):
                    raise ValueError(
                        f"Hook index {h} exceeds available hidden states ({len(hidden_states)} states available)"
                    )
                res[h] = hidden_states[h].detach().cpu().to(torch.float32)

        return res


def extract_activations(
    behavior: str,
    hooks: list[int],
    run_id: str,
    out_dir: str | Path,
    batch_size: int,
    input_file: str | Path | None = None,
    model: torch.nn.Module | None = None,
    model_name: str = "EleutherAI/pythia-160m",
    model_revision: str | None = None,
    device: str | None = None,
    expected_sha256: str | None = None,
    simulate_crash: bool = False,
) -> dict[str, Any]:
    """Extract hidden states for a frozen behavior dataset into float32 memmapped arrays.

    Requirements:
    - Verifies dataset sha256 against the frozen constant or an explicit expected checksum.
    - Records must have exactly 256 token_ids.
    - hs[0] is taken strictly from embedding lookup (no transformer layers).
    - Other hooks from output_hidden_states of one forward pass.
    - Writes one array runs/acts/<run_id>/<behavior>/hs<h>.npy via tmp file then atomic rename.
    - Generates manifest.json with hashes, model info, device, git info, versions.
    - Refuses to overwrite an existing run directory.
    - Never prints activations or any label-dependent number.
    """
    if behavior not in ALLOWED_BEHAVIORS:
        raise ValueError(f"Unknown behavior '{behavior}'. Allowed: {ALLOWED_BEHAVIORS}")

    if not hooks:
        raise ValueError("hooks list cannot be empty")

    repo_root = Path(__file__).resolve().parents[3]

    # Resolve input file
    if input_file is not None:
        data_path = Path(input_file)
    else:
        fname = DEFAULT_BEHAVIOR_FILENAMES.get(behavior)
        if not fname:
            raise ValueError(f"No default filename configured for behavior '{behavior}'")
        data_path = repo_root / "data" / "behaviors" / fname

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {data_path}")

    frozen_sha = FROZEN_DATASET_SHA256.get(behavior)
    if frozen_sha is None:
        raise ValueError(
            f"{behavior} sha256 constant is unset (file not built yet). "
            "Refusing extraction until the lead adds the frozen checksum."
        )

    target_sha = expected_sha256 if expected_sha256 is not None else frozen_sha
    file_sha = compute_file_sha256(data_path)
    if file_sha != target_sha:
        raise ValueError(
            f"Input file sha256 mismatch for behavior '{behavior}': "
            f"expected {target_sha}, got {file_sha}"
        )

    # Resolve target output directory: out_dir / run_id / behavior
    out_dir_path = Path(out_dir)
    target_dir = out_dir_path / run_id / behavior

    # Refuse to overwrite existing run dir
    if target_dir.exists() and any(target_dir.iterdir()):
        raise FileExistsError(
            f"Output run directory '{target_dir}' already exists and contains files; refusing to overwrite."
        )

    target_dir.mkdir(parents=True, exist_ok=True)

    # First pass: read token_ids, validate token count = 256, record count N
    all_token_ids: list[list[int]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tokens = rec.get("token_ids")
            if tokens is None or len(tokens) != EXPECTED_SEQUENCE_LENGTH:
                got_len = len(tokens) if tokens is not None else 0
                raise ValueError(
                    f"Record {line_idx} in {data_path.name} has {got_len} token_ids, "
                    f"expected exactly {EXPECTED_SEQUENCE_LENGTH}"
                )
            all_token_ids.append(tokens)

    N = len(all_token_ids)
    if N == 0:
        raise ValueError(f"Dataset {data_path} has 0 valid records.")

    # Initialize model wrapper
    wrapper = ModelWrapper(
        model=model,
        model_name=model_name,
        model_revision=model_revision,
        device=device,
    )
    d = wrapper.get_hidden_size()
    eff_revision = wrapper.model_revision

    # Prepare temporary files and memmaps for each hook
    tmp_files: dict[int, Path] = {h: target_dir / f"hs{h}.npy.tmp" for h in hooks}
    final_files: dict[int, Path] = {h: target_dir / f"hs{h}.npy" for h in hooks}

    memmaps: dict[int, np.ndarray] = {}
    for h in hooks:
        memmaps[h] = np.lib.format.open_memmap(
            str(tmp_files[h]),
            mode="w+",
            dtype="float32",
            shape=(N, EXPECTED_SEQUENCE_LENGTH, d),
        )

    try:
        # Extract in batches
        n_batches = (N + batch_size - 1) // batch_size
        print(f"Extracting {N} records across {n_batches} batches (batch_size={batch_size}, d={d}, hooks={hooks})...", flush=True)

        for b_idx in range(n_batches):
            start = b_idx * batch_size
            end = min(N, start + batch_size)
            batch_tokens = torch.tensor(all_token_ids[start:end], dtype=torch.long)

            # Check if only hook 0 is requested (pure embedding lookup)
            if hooks == [0]:
                acts_dict = {0: wrapper.embed_tokens(batch_tokens)}
            else:
                acts_dict = wrapper.forward_hidden_states(batch_tokens, hook_indices=hooks)

            for h in hooks:
                memmaps[h][start:end] = acts_dict[h].numpy()

            if simulate_crash and b_idx == n_batches - 1:
                raise RuntimeError("SIMULATED_CRASH_DURING_EXTRACTION")

        # Flush and close memmaps
        for h in hooks:
            memmaps[h].flush()
        del memmaps

        # Compute array sha256 and atomically rename tmp files
        per_array_sha256: dict[str, str] = {}
        for h in hooks:
            tmp_p = tmp_files[h]
            fin_p = final_files[h]
            arr_sha = compute_file_sha256(tmp_p)
            tmp_p.replace(fin_p)
            per_array_sha256[f"hs{h}.npy"] = arr_sha

        # Gather device and git information
        gpu_name = None
        if wrapper.device == "cuda" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)

        git_rev, git_clean = get_git_info(repo_root)
        if file_sha == frozen_sha:
            prov = get_dataset_provenance(behavior)
        else:
            prov = dict.fromkeys(REQUIRED_PROVENANCE_KEYS, "UNKNOWN")
        prov["jsonl_sha256"] = file_sha

        manifest = {
            "behavior": behavior,
            "input_sha256": file_sha,
            "N": N,
            "hooks": hooks,
            "per_array_sha256": per_array_sha256,
            "model_name": wrapper.model_name,
            "model_repo": wrapper.model_name,
            "model_revision": eff_revision,
            "model_commit_sha": eff_revision,
            "tokenizer": {
                "name": wrapper.model_name,
                "revision": eff_revision if is_40_hex(eff_revision) else "unpinned",
            },
            "dataset_provenance": prov,
            "torch_version": torch.__version__,
            "transformers_version": getattr(sys.modules.get("transformers"), "__version__", "unknown"),
            "numpy_version": np.__version__,
            "device": wrapper.device,
            "gpu_name": gpu_name,
            "git_commit": git_rev,
            "git_clean_src_configs": git_clean,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # Write manifest atomically
        manifest_tmp = target_dir / "manifest.json.tmp"
        manifest_path = target_dir / "manifest.json"
        with open(manifest_tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        manifest_tmp.replace(manifest_path)

        print(f"Extraction completed successfully. Output written to {target_dir}", flush=True)
        return manifest

    except Exception:
        # Atomic cleanup on failure: ensure no final files exist
        for h in hooks:
            if tmp_files[h].exists():
                try:
                    tmp_files[h].unlink()
                except Exception:
                    pass
            if final_files[h].exists():
                try:
                    final_files[h].unlink()
                except Exception:
                    pass
        manifest_tmp = target_dir / "manifest.json.tmp"
        if manifest_tmp.exists():
            try:
                manifest_tmp.unlink()
            except Exception:
                pass
        raise


def main() -> None:
    """CLI entrypoint for extract.py."""
    parser = argparse.ArgumentParser(description="Extract Pythia activations for a Stage 1 frozen behavior dataset.")
    parser.add_argument("--behavior", type=str, required=True, choices=ALLOWED_BEHAVIORS, help="Behavior dataset name")
    parser.add_argument("--hooks", type=str, required=True, help="Comma-separated list of hidden state indices (e.g. '0,9')")
    parser.add_argument("--run-id", type=str, required=True, help="Run identifier")
    parser.add_argument("--out-dir", type=str, required=True, help="Root directory for outputs (e.g. runs/acts)")
    parser.add_argument("--batch-size", type=int, required=True, help="Inference batch size")
    parser.add_argument("--input-file", type=str, default=None, help="Optional input jsonl override")
    parser.add_argument("--expected-sha256", help="Expected SHA-256 for an audited input JSONL")
    parser.add_argument("--audit", type=Path, help="Passing dataset audit JSON for --expected-sha256")
    parser.add_argument("--model-name", type=str, default="EleutherAI/pythia-160m", help="HuggingFace model name")
    parser.add_argument("--model-revision", type=str, required=True, help="Pinned model commit hash / revision (40-hex sha)")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device override")

    args = parser.parse_args()
    if args.expected_sha256 is not None:
        if args.input_file is None or args.audit is None:
            parser.error("--expected-sha256 requires --input-file and --audit")
        try:
            audit = json.loads(args.audit.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read dataset audit {args.audit}: {exc}")
        if not isinstance(audit, dict) or audit.get("errors") != [] or audit.get("jsonl_sha256") != args.expected_sha256:
            parser.error(f"--expected-sha256 does not match a passing dataset audit ({args.audit})")
    elif args.audit is not None:
        parser.error("--audit requires --expected-sha256")

    hooks = parse_hooks_argument(args.hooks)

    extract_activations(
        behavior=args.behavior,
        hooks=hooks,
        run_id=args.run_id,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        input_file=args.input_file,
        model_name=args.model_name,
        model_revision=args.model_revision,
        device=args.device,
        expected_sha256=args.expected_sha256,
    )


if __name__ == "__main__":
    main()
