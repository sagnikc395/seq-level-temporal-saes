"""Feature extraction and data containers for probe training (Ticket #11).

Implements strictly trailing window feature extractors, matched-control donor
assignment, and validation of sequence lengths and bounds.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np

WINDOW_T = 256
ALLOWED_META_KEYS = frozenset({"quad_id", "source_article_id"})


@dataclass
class RecordBatch:
    """Container for activation arrays and per-record metadata across splits.

    Attributes:
        H: Hidden state tensor of shape [N, T, d] where T must equal 256.
        t: Target evaluation token position per record, shape [N], values in [16, 255].
        y: Binary labels per record, shape [N], values strictly in {0, 1}.
        split: Split assignment per record, shape [N], values in {"fit", "select", "test"}.
        cluster: Cluster unit identifier per record, shape [N] (e.g. doc_id or quad_id).
        pair: Pair identifier per record, shape [N].
        record_key: Optional stable record identifier per record, shape [N].
        exclude: Optional list of excluded token position sets per record (for control_samedoc).
        meta: Optional list of metadata dictionaries per record (allowed keys: quad_id, source_article_id).
    """

    H: np.ndarray
    t: np.ndarray
    y: np.ndarray
    split: np.ndarray
    cluster: np.ndarray
    pair: np.ndarray
    record_key: np.ndarray | None = None
    exclude: list[set[int]] | None = None
    meta: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.H = np.asarray(self.H, dtype=np.float32)
        self.t = np.asarray(self.t, dtype=np.int64)
        self.y = np.asarray(self.y, dtype=np.int64)
        self.split = np.asarray(self.split, dtype=object)
        self.cluster = np.asarray(self.cluster, dtype=object)
        self.pair = np.asarray(self.pair, dtype=object)

        n = len(self.H)
        if self.H.ndim != 3:
            raise ValueError(f"H must be 3D [N, T, d], got shape {self.H.shape}")
        if self.H.shape[1] != WINDOW_T:
            raise ValueError(f"H token sequence length must be exactly {WINDOW_T}, got {self.H.shape[1]}")

        if self.record_key is None:
            self.record_key = np.array([f"rec_{i}" for i in range(n)], dtype=object)
            self._has_caller_record_keys = False
        else:
            self.record_key = np.asarray(self.record_key, dtype=object)
            self._has_caller_record_keys = True

        if (
            len(self.t) != n
            or len(self.y) != n
            or len(self.split) != n
            or len(self.cluster) != n
            or len(self.pair) != n
            or len(self.record_key) != n
        ):
            raise ValueError(
                f"Array length mismatch: H={n}, t={len(self.t)}, y={len(self.y)}, "
                f"split={len(self.split)}, cluster={len(self.cluster)}, pair={len(self.pair)}, "
                f"record_key={len(self.record_key)}"
            )

        # Validate t bounds: must be >= 16 and < WINDOW_T
        if np.any(self.t < 16) or np.any(self.t >= WINDOW_T):
            invalid_indices = np.where((self.t < 16) | (self.t >= WINDOW_T))[0]
            raise ValueError(
                f"All target positions t must be within [16, {WINDOW_T - 1}], "
                f"found invalid values at record indices {invalid_indices[:5].tolist()}"
            )

        # Validate y: strictly binary {0, 1}
        unique_y = set(np.unique(self.y))
        if unique_y != {0, 1}:
            raise ValueError(f"Labels y must contain exactly {{0, 1}}, got {unique_y}")

        # Validate splits
        valid_splits = {"fit", "select", "test"}
        unique_splits = set(self.split)
        if not unique_splits.issubset(valid_splits):
            raise ValueError(f"Invalid split names: {unique_splits - valid_splits}")

        # Validate exclude
        if self.exclude is not None:
            if len(self.exclude) != n:
                raise ValueError(f"exclude list length {len(self.exclude)} does not match N={n}")

        # Validate meta keys strictly: require both quad_id and source_article_id on every record, or none on any
        if self.meta is not None:
            if len(self.meta) != n:
                raise ValueError(f"meta list length {len(self.meta)} does not match N={n}")
            has_both = []
            has_none = []
            for idx, m in enumerate(self.meta):
                if not isinstance(m, dict):
                    raise ValueError(f"Record {idx} meta must be a dict, got {type(m)}")
                unknown_keys = set(m.keys()) - ALLOWED_META_KEYS
                if unknown_keys:
                    raise ValueError(
                        f"Record {idx} meta contains unknown key(s) {sorted(unknown_keys)}. "
                        f"Allowed meta keys are strictly {sorted(ALLOWED_META_KEYS)}."
                    )
                keys = set(m.keys())
                if keys == ALLOWED_META_KEYS:
                    has_both.append(idx)
                elif len(keys) == 0:
                    has_none.append(idx)
                else:
                    raise ValueError(
                        f"Record {idx} meta has partial keys {sorted(keys)}. "
                        f"Must have both {sorted(ALLOWED_META_KEYS)} or none."
                    )
            if has_both and has_none:
                raise ValueError(
                    f"Inconsistent metadata: {len(has_both)} records have both keys and "
                    f"{len(has_none)} records have none. Require both on every record, or none on any."
                )

    @property
    def n_records(self) -> int:
        return len(self.H)

    @property
    def d(self) -> int:
        return self.H.shape[2]

    def get_split_indices(self, split_name: str) -> np.ndarray:
        return np.where(self.split == split_name)[0]

    def slice(self, indices: np.ndarray) -> RecordBatch:
        """Create a new RecordBatch containing only the specified record indices."""
        idx = np.asarray(indices, dtype=np.int64)
        b = RecordBatch(
            H=self.H[idx],
            t=self.t[idx],
            y=self.y[idx],
            split=self.split[idx],
            cluster=self.cluster[idx],
            pair=self.pair[idx],
            record_key=self.record_key[idx] if getattr(self, "_has_caller_record_keys", True) else None,
            exclude=[self.exclude[i] for i in idx] if self.exclude is not None else None,
            meta=[self.meta[i] for i in idx] if self.meta is not None else None,
        )
        b._has_caller_record_keys = getattr(self, "_has_caller_record_keys", True)
        return b


def extract_single(batch: RecordBatch, tau: int, indices: np.ndarray | None = None) -> np.ndarray:
    """Extract single-position feature H[i, t_i - tau] for each record.

    Args:
        batch: Activation record batch.
        tau: Offset from target position t (0 <= tau <= t_i).
        indices: Optional subset of record indices to extract.

    Returns:
        Feature matrix of shape [N_subset, d].
    """
    if indices is None:
        indices = np.arange(batch.n_records)
    indices = np.asarray(indices, dtype=np.int64)

    pos = batch.t[indices] - tau
    for idx_num, i in enumerate(indices):
        p = pos[idx_num]
        ti = batch.t[i]
        if p < 0 or p > ti:
            raise ValueError(
                f"Position index t - tau ({p}) for record {i} (t={ti}, tau={tau}) "
                f"is out of bounds [0, t_i]"
            )

    return batch.H[indices, pos, :]


def extract_window_untied(batch: RecordBatch, K: int, indices: np.ndarray | None = None) -> np.ndarray:
    """Extract concatenated trailing window features H[i, t_i - K + 1 .. t_i].

    Features are ordered chronologically: t - K + 1, t - K + 2, ..., t.
    Shape is [N_subset, K * d].
    """
    if indices is None:
        indices = np.arange(batch.n_records)
    indices = np.asarray(indices, dtype=np.int64)

    d = batch.d
    n_sub = len(indices)
    out = np.empty((n_sub, K * d), dtype=np.float32)

    for idx_num, i in enumerate(indices):
        ti = batch.t[i]
        start_pos = ti - K + 1
        if start_pos < 0 or start_pos > ti:
            raise ValueError(
                f"Window start index t - K + 1 ({start_pos}) for record {i} (t={ti}, K={K}) "
                f"is out of bounds [0, t_i]"
            )
        out[idx_num] = batch.H[i, start_pos : ti + 1, :].reshape(-1)

    return out


def extract_window_tied(batch: RecordBatch, K: int, indices: np.ndarray | None = None) -> np.ndarray:
    """Extract mean trailing window features (the averaging probe).

    Computes the mean across the K trailing positions:
        (1 / K) * sum_{tau=0}^{K-1} H[i, t_i - tau]
    Shape is [N_subset, d].
    """
    if indices is None:
        indices = np.arange(batch.n_records)
    indices = np.asarray(indices, dtype=np.int64)

    d = batch.d
    n_sub = len(indices)
    out = np.empty((n_sub, d), dtype=np.float32)

    for idx_num, i in enumerate(indices):
        ti = batch.t[i]
        start_pos = ti - K + 1
        if start_pos < 0 or start_pos > ti:
            raise ValueError(
                f"Window start index t - K + 1 ({start_pos}) for record {i} (t={ti}, K={K}) "
                f"is out of bounds [0, t_i]"
            )
        out[idx_num] = np.mean(batch.H[i, start_pos : ti + 1, :], axis=0)

    return out


def assign_matched_control_donors(
    batch: RecordBatch,
    K: int,
    seed: int,
) -> tuple[dict[int, int], dict[int, dict[str, Any]]]:
    """Assign an unrelated donor document for each pair within each split.

    Unrelated rules:
    - Same split: donor must belong to the same split as the record.
    - Different cluster: donor cluster != record cluster, and donor cluster != partner cluster.
    - Different pair: donor pair != record pair.
    - Metadata disjoint: if quad_id or source_article_id is in meta, donor must not share them with any partner.
    - Valid donor t: donor's t >= K - 1.
    - Pair sharing: ONE donor shared by both members of a pair.
    - Pure function: selection is a deterministic function of (seed, split, pair_id).

    Returns:
        donor_map: Mapping from record index -> donor record index.
        audit_log: Mapping from record index -> audit dictionary.
    """
    donor_map: dict[int, int] = {}
    audit_log: dict[int, dict[str, Any]] = {}

    for split_name in ("fit", "select", "test"):
        split_indices = np.where(batch.split == split_name)[0]
        if len(split_indices) == 0:
            continue

        # Group records by pair_id
        pairs_in_split: dict[Any, list[int]] = {}
        for idx in split_indices:
            p_id = batch.pair[idx]
            pairs_in_split.setdefault(p_id, []).append(int(idx))

        # Build candidate donor pool in this split with t >= K - 1
        valid_donor_pool = [int(idx) for idx in split_indices if batch.t[idx] >= K - 1]
        if not valid_donor_pool:
            raise ValueError(f"Split '{split_name}' has no records with t >= K - 1 (K={K})")

        for p_id in sorted(pairs_in_split.keys(), key=lambda x: str(x)):
            pair_records = pairs_in_split[p_id]
            pair_clusters = set(batch.cluster[r] for r in pair_records)
            pair_pairs = set(batch.pair[r] for r in pair_records)

            # Metadata exclusion (quad_id or source_article_id)
            quad_excludes = set()
            article_excludes = set()
            if batch.meta is not None:
                for r in pair_records:
                    m = batch.meta[r]
                    if "quad_id" in m:
                        quad_excludes.add(m["quad_id"])
                    if "source_article_id" in m:
                        article_excludes.add(m["source_article_id"])

            candidates = []
            for j in valid_donor_pool:
                if batch.cluster[j] in pair_clusters:
                    continue
                if batch.pair[j] in pair_pairs:
                    continue
                if batch.meta is not None:
                    mj = batch.meta[j]
                    if "quad_id" in mj and mj["quad_id"] in quad_excludes:
                        continue
                    if "source_article_id" in mj and mj["source_article_id"] in article_excludes:
                        continue
                candidates.append(j)

            if not candidates:
                raise ValueError(
                    f"No unrelated donor candidates found in split '{split_name}' for pair '{p_id}' "
                    f"with {len(pair_clusters)} pair cluster(s). Need at least 2 distinct clusters per split."
                )

            # Pure deterministic selection independent of labels
            candidates.sort()
            prng = random.Random(f"{seed}:{split_name}:{p_id}")
            donor_j = prng.choice(candidates)

            for r in pair_records:
                donor_map[r] = donor_j
                audit_log[r] = {
                    "record_idx": r,
                    "record_key": str(batch.record_key[r]),
                    "split": split_name,
                    "pair_id": p_id,
                    "cluster": str(batch.cluster[r]),
                    "record_t": int(batch.t[r]),
                    "donor_idx": donor_j,
                    "donor_key": str(batch.record_key[donor_j]),
                    "donor_cluster": str(batch.cluster[donor_j]),
                    "donor_pair": batch.pair[donor_j],
                    "donor_t": int(batch.t[donor_j]),
                }

    return donor_map, audit_log


def extract_control(
    batch: RecordBatch,
    K: int,
    tau_star: int,
    donor_map: dict[int, int],
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Extract matched control features.

    Features:
    - Best single position vector H[i, t_i - tau_star] from the record itself.
    - Plus K-1 vectors from an unrelated donor using donor's own t_j:
      donor positions are t_j - K + 1 .. t_j - 1.
    Concatenated into a single vector of dimension K * d.
    """
    if indices is None:
        indices = np.arange(batch.n_records)
    indices = np.asarray(indices, dtype=np.int64)

    d = batch.d
    n_sub = len(indices)
    out = np.empty((n_sub, K * d), dtype=np.float32)

    for idx_num, i in enumerate(indices):
        ti = batch.t[i]
        pos_target = ti - tau_star
        if pos_target < 0 or pos_target > ti:
            raise ValueError(
                f"Target position t - tau_star ({pos_target}) for record {i} (t={ti}, tau_star={tau_star}) "
                f"is out of bounds [0, t_i]"
            )
        v_target = batch.H[i, pos_target, :]

        j = donor_map[i]
        tj = batch.t[j]
        donor_start = tj - K + 1
        donor_end = tj
        if donor_start < 0 or donor_start >= donor_end or donor_end > tj + 1:
            raise ValueError(
                f"Donor position range [{donor_start}, {donor_end}) for donor {j} (t={tj}, K={K}) "
                f"is out of bounds"
            )

        # Donor K-1 positions: tj - K + 1 .. tj - 1 (chronological order)
        donor_slice = batch.H[j, donor_start:donor_end, :]  # shape [K-1, d]

        out[idx_num, :d] = v_target
        out[idx_num, d:] = donor_slice.reshape(-1)

    return out


def extract_control_samedoc(
    batch: RecordBatch,
    K: int,
    tau_star: int,
    seed: int,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Extract same-document descriptive control features.

    Features:
    - Best single position vector H[i, t_i - tau_star].
    - Plus K-1 positions from the SAME document at positions <= t_i - K
      strictly not in the record's exclude list.
    """
    if indices is None:
        indices = np.arange(batch.n_records)
    indices = np.asarray(indices, dtype=np.int64)

    d = batch.d
    n_sub = len(indices)
    out = np.empty((n_sub, K * d), dtype=np.float32)

    for idx_num, i in enumerate(indices):
        ti = batch.t[i]
        pos_target = ti - tau_star
        if pos_target < 0 or pos_target > ti:
            raise ValueError(
                f"Target position t - tau_star ({pos_target}) for record {i} (t={ti}, tau_star={tau_star}) "
                f"is out of bounds [0, t_i]"
            )
        v_target = batch.H[i, pos_target, :]

        exclude_set = batch.exclude[i] if batch.exclude is not None else set()
        # Candidate positions: strictly 0 <= p <= ti - K not in exclude_set
        max_candidate_pos = ti - K
        candidates = [p for p in range(max_candidate_pos + 1) if p not in exclude_set]

        # Explicitly raise if insufficient candidate positions; never fall back
        if len(candidates) < K - 1:
            raise ValueError(
                f"Record {i} (t={ti}) has only {len(candidates)} valid candidate positions <= t - K ({max_candidate_pos}) "
                f"after exclusions {exclude_set}, but requires K-1={K - 1} positions."
            )

        prng = random.Random(f"{seed}:samedoc:{i}:{K}")
        chosen_pos = sorted(prng.sample(candidates, K - 1))

        # Explicitly assert chosen positions are strictly <= ti - K
        for p in chosen_pos:
            if p < 0 or p > max_candidate_pos:
                raise ValueError(f"Samedoc position {p} exceeds t - K ({max_candidate_pos}) for record {i}")

        out[idx_num, :d] = v_target
        for k_idx, p in enumerate(chosen_pos):
            out[idx_num, (k_idx + 1) * d : (k_idx + 2) * d] = batch.H[i, p, :]

    return out
