"""Single-position, window (K in {2,4,6,8}), and matched-control linear probes.

Ticket: #11 (Probe trainer: single, window untied, window tied, matched control).
Builds the instrument, not the measurement.
All probes are L2 logistic regression (solver='lbfgs', max_iter=1000, seeded).
Hyperparameter C is chosen by grouped 5-fold CV on the FIT split only (grouped by cluster).
tau* is selected once on the SELECT split strictly over confirmatory offsets 0..3.
Test discipline is enforced via a hardened atomic on-disk ledger: runs/<run_id>/TEST_READ.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from stsae.measure.features import (
    RecordBatch,
    assign_matched_control_donors,
    extract_control,
    extract_control_samedoc,
    extract_single,
    extract_window_tied,
    extract_window_untied,
)

C_GRID = np.logspace(-4, 2, 7)  # [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
DEFAULT_K_VALUES = (2, 4, 6, 8)
DEFAULT_TAU_MAX = 3
CONFIRMATORY_TAU_MAX = 3
RUN_ID_REGEX = re.compile(r"^[A-Za-z0-9._-]+$")


class TestLedgerError(RuntimeError):
    """Raised when score_test is called with a run_id that has already been read."""

    __test__ = False


def find_repo_root(start_path: Path | None = None) -> Path:
    """Find repository root directory containing pyproject.toml.

    Raises RuntimeError if no pyproject.toml is found (no silent fallback to cwd).
    """
    curr = (start_path or Path(__file__)).resolve()
    for parent in [curr] + list(curr.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Repository root could not be located: no pyproject.toml found in parent hierarchy.")


def validate_run_id(run_id: str) -> None:
    """Validate run_id against allowed characters and path traversal."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string.")
    if not RUN_ID_REGEX.match(run_id):
        raise ValueError(
            f"Invalid run_id '{run_id}': only characters [A-Za-z0-9._-] are permitted."
        )
    if ".." in run_id:
        raise ValueError(f"Invalid run_id '{run_id}': path traversal '..' is not allowed.")
    if run_id.startswith("."):
        raise ValueError(f"Invalid run_id '{run_id}': leading dot is not allowed.")


def resolve_ledger_dir(
    run_id: str,
    *,
    _test_only_runs_dir_override: str | Path | None = None,
    runs_dir: str | Path | None = None,
) -> Path:
    """Resolve ledger directory against repo root allowlist (<repo_root>/runs/).

    Args:
        run_id: Run identifier (must match ^[A-Za-z0-9._-]+$ without .. or leading dot).
        _test_only_runs_dir_override: Test-only directory override (e.g. pytest tmp_path).
            Must never be under results/.
        runs_dir: Deprecated argument. Raises if passed with paths under results/ or outside runs/.
    """
    validate_run_id(run_id)
    repo_root = find_repo_root()
    allowed_runs_dir = (repo_root / "runs").resolve()

    if runs_dir is not None:
        target_check = Path(runs_dir).resolve()
        parts_lower = [p.lower() for p in target_check.parts]
        if "results" in parts_lower:
            raise ValueError(f"Ledger directory cannot be located under results/: {target_check}")
        try:
            target_check.relative_to(allowed_runs_dir)
        except ValueError:
            raise ValueError(
                f"Ledger directory {target_check} is not allowed: must lie under {allowed_runs_dir}"
            )
        base_dir = target_check
    elif _test_only_runs_dir_override is not None:
        target_check = Path(_test_only_runs_dir_override).resolve()
        parts_lower = [p.lower() for p in target_check.parts]
        if "results" in parts_lower:
            raise ValueError(f"Ledger directory cannot be located under results/: {target_check}")
        base_dir = target_check
    else:
        base_dir = allowed_runs_dir

    # Always append run_id as a subdirectory (remove name != run_id heuristic)
    target_dir = (base_dir / run_id).resolve()

    if _test_only_runs_dir_override is None and runs_dir is None:
        try:
            target_dir.relative_to(allowed_runs_dir)
        except ValueError:
            raise ValueError(
                f"Ledger directory {target_dir} is not allowed: must lie under {allowed_runs_dir}"
            )

    return target_dir


@dataclass
class FittedProbe:
    """Fitted probe containing trained model, scaler, and CV selection metadata."""

    name: str
    probe_type: str
    model: LogisticRegression
    scaler: StandardScaler
    best_C: float
    c_at_edge: bool
    best_cv_auroc: float
    cv_scores: dict[float, float]
    cv_folds: list[tuple[np.ndarray, np.ndarray]]
    single_class_fold_count: int
    n_iter: int
    converged: bool
    tau: int | None = None
    K: int | None = None
    tau_star: int | None = None
    confirmatory: bool = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict positive class probabilities for unscaled features X."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def score_auroc(self, X: np.ndarray, y: np.ndarray, split: str | None = None) -> float:
        """Compute AUROC for unscaled features X and ground truth labels y.

        Explicitly refuses direct evaluation on the test split.
        """
        if split == "test":
            raise TestLedgerError(
                "Direct test split scoring on FittedProbe is prohibited. "
                "Use score_test(run_id, sweeps) instead."
            )
        probs = self.predict_proba(X)
        return float(roc_auc_score(y, probs))


def fit_logistic_probe_cv(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    clusters_fit: np.ndarray,
    seed: int = 42,
    c_grid: np.ndarray | None = None,
    cv_folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[
    LogisticRegression,
    StandardScaler,
    float,
    bool,
    float,
    dict[float, float],
    list[tuple[np.ndarray, np.ndarray]],
    int,
    int,
    bool,
]:
    """Fit L2 logistic regression with grouped 5-fold CV hyperparameter selection on FIT split.

    Folds are strictly grouped by cluster so no cluster appears in both train and validation.
    Features are standardized using training fold statistics only.
    Final scaler and model are fitted on the entire FIT split using the selected best C.

    Returns:
        model, scaler, best_c, c_at_edge, best_cv_auroc, cv_scores, cv_folds,
        single_class_fold_count, n_iter, converged
    """
    if c_grid is None:
        c_grid = C_GRID

    if cv_folds is None:
        unique_clusters = np.unique(clusters_fit)
        n_splits = 5
        if len(unique_clusters) < n_splits:
            raise ValueError(
                f"Need at least {n_splits} distinct clusters on fit split for grouped 5-fold CV, "
                f"got {len(unique_clusters)} cluster(s)."
            )
        gkf = GroupKFold(n_splits=n_splits)
        folds = list(gkf.split(X_fit, y_fit, groups=clusters_fit))
    else:
        folds = cv_folds

    # Strictly assert no cluster appears in both train and validation in any fold
    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        tr_clusters = set(clusters_fit[tr_idx])
        val_clusters = set(clusters_fit[val_idx])
        overlap = tr_clusters.intersection(val_clusters)
        if overlap:
            raise ValueError(
                f"Cluster leakage detected in CV fold {fold_idx}: "
                f"{len(overlap)} overlapping cluster(s) {sorted(overlap)[:5]}"
            )

    cv_scores: dict[float, float] = {}
    best_c = float(c_grid[0])
    best_mean_auc = -1.0
    single_class_fold_count = 0

    for c_val in c_grid:
        c_float = float(c_val)
        fold_aucs: list[float] = []

        for tr_idx, val_idx in folds:
            X_tr, y_tr = X_fit[tr_idx], y_fit[tr_idx]
            X_val, y_val = X_fit[val_idx], y_fit[val_idx]

            fold_scaler = StandardScaler()
            X_tr_s = fold_scaler.fit_transform(X_tr)
            X_val_s = fold_scaler.transform(X_val)

            clf = LogisticRegression(
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
                C=c_float,
            )
            clf.fit(X_tr_s, y_tr)
            prob_val = clf.predict_proba(X_val_s)[:, 1]

            if len(np.unique(y_val)) > 1:
                auc = float(roc_auc_score(y_val, prob_val))
            else:
                auc = 0.5
                single_class_fold_count += 1
            fold_aucs.append(auc)

        mean_auc = float(np.mean(fold_aucs))
        cv_scores[c_float] = mean_auc

        # Pick highest mean AUC; if tie, lowest C (conservative regularization)
        if mean_auc > best_mean_auc:
            best_mean_auc = mean_auc
            best_c = c_float

    c_at_edge = bool(best_c == float(c_grid[0]) or best_c == float(c_grid[-1]))

    # Final fit on complete FIT split
    final_scaler = StandardScaler()
    X_fit_s = final_scaler.fit_transform(X_fit)

    final_model = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
        C=best_c,
    )
    final_model.fit(X_fit_s, y_fit)

    n_iter = int(final_model.n_iter_[0])
    converged = bool(n_iter < final_model.max_iter)

    return (
        final_model,
        final_scaler,
        best_c,
        c_at_edge,
        best_mean_auc,
        cv_scores,
        folds,
        single_class_fold_count,
        n_iter,
        converged,
    )


def train_single(batch: RecordBatch, tau: int, seed: int = 42) -> FittedProbe:
    """Train single-position probe H[i, t_i - tau] on FIT split with grouped CV."""
    fit_idx = batch.get_split_indices("fit")
    X_fit = extract_single(batch, tau=tau, indices=fit_idx)
    y_fit = batch.y[fit_idx]
    clust_fit = batch.cluster[fit_idx]

    (
        model,
        scaler,
        best_c,
        c_edge,
        cv_auc,
        cv_scores,
        folds,
        single_class_count,
        n_iter,
        converged,
    ) = fit_logistic_probe_cv(X_fit, y_fit, clust_fit, seed=seed)

    is_confirmatory = bool(tau <= CONFIRMATORY_TAU_MAX)
    ptype = "single" if is_confirmatory else "single_descriptive"

    return FittedProbe(
        name=f"single_tau_{tau}",
        probe_type=ptype,
        model=model,
        scaler=scaler,
        best_C=best_c,
        c_at_edge=c_edge,
        best_cv_auroc=cv_auc,
        cv_scores=cv_scores,
        cv_folds=folds,
        single_class_fold_count=single_class_count,
        n_iter=n_iter,
        converged=converged,
        tau=tau,
        confirmatory=is_confirmatory,
    )


def train_window(batch: RecordBatch, K: int, tied: bool = False, seed: int = 42) -> FittedProbe:
    """Train window probe on FIT split (untied concatenation or tied averaging)."""
    fit_idx = batch.get_split_indices("fit")
    if tied:
        X_fit = extract_window_tied(batch, K=K, indices=fit_idx)
        name = f"window_tied_K_{K}"
        ptype = "window_tied"
    else:
        X_fit = extract_window_untied(batch, K=K, indices=fit_idx)
        name = f"window_untied_K_{K}"
        ptype = "window_untied"

    y_fit = batch.y[fit_idx]
    clust_fit = batch.cluster[fit_idx]

    (
        model,
        scaler,
        best_c,
        c_edge,
        cv_auc,
        cv_scores,
        folds,
        single_class_count,
        n_iter,
        converged,
    ) = fit_logistic_probe_cv(X_fit, y_fit, clust_fit, seed=seed)

    return FittedProbe(
        name=name,
        probe_type=ptype,
        model=model,
        scaler=scaler,
        best_C=best_c,
        c_at_edge=c_edge,
        best_cv_auroc=cv_auc,
        cv_scores=cv_scores,
        cv_folds=folds,
        single_class_fold_count=single_class_count,
        n_iter=n_iter,
        converged=converged,
        K=K,
    )


def train_control(
    batch: RecordBatch,
    K: int,
    tau_star: int,
    donor_map: dict[int, int] | None = None,
    max_k: int | None = None,
    seed: int = 42,
) -> tuple[FittedProbe, dict[int, int], dict[int, dict[str, Any]]]:
    """Train matched control probe on FIT split.

    If donor_map is not provided, draws donors using max_k (defaulting to max(DEFAULT_K_VALUES, K)).
    """
    audit_log = {}
    if donor_map is None:
        effective_k = max_k if max_k is not None else max(max(DEFAULT_K_VALUES), K)
        donor_map, audit_log = assign_matched_control_donors(batch, K=effective_k, seed=seed)

    fit_idx = batch.get_split_indices("fit")
    X_fit = extract_control(batch, K=K, tau_star=tau_star, donor_map=donor_map, indices=fit_idx)
    y_fit = batch.y[fit_idx]
    clust_fit = batch.cluster[fit_idx]

    (
        model,
        scaler,
        best_c,
        c_edge,
        cv_auc,
        cv_scores,
        folds,
        single_class_count,
        n_iter,
        converged,
    ) = fit_logistic_probe_cv(X_fit, y_fit, clust_fit, seed=seed)

    probe = FittedProbe(
        name=f"control_K_{K}",
        probe_type="control",
        model=model,
        scaler=scaler,
        best_C=best_c,
        c_at_edge=c_edge,
        best_cv_auroc=cv_auc,
        cv_scores=cv_scores,
        cv_folds=folds,
        single_class_fold_count=single_class_count,
        n_iter=n_iter,
        converged=converged,
        K=K,
        tau_star=tau_star,
        confirmatory=False,
    )
    return probe, donor_map, audit_log


def train_control_samedoc(
    batch: RecordBatch,
    K: int,
    tau_star: int,
    seed: int = 42,
) -> FittedProbe:
    """Train same-document descriptive control probe on FIT split."""
    fit_idx = batch.get_split_indices("fit")
    X_fit = extract_control_samedoc(batch, K=K, tau_star=tau_star, seed=seed, indices=fit_idx)
    y_fit = batch.y[fit_idx]
    clust_fit = batch.cluster[fit_idx]

    (
        model,
        scaler,
        best_c,
        c_edge,
        cv_auc,
        cv_scores,
        folds,
        single_class_count,
        n_iter,
        converged,
    ) = fit_logistic_probe_cv(X_fit, y_fit, clust_fit, seed=seed)

    return FittedProbe(
        name=f"control_samedoc_K_{K}",
        probe_type="control_samedoc",
        model=model,
        scaler=scaler,
        best_C=best_c,
        c_at_edge=c_edge,
        best_cv_auroc=cv_auc,
        cv_scores=cv_scores,
        cv_folds=folds,
        single_class_fold_count=single_class_count,
        n_iter=n_iter,
        converged=converged,
        K=K,
        tau_star=tau_star,
        confirmatory=False,
    )


class SweepResult:
    """Holds fitted models, selection decisions, and encapsulates test data."""

    def __init__(
        self,
        full_batch: RecordBatch,
        probes: dict[str, FittedProbe],
        tau_star: int,
        select_aurocs_by_tau: dict[int, float],
        donor_map: dict[int, int],
        donor_audit: dict[int, dict[str, Any]],
        seed: int,
        k_values: tuple[int, ...],
        include_samedoc: bool,
    ) -> None:
        self._full_batch_private = full_batch
        self._fit_select_batch: RecordBatch | None = None
        self.probes = probes
        self.tau_star = tau_star
        self.select_aurocs_by_tau = select_aurocs_by_tau
        self.donor_map = donor_map
        self.donor_audit = donor_audit
        self.seed = seed
        self.k_values = k_values
        self.include_samedoc = include_samedoc

        self._select_scored = False
        self._select_scores_cache: dict[str, float] = {}
        self._test_scored = False
        self._test_scores_cache: dict[str, Any] = {}

    @property
    def batch(self) -> RecordBatch:
        """Returns batch view containing strictly fit and select records.

        Test records are quarantined and inaccessible through this property.
        """
        if self._fit_select_batch is None:
            fit_sel_idx = np.where(self._full_batch_private.split != "test")[0]
            self._fit_select_batch = self._full_batch_private.slice(fit_sel_idx)
        return self._fit_select_batch

    def score_select(self) -> dict[str, float]:
        """Compute and return AUROC for all sweep probes on the SELECT split.

        Free to call multiple times without ledger restrictions.
        """
        sel_idx = self._full_batch_private.get_split_indices("select")
        y_sel = self._full_batch_private.y[sel_idx]
        scores: dict[str, float] = {}

        for name, probe in self.probes.items():
            if probe.probe_type in ("single", "single_descriptive"):
                X_sel = extract_single(self._full_batch_private, tau=probe.tau, indices=sel_idx)
            elif probe.probe_type == "window_untied":
                X_sel = extract_window_untied(self._full_batch_private, K=probe.K, indices=sel_idx)
            elif probe.probe_type == "window_tied":
                X_sel = extract_window_tied(self._full_batch_private, K=probe.K, indices=sel_idx)
            elif probe.probe_type == "control":
                X_sel = extract_control(
                    self._full_batch_private,
                    K=probe.K,
                    tau_star=probe.tau_star,
                    donor_map=self.donor_map,
                    indices=sel_idx,
                )
            elif probe.probe_type == "control_samedoc":
                X_sel = extract_control_samedoc(
                    self._full_batch_private,
                    K=probe.K,
                    tau_star=probe.tau_star,
                    seed=self.seed,
                    indices=sel_idx,
                )
            else:
                raise ValueError(f"Unknown probe type: {probe.probe_type}")

            auc = probe.score_auroc(X_sel, y_sel, split="select")
            scores[name] = auc

        self._select_scored = True
        self._select_scores_cache = scores
        return dict(scores)

    def score_test(self, *args: Any, **kwargs: Any) -> None:
        """Prohibited: score_test cannot be called as a method on SweepResult.

        Use module-level score_test(run_id, sweeps={'label': sweep}, ...) instead.
        """
        raise NotImplementedError(
            "SweepResult.score_test is prohibited. "
            "Call the module-level score_test(run_id, sweeps={'label': sweep}, ...) function instead."
        )

    @property
    def test_aurocs(self) -> dict[str, float]:
        """Access test AUROCs. Raises RuntimeError if score_test has not been called."""
        if not self._test_scored:
            raise RuntimeError("No function returns a test AUROC unless score_test was called.")
        return dict(self._test_scores_cache["aurocs"])


def score_test(
    run_id: str,
    sweeps: dict[str, SweepResult],
    *,
    _test_only_runs_dir_override: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute the single atomic test read for all sweeps under a strict on-disk ledger.

    Requirements:
    1. Compares FULL record_key, split, cluster, pair, y across sweeps (not only test subset).
    2. Requires caller-supplied record keys that are unique (no auto rec_{i} fallback).
    3. Asserts all sweeps share the same seed and same test donor_map.
    4. Executes all label-free checks (features, bounds, donor coverage, class presence, JSON serializability)
       BEFORE ledger is created, so a bug does not burn run_id.
    5. Creates runs/<run_id>/TEST_READ atomically with O_CREAT | O_EXCL.
    6. Writes test_metadata.json and donor_audit.json atomically (temp file then rename).
    7. Appends 'TEST_READ completed ...' line on success.
    """
    if not sweeps:
        raise ValueError("sweeps dictionary cannot be empty.")

    validate_run_id(run_id)
    runs_dir = kwargs.get("runs_dir")

    # Step A: Pre-validation of sweeps and full record alignment BEFORE writing anything
    sweep_names = list(sweeps.keys())
    ref_name = sweep_names[0]
    ref_sw = sweeps[ref_name]
    ref_batch = ref_sw._full_batch_private
    n_total = ref_batch.n_records

    # 1. Require caller-supplied record keys that are unique
    if not getattr(ref_batch, "_has_caller_record_keys", True):
        raise ValueError(
            f"Sweep '{ref_name}' uses auto-fallback record keys (rec_{{i}}). "
            f"score_test requires caller-supplied record keys."
        )
    if len(set(ref_batch.record_key)) != n_total:
        raise ValueError(
            f"Duplicate record keys found in reference sweep '{ref_name}'. "
            f"All record keys must be unique."
        )

    # 2. Check per-split class presence on reference sweep
    for split_name in ("fit", "select", "test"):
        s_idx = ref_batch.get_split_indices(split_name)
        if len(s_idx) == 0:
            raise ValueError(f"Reference sweep '{ref_name}' has 0 records for split '{split_name}'.")
        if len(set(ref_batch.y[s_idx])) < 2:
            raise ValueError(
                f"Split '{split_name}' in sweep '{ref_name}' does not contain both classes (0 and 1)."
            )

    # 3. Check reference test donor coverage
    ref_test_idx = ref_batch.get_split_indices("test")
    for r in ref_test_idx:
        if r not in ref_sw.donor_map:
            raise ValueError(f"Test record index {r} missing from donor_map in reference sweep '{ref_name}'.")
    ref_seed = ref_sw.seed
    ref_test_donor_map = {r: ref_sw.donor_map[r] for r in ref_test_idx}

    # 4. Compare FULL record_key, split, cluster, pair, y across sweeps, plus seed and test donor_map
    for name, sw in sweeps.items():
        sw_batch = sw._full_batch_private
        if sw_batch.n_records != n_total:
            raise ValueError(
                f"Record count mismatch: sweep '{name}' has {sw_batch.n_records} records, "
                f"while reference sweep '{ref_name}' has {n_total}."
            )
        if not getattr(sw_batch, "_has_caller_record_keys", True):
            raise ValueError(
                f"Sweep '{name}' uses auto-fallback record keys. "
                f"score_test requires caller-supplied record keys."
            )
        if len(set(sw_batch.record_key)) != n_total:
            raise ValueError(
                f"Duplicate record keys found in sweep '{name}'. "
                f"All record keys must be unique."
            )

        # FULL array comparison across all rows
        for i in range(n_total):
            if sw_batch.record_key[i] != ref_batch.record_key[i]:
                raise ValueError(
                    f"Record key mismatch between sweep '{name}' and '{ref_name}' at index {i}: "
                    f"'{sw_batch.record_key[i]}' != '{ref_batch.record_key[i]}'"
                )
            if sw_batch.split[i] != ref_batch.split[i]:
                raise ValueError(
                    f"Split mismatch between sweep '{name}' and '{ref_name}' at index {i}: "
                    f"'{sw_batch.split[i]}' != '{ref_batch.split[i]}'"
                )
            if sw_batch.cluster[i] != ref_batch.cluster[i]:
                raise ValueError(
                    f"Cluster mismatch between sweep '{name}' and '{ref_name}' at index {i}: "
                    f"'{sw_batch.cluster[i]}' != '{ref_batch.cluster[i]}'"
                )
            if sw_batch.pair[i] != ref_batch.pair[i]:
                raise ValueError(
                    f"Pair mismatch between sweep '{name}' and '{ref_name}' at index {i}: "
                    f"'{sw_batch.pair[i]}' != '{ref_batch.pair[i]}'"
                )
            if sw_batch.y[i] != ref_batch.y[i]:
                raise ValueError(
                    f"Label y mismatch between sweep '{name}' and '{ref_name}' at index {i}: "
                    f"'{sw_batch.y[i]}' != '{ref_batch.y[i]}'"
                )
            if sw_batch.t[i] != ref_batch.t[i]:
                raise ValueError(
                    f"Position t mismatch between sweep '{name}' and '{ref_name}' at index {i}: "
                    f"'{sw_batch.t[i]}' != '{ref_batch.t[i]}'"
                )

        if sw.seed != ref_seed:
            raise ValueError(
                f"Seed mismatch between sweep '{name}' (seed={sw.seed}) and reference '{ref_name}' (seed={ref_seed})"
            )

        sw_test_donor_map = {r: sw.donor_map[r] for r in ref_test_idx}
        if sw_test_donor_map != ref_test_donor_map:
            raise ValueError(
                f"Test donor_map mismatch between sweep '{name}' and reference '{ref_name}'"
            )

    # Step B: Pre-compute test predictions and verify JSON serializability BEFORE touching ledger
    all_scores: dict[str, dict[str, list[float]]] = {}
    all_aurocs: dict[str, dict[str, float]] = {}

    for sw_name, sw in sweeps.items():
        test_idx = sw._full_batch_private.get_split_indices("test")
        y_test = sw._full_batch_private.y[test_idx]
        sw_scores: dict[str, list[float]] = {}
        sw_aurocs: dict[str, float] = {}

        for pname, probe in sw.probes.items():
            if probe.probe_type in ("single", "single_descriptive"):
                X_test = extract_single(sw._full_batch_private, tau=probe.tau, indices=test_idx)
            elif probe.probe_type == "window_untied":
                X_test = extract_window_untied(sw._full_batch_private, K=probe.K, indices=test_idx)
            elif probe.probe_type == "window_tied":
                X_test = extract_window_tied(sw._full_batch_private, K=probe.K, indices=test_idx)
            elif probe.probe_type == "control":
                X_test = extract_control(
                    sw._full_batch_private,
                    K=probe.K,
                    tau_star=probe.tau_star,
                    donor_map=sw.donor_map,
                    indices=test_idx,
                )
            elif probe.probe_type == "control_samedoc":
                X_test = extract_control_samedoc(
                    sw._full_batch_private,
                    K=probe.K,
                    tau_star=probe.tau_star,
                    seed=sw.seed,
                    indices=test_idx,
                )
            else:
                raise ValueError(f"Unknown probe type: {probe.probe_type}")

            probs = probe.predict_proba(X_test)
            auc = float(roc_auc_score(y_test, probs))
            sw_scores[pname] = probs.tolist()
            sw_aurocs[pname] = auc

        all_scores[sw_name] = sw_scores
        all_aurocs[sw_name] = sw_aurocs

    donor_map_summary: dict[str, dict[str, Any]] = {}
    for r in ref_test_idx:
        r_key = str(ref_sw._full_batch_private.record_key[r])
        d_idx = ref_sw.donor_map[r]
        d_key = str(ref_sw._full_batch_private.record_key[d_idx])
        d_cluster = str(ref_sw._full_batch_private.cluster[d_idx])
        donor_map_summary[r_key] = {
            "donor_record_key": d_key,
            "donor_cluster": d_cluster,
        }

    timestamp = datetime.now(timezone.utc).isoformat()
    ref_keys = ref_sw._full_batch_private.record_key[ref_test_idx]
    ref_split = ref_sw._full_batch_private.split[ref_test_idx]
    ref_cluster = ref_sw._full_batch_private.cluster[ref_test_idx]
    ref_pair = ref_sw._full_batch_private.pair[ref_test_idx]
    ref_y = ref_sw._full_batch_private.y[ref_test_idx]

    out_result: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": timestamp,
        "seed": ref_sw.seed,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "record_key": [str(k) for k in ref_keys],
        "cluster": [str(c) for c in ref_cluster],
        "pair": [str(p) for p in ref_pair],
        "y": [int(y_val) for y_val in ref_y],
        "split": [str(s) for s in ref_split],
        "tau_star": {sw_name: sw.tau_star for sw_name, sw in sweeps.items()},
        "donor_map": donor_map_summary,
        "chosen_C": {
            sw_name: {pname: float(probe.best_C) for pname, probe in sw.probes.items()}
            for sw_name, sw in sweeps.items()
        },
        "probe_type": {
            sw_name: {pname: probe.probe_type for pname, probe in sw.probes.items()}
            for sw_name, sw in sweeps.items()
        },
        "confirmatory": {
            sw_name: {pname: bool(probe.confirmatory) for pname, probe in sw.probes.items()}
            for sw_name, sw in sweeps.items()
        },
        "converged": {
            sw_name: {pname: bool(probe.converged) for pname, probe in sw.probes.items()}
            for sw_name, sw in sweeps.items()
        },
        "n_iter": {
            sw_name: {pname: int(probe.n_iter) for pname, probe in sw.probes.items()}
            for sw_name, sw in sweeps.items()
        },
        "single_class_fold_count": {
            sw_name: {pname: int(probe.single_class_fold_count) for pname, probe in sw.probes.items()}
            for sw_name, sw in sweeps.items()
        },
        "c_at_edge": {
            sw_name: {pname: bool(probe.c_at_edge) for pname, probe in sw.probes.items()}
            for sw_name, sw in sweeps.items()
        },
        "scores": all_scores,
        "aurocs": all_aurocs,
        "select_aurocs_by_tau": {
            sw_name: {int(k): float(v) for k, v in sw.select_aurocs_by_tau.items()}
            for sw_name, sw in sweeps.items()
        },
        "select_aurocs": {
            sw_name: sw.score_select() for sw_name, sw in sweeps.items()
        },
    }

    serializable_audit = {
        str(k): v for k, v in ref_sw.donor_audit.items() if k in ref_test_idx
    }

    # Verify JSON serializability before creating ledger
    meta_json_str = json.dumps(out_result, indent=2)
    audit_json_str = json.dumps(serializable_audit, indent=2)

    # Step C: Ledger creation & atomic persistence
    target_dir = resolve_ledger_dir(
        run_id,
        _test_only_runs_dir_override=_test_only_runs_dir_override,
        runs_dir=runs_dir,
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = target_dir / "TEST_READ"

    try:
        fd = os.open(str(ledger_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"TEST_READ timestamp={timestamp} run_id={run_id} status=in_progress\n")
    except FileExistsError:
        raise TestLedgerError(
            f"Test split already read for run_id '{run_id}' at {ledger_path}. "
            f"Test scores may only be retrieved ONCE per run_id. "
            f"A fix after a read requires a new run_id."
        )

    # Atomically write test_metadata.json (temp file then rename)
    meta_path = target_dir / "test_metadata.json"
    meta_tmp = target_dir / "test_metadata.json.tmp"
    with open(meta_tmp, "w", encoding="utf-8") as f:
        f.write(meta_json_str)
    meta_tmp.replace(meta_path)

    # Atomically write donor_audit.json (temp file then rename)
    audit_path = target_dir / "donor_audit.json"
    audit_tmp = target_dir / "donor_audit.json.tmp"
    with open(audit_tmp, "w", encoding="utf-8") as f:
        f.write(audit_json_str)
    audit_tmp.replace(audit_path)

    # Write final completed line to TEST_READ
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(f"TEST_READ completed timestamp={datetime.now(timezone.utc).isoformat()}\n")

    # Update cache on all sweep objects
    for sw_name, sw in sweeps.items():
        sw._test_scored = True
        sw._test_scores_cache = {
            "run_id": run_id,
            "aurocs": all_aurocs[sw_name],
            "scores": all_scores[sw_name],
        }

    return out_result


def run_probe_sweep(
    batch: RecordBatch,
    seed: int = 42,
    tau_max: int = DEFAULT_TAU_MAX,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    include_samedoc: bool = True,
) -> SweepResult:
    """Run full probe training and selection protocol.

    1. Fits single(tau) probes on FIT split for tau in 0..max(3, tau_max).
    2. Confirmatory tau* search is strictly pinned to tau in 0..3 (tau > 3 are descriptive only).
    3. Computes matched-control donor assignment using seed and pair/cluster constraints.
    4. Fits window_untied(K), window_tied(K), and control(K) on FIT split for all K.
    5. Optionally fits control_samedoc(K) on FIT split.
    6. Returns SweepResult encapsulating test data and enforcing on-disk ledger discipline.
    """
    sel_idx = batch.get_split_indices("select")
    y_sel = batch.y[sel_idx]

    # Step 1: Single probes - ALWAYS train range(0, max(3, tau_max) + 1)
    single_probes: dict[int, FittedProbe] = {}
    select_aurocs_by_tau: dict[int, float] = {}

    max_tau_train = max(CONFIRMATORY_TAU_MAX, tau_max)
    for tau in range(max_tau_train + 1):
        probe = train_single(batch, tau=tau, seed=seed)
        single_probes[tau] = probe

        X_sel = extract_single(batch, tau=tau, indices=sel_idx)
        auc = probe.score_auroc(X_sel, y_sel, split="select")
        select_aurocs_by_tau[tau] = auc

    # Step 2: B4 Pin tau* strictly to confirmatory offsets 0..3
    confirmatory_taus = list(range(CONFIRMATORY_TAU_MAX + 1))
    best_tau = 0
    best_auc = -1.0
    for tau in sorted(confirmatory_taus):
        auc = select_aurocs_by_tau[tau]
        if auc > best_auc:
            best_auc = auc
            best_tau = tau
    tau_star = best_tau

    # Step 3: Draw matched control donors across all K values using max_k
    max_k = max(k_values)
    donor_map, donor_audit = assign_matched_control_donors(batch, K=max_k, seed=seed)

    # Step 4: Window and Control probes
    all_probes: dict[str, FittedProbe] = {}
    for tau, probe in single_probes.items():
        all_probes[probe.name] = probe

    for K in k_values:
        untied_probe = train_window(batch, K=K, tied=False, seed=seed)
        all_probes[untied_probe.name] = untied_probe

        tied_probe = train_window(batch, K=K, tied=True, seed=seed)
        all_probes[tied_probe.name] = tied_probe

        ctrl_probe, _, _ = train_control(
            batch, K=K, tau_star=tau_star, donor_map=donor_map, max_k=max_k, seed=seed
        )
        all_probes[ctrl_probe.name] = ctrl_probe

        if include_samedoc:
            sd_probe = train_control_samedoc(
                batch, K=K, tau_star=tau_star, seed=seed
            )
            all_probes[sd_probe.name] = sd_probe

    return SweepResult(
        full_batch=batch,
        probes=all_probes,
        tau_star=tau_star,
        select_aurocs_by_tau=select_aurocs_by_tau,
        donor_map=donor_map,
        donor_audit=donor_audit,
        seed=seed,
        k_values=k_values,
        include_samedoc=include_samedoc,
    )

