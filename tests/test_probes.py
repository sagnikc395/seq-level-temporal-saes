"""Gates K1 through K8 and review fixes verification (Ticket #11).

Strict adherence to docs/prompts/11_probe_trainer.md and Opus code review fixes:
- B1: One test read for the whole sweep (module-level score_test across multi-hook sweeps)
- B2: Hardened ledger (repo root resolution, results/ refusal, atomic O_CREAT|O_EXCL, run_id regex)
- B3: Extended test metadata returned and exported as JSON next to TEST_READ
- B4: Confirmatory tau* search strictly pinned to 0..3 (tau > 3 descriptive only)
- Bounds: t >= 16 asserted in RecordBatch; index bounds [0, t_i] in all extractors
- Small fixes: convergence/n_iter exposed, single-class fold counted, samedoc no-fallback raise,
  meta key validation, test data quarantine in SweepResult.batch.
- Gates K1-K8 strengthened per review specification.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold

from stsae.measure.features import (
    WINDOW_T,
    RecordBatch,
    assign_matched_control_donors,
    extract_control,
    extract_control_samedoc,
    extract_single,
    extract_window_tied,
    extract_window_untied,
)
from stsae.measure.probes import (
    DEFAULT_K_VALUES,
    TestLedgerError,
    find_repo_root,
    fit_logistic_probe_cv,
    run_probe_sweep,
    score_test,
    train_control,
    train_control_samedoc,
    train_single,
    train_window,
)


def make_synthetic_batch(
    seed: int = 42,
    N: int = 1600,
    T: int = WINDOW_T,
    d: int = 16,
    n_clusters_per_split: int = 40,
    split_pair_clusters: bool = False,
) -> RecordBatch:
    """Generate base synthetic activation batch with Gaussian noise and structured metadata.

    If split_pair_clusters is True (the real #7 structure), the two records in each pair
    belong to DIFFERENT clusters.
    """
    rng = np.random.RandomState(seed)

    H = rng.randn(N, T, d).astype(np.float32)
    # Target positions in [80, 200] ensuring trailing window K <= 8 fits easily (and >= 16)
    t = rng.randint(80, 200, size=N)
    # Balanced binary labels strictly in {0, 1}
    y = np.array([0, 1] * (N // 2), dtype=np.int64)

    # 50% fit, 25% select, 25% test
    n_fit = N // 2
    n_sel = N // 4
    n_test = N - n_fit - n_sel
    split = np.array(["fit"] * n_fit + ["select"] * n_sel + ["test"] * n_test, dtype=object)

    # Records organized into pairs
    pair = np.repeat(np.arange(N // 2), 2)
    record_key = np.array([f"rec_{i:05d}" for i in range(N)], dtype=object)

    # Assign clusters
    clusters = np.empty(N, dtype=object)
    for s_name, count, offset in [
        ("fit", n_fit, 0),
        ("select", n_sel, 1000),
        ("test", n_test, 2000),
    ]:
        s_idx = np.where(split == s_name)[0]
        s_pairs = np.unique(pair[s_idx])
        pairs_per_cluster = max(1, len(s_pairs) // n_clusters_per_split)

        for p in s_pairs:
            p_recs = s_idx[pair[s_idx] == p]
            if split_pair_clusters:
                # Pair members in DIFFERENT clusters (#7 structure)
                clusters[p_recs[0]] = f"{s_name}_c{offset + (p // pairs_per_cluster)}_A"
                clusters[p_recs[1]] = f"{s_name}_c{offset + (p // pairs_per_cluster)}_B"
            else:
                clust_id = f"{s_name}_c{offset + (p // pairs_per_cluster)}"
                clusters[p_recs] = clust_id

    # Optional metadata with quad_id and source_article_id strictly adhering to allowed keys
    meta = [
        {"quad_id": int(pair[i] // 2), "source_article_id": f"art_{pair[i] // 3}"}
        for i in range(N)
    ]
    # Optional exclude list for control_samedoc: positions that are excluded from sampling
    exclude = [{int(t[i] - 15), int(t[i] - 25)} for i in range(N)]

    return RecordBatch(
        H=H,
        t=t,
        y=y,
        split=split,
        cluster=clusters,
        pair=pair,
        record_key=record_key,
        exclude=exclude,
        meta=meta,
    )


def test_gate_k1_spread_signal():
    """K1 spread signal (known answer) & shifted window check:

    - Signal split across offsets 0..3 with weak amount at each.
    - Assert tau* == 1 and single_aurocs[1] is strictly higher than all other offsets (non-tautological).
    - Assert window_untied AUROC > best single AUROC + 0.05.
    - Assert control AUROC within 0.02 of best single AUROC.
    - Assert window_untied beats control by > 0.05.
    - Assert a window shifted back one position (t-K..t-1) loses to the correct window (t-K+1..t).
    """
    seed = 42
    batch = make_synthetic_batch(seed=seed, N=1600, d=16)
    y_sign = (2 * batch.y - 1).astype(np.float32)

    # Orthogonal unit directions for offsets 0..3
    v = np.zeros((4, batch.d), dtype=np.float32)
    for i in range(4):
        v[i, i] = 1.0

    # Signal split across offsets 0..3; offset 1 is slightly strongest
    strengths = [0.35, 0.42, 0.32, 0.30]
    for tau in range(4):
        sig = (strengths[tau] * y_sign)[:, None] * v[tau : tau + 1]
        batch.H[np.arange(batch.n_records), batch.t - tau] += sig

    # Run sweep protocol for K=4
    sweep = run_probe_sweep(batch, seed=seed, tau_max=3, k_values=(4,))
    sel_scores = sweep.score_select()

    single_aurocs = {tau: sweep.select_aurocs_by_tau[tau] for tau in range(4)}
    tau_star = sweep.tau_star
    best_single_auc = single_aurocs[tau_star]
    untied_auc = sel_scores["window_untied_K_4"]
    control_auc = sel_scores["control_K_4"]

    # 1. Real non-tautological assertion: tau* == 1 and single(1) beats single(0), single(2), single(3)
    assert tau_star == 1, f"Expected tau* == 1, got {tau_star}"
    assert single_aurocs[1] > single_aurocs[0], f"single(1) {single_aurocs[1]} <= single(0) {single_aurocs[0]}"
    assert single_aurocs[1] > single_aurocs[2], f"single(1) {single_aurocs[1]} <= single(2) {single_aurocs[2]}"
    assert single_aurocs[1] > single_aurocs[3], f"single(1) {single_aurocs[1]} <= single(3) {single_aurocs[3]}"

    # 2. window_untied AUROC > best single AUROC + 0.05
    gain_over_single = untied_auc - best_single_auc
    assert gain_over_single > 0.05, f"Untied gain {gain_over_single:.4f} not > 0.05"

    # 3. Control AUROC within 0.02 of best single AUROC
    control_single_diff = abs(control_auc - best_single_auc)
    assert control_single_diff <= 0.02, (
        f"Control AUROC {control_auc:.4f} differs from single {best_single_auc:.4f} "
        f"by {control_single_diff:.4f} > 0.02"
    )

    # 4. window_untied beats control by more than 0.05
    gain_over_control = untied_auc - control_auc
    assert gain_over_control > 0.05, f"Untied - Control {gain_over_control:.4f} not > 0.05"

    # 5. Shifted window check: window shifted back one position (t-K .. t-1, missing t)
    # Correct window is t-K+1..t. Shifted window is t-K..t-1 (missing offset 0 at t).
    fit_idx = batch.get_split_indices("fit")
    sel_idx = batch.get_split_indices("select")
    K = 4

    # Extract shifted window: positions t-K .. t-1
    X_shifted_fit = np.empty((len(fit_idx), K * batch.d), dtype=np.float32)
    for idx_num, i in enumerate(fit_idx):
        ti = batch.t[i]
        X_shifted_fit[idx_num] = batch.H[i, ti - K : ti, :].reshape(-1)

    X_shifted_sel = np.empty((len(sel_idx), K * batch.d), dtype=np.float32)
    for idx_num, i in enumerate(sel_idx):
        ti = batch.t[i]
        X_shifted_sel[idx_num] = batch.H[i, ti - K : ti, :].reshape(-1)

    shifted_probe, _, _, _, _, _, _, _, _, _ = fit_logistic_probe_cv(
        X_shifted_fit, batch.y[fit_idx], batch.cluster[fit_idx], seed=seed
    )
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_shifted_fit)
    prob_shifted = shifted_probe.predict_proba(sc.transform(X_shifted_sel))[:, 1]
    from sklearn.metrics import roc_auc_score
    shifted_auc = float(roc_auc_score(batch.y[sel_idx], prob_shifted))

    # Shifted window must lose to the correct window
    assert shifted_auc < untied_auc, (
        f"Shifted window AUROC {shifted_auc:.4f} did not lose to correct window AUROC {untied_auc:.4f}"
    )


def test_gate_k2_single_position_signal():
    """K2 single-position signal:

    Signal only at offset 2.
    Expect:
    - tau* == 2
    - window_untied within 0.02 of single (extra dims add no gain).
    """
    seed = 42
    batch = make_synthetic_batch(seed=seed, N=1600, d=16)
    y_sign = (2 * batch.y - 1).astype(np.float32)

    v = np.zeros(batch.d, dtype=np.float32)
    v[0] = 1.0

    # Signal injected ONLY at offset 2
    strength = 1.2
    sig = (strength * y_sign)[:, None] * v[None, :]
    batch.H[np.arange(batch.n_records), batch.t - 2] += sig

    sweep = run_probe_sweep(batch, seed=seed, tau_max=3, k_values=(4,))
    sel_scores = sweep.score_select()

    single_auc_2 = sweep.select_aurocs_by_tau[2]
    untied_auc = sel_scores["window_untied_K_4"]

    assert sweep.tau_star == 2, f"Expected tau* == 2, got {sweep.tau_star}"
    diff = abs(untied_auc - single_auc_2)
    assert diff <= 0.02, f"|Window ({untied_auc:.4f}) - Single(2) ({single_auc_2:.4f})| = {diff:.4f} > 0.02"


def test_gate_k3_extra_inputs_not_information():
    """K3 extra inputs are not information:

    Signal only at offset 0; extra window positions are pure noise.
    Expect:
    - control(K) and window_untied both within 0.02 of single.
    """
    seed = 42
    batch = make_synthetic_batch(seed=seed, N=1600, d=16)
    y_sign = (2 * batch.y - 1).astype(np.float32)

    v = np.zeros(batch.d, dtype=np.float32)
    v[0] = 1.0

    # Signal injected ONLY at offset 0
    strength = 1.2
    sig = (strength * y_sign)[:, None] * v[None, :]
    batch.H[np.arange(batch.n_records), batch.t - 0] += sig

    sweep = run_probe_sweep(batch, seed=seed, tau_max=3, k_values=(4,))
    sel_scores = sweep.score_select()

    single_auc_0 = sweep.select_aurocs_by_tau[0]
    untied_auc = sel_scores["window_untied_K_4"]
    control_auc = sel_scores["control_K_4"]

    assert sweep.tau_star == 0, f"Expected tau* == 0, got {sweep.tau_star}"

    diff_win = abs(untied_auc - single_auc_0)
    assert diff_win <= 0.02, f"|Window ({untied_auc:.4f}) - Single(0) ({single_auc_0:.4f})| = {diff_win:.4f} > 0.02"

    diff_ctrl = abs(control_auc - single_auc_0)
    assert diff_ctrl <= 0.02, f"|Control ({control_auc:.4f}) - Single(0) ({single_auc_0:.4f})| = {diff_ctrl:.4f} > 0.02"


def test_gate_k4_order_versus_averaging():
    """K4 order versus averaging:

    Part 1: The signal's direction flips sign with offset (+ at offset 0, - at 1, + at 2, - at 3).
            Expect window_untied well above window_tied (tied is near chance).
    Part 2: For a same-sign signal across all offsets, expect tied close to untied.
    """
    seed = 42

    # Part 1: Alternating sign along direction v
    batch_alt = make_synthetic_batch(seed=seed, N=1600, d=16)
    y_sign = (2 * batch_alt.y - 1).astype(np.float32)

    v = np.zeros(batch_alt.d, dtype=np.float32)
    v[0] = 1.0
    signs = [+1.0, -1.0, +1.0, -1.0]
    strength = 0.8
    for tau in range(4):
        sig = (signs[tau] * strength * y_sign)[:, None] * v[None, :]
        batch_alt.H[np.arange(batch_alt.n_records), batch_alt.t - tau] += sig

    sweep_alt = run_probe_sweep(batch_alt, seed=seed, tau_max=3, k_values=(4,))
    scores_alt = sweep_alt.score_select()

    untied_alt = scores_alt["window_untied_K_4"]
    tied_alt = scores_alt["window_tied_K_4"]

    assert untied_alt > 0.90, f"Untied AUROC {untied_alt:.4f} should be high"
    assert abs(tied_alt - 0.50) <= 0.05, f"Tied AUROC {tied_alt:.4f} should be near chance (~0.50)"
    assert (untied_alt - tied_alt) > 0.35, f"Untied ({untied_alt:.4f}) must be well above tied ({tied_alt:.4f})"

    # Part 2: Same-sign (+1 at all offsets)
    batch_same = make_synthetic_batch(seed=seed + 1, N=1600, d=16)
    y_sign_same = (2 * batch_same.y - 1).astype(np.float32)
    for tau in range(4):
        sig = (+1.0 * strength * y_sign_same)[:, None] * v[None, :]
        batch_same.H[np.arange(batch_same.n_records), batch_same.t - tau] += sig

    sweep_same = run_probe_sweep(batch_same, seed=seed, tau_max=3, k_values=(4,))
    scores_same = sweep_same.score_select()

    untied_same = scores_same["window_untied_K_4"]
    tied_same = scores_same["window_tied_K_4"]

    assert untied_same > 0.90, f"Untied same-sign AUROC {untied_same:.4f} should be high"
    assert tied_same > 0.90, f"Tied same-sign AUROC {tied_same:.4f} should be high"
    diff_same = abs(untied_same - tied_same)
    assert diff_same <= 0.02, f"Same-sign |Untied - Tied| = {diff_same:.4f} > 0.02"


def test_gate_k5_must_fail_leakage(tmp_path):
    """K5 must-fail, leakage:

    1. Shuffled labels give all AUROCs within 0.5 +/- 0.04 over 5 seeds.
    2. Changing select/test features does not change anything fitted on fit
       (assert fitted weights, scalers for single, untied, tied, control, and samedoc are byte-identical).
    3. Assert on actual cv_folds used by fit_logistic_probe_cv; assert that plain KFold fails with ValueError.
    4. Second score_test with same run_id raises TestLedgerError, including from a fresh process.
    """
    runs_dir = tmp_path / "runs"

    # 1. Shuffled labels over 5 seeds (evaluated on held-out split with N=3200)
    for s in range(5):
        batch_shuff = make_synthetic_batch(seed=100 + s, N=3200, d=16)
        rng = np.random.RandomState(200 + s)
        batch_shuff.y = rng.permutation(batch_shuff.y)
        sweep_shuff = run_probe_sweep(batch_shuff, seed=100 + s, tau_max=1, k_values=(2,))

        eval_idx = np.where(batch_shuff.split != "fit")[0]
        y_eval = batch_shuff.y[eval_idx]

        for name, probe in sweep_shuff.probes.items():
            if probe.probe_type == "single":
                X = extract_single(batch_shuff, probe.tau, eval_idx)
            elif probe.probe_type == "window_untied":
                X = extract_window_untied(batch_shuff, probe.K, eval_idx)
            elif probe.probe_type == "window_tied":
                X = extract_window_tied(batch_shuff, probe.K, eval_idx)
            elif probe.probe_type == "control":
                X = extract_control(batch_shuff, probe.K, probe.tau_star, sweep_shuff.donor_map, eval_idx)
            elif probe.probe_type == "control_samedoc":
                X = extract_control_samedoc(batch_shuff, probe.K, probe.tau_star, 100 + s, eval_idx)
            else:
                continue

            auc = probe.score_auroc(X, y_eval)
            assert abs(auc - 0.50) <= 0.04, (
                f"Seed {s}, probe {name}: AUROC {auc:.4f} outside [0.46, 0.54] with shuffled labels"
            )

    # 2. Invariance to select/test feature changes across single, untied, tied, control, samedoc
    batch_base = make_synthetic_batch(seed=42, N=1200, d=16)
    p_single_1 = train_single(batch_base, tau=0, seed=42)
    p_untied_1 = train_window(batch_base, K=4, tied=False, seed=42)
    p_tied_1 = train_window(batch_base, K=4, tied=True, seed=42)
    p_ctrl_1, dmap, _ = train_control(batch_base, K=4, tau_star=0, seed=42)
    p_samedoc_1 = train_control_samedoc(batch_base, K=4, tau_star=0, seed=42)

    # Modify ONLY select and test features in H
    batch_mod = make_synthetic_batch(seed=42, N=1200, d=16)
    sel_test_mask = batch_mod.split != "fit"
    batch_mod.H[sel_test_mask] = np.random.randn(*batch_mod.H[sel_test_mask].shape)

    p_single_2 = train_single(batch_mod, tau=0, seed=42)
    p_untied_2 = train_window(batch_mod, K=4, tied=False, seed=42)
    p_tied_2 = train_window(batch_mod, K=4, tied=True, seed=42)
    p_ctrl_2, _, _ = train_control(batch_mod, K=4, tau_star=0, donor_map=dmap, seed=42)
    p_samedoc_2 = train_control_samedoc(batch_mod, K=4, tau_star=0, seed=42)

    # Byte-identical assertions for single, untied, tied, control, samedoc
    for p1, p2 in [
        (p_single_1, p_single_2),
        (p_untied_1, p_untied_2),
        (p_tied_1, p_tied_2),
        (p_ctrl_1, p_ctrl_2),
        (p_samedoc_1, p_samedoc_2),
    ]:
        np.testing.assert_array_equal(p1.model.coef_, p2.model.coef_)
        np.testing.assert_array_equal(p1.model.intercept_, p2.model.intercept_)
        np.testing.assert_array_equal(p1.scaler.mean_, p2.scaler.mean_)
        np.testing.assert_array_equal(p1.scaler.scale_, p2.scaler.scale_)

    # 3. Assert on actual cv_folds used by fit_logistic_probe_cv
    fit_idx = batch_base.get_split_indices("fit")
    clust_fit = batch_base.cluster[fit_idx]
    for tr, val in p_single_1.cv_folds:
        tr_clusters = set(clust_fit[tr])
        val_clusters = set(clust_fit[val])
        assert tr_clusters.isdisjoint(val_clusters), "Cluster leakage in probe's actual cv_folds!"

    # Test that swapping in plain KFold (which leaks clusters) causes fit_logistic_probe_cv to raise
    kf = KFold(n_splits=5, shuffle=False)
    plain_folds = list(kf.split(extract_single(batch_base, 0, fit_idx)))
    with pytest.raises(ValueError, match="Cluster leakage detected"):
        fit_logistic_probe_cv(
            extract_single(batch_base, 0, fit_idx),
            batch_base.y[fit_idx],
            clust_fit,
            cv_folds=plain_folds,
        )

    # 4. On-disk ledger enforcement
    run_id = "test_run_ledger_check"
    sweep_ledger = run_probe_sweep(batch_base, seed=42, tau_max=1, k_values=(2,))

    res1 = score_test(run_id, sweeps={"default": sweep_ledger}, _test_only_runs_dir_override=runs_dir)
    assert (runs_dir / run_id / "TEST_READ").exists()
    assert (runs_dir / run_id / "test_metadata.json").exists()
    assert (runs_dir / run_id / "donor_audit.json").exists()

    with open(runs_dir / run_id / "TEST_READ", "r") as f:
        ledger_content = f.read()
    assert "TEST_READ completed" in ledger_content

    with pytest.raises(TestLedgerError):
        score_test(run_id, sweeps={"default": sweep_ledger}, _test_only_runs_dir_override=runs_dir)

    sweep_fresh = run_probe_sweep(batch_base, seed=42, tau_max=1, k_values=(2,))
    with pytest.raises(TestLedgerError):
        score_test(run_id, sweeps={"default": sweep_fresh}, _test_only_runs_dir_override=runs_dir)

    proc_cmd = [
        sys.executable,
        "-c",
        f"""
import sys
from tests.test_probes import make_synthetic_batch
from stsae.measure.probes import run_probe_sweep, score_test, TestLedgerError
batch = make_synthetic_batch(seed=42, N=800, d=16)
sweep = run_probe_sweep(batch, seed=42, tau_max=1, k_values=(2,))
try:
    score_test('{run_id}', sweeps={{'default': sweep}}, _test_only_runs_dir_override='{runs_dir}')
    sys.exit(1)
except TestLedgerError:
    sys.exit(0)
""",
    ]
    proc_res = subprocess.run(proc_cmd, capture_output=True, text=True)
    assert proc_res.returncode == 0, f"Fresh process failed to raise TestLedgerError: {proc_res.stderr}"


def test_gate_k6_must_fail_trailing_only():
    """K6 must-fail, trailing only:

    - Changing H at positions > t does not change any feature vector or score.
    - Assert control_samedoc never reads positions > t - K.
    """
    seed = 42
    batch1 = make_synthetic_batch(seed=seed, N=800, d=16)

    sweep1 = run_probe_sweep(batch1, seed=seed, tau_max=3, k_values=(2, 4))
    sel_scores1 = sweep1.score_select()

    # Create batch2: identical except random noise at ALL positions > t
    batch2 = make_synthetic_batch(seed=seed, N=800, d=16)
    rng = np.random.RandomState(999)
    for i in range(batch2.n_records):
        ti = batch2.t[i]
        if ti + 1 < WINDOW_T:
            batch2.H[i, ti + 1 :, :] = rng.randn(WINDOW_T - (ti + 1), batch2.d).astype(np.float32)

    # Feature matrices must be byte-identical
    for tau in range(4):
        f1 = extract_single(batch1, tau)
        f2 = extract_single(batch2, tau)
        np.testing.assert_array_equal(f1, f2)

    for K in (2, 4):
        u1 = extract_window_untied(batch1, K)
        u2 = extract_window_untied(batch2, K)
        np.testing.assert_array_equal(u1, u2)

        t1 = extract_window_tied(batch1, K)
        t2 = extract_window_tied(batch2, K)
        np.testing.assert_array_equal(t1, t2)

    sweep2 = run_probe_sweep(batch2, seed=seed, tau_max=3, k_values=(2, 4))
    sel_scores2 = sweep2.score_select()
    for k in sel_scores1:
        assert sel_scores1[k] == sel_scores2[k]

    # Real K6 samedoc gate: perturb H at every position in (t-K, 255] except t-tau*
    K_check = 4
    tau_star_check = 1
    seed_check = 42

    feats_unperturbed = extract_control_samedoc(
        batch1, K=K_check, tau_star=tau_star_check, seed=seed_check
    )

    batch_perturbed = make_synthetic_batch(seed=seed, N=800, d=16)
    for i in range(batch_perturbed.n_records):
        ti = batch_perturbed.t[i]
        target_pos = ti - tau_star_check
        # Perturb every position in (ti - K_check, 255] except target_pos
        for p in range(ti - K_check + 1, WINDOW_T):
            if p != target_pos:
                batch_perturbed.H[i, p, :] += 999.0

    feats_perturbed = extract_control_samedoc(
        batch_perturbed, K=K_check, tau_star=tau_star_check, seed=seed_check
    )
    np.testing.assert_array_equal(feats_unperturbed, feats_perturbed)


def test_gate_k7_control_audit():
    """K7 control audit:

    - Pair partners in DIFFERENT clusters (real #7 structure): assert donor is never in
      the record's cluster or its partner's cluster.
    - Donors honor quad_id and source_article_id.
    - Donor map is identical when labels y are randomly permuted.
    - Donor's t is used (not record's t).
    """
    seed = 42
    # Pair partners in DIFFERENT clusters
    batch = make_synthetic_batch(seed=seed, N=800, d=16, split_pair_clusters=True)

    donor_map1, audit1 = assign_matched_control_donors(batch, K=4, seed=seed)

    # Assert donor map is identical when labels y are randomly permuted
    batch_perm = make_synthetic_batch(seed=seed, N=800, d=16, split_pair_clusters=True)
    batch_perm.y = np.random.RandomState(1234).permutation(batch_perm.y)
    donor_map_perm, _ = assign_matched_control_donors(batch_perm, K=4, seed=seed)
    assert donor_map1 == donor_map_perm, "Donor assignment changed when labels were permuted!"

    # Check pair and cluster constraints
    pairs_seen = {}
    for i in range(batch.n_records):
        donor_idx = donor_map1[i]
        p_id = batch.pair[i]
        # Partner index in the pair
        partner_idx = i + 1 if (i % 2 == 0) else i - 1

        assert batch.split[donor_idx] == batch.split[i], "Donor split mismatch!"
        assert batch.cluster[donor_idx] != batch.cluster[i], "Donor in same cluster as record!"
        assert batch.cluster[donor_idx] != batch.cluster[partner_idx], "Donor in same cluster as partner!"
        assert batch.pair[donor_idx] != batch.pair[i], "Donor in same pair as record!"

        # Donors honor quad_id and source_article_id
        if batch.meta is not None:
            m_rec = batch.meta[i]
            m_partner = batch.meta[partner_idx]
            m_donor = batch.meta[donor_idx]
            assert m_donor.get("quad_id") != m_rec.get("quad_id"), "Donor shares quad_id with record!"
            assert m_donor.get("quad_id") != m_partner.get("quad_id"), "Donor shares quad_id with partner!"
            assert m_donor.get("source_article_id") != m_rec.get("source_article_id"), "Donor shares article with record!"
            assert m_donor.get("source_article_id") != m_partner.get("source_article_id"), "Donor shares article with partner!"

        # Both pair partners share the exact same donor
        if p_id in pairs_seen:
            assert pairs_seen[p_id] == donor_idx, f"Pair {p_id} members assigned different donors!"
        else:
            pairs_seen[p_id] = donor_idx

        # Donor's t is used in audit
        assert audit1[i]["donor_t"] == int(batch.t[donor_idx])
        assert audit1[i]["record_t"] == int(batch.t[i])

    # Extract control and verify features match donor's t
    ctrl_feats = extract_control(batch, K=4, tau_star=0, donor_map=donor_map1)
    d = batch.d
    for i in range(10):
        donor_idx = donor_map1[i]
        t_d = batch.t[donor_idx]
        expected_donor_slice = batch.H[donor_idx, t_d - 3 : t_d, :].reshape(-1)
        actual_donor_slice = ctrl_feats[i, d:]
        np.testing.assert_array_equal(actual_donor_slice, expected_donor_slice)


def test_gate_k8_determinism():
    """K8 determinism:

    - Two runs with the same seed are identical.
    - A different seed changes the donor draw but not the fit-only scaler.
    """
    batch1 = make_synthetic_batch(seed=42, N=800, d=16)
    batch2 = make_synthetic_batch(seed=42, N=800, d=16)

    sweep1 = run_probe_sweep(batch1, seed=42, tau_max=2, k_values=(2, 4))
    sweep2 = run_probe_sweep(batch2, seed=42, tau_max=2, k_values=(2, 4))

    scores1 = sweep1.score_select()
    scores2 = sweep2.score_select()
    assert scores1 == scores2
    assert sweep1.donor_map == sweep2.donor_map

    sweep3 = run_probe_sweep(batch1, seed=999, tau_max=2, k_values=(2, 4))
    assert sweep1.donor_map != sweep3.donor_map, "Different seed must change donor draw!"

    p1 = sweep1.probes["window_untied_K_4"]
    p3 = sweep3.probes["window_untied_K_4"]
    np.testing.assert_array_equal(p1.scaler.mean_, p3.scaler.mean_)
    np.testing.assert_array_equal(p1.scaler.scale_, p3.scaler.scale_)


def test_gate_b1_multi_sweep_and_order_validation(tmp_path):
    """B1: Multi-sweep test read, order consistency, and B3 metadata export."""
    runs_dir = tmp_path / "runs"
    batch = make_synthetic_batch(seed=42, N=800, d=16)

    # Two sweeps simulating different hooks e.g. hs8 and hs9
    sw_hs8 = run_probe_sweep(batch, seed=42, tau_max=3, k_values=(2, 4))
    sw_hs9 = run_probe_sweep(batch, seed=42, tau_max=3, k_values=(2, 4))

    # Single call to module-level score_test with both sweeps
    run_id = "test_run_multi_sweep"
    res = score_test(run_id=run_id, sweeps={"hs8": sw_hs8, "hs9": sw_hs9}, _test_only_runs_dir_override=runs_dir)

    # Check that B3 fields and extra probe diagnostics are present
    assert res["run_id"] == run_id
    assert "scores" in res and "hs8" in res["scores"] and "hs9" in res["scores"]
    assert "aurocs" in res and "hs8" in res["aurocs"] and "hs9" in res["aurocs"]
    assert "donor_map" in res
    assert "tau_star" in res and res["tau_star"]["hs8"] == sw_hs8.tau_star
    assert "chosen_C" in res
    assert "probe_type" in res
    assert "confirmatory" in res
    assert "converged" in res
    assert "n_iter" in res
    assert "single_class_fold_count" in res
    assert "c_at_edge" in res
    assert "record_key" in res
    assert "cluster" in res
    assert "pair" in res
    assert "y" in res
    assert "split" in res
    assert "sklearn_version" in res
    assert "numpy_version" in res
    assert "seed" in res

    # Verify SweepResult.test_aurocs works without hardcoding "default"
    assert sw_hs8.test_aurocs == res["aurocs"]["hs8"]
    assert sw_hs9.test_aurocs == res["aurocs"]["hs9"]

    # Verify SweepResult.score_test raises NotImplementedError pointing to module function
    with pytest.raises(NotImplementedError, match="SweepResult.score_test is prohibited"):
        sw_hs8.score_test("some_id")

    # Check files created on disk next to TEST_READ
    target_dir = runs_dir / run_id
    assert (target_dir / "TEST_READ").exists()
    assert (target_dir / "test_metadata.json").exists()
    assert (target_dir / "donor_audit.json").exists()

    # Gate: Swapped fit-row order across sweeps raises
    batch_swap = make_synthetic_batch(seed=42, N=800, d=16)
    fit_indices = batch_swap.get_split_indices("fit")
    batch_swap.record_key[fit_indices[0]], batch_swap.record_key[fit_indices[1]] = (
        batch_swap.record_key[fit_indices[1]],
        batch_swap.record_key[fit_indices[0]],
    )
    sw_swapped = run_probe_sweep(batch_swap, seed=42, tau_max=3, k_values=(2, 4))
    with pytest.raises(ValueError, match="Record key mismatch"):
        score_test("test_swap_fit", sweeps={"hs8": sw_hs8, "bad": sw_swapped}, _test_only_runs_dir_override=runs_dir)

    # Gate: Duplicate keys raise
    batch_dup = make_synthetic_batch(seed=42, N=800, d=16)
    batch_dup.record_key[1] = batch_dup.record_key[0]
    sw_dup = run_probe_sweep(batch_dup, seed=42, tau_max=3, k_values=(2, 4))
    with pytest.raises(ValueError, match="Duplicate record keys"):
        score_test("test_dup_keys", sweeps={"sw": sw_dup}, _test_only_runs_dir_override=runs_dir)

    # Gate: Auto rec_{i} fallback raises in score_test
    batch_auto = make_synthetic_batch(seed=42, N=800, d=16)
    batch_auto._has_caller_record_keys = False
    sw_auto = run_probe_sweep(batch_auto, seed=42, tau_max=3, k_values=(2, 4))
    with pytest.raises(ValueError, match="score_test requires caller-supplied record keys"):
        score_test("test_auto_keys", sweeps={"sw": sw_auto}, _test_only_runs_dir_override=runs_dir)

    # Gate: Differing seed raises
    sw_diff_seed = run_probe_sweep(batch, seed=999, tau_max=3, k_values=(2, 4))
    with pytest.raises(ValueError, match="Seed mismatch"):
        score_test("test_diff_seed", sweeps={"hs8": sw_hs8, "bad": sw_diff_seed}, _test_only_runs_dir_override=runs_dir)

    # Gate: Differing test donor map raises
    sw_diff_donor = run_probe_sweep(batch, seed=42, tau_max=3, k_values=(2, 4))
    test_idx = sw_diff_donor._full_batch_private.get_split_indices("test")
    sw_diff_donor.donor_map[test_idx[0]] = (sw_diff_donor.donor_map[test_idx[0]] + 1) % batch.n_records
    with pytest.raises(ValueError, match="Test donor_map mismatch"):
        score_test("test_diff_donor", sweeps={"hs8": sw_hs8, "bad": sw_diff_donor}, _test_only_runs_dir_override=runs_dir)

    # Gate: After an alignment-mismatch error no TEST_READ exists
    mismatch_run_id = "test_run_mismatch_no_ledger"
    with pytest.raises(ValueError, match="Record key mismatch"):
        score_test(mismatch_run_id, sweeps={"hs8": sw_hs8, "bad": sw_swapped}, _test_only_runs_dir_override=runs_dir)
    assert not (runs_dir / mismatch_run_id / "TEST_READ").exists()
    assert not (runs_dir / mismatch_run_id).exists()


def test_gate_b2_ledger_hardening(tmp_path):
    """B2: Ledger hardening against results/ directory and invalid run_ids."""
    runs_dir = tmp_path / "runs"
    batch = make_synthetic_batch(seed=42, N=800, d=16)
    sw = run_probe_sweep(batch, seed=42, tau_max=1, k_values=(2,))

    # Refuse path traversal or leading dot
    with pytest.raises(ValueError, match="leading dot"):
        score_test(".hidden_run", sweeps={"sw": sw}, _test_only_runs_dir_override=runs_dir)

    with pytest.raises(ValueError, match="path traversal"):
        score_test("run..path", sweeps={"sw": sw}, _test_only_runs_dir_override=runs_dir)

    with pytest.raises(ValueError, match="only characters"):
        score_test("bad/run/slash", sweeps={"sw": sw}, _test_only_runs_dir_override=runs_dir)

    # Explicit gate: run_id ../results/x raises
    with pytest.raises(ValueError):
        score_test("../results/x", sweeps={"sw": sw}, _test_only_runs_dir_override=runs_dir)

    # find_repo_root raises RuntimeError if no pyproject.toml found
    with pytest.raises(RuntimeError, match="Repository root could not be located"):
        find_repo_root(Path("/tmp"))

    # Refuse any path under results/
    repo_root = find_repo_root()
    results_target = repo_root / "results" / "ledger_attempt"
    with pytest.raises(ValueError, match="cannot be located under results/"):
        score_test("test_in_results", sweeps={"sw": sw}, runs_dir=results_target)

    # Gate: runs_dir=<repo>/RESULTS/x raises (case-insensitive check)
    results_target_upper = repo_root / "RESULTS" / "ledger_attempt"
    with pytest.raises(ValueError, match="cannot be located under results/"):
        score_test("test_in_results_upper", sweeps={"sw": sw}, runs_dir=results_target_upper)

    # Gate: any absolute path outside runs/ raises
    with pytest.raises(ValueError, match="must lie under"):
        score_test("test_outside_runs", sweeps={"sw": sw}, runs_dir=Path("/var/tmp/not_runs"))

    # Also refuse if passed via _test_only_runs_dir_override under results
    with pytest.raises(ValueError, match="cannot be located under results/"):
        score_test("test_in_results_override", sweeps={"sw": sw}, _test_only_runs_dir_override=results_target)

    # Assert no file was ever written under results/
    assert not (repo_root / "results" / "x").exists()
    assert not (repo_root / "results" / "ledger_attempt").exists()
    assert not (repo_root / "results" / "test_in_results").exists()


def test_gate_b4_pinned_tau_star(tmp_path):
    """B4: Confirmatory tau* search is strictly over 0..3 even when tau_max=7,

    and tau_max=0 or 1 gives identical tau* and control to tau_max=3.
    """
    runs_dir = tmp_path / "runs"
    seed = 42
    batch = make_synthetic_batch(seed=seed, N=1600, d=16)
    y_sign = (2 * batch.y - 1).astype(np.float32)

    v = np.zeros(batch.d, dtype=np.float32)
    v[0] = 1.0

    # Inject strong signal at offset 1 (in 0..3)
    batch.H[np.arange(batch.n_records), batch.t - 1] += (0.8 * y_sign)[:, None] * v[None, :]
    # Inject even stronger signal at offset 5 (outside 0..3)
    batch.H[np.arange(batch.n_records), batch.t - 5] += (1.5 * y_sign)[:, None] * v[None, :]

    sweep_tau0 = run_probe_sweep(batch, seed=seed, tau_max=0, k_values=(4,))
    sweep_tau1 = run_probe_sweep(batch, seed=seed, tau_max=1, k_values=(4,))
    sweep_tau3 = run_probe_sweep(batch, seed=seed, tau_max=3, k_values=(4,))
    sweep_tau7 = run_probe_sweep(batch, seed=seed, tau_max=7, k_values=(4,))

    # Gate: tau_max=1 and tau_max=0 give the same tau* and the same control as tau_max=3
    assert sweep_tau0.tau_star == sweep_tau3.tau_star == 1
    assert sweep_tau1.tau_star == sweep_tau3.tau_star == 1
    np.testing.assert_array_equal(
        sweep_tau0.probes["control_K_4"].model.coef_,
        sweep_tau3.probes["control_K_4"].model.coef_,
    )
    np.testing.assert_array_equal(
        sweep_tau1.probes["control_K_4"].model.coef_,
        sweep_tau3.probes["control_K_4"].model.coef_,
    )

    # Even though offset 5 has stronger signal, confirmatory tau* MUST be pinned to 0..3
    assert sweep_tau7.tau_star == 1, f"Expected tau* == 1 pinned to 0..3, got {sweep_tau7.tau_star}"
    np.testing.assert_array_equal(
        sweep_tau3.probes["control_K_4"].model.coef_,
        sweep_tau7.probes["control_K_4"].model.coef_,
    )

    # Gate: B3 descriptive singles with tau > 3 carry probe_type="single_descriptive" and confirmatory=False
    for tau in range(4):
        p = sweep_tau7.probes[f"single_tau_{tau}"]
        assert p.probe_type == "single"
        assert p.confirmatory is True

    for tau in range(4, 8):
        p = sweep_tau7.probes[f"single_tau_{tau}"]
        assert p.probe_type == "single_descriptive"
        assert p.confirmatory is False

    res_tau7 = score_test("test_run_tau7_metadata", sweeps={"tau7": sweep_tau7}, _test_only_runs_dir_override=runs_dir)
    for tau in range(4):
        assert res_tau7["confirmatory"]["tau7"][f"single_tau_{tau}"] is True
        assert res_tau7["probe_type"]["tau7"][f"single_tau_{tau}"] == "single"
    for tau in range(4, 8):
        assert res_tau7["confirmatory"]["tau7"][f"single_tau_{tau}"] is False
        assert res_tau7["probe_type"]["tau7"][f"single_tau_{tau}"] == "single_descriptive"


def test_bounds_and_small_fixes():
    """Verify bounds, validation raises, and encapsulation:

    - RecordBatch asserts t >= 16.
    - RecordBatch asserts y in {0, 1}.
    - RecordBatch rejects unknown meta keys (near-miss 'quad' or 'article_id').
    - control_samedoc raises if candidate positions < K - 1 (no silent fallback).
    - FittedProbe exposes n_iter and converged flag.
    - SweepResult.batch quarantines test records.
    - Direct probe.score_auroc on test data raises TestLedgerError.
    """
    batch = make_synthetic_batch(seed=42, N=800, d=16)

    # 1. Assert t >= 16
    with pytest.raises(ValueError, match="must be within"):
        bad_t = batch.t.copy()
        bad_t[0] = 15
        RecordBatch(
            H=batch.H,
            t=bad_t,
            y=batch.y,
            split=batch.split,
            cluster=batch.cluster,
            pair=batch.pair,
        )

    # 2. Assert y strictly {0, 1}
    with pytest.raises(ValueError, match="Labels y must contain exactly"):
        bad_y = batch.y.copy()
        bad_y[0] = 2
        RecordBatch(
            H=batch.H,
            t=batch.t,
            y=bad_y,
            split=batch.split,
            cluster=batch.cluster,
            pair=batch.pair,
        )

    with pytest.raises(ValueError, match="Labels y must contain exactly"):
        bad_y_single = np.zeros(batch.n_records, dtype=np.int64)
        RecordBatch(
            H=batch.H,
            t=batch.t,
            y=bad_y_single,
            split=batch.split,
            cluster=batch.cluster,
            pair=batch.pair,
        )

    # 3. Reject unknown near-miss meta keys
    with pytest.raises(ValueError, match="unknown key"):
        bad_meta = [{"quad": 12} for _ in range(batch.n_records)]
        RecordBatch(
            H=batch.H,
            t=batch.t,
            y=batch.y,
            split=batch.split,
            cluster=batch.cluster,
            pair=batch.pair,
            meta=bad_meta,
        )

    with pytest.raises(ValueError, match="unknown key"):
        bad_meta = [{"article_id": "art_1"} for _ in range(batch.n_records)]
        RecordBatch(
            H=batch.H,
            t=batch.t,
            y=batch.y,
            split=batch.split,
            cluster=batch.cluster,
            pair=batch.pair,
            meta=bad_meta,
        )

    # Require both quad_id and source_article_id on every record, or none on any
    with pytest.raises(ValueError, match="meta has partial keys"):
        bad_meta_partial = [{"quad_id": 1} for _ in range(batch.n_records)]
        RecordBatch(
            H=batch.H,
            t=batch.t,
            y=batch.y,
            split=batch.split,
            cluster=batch.cluster,
            pair=batch.pair,
            meta=bad_meta_partial,
        )

    with pytest.raises(ValueError, match="Inconsistent metadata"):
        bad_meta_mixed = [
            {"quad_id": 1, "source_article_id": "a1"} for _ in range(batch.n_records)
        ]
        bad_meta_mixed[0] = {}
        RecordBatch(
            H=batch.H,
            t=batch.t,
            y=batch.y,
            split=batch.split,
            cluster=batch.cluster,
            pair=batch.pair,
            meta=bad_meta_mixed,
        )

    # Empty meta on all records passes
    empty_meta = [{} for _ in range(batch.n_records)]
    batch_empty_meta = RecordBatch(
        H=batch.H,
        t=batch.t,
        y=batch.y,
        split=batch.split,
        cluster=batch.cluster,
        pair=batch.pair,
        meta=empty_meta,
    )
    assert batch_empty_meta.meta is not None

    # 4. control_samedoc raises when candidate positions < K - 1
    # Exclude all positions <= t - K
    bad_exclude = [set(range(batch.t[i] - 4 + 1)) for i in range(batch.n_records)]
    batch_excess_exclude = RecordBatch(
        H=batch.H,
        t=batch.t,
        y=batch.y,
        split=batch.split,
        cluster=batch.cluster,
        pair=batch.pair,
        exclude=bad_exclude,
    )
    with pytest.raises(ValueError, match="valid candidate positions"):
        extract_control_samedoc(batch_excess_exclude, K=4, tau_star=0, seed=42)

    # 5. Convergence / n_iter exposure
    probe = train_single(batch, tau=0, seed=42)
    assert hasattr(probe, "n_iter") and isinstance(probe.n_iter, int)
    assert hasattr(probe, "converged") and isinstance(probe.converged, bool)
    assert hasattr(probe, "single_class_fold_count") and isinstance(probe.single_class_fold_count, int)

    # 6. SweepResult.batch quarantines test data
    sweep = run_probe_sweep(batch, seed=42, tau_max=1, k_values=(2,))
    assert len(sweep.batch.get_split_indices("test")) == 0, "Test records leaked into sweep.batch!"
    assert set(sweep.batch.split) == {"fit", "select"}

    # 7. Direct score_auroc on test split raises TestLedgerError
    with pytest.raises(TestLedgerError, match="Direct test split scoring"):
        probe.score_auroc(extract_single(batch, 0), batch.y, split="test")

    # 8. Standalone train_control with no donor_map uses same max-K donor draw as sweep
    sweep_def = run_probe_sweep(batch, seed=42, tau_max=0)
    _, standalone_dmap, _ = train_control(batch, K=4, tau_star=0, seed=42)
    assert standalone_dmap == sweep_def.donor_map


def test_extract_window_direct_indexing():
    """Direct index tests for extract_window_untied and extract_window_tied against known positions."""
    N = 100
    T = WINDOW_T
    d = 4
    batch = make_synthetic_batch(seed=42, N=N, d=d)

    # Set H to known values where token at pos has value pos across all dimensions
    for i in range(N):
        for pos in range(T):
            batch.H[i, pos, :] = float(pos)

    K = 4
    untied = extract_window_untied(batch, K=K)
    tied = extract_window_tied(batch, K=K)

    for i in range(N):
        ti = batch.t[i]
        # Untied should be chronological: ti - 3, ti - 2, ti - 1, ti
        expected_untied = np.concatenate([
            np.full(d, float(ti - 3)),
            np.full(d, float(ti - 2)),
            np.full(d, float(ti - 1)),
            np.full(d, float(ti)),
        ])
        np.testing.assert_array_equal(untied[i], expected_untied)

        # Tied should be mean of ti - 3 .. ti: (4*ti - 6)/4 = ti - 1.5
        expected_tied = np.full(d, float(ti - 1.5))
        np.testing.assert_allclose(tied[i], expected_tied)


def test_gate_cross_sweep_alignment_mismatch_t(tmp_path):
    """Alignment check must assert identical t across sweeps and fail before writing TEST_READ."""
    runs_dir = tmp_path / "runs"
    batch1 = make_synthetic_batch(seed=42, N=800, d=16)
    batch2 = make_synthetic_batch(seed=42, N=800, d=16)

    # Modify ONLY t in batch2 at index 0
    batch2.t[0] += 1

    # Verify other arrays are identical
    np.testing.assert_array_equal(batch1.record_key, batch2.record_key)
    np.testing.assert_array_equal(batch1.split, batch2.split)
    np.testing.assert_array_equal(batch1.cluster, batch2.cluster)
    np.testing.assert_array_equal(batch1.pair, batch2.pair)
    np.testing.assert_array_equal(batch1.y, batch2.y)

    sw1 = run_probe_sweep(batch1, seed=42, tau_max=1, k_values=(2,))
    sw2 = run_probe_sweep(batch2, seed=42, tau_max=1, k_values=(2,))

    run_id = "test_run_t_mismatch"
    with pytest.raises(ValueError, match="Position t mismatch"):
        score_test(run_id, sweeps={"sw1": sw1, "sw2": sw2}, _test_only_runs_dir_override=runs_dir)

    # Assert no TEST_READ or run directory is written
    assert not (runs_dir / run_id / "TEST_READ").exists()
    assert not (runs_dir / run_id).exists()


def test_score_select_with_descriptive_singles():
    """score_select must accept single_descriptive probes (tau_max > 3) and preserve confirmatory=False."""
    batch = make_synthetic_batch(seed=42, N=800, d=16)
    sweep = run_probe_sweep(batch, seed=42, tau_max=5, k_values=(2, 4))

    # score_select runs cleanly without raising ValueError("Unknown probe type")
    scores = sweep.score_select()

    for tau in range(4):
        pname = f"single_tau_{tau}"
        assert pname in scores
        assert isinstance(scores[pname], float)
        assert sweep.probes[pname].probe_type == "single"
        assert sweep.probes[pname].confirmatory is True

    for tau in (4, 5):
        pname = f"single_tau_{tau}"
        assert pname in scores
        assert isinstance(scores[pname], float)
        assert sweep.probes[pname].probe_type == "single_descriptive"
        assert sweep.probes[pname].confirmatory is False


def test_score_test_saves_select_aurocs_and_second_call_raises(tmp_path):
    """score_test must save select_aurocs_by_tau and select_aurocs in test_metadata.json; second call raises."""
    runs_dir = tmp_path / "runs"
    batch = make_synthetic_batch(seed=42, N=800, d=16)
    sw = run_probe_sweep(batch, seed=42, tau_max=3, k_values=(2, 4))
    run_id = "test_select_aurocs_saved"

    score_test(run_id, sweeps={"L8": sw}, _test_only_runs_dir_override=runs_dir)

    meta_file = runs_dir / run_id / "test_metadata.json"
    assert meta_file.exists()
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert "select_aurocs_by_tau" in meta
    assert "select_aurocs" in meta
    assert "L8" in meta["select_aurocs_by_tau"]
    assert "L8" in meta["select_aurocs"]

    # Check that tau 0..3 are present in select_aurocs_by_tau
    for tau in ("0", "1", "2", "3"):
        assert tau in meta["select_aurocs_by_tau"]["L8"]
        assert isinstance(meta["select_aurocs_by_tau"]["L8"][tau], float)

    # Check select_aurocs contains probes
    assert "single_tau_0" in meta["select_aurocs"]["L8"]
    assert "window_untied_K_4" in meta["select_aurocs"]["L8"]

    # Assert a second score_test on the same run_id still raises TestLedgerError
    with pytest.raises(TestLedgerError, match="Test split already read"):
        score_test(run_id, sweeps={"L8": sw}, _test_only_runs_dir_override=runs_dir)

