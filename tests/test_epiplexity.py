"""Epiplexity metric (#16): known answers on hand-computable curves, and must-fail cases for every refusal the text promises.

known answer: a linear loss curve has an exact trapezoid area; the t-interval over five rho values is checked by hand; the decision table and
the insensitivity rule are checked on constructed inputs.
must fail: a resumed run, a log that is not one line per step, and a pair with different steps, tokens or lr are all refused.
"""
import json

import numpy as np
import pytest

from stsae.measure import epiplexity as ep

N = 100


def _log(tmp_path, name, mse, lr=None, tokens_per_step=10, resumed=False, skip=(), order="natural", seed=0, perm=None, cond="t", tokens=1000):
    lines = [f"node=n cond={cond} order={order} seed={seed} perm_seed={seed if perm is None else perm} kw=8 acts=a tokens={tokens} ckpt=c"]
    lines += ["resumed from ckpt at step 5"] if resumed else []
    for i in range(1, len(mse) + 1):
        if i in skip:
            continue
        lines.append(json.dumps({"step": i, "tokens": i * tokens_per_step, "lr": 1.0 if lr is None else lr[i - 1], "mse": float(mse[i - 1])}))
    p = tmp_path / name
    p.write_text("\n".join(lines))
    return p


def _linear(offset, slope):
    return offset + slope * (N - np.arange(1, N + 1))        # decays to `offset` at the last step


def test_area_known_answer_and_secondary_statistics(tmp_path) -> None:
    nat, shuf = ep.read_log(_log(tmp_path, "n", _linear(1.0, 1.5))), ep.read_log(_log(tmp_path, "s", _linear(1.1, 1.0)))
    s = ep.pair_stats(nat, shuf)
    a_shuf = 10 * (N - 1) ** 2 / 2                            # integral of (N-i) di over i=1..N at 10 tokens per step
    assert s["area_shuffled"] == pytest.approx(a_shuf) and s["area_natural"] == pytest.approx(1.5 * a_shuf)
    assert s["rho"] == pytest.approx(0.5) and s["delta_e"] == pytest.approx(0.5 * a_shuf)
    assert s["final_gap"] == pytest.approx(1 - 1.0 / 1.1)
    assert nat["warmup_end"] == 0                              # constant lr: first step is already at the peak


def test_s1_starts_where_the_logged_lr_peaks(tmp_path) -> None:
    """known answer: natural has extra loss only inside warmup, so S1 (area from the end of warmup) is exactly 0 while rho is not."""
    lr = np.minimum(np.arange(N) / 5, 1.0)                    # rises over 5 steps, peak (first max) at index 5
    bump = np.zeros(N); bump[:5] = 2.0
    nat = ep.read_log(_log(tmp_path, "n", _linear(1.0, 1.0) + bump, lr=lr))
    shuf = ep.read_log(_log(tmp_path, "s", _linear(1.0, 1.0), lr=lr, order="shuffled"))
    assert nat["warmup_end"] == 5
    s = ep.pair_stats(nat, shuf)
    assert s["rho_post_warmup"] == 0 and s["final_gap"] == 0
    assert s["rho"] == pytest.approx(2.0 * 45 / (10 * (N - 1) ** 2 / 2))      # bump 2 on steps 1..5 over 10-token steps: trapezoid 45*2


def test_pairing_is_checked_from_the_headers(tmp_path) -> None:
    mse = _linear(1.0, 1.0)
    nat0, shuf0 = (ep.read_log(_log(tmp_path, f"a{i}", mse, order=o)) for i, o in enumerate(("natural", "shuffled")))
    ep.check_pair(nat0, shuf0, "order")                                                    # fine
    for bad in (dict(seed=1), dict(cond="other"), dict(tokens=999), dict(perm=100)):      # each header field that must match
        with pytest.raises(ValueError, match="not a 'order' pair"):
            ep.check_pair(nat0, ep.read_log(_log(tmp_path, "b", mse, order="shuffled", **bad)), "order")
    with pytest.raises(ValueError, match="not a 'order' pair"):
        ep.check_pair(shuf0, nat0, "order")                                               # wrong direction
    ep.check_pair(shuf0, ep.read_log(_log(tmp_path, "c", mse, order="shuffled", perm=100)), "perm")      # C3a
    ep.check_pair(nat0, ep.read_log(_log(tmp_path, "d", mse, order="natural", seed=3)), "seed")         # C3b
    with pytest.raises(ValueError, match="no header"):
        (tmp_path / "e").write_text('{"step": 1}'); ep.read_log(tmp_path / "e")


def test_identical_curves_give_rho_zero() -> None:
    mse = _linear(1.0, 1.0)
    r = ep.pair_stats({"steps": np.arange(1, N + 1), "tokens": np.arange(1, N + 1) * 10.0, "lr": np.ones(N), "mse": mse, "warmup_end": 5},
                      {"steps": np.arange(1, N + 1), "tokens": np.arange(1, N + 1) * 10.0, "lr": np.ones(N), "mse": mse.copy(), "warmup_end": 5})
    assert r["rho"] == 0 and r["final_gap"] == 0


def test_t_interval_known_answer() -> None:
    m, lo, hi = ep.t_interval([0.1, 0.2, 0.3, 0.4, 0.5])
    half = 2.776 * np.std([0.1, 0.2, 0.3, 0.4, 0.5], ddof=1) / np.sqrt(5)
    assert (m, lo, hi) == pytest.approx((0.3, 0.3 - half, 0.3 + half)) and half == pytest.approx(0.19628, abs=1e-4)


def test_decision_table() -> None:
    assert ep.decide(0.15, 0.11, 0.19) == "go"
    assert ep.decide(0.15, -0.01, 0.31) == "borderline"      # rho >= 0.10 but the CI includes 0
    assert ep.decide(0.02, -0.01, 0.04) == "no-go"
    assert ep.decide(0.07, 0.04, 0.10) == "borderline"


def _rows(rho, s1, s2):
    return [{"rho": rho, "rho_post_warmup": s1, "final_gap": s2}] * 3


def test_insensitivity_rule_cases() -> None:
    assert ep.calibration_verdict({0.5: _rows(0.02, 0.02, 0.01), 1.0: _rows(0.02, 0.02, 0.02)})["verdict"] == "inconclusive: frozen rho decides"
    assert ep.calibration_verdict({1.0: _rows(0.3, 0.3, 0.08)})["verdict"] == "sensitive: frozen rho decides"
    assert ep.calibration_verdict({1.0: _rows(0.04, 0.30, 0.08)})["verdict"] == "insensitive: S1 decides"
    assert ep.calibration_verdict({1.0: _rows(0.04, 0.05, 0.08)})["verdict"] == "uninformative"


def test_resumed_run_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="resumed"):
        ep.read_log(_log(tmp_path, "r", _linear(1, 1), resumed=True))


def test_log_every_not_one_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="consecutive"):
        ep.read_log(_log(tmp_path, "g", _linear(1, 1), skip=(10, 11)))


def test_mismatched_budget_is_refused(tmp_path) -> None:
    base = ep.read_log(_log(tmp_path, "a", _linear(1, 1)))
    for name, kw, msg in (("t", dict(tokens_per_step=11), "token"), ("l", dict(lr=np.linspace(1, 0, N)), "lr")):
        with pytest.raises(ValueError, match=msg):
            ep.pair_stats(base, ep.read_log(_log(tmp_path, name, _linear(1, 1), **kw)))
    with pytest.raises(ValueError, match="step counts"):
        ep.pair_stats(base, ep.read_log(_log(tmp_path, "short", _linear(1, 1)[:-1])))
