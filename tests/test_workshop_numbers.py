"""report/stage1.tex reads every result from analysis/workshop_numbers.py, never from typed text.

known answer: the formatted values equal the saved artifact values (hand-computed rounding), and every \\val{key} in stage1.tex is defined by the generator.
must fail: a macro the generator does not define is reported (the key set check) and a missing input file is an error, not an empty value.
"""
import csv, json, re, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.workshop_numbers import build, f3, s3, ci


def _write(tmp_path):
    ov = {"n_records": 1000, "n_documents": 500, "B": 10000,
          **{f"auroc_{k}": {"point": p, "ci_lo": p - 0.02, "ci_hi": p + 0.02} for k, p in (("single", 0.765), ("shared", 0.8248), ("separate", 0.8071))},
          **{k: {"point": p, "ci_lo": p - 0.01, "ci_hi": p + 0.01} for k, p in (("shared_minus_separate", 0.0177), ("shared_minus_single", 0.0597), ("separate_minus_single", 0.042))}}
    (tmp_path / "paired.json").write_text(json.dumps({"tau_star": 3, "overall": ov, "strata": {}}))
    with (tmp_path / "cells.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planting", "target_gap", "directions", "repeats", "oracle_select_gap", "G", "shared_minus_separate"])
        w.writerow(["avg", "0.03", 12, 48, "", "0.0007", "-0.0013"])
        w.writerow(["one position", "0.0", 8, 32, "0.0", "-0.0306", "-0.0351"])
    arch = {"pipe": "B", "beh": "structural", "n": 1000, "tau*": {"L8": 3}, "G_mine": 0.0181, "G_CI_mine": [0.004, 0.032], "S_mine": -0.0164, "S_CI_mine": [-0.0244, -0.0081],
            "L8_test_auroc_selected": {"single_tau_3": 0.7786, "window_untied_K_4": 0.7966, "window_tied_K_4": 0.813}}
    (tmp_path / "arch.txt").write_text(json.dumps(arch) + "\n")
    return tmp_path / "paired.json", tmp_path / "cells.csv", tmp_path / "arch.txt"


def test_values_are_the_artifact_values_rounded(tmp_path):
    v = build(*_write(tmp_path))
    assert v["fresh-shared"] == "0.825" and v["fresh-shsep"] == "+0.018" and v["fresh-B"] == "10{,}000"
    assert v["arch-dd-shsep"] == "+0.016"                    # S = separate minus shared, so the contrast flips sign
    assert v["arch-dd-shsep-ci"] == "[+0.008, +0.024]"
    assert v["cal-avg-0p03-oracle"] == "n/a" and v["cal-avg-0p03-shsep"] == "\\ensuremath{-}0.001" and v["cal-one-0-dirs"] == "8"


def test_formatters():
    assert f3(0.8248) == "0.825" and s3(-0.0004) == "\\ensuremath{-}0.000" and ci(-0.007, 0.028) == "[\\ensuremath{-}0.007, +0.028]"


def test_missing_input_is_an_error(tmp_path):
    p, c, a = _write(tmp_path)
    with pytest.raises(FileNotFoundError):
        build(tmp_path / "nope.json", c, a)


def test_every_macro_in_the_section_is_defined():
    nums = ROOT / "report" / "stage1_numbers.tex"
    if not nums.exists():
        pytest.skip("report/stage1_numbers.tex not generated")
    used = set(re.findall(r"\\val\{([^}]+)\}", "\n".join(l for l in (ROOT / "report" / "stage1.tex").read_text().splitlines() if not l.lstrip().startswith("%"))))
    have = set(re.findall(r"csname val@([^\\]+)\\endcsname", nums.read_text()))
    assert not used - have, sorted(used - have)


def test_token_order_and_context_values_match_the_csvs():
    from analysis.workshop_numbers import context_correction, token_order
    assert token_order(ROOT)["epi-rho"] == "0.129"                                  # mean of the 5 rows
    v = context_correction(ROOT)
    assert v["ctx-std-same-1"] == "+0.916" and v["ctx-dd-same-1"] == "+0.819"       # percent, as in the #15 record
    assert v["ctx-std-pd-1"] == "\\ensuremath{-}0.728" and v["ctx-dd-n-8"] == "128"


def test_context_prose_claims_must_fail_on_other_data(tmp_path):
    from analysis.workshop_numbers import context_correction
    out = tmp_path / "results" / "stage1"; out.mkdir(parents=True)
    text = (ROOT / "results/stage1/context_correction.csv").read_text()
    out.joinpath("context_correction.csv").write_text(text.replace(",pairs - diagonal_top,1,5849,-", ",pairs - diagonal_top,1,5849,"))
    with pytest.raises(AssertionError):
        context_correction(tmp_path)
