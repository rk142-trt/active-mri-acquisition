"""Tests for study.figures on synthetic runs; no torch or GPU is required."""
import csv
import sys

import pytest

from study import analysis, figures

from .test_analysis import _tree, _write_run


def _val_runs(root):
    """val_sub10 evaluations: S15 seed 1 after 25,060 and 50,050 steps and at the end, and two random runs."""
    for k in (1, 2):
        _write_run(root, "val_random{}_s15".format(k), 0.50)
    _write_run(root, "S15_seed1_snapshot_0025060_s15", 0.502)
    _write_run(root, "S15_seed1_snapshot_0050050_s15", 0.505)
    _write_run(root, "S15_seed1_final_s15", 0.508)


def _run(monkeypatch, tmp_path, *extra):
    argv = ["figures", "--root", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), "--n_boot", "100"]
    monkeypatch.setattr(sys, "argv", argv + list(extra))
    figures.main()
    with open(str(tmp_path / "out" / "values.csv")) as f:
        return list(csv.DictReader(f))


def test_figures_and_their_values_are_written(tmp_path, monkeypatch):
    _tree(tmp_path / "raw")
    _val_runs(tmp_path / "raw")
    rows = _run(monkeypatch, tmp_path, "--val_random", str(tmp_path / "raw" / "val_random*_{setting}"))
    for name in ("gain_by_setting", "worst_case_regret", "learning_curves"):
        assert (tmp_path / "out" / (name + ".pdf")).read_bytes().startswith(b"%PDF")
    value = {(r["figure"], r["condition_or_run"], r["setting"], r["steps"]): float(r["estimate"]) for r in rows}
    assert len(rows) == 9 + 3 + 3  # three conditions at three settings, three regrets, three curve points
    assert value[("gain_by_setting", "M", "s15", "")] == pytest.approx(0.008)
    # By hand: the specialists' gains are 0.010 (S15 at s15) and 0.002 (S35 at s35). M gains 0.008 and 0.002
    # there, so its regrets are 0.002 and 0; S15 loses 0.001 at s35 and S35 loses 0.006 at s15.
    assert value[("worst_case_regret", "M", "", "")] == pytest.approx(0.002)
    assert value[("worst_case_regret", "S15", "", "")] == pytest.approx(0.001)
    assert value[("worst_case_regret", "S35", "", "")] == pytest.approx(0.006)
    curve = {k[3]: v for k, v in value.items() if k[0] == "learning_curves"}
    assert curve == pytest.approx({"25060": 0.002, "50050": 0.005, "200000": 0.008})
    # The test-split evaluation of the 100k snapshot (test_ prefix) is not mistaken for a curve point.
    assert not any(r["steps"] == "100030" for r in rows)


def test_figure_values_equal_the_analysis_table(tmp_path, monkeypatch):
    _tree(tmp_path / "raw")
    rows = _run(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["analysis", "--root", str(tmp_path / "raw"),
                                      "--out", str(tmp_path / "tables"), "--n_boot", "100"])
    analysis.main()
    with open(str(tmp_path / "tables" / "hypotheses.csv")) as f:
        table = {r["name"]: r for r in csv.DictReader(f)}
    for r in rows:
        if r["figure"] == "gain_by_setting":
            ref = table["gain {} at {}".format(r["condition_or_run"], r["setting"])]
            for mine, theirs in ((r["estimate"], ref["estimate"]), (r["ci_low"], ref["ci_low"]),
                                 (r["ci_high"], ref["ci_high"])):
                assert float(mine) == pytest.approx(float(theirs), rel=1e-9, abs=1e-12)


def test_learning_curves_need_val_random(tmp_path, monkeypatch, capsys):
    _tree(tmp_path / "raw")
    _val_runs(tmp_path / "raw")
    rows = _run(monkeypatch, tmp_path)
    assert not (tmp_path / "out" / "learning_curves.pdf").exists()
    assert {r["figure"] for r in rows} == {"gain_by_setting", "worst_case_regret"}
    # Random runs exist for s15 only, so a curve evaluated at another setting is left out and said so.
    _write_run(tmp_path / "raw", "S35_seed1_final_s35", 0.503)
    _run(monkeypatch, tmp_path, "--val_random", str(tmp_path / "raw" / "val_random*_{setting}"))
    assert "no val_sub10 random run for s35" in capsys.readouterr().out


def test_conditions_option_never_reads_the_excluded_condition(tmp_path, monkeypatch):
    _tree(tmp_path / "raw")
    (tmp_path / "raw" / "test_M_seed1_final_s15" / "scores.npz").write_bytes(b"corrupt")
    rows = _run(monkeypatch, tmp_path, "--conditions", "S15", "S35")
    assert {r["condition_or_run"] for r in rows if r["figure"] == "worst_case_regret"} == {"S15", "S35"}
    with pytest.raises(Exception):  # control: with M included the corrupt file is hit
        _run(monkeypatch, tmp_path)
