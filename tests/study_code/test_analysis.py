"""Tests for study.analysis done on synthetic runs. No torch or GPU is required."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

from study import analysis


def _gm():
    """Per-seed mean gains with round numbers, so every statistic can also be checked by hand."""
    def two(x):
        return np.array(x, dtype=float)

    return {
        "S15": {"s15": two([0.010, 0.010]), "s25": two([0.006, 0.006]), "s35": two([0.001, 0.001])},
        "S35": {"s15": two([0.004, 0.004]), "s25": two([0.004, 0.004]), "s35": two([0.002, 0.002])},
        "M": {"s15": two([0.008, 0.006]), "s25": two([0.005, 0.005]), "s35": two([0.002, 0.002])},
    }


def test_regret_and_worst_case_regret():
    out, worst = analysis.endpoints(_gm())
    approx = pytest.approx
    assert out["margin_s15"] == approx(0.0025) and out["margin_s35"] == approx(0.0005)
    assert out["r_S35_s15"] == approx(0.006) and out["r_S15_s35"] == approx(0.001)
    assert list(worst["M"]) == approx([0.002, 0.004])  # M's regret at s35 is 0 for both seeds
    assert out["W_S15"] == approx(0.001) and out["W_S35"] == approx(0.006)
    assert out["H2_M_S15"] == approx(0.002) and out["H2_M_S35"] == approx(-0.003)
    assert out["H1"] == approx(0.006) and out["H3"] == approx(0.005)
    assert out["H4_s15"] == approx(0.0005) and out["H4_s35"] == approx(-0.0005)
    assert out["H5_S15"] == approx(-0.001) and out["H5_S35"] == approx(0.001)
    assert out["best_M_s15"] == approx(0.003)  # the best condition at s15 is S15, 0.010
    assert out["best_S15_s15"] == approx(0.0)


def test_exact_permutation_p_values():
    a, b = [1.0, 2, 3, 4], [5.0, 6, 7, 8]
    assert analysis.exact_permutation_p(a, b) == pytest.approx(1 / 70)
    assert analysis.exact_permutation_p(a[:3], b[:3]) == pytest.approx(1 / 20)
    assert analysis.exact_permutation_p(a, b[:3]) == pytest.approx(1 / 35)
    assert analysis.exact_permutation_p(a[:2], b) == pytest.approx(1 / 15)
    assert analysis.exact_permutation_p(b, a) == pytest.approx(1.0)
    assert analysis.exact_permutation_p([3.0, 3.0], [3.0, 3.0]) == pytest.approx(1.0)


def test_holm():
    assert analysis.holm(np.array([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    assert analysis.holm(np.array([0.5, 0.9])) == pytest.approx([1.0, 1.0])


def test_verdicts():
    assert analysis.verdict_h1(0.006, (0.004, 0.008), 0.0025) == "supported"
    assert analysis.verdict_h1(0.001, (-0.001, 0.002), 0.0025) == "rejected"
    assert analysis.verdict_h1(0.003, (-0.001, 0.008), 0.0025) == "inconclusive"
    ci_good, ci_bad, ci_span = (-0.004, -0.001), (0.001, 0.003), (-0.002, 0.001)
    assert analysis.verdict_h2([0.02, 0.03], [ci_good, ci_good]) == "supported"
    assert analysis.verdict_h2([0.02, 0.07], [ci_good, ci_good]) == "inconclusive"
    assert analysis.verdict_h2([0.02, 0.5], [ci_good, ci_bad]) == "rejected"
    assert analysis.verdict_h2([0.02, 0.5], [ci_good, ci_span]) == "inconclusive"


def _data(n_seeds=3, n_vol=8, volume_effect=True):
    """Constant effects plus a per-volume offset shared by every policy (so pairing matters)."""
    rng = np.random.RandomState(0)
    offset = rng.randn(n_vol) * 0.01 if volume_effect else np.zeros(n_vol)
    data = {}
    for cond, gm in _gm().items():
        data[cond] = {s: np.tile(g[0], (n_seeds, 1)) + offset for s, g in gm.items()}
    data["M"]["s15"] = data["M"]["s15"] + np.linspace(-0.001, 0.001, n_seeds)[:, None]
    return data


def test_bootstrap_resamples_volumes_jointly_and_is_reproducible():
    data = _data()
    draws = analysis.bootstrap(data, n_boot=200, seed=3)
    # a volume offset shared by all policies cancels in every regret, only if volumes are shared
    assert np.ptp(draws["H3"]) < 1e-12
    assert np.ptp(draws["H1"]) < 1e-12
    assert np.ptp(draws["H2_M_S15"]) > 0  # M's seeds differ, so resampling seeds moves it
    again = analysis.bootstrap(data, n_boot=200, seed=3)
    assert all(np.array_equal(draws[k], again[k]) for k in draws)
    other = analysis.bootstrap(data, n_boot=200, seed=4)
    assert not np.array_equal(draws["H2_M_S15"], other["H2_M_S15"])


def _write_run(root, name, auc):
    ids = [("v{}.h5".format(v), s) for v in range(4) for s in range(3)]
    path = Path(root) / name
    path.mkdir(parents=True)
    np.savez(str(path / "scores.npz"), ssim=np.full((len(ids), 5), auc),
             fname=np.asarray([a for a, _ in ids]), slice_id=np.asarray([b for _, b in ids]))


def _tree(root, seeds=(1, 2)):
    gain = {"S15": (0.010, 0.006, 0.001), "S35": (0.004, 0.004, 0.002), "M": (0.008, 0.005, 0.002)}
    for k in (1, 2, 3):
        for s in analysis.SETTINGS:
            _write_run(root, "test_random{}_{}".format(k, s), 0.50)
    for cond, g in gain.items():
        for seed in seeds:
            for s, x in zip(analysis.SETTINGS, g):
                suffix = "_b4" if cond == "S35" else ""  # either name has to be found
                _write_run(root, "test_{}_seed{}_final_{}{}".format(cond, seed, s, suffix), 0.50 + x)
    _write_run(root, "test_S15_seed1_snapshot_0100030_s15", 0.504)
    _write_run(root, "test_S35_seed2_snapshot_0100020_s35_b4", 0.501)


def test_load_finds_both_names_and_leaves_out_missing_seeds(tmp_path, capsys):
    _tree(tmp_path)
    data, used = analysis.load(str(tmp_path))
    assert used["S15"] == used["S35"] == used["M"] == [1, 2]
    assert data["S35"]["s25"].shape == (2, 4)
    assert data["S15"]["s15"] == pytest.approx(0.010)
    assert "left out: S15 seed 3" in capsys.readouterr().out
    assert used["S15_100k"] == [1] and used["S35_100k"] == [2]
    assert list(data["S15_100k"]) == ["s15"] and data["S15_100k"]["s15"] == pytest.approx(0.004)


def test_load_refuses_a_policy_evaluated_at_both_batch_sizes(tmp_path):
    _tree(tmp_path)
    _write_run(tmp_path, "test_M_seed1_final_s15_b4", 0.51)
    with pytest.raises(ValueError, match="evaluated twice"):
        analysis.load(str(tmp_path))


def test_report_and_command_line_write_the_tables(tmp_path, monkeypatch):
    _tree(tmp_path / "raw")
    out = tmp_path / "tables"
    monkeypatch.setattr(sys, "argv", ["analysis", "--root", str(tmp_path / "raw"),
                                      "--out", str(out), "--n_boot", "200"])
    analysis.main()
    with open(str(out / "hypotheses.csv")) as f:
        table = list(csv.reader(f))
    names = [row[0] for row in table]
    assert table[0][:2] == ["name", "estimate"]
    for wanted in ("H1", "H2 W(M) - W(S15)", "H3 (family", "H4 (family", "H5 (family"):
        assert any(n.startswith(wanted) for n in names), wanted
    assert any("extra: G(M) - G(S15, 100k) at s15" in n for n in names)
    seed_rows = (out / "gain_by_seed.csv").read_text().splitlines()
    assert len(seed_rows) == 1 + 3 * 3 * 2 + 1 + 1  # three conditions, three settings, two seeds, two snapshots
    with open(str(out / "gain_by_seed.csv")) as f:
        by_seed = list(csv.DictReader(f))
    assert {r["seed"] for r in by_seed if r["condition"] == "M"} == {"1", "2"}
    # the S35 snapshot is seed 2, the first and only row of its condition, so it must not read 0
    assert {r["seed"] for r in by_seed if r["condition"] == "S35_100k"} == {"2"}


def test_conditions_option_never_reads_the_excluded_condition(tmp_path, monkeypatch, capsys):
    _tree(tmp_path / "raw")
    # A corrupt M result: reading it fails, so the run only succeeds if M is never opened.
    (tmp_path / "raw" / "test_M_seed1_final_s15" / "scores.npz").write_bytes(b"corrupt")
    out = tmp_path / "tables"
    argv = ["analysis", "--root", str(tmp_path / "raw"), "--out", str(out), "--n_boot", "100"]
    monkeypatch.setattr(sys, "argv", argv + ["--conditions", "S15", "S35"])
    analysis.main()
    names = [row[0] for row in csv.reader(open(str(out / "hypotheses.csv")))]
    assert any(n.startswith("H1") for n in names) and any(n.startswith("H3") for n in names)
    assert not any(n.startswith(("H2", "H4", "H5", "extra")) or " M " in n for n in names)
    assert "M:" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(Exception):  # control: with M included the corrupt file is hit
        analysis.main()


def test_check_lists_what_was_found_and_computes_nothing(tmp_path, monkeypatch, capsys):
    _tree(tmp_path / "raw")
    out = tmp_path / "tables"
    monkeypatch.setattr(sys, "argv", ["analysis", "--root", str(tmp_path / "raw"),
                                      "--out", str(out), "--check"])
    analysis.main()
    text = capsys.readouterr().out
    assert "M: seeds [1, 2]" in text and "volumes per run: 4" in text
    assert "H1" not in text and not out.exists()
