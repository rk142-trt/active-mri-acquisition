"""Tests for the study code that do not need torch, a GPU or the data.

Run from the repository root:  python -m pytest tests/study_code -q
"""
import functools
import importlib
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from study import checks, evaluate, metrics, pilot, snapshot_configs, subsets
from study.settings import SETTINGS, Setting, settings_from_config

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeEnv:
    """Stands in for StudyEnv: same methods, synthetic scores, no reconstructor."""

    KEYS = ["mse", "nmse", "ssim", "psnr"]

    def __init__(self, setting, n_images=19, batch=8, bad_initial_mask=False):
        self.setting, self.n, self.b = setting, n_images, batch
        self.bad_initial_mask = bad_initial_mask
        self.order, self.pos, self.cur, self.steps = None, 0, None, 0

    def score_keys(self):
        return list(self.KEYS)

    def seed(self, s):
        self.order = np.random.RandomState(s).permutation(self.n)
        self.pos = 0

    def set_val(self):
        self.pos = 0

    set_test = set_val

    def _score(self, step):
        return {k: self.cur * 0.001 + 0.01 * step + j for j, k in enumerate(self.KEYS)}

    def reset(self):
        if self.pos >= self.n:
            return {}, {}
        self.cur = self.order[self.pos : self.pos + self.b]
        self.pos += self.b
        self.steps = 0
        meta = {
            "fname": ["f{}.h5".format(i // 5) for i in self.cur],
            "slice_id": [int(i % 5) for i in self.cur],
            "current_score": self._score(0),
        }
        return {"reconstruction": [0] * len(self.cur)}, meta

    def acquired_column_counts(self):
        start = self.setting.init_cols_total + (1 if self.bad_initial_mask else 0)
        return np.full(len(self.cur), start + self.steps)

    def step(self, action):
        assert len(action) == len(self.cur)
        self.steps += 1
        done = [self.steps >= self.setting.budget] * len(self.cur)
        obs = {"reconstruction": [0] * len(self.cur)}
        return obs, np.zeros(len(self.cur)), done, {"current_score": self._score(self.steps)}


class FakePolicy:
    """Returns a bare int for a batch of one, as upstream's RandomPolicy does."""

    def get_action(self, obs):
        n = len(obs["reconstruction"])
        return 7 if n == 1 else [7] * n


def _evaluate(setting, n_images, **env_kwargs):
    env = FakeEnv(setting, n_images=n_images, **env_kwargs)
    env.seed(1)
    return evaluate.evaluate(env, FakePolicy(), setting, log=lambda *_: None)


def test_every_setting_ends_at_100_columns():
    for s in SETTINGS.values():
        assert 2 * s.init_cols_per_side + s.budget == 100
    with pytest.raises(ValueError):
        Setting("bad", 15, 60)


@pytest.mark.parametrize("name", ["s15", "s35"])
def test_results_have_the_right_shapes(name):
    setting = SETTINGS[name]
    out = _evaluate(setting, 17)  # batches of 8, 8 and 1
    assert out["ssim"].shape == (17, setting.budget + 1)
    assert out["actions"].shape == (17, setting.budget)
    assert set(out["final_columns"].tolist()) == {100}
    assert len(set(zip(out["fname"].tolist(), out["slice_id"].tolist()))) == 17


def test_wrong_initial_mask_is_rejected():
    with pytest.raises(RuntimeError, match="Initial mask"):
        _evaluate(SETTINGS["s15"], 8, bad_initial_mask=True)


def test_run_writes_scores_and_manifest(tmp_path):
    cfg = {"name": "unit", "setting": "s35", "mode": "test", "split": "x"}
    evaluate.run(cfg, FakeEnv(SETTINGS["s35"], n_images=12), FakePolicy(), tmp_path,
                 log=lambda *_: None)
    manifest = json.load(open(str(tmp_path / "manifest.json")))
    assert manifest["num_images"] == 12
    assert manifest["images_not_ending_at_100_columns"] == 0
    assert (tmp_path / "scores.npz").is_file()


def test_subset_files_match_a_fresh_draw(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    drawn = subsets.draw()
    assert [len(drawn[k]) for k in ("val_sub10", "test_sub20", "smoke2")] == [10, 20, 2]
    assert set(drawn["smoke2"]) <= set(drawn["test_sub20"])
    for name, volumes in drawn.items():
        assert subsets.read_list(name) == volumes


def test_regress_passes_on_identical_and_fails_on_perturbed(tmp_path):
    rng = np.random.RandomState(0)
    old = {k: rng.rand(10, 71) for k in ("mse", "nmse", "ssim", "psnr")}
    ids = [("f{}.h5".format(i // 5), i % 5) for i in range(10)]
    (tmp_path / "old").mkdir()
    np.save(str(tmp_path / "old" / "scores.npy"), old, allow_pickle=True)
    with open(str(tmp_path / "old" / "img_ids.pkl"), "wb") as f:
        pickle.dump(ids, f)

    order = [3, 1, 7, 0]  # the new run sees some of the images, in another order
    new = {k: old[k][order] for k in old}
    new["fname"] = np.asarray([ids[i][0] for i in order])
    new["slice_id"] = np.asarray([ids[i][1] for i in order])
    (tmp_path / "new").mkdir()
    np.savez(str(tmp_path / "new" / "scores.npz"), **new)
    assert checks.regress(tmp_path / "new", tmp_path / "old")

    new["ssim"] = new["ssim"] + 1e-2
    np.savez(str(tmp_path / "new" / "scores.npz"), **new)
    assert not checks.regress(tmp_path / "new", tmp_path / "old")


def _write_run(path, auc, skip=()):
    """A run with 4 volumes of 3 slices; every image has a flat SSIM curve equal to `auc`."""
    ids = [("v{}.h5".format(v), s) for v in range(4) for s in range(3)]
    ids = [x for i, x in enumerate(ids) if i not in skip]
    path.mkdir()
    np.savez(str(path / "scores.npz"), ssim=np.full((len(ids), 5), auc),
             fname=np.asarray([a for a, _ in ids]), slice_id=np.asarray([b for _, b in ids]))
    return path


def test_gain_over_random_is_paired_and_averages_the_random_runs(tmp_path):
    policy = _write_run(tmp_path / "p", 0.51)
    rnd = [_write_run(tmp_path / "r1", 0.49), _write_run(tmp_path / "r2", 0.51)]
    names, gains = metrics.volume_gains(policy, rnd)
    assert names == ["v0.h5", "v1.h5", "v2.h5", "v3.h5"]
    assert np.allclose(gains, 0.01)
    mean, low, high = metrics.bootstrap_ci(gains)
    assert np.allclose([mean, low, high], 0.01)


def test_gain_needs_the_same_images(tmp_path):
    policy = _write_run(tmp_path / "p", 0.51)
    rnd = _write_run(tmp_path / "r", 0.50, skip=(4,))
    with pytest.raises(ValueError, match="same images"):
        metrics.volume_gains(policy, [rnd])


def test_bootstrap_interval_contains_the_mean_and_is_reproducible():
    values = [0.0, 0.01, 0.02, 0.03]
    mean, low, high = metrics.bootstrap_ci(values)
    assert low < mean < high
    assert (mean, low, high) == metrics.bootstrap_ci(values)


def test_pilot_rule():
    released = (0.02, 0.01, 0.03)
    assert pilot.call((0.010, 0.004, 0.016), (0.01, 0.002, 0.02), released) == "PASS"
    assert pilot.call((0.003, 0.001, 0.005), (0.01, 0.002, 0.02), released) == "MARGINAL"
    assert pilot.call((0.010, -0.001, 0.02), (0.01, 0.002, 0.02), released) == "FAIL"
    assert pilot.call((0.010, 0.004, 0.016), (0.00, -0.002, 0.02), released).startswith(
        "S35 FAILS ONLY")


class _FakeStudyEnv:
    """Stands in for StudyEnv, whose real class needs torch and the upstream package."""

    def __init__(self, setting, **kwargs):
        self.setting, self.budget = setting, setting.budget
        self._mask_func = functools.partial(
            lambda args, *a, **k: dict(args), {"min_cols": 0, "max_cols": 0}
        )

    def seed(self, seed=None):
        pass

    def reset(self):
        self.mask_args, self.budget_at_reset = self._mask_func([], None), self.budget
        return {}, {}

    def step(self, action):
        return None


@pytest.fixture
def mixed(monkeypatch):
    fake = types.ModuleType("study.env")
    fake.StudyEnv = _FakeStudyEnv
    monkeypatch.setitem(sys.modules, "study.env", fake)
    sys.modules.pop("study.mixed", None)
    yield importlib.import_module("study.mixed")
    sys.modules.pop("study.mixed", None)


def _run_episodes(env, n):
    sequence = []
    for _ in range(n):
        env.reset()
        sequence.append(env.setting.name)
        assert env.budget_at_reset == env.setting.budget
        L = env.setting.init_cols_per_side
        assert env.mask_args["min_cols"] == env.mask_args["max_cols"] == L
        for _ in range(env.budget):
            env.step([0])
        steps = list(env.steps_by_setting.values())
        assert abs(steps[0] - steps[1]) <= 70  # never more than the longest episode apart
    return sequence


def test_next_setting_picks_the_one_with_fewer_steps(mixed):
    two = [SETTINGS["s15"], SETTINGS["s35"]]
    rng = np.random.RandomState(0)
    assert mixed.next_setting(two, {"s15": 70, "s35": 30}, rng).name == "s35"
    assert mixed.next_setting(two, {"s15": 10, "s35": 30}, rng).name == "s15"
    tied = {mixed.next_setting(two, {"s15": 0, "s35": 0}, np.random.RandomState(s)).name
            for s in range(10)}
    assert tied == {"s15", "s35"}


def test_mixed_env_splits_the_steps_evenly(mixed):
    env = mixed.MixedEnv([SETTINGS["s15"], SETTINGS["s35"]])
    env.seed(1)
    _run_episodes(env, 1000)
    steps = env.steps_by_setting
    assert abs(steps["s15"] - steps["s35"]) <= 70
    assert env.episodes_by_setting["s35"] > 2 * env.episodes_by_setting["s15"]  # 70 / 30 steps


def test_mixed_env_is_reproducible_for_a_seed(mixed):
    def sequence(seed):
        env = mixed.MixedEnv([SETTINGS["s15"], SETTINGS["s35"]])
        env.seed(seed)
        return _run_episodes(env, 30)

    assert sequence(3) == sequence(3)


def test_snapshot_configs_are_written_once_for_every_saved_policy(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in ("snapshot_0025060.pt", "snapshot_0050050.pt", "final.pt", "train.log"):
        (ckpt / name).write_text("x")
    out = tmp_path / "cfg"
    written = snapshot_configs.write_configs("S15_seed1", "s15", ckpt, out, batch=4)
    assert sorted(p.name for p in written) == [
        "S15_seed1_final_s15.json",
        "S15_seed1_snapshot_0025060_s15.json",
        "S15_seed1_snapshot_0050050_s15.json",
    ]
    cfg = json.load(open(str(out / "S15_seed1_snapshot_0025060_s15.json")))
    assert cfg["setting"] == "s15" and cfg["split"] == "val_sub10" and cfg["mode"] == "val"
    assert cfg["num_parallel_episodes"] == 4 and cfg["data_seed"] == 1
    assert cfg["policy"] == {
        "kind": "ddqn", "checkpoint": "~/checkpoints/S15_seed1/snapshot_0025060.pt"}
    assert snapshot_configs.write_configs("S15_seed1", "s15", ckpt, out) == []  # nothing new
    with pytest.raises(ValueError):
        snapshot_configs.write_configs("S15_seed1", "s99", ckpt, out)


def test_settings_from_config():
    assert [x.name for x in settings_from_config({"setting": "s15"})] == ["s15"]
    assert [x.name for x in settings_from_config({"settings": ["s15", "s35"]})] == ["s15", "s35"]
    for bad in [{}, {"setting": "s15", "settings": ["s15", "s35"]}, {"settings": ["s15", "s15"]}]:
        with pytest.raises(ValueError):
            settings_from_config(bad)
    with pytest.raises(KeyError):
        settings_from_config({"setting": "s99"})


def test_training_configs_name_valid_settings():
    for path in (REPO_ROOT / "configs/study/train").glob("*.json"):
        cfg = json.loads(path.read_text())
        assert cfg["name"] == path.stem
        settings_from_config(cfg)
