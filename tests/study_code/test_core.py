"""Tests for the study code that do not need torch, a GPU or the data.

Run from the repository root:  python -m pytest tests/study_code -q
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from study import checks, evaluate, subsets
from study.settings import SETTINGS, Setting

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
