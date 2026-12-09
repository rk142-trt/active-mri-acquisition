"""Tests for study/test_configs.py: the evaluation configs of the main results."""
import json

from study import test_configs
from study.settings import SETTINGS


def test_main_configs_are_complete_and_valid():
    configs = test_configs.main_configs()
    names = [c["name"] for c in configs]
    assert len(names) == len(set(names))
    # per setting: 3 random seeds, the released policy, and 12 final snapshots
    assert len(configs) == 3 * (3 + 1 + 12)
    for c in configs:
        assert c["setting"] in SETTINGS
        assert (c["mode"], c["split"], c["data_seed"]) == ("test", "test", 1)
        if c["policy"]["kind"] == "random":
            assert c["policy"]["seed"] > 0 and c["run_seed"] == c["policy"]["seed"]
        else:
            assert ("legacy_offset" in c["policy"]) == ("released" in c["name"])


def test_snapshot_100k_picks_one_file_per_run(tmp_path):
    for run, step in (("S15_seed1", "0100030"), ("S35_seed1", "0100020"), ("S15_seed2", "0100060")):
        (tmp_path / run).mkdir()
        (tmp_path / run / "snapshot_{}.pt".format(step)).write_text("x")
        (tmp_path / run / "snapshot_0075000.pt").write_text("x")
    configs = test_configs.snapshot_100k_configs(str(tmp_path))
    found = {(c["name"], c["setting"]) for c in configs}
    assert found == {
        ("test_S15_seed1_snapshot_0100030_s15", "s15"),
        ("test_S15_seed2_snapshot_0100060_s15", "s15"),
        ("test_S35_seed1_snapshot_0100020_s35", "s35"),
    }


def test_write_leaves_existing_files_alone(tmp_path):
    configs = test_configs.main_configs()[:2]
    first = test_configs.write_configs(configs, tmp_path)
    assert len(first) == 2
    (tmp_path / (configs[0]["name"] + ".json")).write_text("{}")
    assert test_configs.write_configs(configs, tmp_path) == []
    assert json.loads((tmp_path / (configs[0]["name"] + ".json")).read_text()) == {}
