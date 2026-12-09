"""Writes the evaluation configs for the main results: the full test split.

    python -m study.test_configs   # random, released policy, final snapshots
    python -m study.test_configs --snapshots_100k  # 100k-step snapshots of S15 and S35

Every config evaluates one policy at one setting on the 49 test volumes (split "test"), with
the same data seed, so all policies see the same images in the same order. Output goes to
configs/study/test/; configs that already exist are left alone.

The first form needs no checkpoints: it writes random policies (seeds 1 to 3) and the released
policy at s15, s25 and s35, and the final snapshot of each of the 12 training runs at the three
settings. The second form looks in ~/checkpoints for the first snapshot at or after 100,000
steps of S15 (evaluated at s15) and of S35 (evaluated at s35).

Batch 8 needs a card with at least 40 GB, so these configs cannot run on an RTX6000.
"""
import argparse
import json
import os
from pathlib import Path

CONDITIONS = ("S15", "S35", "M")
SEEDS = (1, 2, 3, 4)
SETTINGS = ("s15", "s25", "s35")
RELEASED = "~/saved_models/miccai2020_ss-ddqn_ssim_normal.pth"


def _config(name, setting, policy, run_seed=1):
    return {
        "name": name,
        "setting": setting,
        "mode": "test",
        "split": "test",
        "policy": policy,
        "num_parallel_episodes": 8,
        "data_seed": 1,
        "run_seed": run_seed,
    }


def main_configs():
    configs = []
    for setting in SETTINGS:
        for seed in (1, 2, 3):
            policy = {"kind": "random", "seed": seed}
            configs.append(_config("test_random{}_{}".format(seed, setting), setting, policy, seed))
        policy = {"kind": "ddqn", "checkpoint": RELEASED, "legacy_offset": 15}
        configs.append(_config("test_released_" + setting, setting, policy))
        for condition in CONDITIONS:
            for seed in SEEDS:
                run = "{}_seed{}".format(condition, seed)
                policy = {"kind": "ddqn", "checkpoint": "~/checkpoints/{}/final.pt".format(run)}
                configs.append(_config("test_{}_final_{}".format(run, setting), setting, policy))
    return configs


def snapshot_100k_configs(checkpoint_root):
    configs = []
    for condition, setting in (("S15", "s15"), ("S35", "s35")):
        for seed in SEEDS:
            run = "{}_seed{}".format(condition, seed)
            found = sorted(Path(checkpoint_root, run).glob("snapshot_01000??.pt"))
            if len(found) > 1:
                raise ValueError("{}: more than one snapshot near 100,000 steps".format(run))
            if not found:
                print("skipped {}: no snapshot between 100,000 and 100,099 steps".format(run))
                continue
            policy = {"kind": "ddqn", "checkpoint": "~/checkpoints/{}/{}".format(run, found[0].name)}
            name = "test_{}_{}_{}".format(run, found[0].stem, setting)
            configs.append(_config(name, setting, policy))
    return configs


def write_configs(configs, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for cfg in configs:
        path = out_dir / (cfg["name"] + ".json")
        if path.exists():
            continue
        with open(str(path), "w") as out:
            json.dump(cfg, out, indent=2, sort_keys=True)
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots_100k", action="store_true")
    parser.add_argument("--checkpoint_root", default="~/checkpoints")
    parser.add_argument("--out_dir", default="configs/study/test")
    args = parser.parse_args()
    if args.snapshots_100k:
        configs = snapshot_100k_configs(os.path.expanduser(args.checkpoint_root))
    else:
        configs = main_configs()
    for path in write_configs(configs, args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
