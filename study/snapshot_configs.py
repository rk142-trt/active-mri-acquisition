"""Writes one evaluation config for each saved policy of a training run.

    python -m study.snapshot_configs S15_seed1 s15 [--batch 4]

Looks in ~/checkpoints/<run> for snapshot_*.pt and final.pt and writes
configs/study/snapshots/<run>_<file>_<setting>.json. Each config evaluates that policy at the
given setting on val_sub10 in validation mode, with the same data seed as the random
reference runs, so the images and their order are the same. A policy trained in this study has
no legacy offset. Configs that already exist are left alone.

The default batch of 4 fits the 24 GB of an RTX6000; 8 needs a card with 48 GB.
"""
import argparse
import json
import os
from pathlib import Path

from study.settings import SETTINGS


def write_configs(run, setting, checkpoint_dir, out_dir, batch=4):
    if setting not in SETTINGS:
        raise ValueError("Unknown setting: {}".format(setting))
    checkpoint_dir, out_dir = Path(checkpoint_dir), Path(out_dir)
    files = sorted(checkpoint_dir.glob("snapshot_*.pt")) + sorted(checkpoint_dir.glob("final.pt"))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for f in files:
        name = "{}_{}_{}".format(run, f.stem, setting)
        path = out_dir / (name + ".json")
        if path.exists():
            continue
        cfg = {
            "name": name,
            "setting": setting,
            "mode": "val",
            "split": "val_sub10",
            "policy": {"kind": "ddqn", "checkpoint": "~/checkpoints/{}/{}".format(run, f.name)},
            "num_parallel_episodes": batch,
            "data_seed": 1,
            "run_seed": 1,
        }
        with open(str(path), "w") as out:
            json.dump(cfg, out, indent=2, sort_keys=True)
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("setting")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--checkpoint_root", default="~/checkpoints")
    parser.add_argument("--out_dir", default="configs/study/snapshots")
    args = parser.parse_args()
    root = os.path.expanduser(args.checkpoint_root)
    for path in write_configs(args.run, args.setting, os.path.join(root, args.run),
                              args.out_dir, args.batch):
        print(path)


if __name__ == "__main__":
    main()
