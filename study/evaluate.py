"""Evaluates one policy at one acquisition setting on one split.

Run from the repository root:
    python -m study.evaluate configs/study/step0/step0_released_s15.json [--max_batches N]

The episode loop follows `activemri.baselines.evaluation.evaluate` (Facebook, MIT
licence). Differences: the setting (L, T) is checked, the chosen column is saved at every
step, and a manifest with the code version and hardware is written.

Config keys: name, setting ("s15" | "s25" | "s35"), mode ("val" | "test"), split (name of
a split file), policy (see study/policies.py), and optionally num_parallel_episodes (8),
data_seed (1, fixes the image order), run_seed (1) and device ("cuda:0").

Outputs in results/raw/<name>/:
    scores.npz     ssim, psnr, nmse, mse (images x (T+1)), actions (images x T),
                   final_columns, fname, slice_id
    manifest.json  config, git commit, versions, hardware, run time
"""
import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

from study import seeding
from study.settings import SETTINGS, TOTAL_COLUMNS_AT_END


def _as_list(action):
    if hasattr(action, "tolist"):
        action = action.tolist()
    if isinstance(action, int):  # a batch of one can come back as a bare int
        action = [action]
    return [int(a) for a in action]


def evaluate(env, policy, setting, max_batches=None, log=print):
    """Runs every batch of the current split and returns the stacked results."""
    keys = list(env.score_keys())
    parts = []
    while max_batches is None or len(parts) < max_batches:
        t0 = time.time()
        obs, meta = env.reset()
        if not obs:  # split exhausted
            break
        n = len(obs["reconstruction"])
        counts = env.acquired_column_counts()
        if not np.all(counts == setting.init_cols_total):
            raise RuntimeError(
                "Initial mask has {} columns, expected {} for {}".format(
                    sorted(set(counts.tolist())), setting.init_cols_total, setting.name
                )
            )

        scores = {k: [np.asarray(meta["current_score"][k], dtype=np.float64)] for k in keys}
        actions, done = [], [False] * n
        while not all(done):
            action = _as_list(policy.get_action(obs))
            obs, _, done, step_meta = env.step(action)
            actions.append(action)
            for k in keys:
                scores[k].append(np.asarray(step_meta["current_score"][k], dtype=np.float64))
        if len(actions) != setting.budget:
            raise RuntimeError(
                "Episode lasted {} steps, expected T={}".format(len(actions), setting.budget)
            )

        part = {k: np.stack(v, axis=1) for k, v in scores.items()}  # (n, T+1)
        part["actions"] = np.asarray(actions, dtype=np.int64).T  # (n, T)
        part["final_columns"] = env.acquired_column_counts().astype(np.int64)
        part["fname"] = np.asarray([str(x) for x in meta["fname"]])
        part["slice_id"] = np.asarray([int(x) for x in meta["slice_id"]], dtype=np.int64)
        parts.append(part)
        log("batch {}: {} images, {:.1f} s".format(len(parts), n, time.time() - t0))

    if not parts:
        raise RuntimeError("The split gave no images.")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _git(*args):
    try:
        out = subprocess.run(["git"] + list(args), capture_output=True, text=True)
        return out.stdout.strip()
    except OSError:
        return "unknown"


def run(cfg, env, policy, out_dir, max_batches=None, log=print):
    """Evaluates one config. `env` and `policy` are built by the caller."""
    setting = SETTINGS[cfg["setting"]]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    seeding.seed_everything(cfg.get("run_seed", 1))
    env.seed(cfg.get("data_seed", 1))  # fixes the order of the images
    if cfg["mode"] == "val":
        env.set_val()
    elif cfg["mode"] == "test":
        env.set_test()
    else:
        raise ValueError("mode must be 'val' or 'test'")

    results = evaluate(env, policy, setting, max_batches, log)
    np.savez_compressed(str(out_dir / "scores.npz"), **results)

    manifest = {
        "config": cfg,
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "host": socket.gethostname(),
        "pbs_job_id": os.environ.get("PBS_JOBID"),
        "run_time_seconds": round(time.time() - start),
        "num_images": int(len(results["fname"])),
        "images_not_ending_at_100_columns": int(
            np.sum(results["final_columns"] != TOTAL_COLUMNS_AT_END)
        ),
    }
    try:
        import torch

        manifest["torch"] = torch.__version__
        if torch.cuda.is_available():
            manifest["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    with open(str(out_dir / "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    log("{}: {} images".format(cfg["name"], manifest["num_images"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--out_root", default="results/raw")
    parser.add_argument("--max_batches", type=int, default=None, help="for smoke tests")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    import torch

    from study.env import StudyEnv
    from study.policies import build_policy

    env = StudyEnv(
        SETTINGS[cfg["setting"]],
        num_parallel_episodes=cfg.get("num_parallel_episodes", 8),
        val_split=cfg["split"],
        test_split=cfg["split"],
        load_train=False,
    )
    policy = build_policy(cfg["policy"], torch.device(cfg.get("device", "cuda:0")))
    run(cfg, env, policy, Path(args.out_root) / cfg["name"], args.max_batches)


if __name__ == "__main__":
    main()
