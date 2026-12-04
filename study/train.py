"""Trains one Double DQN policy at one acquisition setting.

Run from the repository root:
    python -m study.train configs/study/train/S15_seed1.json [--out_root ~/checkpoints]

The training loop is upstream's `activemri.baselines.DDQNTrainer`, unchanged. What differs,
all set from the config: the setting (L, T) of the environment, seeding of python, numpy
and torch (upstream seeds only the data order), weights-only snapshots, and no
replay-buffer file at the end (it would be tens of GB). Condition M lists two settings; the
environment then switches between them from episode to episode (see study/mixed.py).

Snapshots: `snapshot_<steps>.pt` at the first episode boundary after each multiple of
`snapshot_every` environment steps, and `final.pt` when training ends. An episode lasts T
steps, so a snapshot can be up to T - 1 steps late. The step count is stored in the file.

Config keys: name, setting (or settings, a list, for condition M), seed, num_train_steps,
num_parallel_episodes, mem_capacity, epsilon_start, epsilon_decay, epsilon_end,
dqn_learning_rate, gamma, dqn_batch_size, dqn_burn_in, target_net_update_freq,
snapshot_every, and optionally device ("cuda:0").
"""
import argparse
import json
import os
import socket
import time
from pathlib import Path

import torch

from activemri.baselines import DDQNTrainer
from study import seeding
from study.evaluate import _git
from study.settings import settings_from_config


class SnapshotTrainer(DDQNTrainer):
    def __init__(self, options, env, device, snapshot_every):
        super().__init__(options, env, device)
        self.snapshot_every = snapshot_every
        self.next_snapshot = snapshot_every

    def checkpoint(self, save_memory=True):
        # Upstream calls this at the start of every episode (save_memory=False) and once
        # when training ends (save_memory=True). Here both save weights only.
        final = save_memory
        if not final and self.steps < self.next_snapshot:
            return
        name = "final.pt" if final else "snapshot_{:07d}.pt".format(self.steps)
        path = os.path.join(self.options.checkpoints_dir, name)
        torch.save(
            {
                "dqn_weights": self.policy.state_dict(),
                "options": self.options,
                "steps": self.steps,
                "episode": self.episode,
            },
            path,
        )
        self.logger.info("Saved {} at step {}".format(path, self.steps))
        while self.next_snapshot <= self.steps:
            self.next_snapshot += self.snapshot_every


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--out_root", default="~/checkpoints")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    settings = settings_from_config(cfg)
    # Recorded before training starts: the manifest is written at the end, and the checkout
    # may have changed by then.
    git_commit = _git("rev-parse", "HEAD")
    uncommitted = bool(_git("status", "--porcelain", "--untracked-files=no"))
    out_dir = Path(os.path.expanduser(args.out_root)) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    seeding.seed_everything(cfg["seed"])

    from study.env import StudyEnv

    # val and test are the same small split: training only needs the training data, and
    # loading each extra split means opening every file in the validation folder.
    env_args = dict(
        num_parallel_episodes=cfg["num_parallel_episodes"],
        val_split="val_sub10",
        test_split="val_sub10",
        load_train=True,
    )
    if len(settings) == 1:
        env = StudyEnv(settings[0], **env_args)
    else:
        from study.mixed import MixedEnv

        env = MixedEnv(settings, **env_args)
    env.seed(cfg["seed"])

    options = argparse.Namespace(
        checkpoints_dir=str(out_dir),
        budget=max(s.budget for s in settings),
        seed=cfg["seed"],
        num_train_steps=cfg["num_train_steps"],
        mem_capacity=cfg["mem_capacity"],
        epsilon_start=cfg["epsilon_start"],
        epsilon_decay=cfg["epsilon_decay"],
        epsilon_end=cfg["epsilon_end"],
        dqn_learning_rate=cfg["dqn_learning_rate"],
        gamma=cfg["gamma"],
        dqn_batch_size=cfg["dqn_batch_size"],
        dqn_burn_in=cfg["dqn_burn_in"],
        target_net_update_freq=cfg["target_net_update_freq"],
        # Fixed as in upstream's train_ddqn.sh.
        dqn_model_type="evaluator",
        reward_metric="ssim",
        mask_embedding_dim=0,
        dqn_normalize=False,
        # Unused here: no resuming, no periodic validation, a snapshot hook instead.
        resume=False,
        dqn_only_test=False,
        dqn_weights_path=None,
        dqn_test_episode_freq=None,
        num_test_episodes=0,
        freq_dqn_checkpoint_save=1,
        debug=False,
    )
    trainer = SnapshotTrainer(
        options, env, torch.device(cfg.get("device", "cuda:0")), cfg["snapshot_every"]
    )
    start = time.time()
    trainer()

    manifest = {
        "config": cfg,
        "git_commit": git_commit,
        "uncommitted_changes": uncommitted,
        "host": socket.gethostname(),
        "pbs_job_id": os.environ.get("PBS_JOBID"),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "final_steps": trainer.steps,
        "episodes": trainer.episode,
        "run_time_seconds": round(time.time() - start),
    }
    if len(settings) > 1:
        manifest["steps_by_setting"] = env.steps_by_setting
        manifest["episodes_by_setting"] = env.episodes_by_setting
    with open(str(out_dir / "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
