"""Builds the policies the study evaluates from a small config dictionary.

  {"kind": "random", "seed": 1}      the seed must be non-zero (upstream ignores 0)
  {"kind": "lowtohigh"}
  {"kind": "ddqn", "checkpoint": "...", "legacy_offset": 15}
      `legacy_offset` is only for the released checkpoint, which hides 15 edge columns
      per side. Policies trained in this study have no offset: leave the key out.
"""
import os


def build_policy(cfg, device):
    import torch

    import activemri.baselines as baselines

    kind = cfg["kind"]
    if kind == "random":
        if not cfg.get("seed"):
            raise ValueError("A random policy needs a non-zero seed.")
        return baselines.RandomPolicy(seed=cfg["seed"])
    if kind == "lowtohigh":
        return baselines.LowestIndexPolicy(alternate_sides=True, centered=False)
    if kind == "ddqn":
        checkpoint = torch.load(os.path.expanduser(cfg["checkpoint"]), map_location=device)
        options = checkpoint["options"]
        if cfg.get("legacy_offset"):
            options.legacy_offset = cfg["legacy_offset"]
        policy = baselines.DDQN(device, None, options)
        policy.load_state_dict(checkpoint["dqn_weights"])
        return policy
    raise ValueError("Unknown policy kind: {}".format(kind))
