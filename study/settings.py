"""Acquisition settings used in the study.

A setting is (L, T): L initial low-frequency columns per side and a budget of T further
columns. T is tied to L so that every episode ends with the same number of acquired
columns (2L + T = 100), as in the scenarios of Pineda et al. (2020).
"""
from dataclasses import dataclass

TOTAL_COLUMNS_AT_END = 100


@dataclass(frozen=True)
class Setting:
    name: str
    init_cols_per_side: int
    budget: int

    def __post_init__(self):
        if 2 * self.init_cols_per_side + self.budget != TOTAL_COLUMNS_AT_END:
            raise ValueError("Setting {} does not end at 100 columns".format(self.name))

    @property
    def init_cols_total(self):
        return 2 * self.init_cols_per_side


SETTINGS = {
    "s15": Setting("s15", init_cols_per_side=15, budget=70),
    "s25": Setting("s25", init_cols_per_side=25, budget=50),
    "s35": Setting("s35", init_cols_per_side=35, budget=30),
}


def settings_from_config(cfg):
    """Settings named in a training config: "setting" (one name) or "settings" (a list)."""
    if ("setting" in cfg) == ("settings" in cfg):
        raise ValueError('A training config needs exactly one of "setting" and "settings"')
    names = cfg["settings"] if "settings" in cfg else [cfg["setting"]]
    if len(set(names)) != len(names):
        raise ValueError("Setting listed twice: {}".format(names))
    return [SETTINGS[name] for name in names]
