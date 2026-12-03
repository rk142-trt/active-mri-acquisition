"""Training environment for condition M: the setting changes from episode to episode.

Before each reset, the setting that has had fewer environment steps so far is used (ties are
broken by a random generator seeded through `seed()`), so the steps split evenly between the
settings even though their episodes have different lengths (s15: 70 steps, s35: 30). Choosing
a setting uniformly at random per episode would not do that. At any time the two step counts
differ by at most the longest episode.

One step is one call of `step()`, which is also how the trainer counts steps. All images of a
parallel batch share the setting, because the budget belongs to the environment.
"""
import functools
import logging

import numpy as np

from study.env import StudyEnv


def next_setting(settings, steps, rng):
    """The setting with the fewest steps so far. `steps` maps setting name to step count."""
    fewest = min(steps[s.name] for s in settings)
    tied = [s for s in settings if steps[s.name] == fewest]
    return tied[0] if len(tied) == 1 else tied[rng.randint(len(tied))]


class MixedEnv(StudyEnv):
    def __init__(self, settings, **kwargs):
        super().__init__(settings[0], **kwargs)
        self.settings = list(settings)
        self.steps_by_setting = {s.name: 0 for s in self.settings}
        self.episodes_by_setting = {s.name: 0 for s in self.settings}
        self._mix_rng = np.random.RandomState(0)

    def seed(self, seed=None):
        super().seed(seed)
        self._mix_rng = np.random.RandomState(seed)

    def _use(self, setting):
        self.setting = setting
        self.budget = setting.budget
        mask_func = self._mask_func  # a partial of the mask function and its argument dict
        args = dict(mask_func.args[0])
        args["min_cols"] = args["max_cols"] = setting.init_cols_per_side
        self._mask_func = functools.partial(mask_func.func, args)

    def reset(self):
        self._use(next_setting(self.settings, self.steps_by_setting, self._mix_rng))
        self.episodes_by_setting[self.setting.name] += 1
        logging.getLogger().info(
            "Setting {}, environment steps so far {}".format(
                self.setting.name, self.steps_by_setting
            )
        )
        return super().reset()

    def step(self, action):
        out = super().step(action)
        self.steps_by_setting[self.setting.name] += 1
        return out
