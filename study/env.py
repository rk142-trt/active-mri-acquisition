"""Environment for the study: MICCAI2020Env with a settable (L, T) and split files.
 
What is added to the upstream environment:
  * L (initial columns per side) and T (budget) are set from a `Setting`;
  * validation and test data can come from any split file in the directory
    activemri/data/splits/knee_singlecoil/;
  * training data can be skipped for evaluation runs (indexing it takes minutes);
  * a helper that counts the acquired columns of each image.
The reconstructor, reward and observations are those of upstream. Nede to run from the
repository root, because upstream loads its JSON config by relative path.
"""
import functools
import pathlib
 
import numpy as np
 
import activemri.data.singlecoil_knee_data as scknee_data
from activemri.envs import masks
from activemri.envs.envs import ActiveMRIEnv, MICCAI2020Env
 
 
class StudyEnv(MICCAI2020Env):
    def __init__(self, setting, num_parallel_episodes=1, val_split="val",
                 test_split="test", load_train=True):
        # These must exist before the parent constructor calls _create_dataset().
        self._val_split = val_split
        self._test_split = test_split
        self._load_train = load_train
        super().__init__(
            num_parallel_episodes=num_parallel_episodes,
            budget=setting.budget,
            seed=None,
            extreme=False,
            obs_includes_padding=True,
        )
        # Fix L: the mask always starts with exactly L columns on each side.
        args = dict(self._cfg["mask"]["args"])
        args["min_cols"] = setting.init_cols_per_side
        args["max_cols"] = setting.init_cols_per_side
        self._mask_func = functools.partial(masks.sample_low_frequency_mask, args)
        self.setting = setting
 
    def acquired_column_counts(self):
        """Acquired columns per image, not counting the high-frequency padding columns.
 
        Upstream's transform sets the 36 padding columns (START_PADDING:END_PADDING) to 1
        in the mask in place, so they are always on and are not choices of the policy.
        Counting only the other columns gives 2L at the start and 2L + T at the end.
        """
        m = self._current_mask.cpu().numpy()
        outside = np.concatenate(
            [m[..., : self.START_PADDING], m[..., self.END_PADDING :]], axis=-1
        )
        return outside.reshape(len(m), -1).sum(axis=1).astype(np.int64)
 
    def _create_dataset(self):
        root_path = pathlib.Path(self._data_location)
        void = ActiveMRIEnv._void_transform
 
        def load(path, **kwargs):
            return scknee_data.MICCAI2020Data(
                path, void, num_cols=self.KSPACE_WIDTH, **kwargs
            )
 
        val_path = root_path / "knee_singlecoil_val"
        val_data = load(val_path, custom_split=self._val_split)
        if self._test_split == self._val_split:
            test_data = val_data
        else:
            test_data = load(val_path, custom_split=self._test_split)
        if self._load_train:
            train_data = load(root_path / "knee_singlecoil_train")
        else:
            train_data = val_data  # placeholder, never used in evaluation
        return train_data, val_data, test_data