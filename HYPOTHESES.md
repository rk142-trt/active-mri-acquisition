03/12/2026
# Hypotheses for Active MRI Acquisition
Note: no pilot or main result exists yet. This document solely presents the hypotheses to be tested in this project. 
The code checks and smoke runs do not classify as pilot results.

## The question we aim to test
Does a policy trained on a given setting lose performance when evaluated on a different setting? If so, does training a policy
on a mixture of settings reduce the performance loss? 

## Settings and conditions
A setting is written as s(L), where L is the number of k-space columns already measured on either side of the center. T=100-2L is
the number of further columns that the policy may choose. Every episode therefore ends when 100 total columns are measured.
1. s15: L=15, T=70. This is the setting of the original paper's experiments.
2. s25: L=25, T=50. No policy is trained on this setting; it is used only for evaluation of the generalist policy.
3. s35: L=35, T=30. This is the new setting.

Conditions (the policy is trained on these):
1. S15 trained on s15 only. It acts as the control (reproduction of the original paper's results).
2. S35 trained on s35 only. It acts as the control for the new setting.
3. M trained on a mixture of s15 and s35, with half the steps in each. At every reset, it picks the setting with fewer steps so far. Any
ties are broken by the run's seeded random number generator.

## Budget and seeds
1. Every environment gets 200,000 steps, 2 parallel episodes and identical hyperparameters. 
2. Initially planned seeds are 1 to 4. It drops to 3 only if computational costs are too high. This is decided before any main result.
3. The pilot runs S35_seed1 and S15_seed1 become seed 1 of the main runs. The other seeds are independent.

## Metrics used
1. AUC: it is equivalent to the mean SSIM over the episode, per image, then averaged per volume.
2. Gain: the policy's AUC minus the AUC of the random policy on the same setting (paired on the same images).
3. Regret: for a policy at a given setting, it is the difference between the gain of the specialist policy trained at that setting and that of the policy.
4. Primary endpoint is the worst case regret over s15 and s35, per seed.

The smallest effect of interest is a loss of 25% of the specialist's gain over random. Any shift or training method matters here only if it 
costs or recovers at least that much. This value is a judgement call, fixed before any data is obtained. It is motivated by the released policy
(original paper) beating random by only 1.9% in AUC in our own baseline runs on the full test set.

## Hypotheses
1. H1: S35 deployed at s15 setting loses at least 25% of the S15 specialist's policy gain. This is supported if the lower bound of the 95% CI of this regret is above zero,
and the estimate is at least 25% of the specialist's gain. It is rejected if the upper bound of the CI is below 25% of the specialist's gain, since the policy would then be too
robust to shift.
2. H2 (primary): M has lower worst-case regret than S15 and S35. It is only supported if both comparisons
pass a one-sided permutation test across seeds at alpha=0.05, and the 95% bootstrap CIs of each difference exclude 0. Rejected if either CI lies entirely above 0, since it means that
M is worse in the worst case. Any other result is deemed inconclusive.
3. H3: regret of S35 at s15 is larger than regret of S15 at s35.
4. H4: M's regret is at most 25% of the specialist policy's gain at both settings.
5. H5: at s25, M's gain is at least that of S15 and S35.
6. The tests H3 to H5 are Bonferroni-Holm corrected (to reduce Type 1 errors and simultaneously increase power).

## Pilot
The pilot runs are S15_seed1 and S35_seed1. Each is evaluated on its 200,000 step policy on val_sub10 (10 validation volumes), at its
own training setting, paired with random on the same images. All the intervals are 95% bootstrap CIs over volumes. The released gain is 
the gain of the released policy over random at s15 on the same images.
1. Pass: the S15 gain at s15 has a lower CI bound that excludes zero, and an estimate of at least 25% of the released gain, and the S35 gain
at s35 has a lower CI bound that excludes zero. The main runs are then started with seeds 2 to 4 (the pilot serves as seed 1).
2. Marginal: the S15 lower bound is above 0 but its estimate is below 25% of the released gain. The main runs are still started,
but the small margin is reported as a limitation.
3. S35 fails only: the S35 lower bound includes 0, while S15 lower bound does not include 0. Here, the upper setting becomes L=25. S35 is replaced by a policy trained on s25. M is then 
trained on s15 and s25, and s20 (a different setting) is used for evaluation.
4. Fail: the S15 CI includes 0. The main runs are not started, and a warm start from the released checkpoint is done for all three conditions

Note that if the released policy's gain at s15 on val_sub10 has a 95% CI that includes zero, val_sub10 is enlarged to 20 volumes before any pilot 
snapshot is evaluated. Also, if the 100,000-step S15 policy already has a CI lower bound above 0, the remaining main runs are started immediately.

## Results opened before this commit
* 3 Dec, at 17:41:  released policy at s35 against random (seed 1) evaluated on val_sub10. Obtained gain +0.0056, with 95% CI [+0.0042, +0.0070].

No pilot snapshot or main run has been opened at this time. 

## Decided 5 December 2026, after the pilot verdict is released and before any main result is opened
Results opened since first commit:

1. 4 Dec, at 23:39: S15_seed1 evaluated on val_sub10 at s15 (100k steps, snapshot at 100,030). Acquired gain as +0.00318 with 95% CI as [+0.00276, +0.00371]. The lower
bound is above zero, so the early-read rule was applied and the remaining ten runs were submitted at 23:42. M_seed1 was also submitted with them, and the S35 and M runs were left on the queue pending
the verdict.
2. 4 Dec, 23:39: S15_seed1 final (200,060 steps) at s15 gave gain as +0.00546 with CI [+0.00434,+0.00661].
3. 5 Dec, 00:48: S35_seed1 final (200,010 steps) at s35 gave gain as +0.00099 with CI [+0.00057, +0.00141].
4. The released policy at s15 on val_sub10 has the gain +0.01414 with CI [+0.01095, +0.01751]. 25% of it is 0.00354 (4 Dec, after the first commit, and before any pilot snapshot is opened).
5. Hence, the pilot call is decided to be a PASS, and the pilot runs are taken as seed 1 of S15 and S35.
6. At this time, no main run, no snapshot at a setting other than its training setting, and no test-set result has been opened.

## Seeds
Each condition is trained on seeds 1 to 4. If compute was short, it was planned to drop to three seeds. However, compute was readily available via the Imperial CX3 HPC cluster.
6 of the 10 main runs ran at the same time on Dec 5. Four seeds matter for H2, because with 4 against 4, the smallest possible one-sided permutation p-value is 1/70 = 0.014. With 3 against 3,
this is 1/20 = 0.05, which is only reached by perfect separation.

## Evaluation set
The main results use the fastMRI knee test set, which contains 49 volumes (a total of 1,851 images). The design used the full test set if at least four GPUs ran concurrently. Each trained policy is then
evaluated greedily, from its final snapshot, at s15, s25, and s35. val_sub10 is only used for the pilot and the learning curves, so no main claim arises from images that helped guide a decision.

## Random baseline
The gain is measured against the random policies with seeds 1,2, and 3. For each image, the three random AUCs are averaged, and the average is subtracted from the policy's AUC. Regret is the difference between
two gains on the same images. This way, the random term cancels out, and the primary endpoint does not depend on it.

## Statistics
Every estimate gets a 95% percentile CI from a hierarchical bootstrap method with 10,000 resamples. Each resample draws image volumes with replacement, and utilises the same volumes for every policy to allow
the comparisons to be paired. It then draws seeds with replacement within each condition. This hence covers both sources of variation, the images and the training runs. Note that per-seed CIs and the standard
deviation across seeds are reported alongside to show which of the sources dominates.

## Added analyses (not part of H1-H5, not Holm corrected, reported with respective CIs)
1. M's gain at s15 and at s35 is compared with the 100k snapshots of S15 and S35 at those settings, per seed on the test. This is done to separate the effect of mixing from the effect of halving the budget.
2. Regret is also measured against the best condition of each setting, not only the own-setting specialist.
