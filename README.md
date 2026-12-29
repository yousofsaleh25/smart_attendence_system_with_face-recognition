# Face recognition for class attendance: a small comparison study

This repository holds the code and plans for a research paper. It asks:

1. On our data, how does an older face recognition model compare with a current one, when both are trained and tested in the
   same way?
2. What can a photo study of this size show, and what evidence would still be needed before real use?

The study uses 113 photos of 25 university students. Two short video clips were also collected but not analysed. The photos
are too few to show whether such a system is accurate enough for real use, and this study does not claim that it is.

## Models

| | Model | Weights trained on |
|---|---|---|
| A | SENet50, the model of an earlier attendance system | VGGFace2 |
| B | [LVFace-B](https://github.com/bytedance/LVFace), a recent vision transformer | Glint360K |

## Status

**Both models have been trained and scored on the photos.** The original result is the main result, with seed 42:

| Result | Model | Correct | Accuracy | 95% interval, whole students resampled | 95% interval, exact binomial |
|---|---|---|---|---|---|
| **Original** | A: SENet50 | 109 of 113 | 96.5% | 92.9 to 99.1% | 91.2 to 99.0% |
| **Original** | B: LVFace-B | 111 of 113 | 98.2% | 95.6 to 100.0% | 93.8 to 99.8% |
| Corrected | A: SENet50 | 109 of 113 | 96.5% | 92.9 to 99.1% | 91.2 to 99.0% |
| Corrected | B: LVFace-B | 111 of 113 | 98.2% | 95.6 to 100.0% | 93.8 to 99.8% |

For both results, the exact McNemar test gives p = 0.50 and the conclusion is the same. The scoring script writes the conclusion itself, by rules fixed before any score existed:

> These data cannot separate the two models (exact McNemar p = 0.5000, difference B minus A = +1.8 points, 95% bootstrap
> interval +0.0 to +4.5 points). Only 2 photos were recognised by one model and not by the other, and at least 6 are
> needed for p < 0.05. This does not show that the models are equal.

- These photos show 25 students from one group. The result does not show that either model is ready for real use.
- **Why there is a corrected result.** In one photo, S15_P5, the system chose a wrong face. This was found after scoring. Both
  models were then trained and scored again without using that photo for training. It is still an error for both models, and
  the conclusion did not change. See [`docs/decisions.md`](docs/decisions.md).

All numbers are in [`results/comparison.json`](results/comparison.json) (original) and
[`results/comparison_v2.json`](results/comparison_v2.json) (corrected).

## Two public datasets and a third model

Easy photos could not separate the models. After that result was known, we added two experiments with public data and a third model, C: AdaFace
IR-101. The plan was fixed and public before any recognition result on these data. All three models are used as released, without training.
Results of different datasets are never pooled.

**Pgu-Face:** 223 people, one enrolled photo each. Correct, of 223:

| Test photos | A: SENet50 | B: LVFace-B | C: AdaFace | A against B |
|---|---|---|---|---|
| Unshaven (main test) | 221 | 221 | 220 | not separated, adjusted p = 1.00 |
| Unshaven with sunglasses (main test) | 189 | 221 | 220 | B better, adjusted p < 0.0001 |
| Clean-shaven with sunglasses (descriptive) | 217 | 222 | 222 | no test |

**ChokePoint:** 25 enrolled people walk through a second doorway, with thresholds set at the first one:

| | A | B | C | Target |
|---|---|---|---|---|
| Missed passages | 81 of 586 (13.8%, interval 7.7 to 20.9%) | 0 of 586 | 0 of 586 | at most 5% |
| Verdict on missed | **not met** | not established | not established | |
| Falsely present | 0 of 600 | 0 of 600 | 0 of 600 | at most 1% |
| Verdict on falsely present | not established | not established | not established | |

**The size of A's missed rate depends on one pair of people.** 0012 and 0026 look alike to all three models, and they alone set all three
thresholds. This check was added on 2026-12-29, **after the results were known**. It is descriptive and changes no verdict. It removes people,
sets the thresholds again at the first doorway, and counts again at the second. Missed passages:

| People removed | A | B | C | B minus A, 95% interval |
|---|---|---|---|---|
| Nobody (the result above) | 81 of 586 (13.8%) | 0 of 586 | 0 of 586 | −13.8 points (−20.9 to −7.7) |
| 0012 | 7 of 564 (1.2%) | 0 of 564 | 0 of 564 | −1.2 points (−2.3 to −0.4) |
| 0026 | 5 of 563 (0.9%) | 0 of 563 | 0 of 563 | −0.9 points (−1.6 to −0.2) |
| Both | 5 of 541 (0.9%) | 0 of 541 | 0 of 541 | −0.9 points (−1.7 to −0.2) |

The direction of the difference stays: A misses more than B. But its size, and A's "not met", depend on this pair. Without either person, A's
observed rate is below the 5% target. If any other single person is removed, A misses 12.3 to 15.1%, B nobody, and C one passage.

- **Model A always found the right person as the closest one.** All its missed passages were below its threshold.
- **No error is not proof.** With 25 people, zero errors still allow 13.7% of people to have some. And "falsely present" was hardly tested: enrolled
  people were always closest to themselves, so only 95 passages of four unknown people could cause such an error.
- **Over all thresholds at the second doorway,** B and C each have a range of thresholds with no error of any kind. A has none: a threshold that
  accepts no unknown person misses at least 7 passages. Such thresholds are chosen on the test data, so they are not results.
- C is not a transformer and did as well as B. This hints at newer training rather than the transformer design, but does not prove it.
- Neither dataset shows a classroom or Iraqi students. No model is shown to be ready for real use.

Numbers: [`results/public/`](results/public/). Plan and limits: [`docs/public_plan.md`](docs/public_plan.md).

## Where to start

- [`docs/evaluation_plan.md`](docs/evaluation_plan.md): how the models are trained, tested and compared
- [`docs/setup.md`](docs/setup.md): environments, pretrained weights and commands
- [`docs/data_report.md`](docs/data_report.md): the photos, how they were checked, and the splits
- [`docs/decisions.md`](docs/decisions.md): important choices and their reasons

## Data

The student photos, videos, face crops, embeddings and trained models are private and will not be released. This repository
refers to students only by IDs such as S01. Without the data, the scripts that read the photos cannot be run as they are.
Instructions for using your own dataset are planned for the final release.

## Licences

The pretrained weights have their own licences, listed in [`docs/licences.md`](docs/licences.md). Some allow
non-commercial research only, and we found no licence for the VGGFace2 weights. A licence for our own code will be added
at release.
