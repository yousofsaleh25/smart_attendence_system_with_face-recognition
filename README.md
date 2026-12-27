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

## Planned: two public datasets and a third model

Easy photos could not separate the models. After that result was known, we planned two more experiments with public data, Pgu-Face
(another day, covered faces) and ChokePoint (people walking through a doorway), and a third model, AdaFace. No recognition model has run on these
data yet. The plan is in [`docs/public_plan.md`](docs/public_plan.md).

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
