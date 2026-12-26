# Face recognition for class attendance: a small comparison study

This repository holds the code and plans for a research paper. It asks:

1. On our data, how does an older face recognition model compare with a current one, when both are trained and tested in the
   same way?
2. What does a small pilot on classroom video show about real use, and what evidence would still be needed?

The data are 113 photos of 25 university students and two short video clips. That is too little to show whether such a
system is accurate enough for real use, and this study does not claim that it is.

## Models

| | Model | Weights trained on |
|---|---|---|
| A | SENet50, the model of an earlier attendance system | VGGFace2 |
| B | [LVFace-B](https://github.com/bytedance/LVFace), a recent vision transformer | Glint360K |

## Status

**Both models have been trained and scored on the photos.** The main result, with seed 42:

| Model | Correct | Accuracy | 95% interval, whole students resampled | 95% interval, exact binomial |
|---|---|---|---|---|
| A: SENet50 | 109 of 113 | 96.5% | 92.9 to 99.1% | 91.2 to 99.0% |
| B: LVFace-B | 111 of 113 | 98.2% | 95.6 to 100.0% | 93.8 to 99.8% |

The exact McNemar test gives p = 0.50. The scoring script writes the conclusion itself, by rules fixed before any score existed:

> These data cannot separate the two models (exact McNemar p = 0.5000, difference B minus A = +1.8 points, 95% bootstrap
> interval +0.0 to +4.5 points). Only 2 photos were recognised by one model and not by the other, and at least 6 are
> needed for p < 0.05. This does not show that the models are equal.

- These photos show 25 students from one group. The result does not show that either model is ready for real use.
- **A correction is in progress.** In one photo, S15_P5, the system chose a wrong face. This was found after scoring. The result
  above stays, and the corrected one will be reported beside it. See [`docs/decisions.md`](docs/decisions.md).

All numbers are in [`results/comparison.json`](results/comparison.json).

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
