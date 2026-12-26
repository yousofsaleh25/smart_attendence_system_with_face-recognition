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

**The training code is written and tested on public photos. There are no results yet.** Model A's
predictions on the photos in this study are saved but not scored. Model B has not been run on them. Scores stay hidden, also
from the authors, until both models are finished.

## Where to start

- [`docs/evaluation_plan.md`](docs/evaluation_plan.md): how the models will be trained, tested and compared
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
