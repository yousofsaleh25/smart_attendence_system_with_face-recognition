# Data report

Written by `scripts/data_report.py` from `splits/` and local detection records. It contains no names. Numbers are also in
`results/data_summary.json`. No face recognition model had run on the photos in this study when it was written.

## Photos

- **113 photos of 25 students,** all male.
  Photos per student: 5 for 15 students, 4 for 8 students, 3 for 2 students. Excluded photos: none.
- The files hold no camera or date information. Filenames carry two dates, in March and April 2022, and no student has
  photos from both. These may be sending dates, not the dates the photos were taken.
- **The number of occasions is unknown.** We do not know whether a student's photos were taken on one day or on several.
  Test photos may share a day, clothes, place and light with training photos, so accuracy may be higher than it would
  be on a new day.

## How the photos were checked

- One person looked at all the photos and reported no problems overall. No separate answer was recorded for each photo
  or pair, so a mistake could have been missed. There was no second checker.
- Software ranked all 6,328 pairs of photos by how alike the whole pictures are, without a face recognition model. Only
  the pair ranked most alike, S15_P3 and S15_P4, was asked about separately. The checker said that it is the same shot.
- **Near-duplicates:** 1 pair, which is kept in one fold. No files are identical. Others may remain.

## Faces

- MTCNN found a face in 113 of 113 photos. 16 photos have more than one face, and there the largest was used.
  No wrong face was reported.
- The longer side of the face box is 39 to 455 pixels, with a median of 168.
- For the smaller-faces test, the number of photos whose face is large enough: 109 at 64 pixels, 113 at 32 pixels, 113 at 24 pixels, 113 at 16 pixels.

## Splits

Five folds, made with seed 42. Each photo is tested once, near-duplicates share a fold, and a student's other photos are
in different folds.

| Test fold | Test photos | Students tested | Training photos | Training photos per student |
|---|---|---|---|---|
| 1 | 22 | 21 | 91 | 2 to 4 |
| 2 | 23 | 23 | 90 | 2 to 4 |
| 3 | 23 | 23 | 90 | 2 to 5 |
| 4 | 23 | 23 | 90 | 2 to 4 |
| 5 | 22 | 22 | 91 | 3 to 4 |

Settings are chosen inside the training folds, where each student has 1 to 4 photos to train on. Photos
kept in training during this step because their student would otherwise have had none: 0.

`tests/test_splits.py` checks these rules on the real files, and shows on invented data that broken splits are noticed.

## What this means for the results

- With 113 photos, one photo is worth 0.9 percentage points of accuracy, so small differences mean little.
- Not every student is tested in every fold. Results per student rest on 3 to 5 photos each.
- All conclusions are limited to these 25 male students and to photos like these. The photos do not show how well a
  system would work in a classroom.
