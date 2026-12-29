# Plan for two public experiments and a third model

Status: **approved by the user on 2026-12-27.** At that time, no face recognition model had run on Pgu-Face or ChokePoint in this study,
and model C had not run on any student photo. The code refuses to do either unless this line says approved and is public.

**Changed with the approval, before any result:** the rule for the verdict "not met", and one named main comparison of A and B on
ChokePoint. Both are marked below.

**Changed on 2026-12-28, with the user's approval,** after looking at the Pgu-Face files and before any detection or recognition on them:
the five points in "Changes after looking at the Pgu-Face files". The experiment no longer claims to test another day.

## Why this was added, and when

**This expansion was decided on 2026-12-27, after the student results were known, because those results could not separate the
models.** Models A and B recognised 109 and 111 of 113 photos and disagreed on two. The two datasets were chosen by licence,
size and relevance, before any recognition result on them in this study. The paper says all of this.

The student experiment in `docs/evaluation_plan.md` stays as it is: same photos, results and conclusion. Results of different
datasets are never pooled. Every result here is reported, whichever model it favours.

The data are described in `docs/public_data.md` and `results/public_data.json`.

## Models

| | A: SENet50 | B: LVFace-B | C: AdaFace IR-101 |
|---|---|---|---|
| Design | convolutional, 2018 | vision transformer, 2025 | convolutional, 2022 |
| Trained on | VGGFace2, 3.3M photos | Glint360K, 17.1M photos | WebFace12M, about 12.7M photos |
| Input | 224x224 square crop, BGR minus means | 112x112 aligned, RGB in [-1, 1] | 112x112 aligned, RGB in [-1, 1] |

- **Pretrained weights only.** On the student photos, training did not improve the scores.
- **A against B stays the main comparison.** C is descriptive: it gets no test.
- **Purpose of C:** it is newer than A but not a transformer. If C is close to B and both differ from A, newer training is the more
  likely reason than the transformer. This is a hint, not proof: loss, training photos, depth and input also differ.
- **C's weights** are the author's WebFace12M release, pinned in `configs/adaface.json`. Its input format was checked on FEI.
- Detector, detector settings, largest-face rule and crops are those of the student experiment (`configs/detection.yaml`).
- Similarity is the cosine between embeddings. A tie goes to the lower ID. All models run in 32 bits.

## Model C on the student photos

C runs without training on the existing folds: each photo goes to the student whose mean training embedding is most similar. This
is the "no training" condition that A and B already have. It is **descriptive and added later**, for the original and the corrected
photo status, beside the known numbers of A and B.

## Experiment 1: Pgu-Face, beards and sunglasses

- **Enrolment:** one photo of each of the 223 people: session 1, nearly clean-shaven, no sunglasses.
- **Test:** each photo goes to the enrolled person with the most similar photo, out of all 223.
- **Two main tests of A against B,** both on photos of session 2: (1) unshaven, (2) unshaven with sunglasses.
  Each person gives one photo to each test. Exact two-sided McNemar tests with Holm correction for the two.
- **A difference is claimed only if** the Holm-adjusted p is below 0.05 **and** the 95% interval of the difference excludes zero.
  Otherwise the photos cannot separate the models, which does not show that they are equal. At least 7 disagreements, all one way,
  are needed if the other test shows nothing.
- **Descriptive:** session 1 with sunglasses; everything about C; accuracy on photos with a detected face.
- **Longer gap, descriptive:** the same accuracies for the 39 people whose original capture dates put at least 6 days, in either direction,
  between the enrolment photo and both main test photos. No test and no claim, because the dates may be wrong. The list was fixed
  before the run. It stays outside the repository, and its SHA-256 is in `configs/public.yaml`.
- **Other repeated people:** after scoring, each test photo where A, B and C all choose the same wrong person is listed for the user to look at.
  Nobody is removed and no result changes because of it.
- **Errors:** a photo without a detected face is an error for all models. If a person's enrolment photo has none, this person
  cannot be recognised, so all of their test photos are errors.
- **Intervals:** 95%, from 10,000 bootstrap samples of people (seed 42), and exact binomial for each accuracy.

## Experiment 2: ChokePoint, walking through a doorway

**Data.** The 72 labelled files: portals 1 and 2, sequences 1 to 4, three cameras. The crowded sequences (S5) have no labels and
are left out.

**Words.** A *walk* is one person going through a doorway once. A *passage* is one walk seen by one camera, and gives one
decision. A *session* is one sequence seen by one camera: the people who walk in it are the people present.

- **Enrolment:** the 25 people of portal 1, each with both still photos in `Still` (neutral and smiling), averaged. They were taken
  on 16 April 2010, the day of portal 1. No video frame is used, so no image serves two purposes.
- **Threshold:** set on portal 1 (16 April). **Test:** portal 2, recorded on 14 May and, for five people, on 31 May.
- **Frames:** all labelled frames. In each, the detector's largest box is used if every labelled eye lies inside it. If not, or if
  no face is found, the frame counts as missed. Two frames are cut off in the published archive (`docs/public_data.md`) and also count
  as missed. Labels never change a box, and another box is never chosen instead.
- **Decision:** the embeddings of the usable frames of a passage are averaged. The most similar enrolled person is marked present if
  the similarity is higher than the threshold. A passage without a usable frame marks nobody.

**Four error rates at portal 2,** all cameras together:

| Error | Counted over |
|---|---|
| **Missed:** an enrolled person's passage does not mark them | passages of the 25 |
| **Falsely present:** someone else's passage marks an enrolled person, whose own passages are ignored, as if absent | each enrolled person in each session |
| **Unknown accepted:** one of the 4 people seen only at portal 2 marks anyone | their passages, also person by person |
| **Left out:** an enrolled person marks someone else after being removed from the list, each person in turn | passages of the 25 |

Also reported: how often the right person is the most similar one, without any threshold.

**Threshold rule.** For each model, the lowest threshold at which, at portal 1, at most 1% of left-out passages are accepted **and**
at most 1% of enrolled people are falsely present. It is saved before any image of portal 2 is used *(corrected on 2026-12-29, see
"Correction about the threshold and portal 2" below)*, and never changed.

**Targets, set by the user:** at most 5% missed and at most 1% falsely present. *(Changed on 2026-12-27, before any result.)* A target is
**"not met"** only if the whole 95% bootstrap interval of the rate is above it. Otherwise it is **"not established"**, because these
recordings cannot show that it would hold elsewhere. There is no third verdict. Beside each verdict stands whether the observed rate
was above the target. The interval of "falsely present" is too narrow (see the limits), so its verdict needs caution, and the result says so.

**Main comparison of A and B.** *(Added on 2026-12-27, before any result.)* The difference in the **missed** rate, B minus A, at portal 2 with all
cameras, each model at its own threshold from portal 1. The difference in "falsely present" stands directly beside it, because a model
can miss fewer people by accepting more. We say that the models differ in missed passages only if the 95% bootstrap interval excludes zero.
An interval that ends at zero does not exclude it. All other differences are descriptive.

**Intervals.** Walks of one person are related, so 10,000 bootstrap samples draw whole people (seed 42). There is **no p-value**.
Beside each rate stands the number of people with at least one error, with an exact binomial interval. With 25 people, no error at all
would still allow 13.7% of people to have errors. For the 4 unknown people only counts are given, with no interval.

**Descriptive:** each camera, the camera with the most frontal view (from the dataset's README), entering and leaving, both days, and
**face size**: single frames of enrolled people, grouped by labelled eye distance (below 20, 20 to 30, 30 to 40, 40 to 60, 60 pixels
and more). In these, the right person must be the most similar, and a missed face is an error.

## Order of work

1. The user approves this plan, and it is pushed. Only then may a recognition model run on the new data.
2. The models run on both datasets, and C on the student photos. Scores are saved outside the repository and not counted.
3. The SHA-256 of every file is committed (`results/public/predictions.json`).
4. `scripts/score_public.py` checks them, counts the errors of all three models together, once, and writes the conclusions itself.

After step 1, nothing changes without the user's approval and a dated note here, and the paper reports it.

## Limits to state in the paper

**Both.** Added after the student results were known. No statement of consent was found for either dataset. The pretrained models may
have seen similar images. Neither dataset shows a classroom or Iraqi students, so neither can show that a system is ready for use.

**Pgu-Face.** All people are Iranian men, aged 16 to 82, not Iraqi students. **It does not show how the models work on another
day.** The paper says that the sessions were at least six days apart. The camera dates disagree for many people: of 138 people with both dates,
35 have less than one hour between the clean-shaven and the unshaven photo, 62 less than one day and 99 less than six days, and for 121 the
clean-shaven photo came later. Clocks can be wrong, but some people also wear the same clothes in both sessions. The test with
sunglasses also includes the beard. One person was in the dataset twice, and others may be under two numbers. Most photos come from
mobile phones and were taken close up. The detector's choice cannot be checked, because face positions are not labelled. All four
photos of one person are missed because of a wrong rotation mark in the files.

**ChokePoint.**
- 29 people are few, and only 25 can be enrolled. Six of the 29 are women.
- It was recorded in 2010 at doorways, one person at a time, with cameras above the door. A classroom has many faces at once.
- **People and days are mixed up.** *(Corrected on 2026-12-29, see "Correction of one limit" below.)* Four enrolled people were filmed at portal 2 only on 31
  May. Unknown person 0002 was filmed there on both days: 4 walks leaving on 14 May and 4 entering on 31 May. Everyone else was filmed
  there only on 14 May. Each of the four unknown people has 8 walks.
- Labels say which frames belong to a passage. A real system must find that out itself, so it would do worse.
- The stills and the portal 1 videos are from the same day, so the threshold is set on same-day data and tested on later data.
- For people who are falsely present, the bootstrap draws the absent people only, not the walkers. This interval is too narrow.
- 15 passages have no labels, 14 of them from one camera in one sequence. They are not counted.
- The dataset's site sets its own terms, and Zenodo states CC BY-NC 4.0. Both allow non-commercial research.

## Choices made while writing this plan, approved by the user on 2026-12-27

1. **C's weights:** WebFace12M rather than WebFace4M, because its size is closest to B's training data.
2. **C on the student photos** is reported for the original and the corrected version.
3. **Pgu-Face:** a missed enrolment photo makes that person's tests errors. A difference needs both the test and the interval.
4. **Enrolment on ChokePoint** uses the still photos, not video frames of portal 1.
5. **One decision for each walk and camera,** all three cameras counted in the main rates. The most frontal camera is descriptive,
   because a real camera cannot choose its best view afterwards.
6. **"Falsely present"** is counted for each enrolled person and session, with walks of unknown people included and both recording
   days of a sequence taken as one session. This is stricter than keeping the days apart.
7. **The threshold rule** limits both kinds of false marks to 1% at portal 1. The user gave this limit only for people falsely present.
8. **A frame counts as missed** if the largest box does not hold every labelled eye, even if another box does.
9. **Two damaged images** of ChokePoint count as missed frames, instead of being repaired or left out. Found on 2026-12-27.
10. **"Not met"** needs the whole interval above the target. The draft used the observed rate alone, and the user changed this.
11. **The groups of eye distance** were chosen from the labels alone.
12. **Order:** each model runs on Pgu-Face first, then on ChokePoint. Nothing is counted until all are finished.
13. **System:** see `docs/public_data.md`, section "Running the models".

## Changes after looking at the Pgu-Face files, approved by the user on 2026-12-28

Made before any detection or recognition on Pgu-Face. Points 1 to 3 correct the plan, and points 4 and 5 are descriptive additions.

1. **223 people instead of 224.** All four photos of person 206 are byte-for-byte those of person 125. 206 is removed everywhere, also from
   enrolment.
2. **22 file names are spelled differently** (`img 01`, `image 01`, `im01`) and are accepted. Any other name stops the script.
3. **The two main tests are "unshaven" and "unshaven with sunglasses".** Every claim about another day is removed.
4. **Longer gap:** 39 people, reported separately.
5. **Other repeated people:** a list of photos where all models choose the same wrong person.

## Sensitivity analysis, added on 2026-12-29 after all results were known

**Everything above was scored on 2026-12-28. This analysis was added afterwards, because of what the results showed. It is descriptive. It
changes no result, threshold, verdict or conclusion above.** This note was committed before the analysis was calculated.

**Why.** All three thresholds were set by one pair of people, 0012 and 0026, who look alike to the models. The user reported that in a
recount *(corrected on 2026-12-29, see "Correction of one word" below)*, model A's missed rate falls from 13.8% to about 1% without either of them, while B and C still miss nobody.

**What.** `scripts/sensitivity_chokepoint.py` reads only the saved scores. No model runs. It writes `results/public/chokepoint_sensitivity.json`.

1. **People removed:** 0012, then 0026, then both, then each other enrolled person in turn. A removed person leaves both the enrolled list and
   the walks, at both portals. The threshold is set again on portal 1 with the same rule. For portal 2, all cameras: threshold, missed, falsely
   present, left out and unknown accepted, for each model. For the first three cases also the difference in missed passages, B minus A, with
   the same bootstrap over whole people. No verdict and no test.
2. **All thresholds:** for each model at portal 2, the missed passages against the left-out passages accepted, and against the unknown passages
   accepted. Also the lowest similarity of an enrolled person's passage to this person, and the highest similarity of an unknown person's
   passage, and of a left-out person's passage, to anyone else. A threshold read from portal 2 is not a result, because it was not set
   on other data.

## Correction of one limit, 2026-12-29, after all results were known

The limit "People and days are mixed up" said that unknown person 0002 was filmed at portal 2 only on 31 May and has 4 walks. That was wrong. The
labels show 8 walks: 4 leaving on 14 May and 4 entering on 31 May. The four enrolled people of 31 May, 0003, 0015, 0021 and 0022, were filmed there
only on that day. **No result changes:** the code always read the walks from the labels, and all 24 passages of person 0002 were already scored.
The mistake was found after scoring, while the numbers of the paper were checked. The user approved this correction.

## Correction of one word, 2026-12-29, after all results were known

The section on the sensitivity analysis called the first recount "independent". That was too strong: it was made by a second session of the same AI
assistant that wrote the code of this study. The user approved this correction. **No result changes.**

## Correction about the threshold and portal 2, 2026-12-29, after all results were known

The threshold rule says that the threshold is saved "before any image of portal 2 is used". That is not exact. The face detector had already run on the
images of portal 2, with fixed settings, on 2026-12-27. No recognition model had run on them when this plan was approved, and for each model the threshold was saved before this model
ran on any image of portal 2. The user approved this correction. **No threshold and no result changes.**
