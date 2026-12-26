# Protocol for the classroom video pilot

**Status, 2026-12-26: not approved and not carried out.** The user decided to leave the video pilot out of the study. See
[`decisions.md`](decisions.md#phase-6-2026-12-26-the-video-pilot-is-left-out). The rest of this file is kept as a record of the
draft. `configs/video.yaml`, `scripts/video_tracks.py`, `scripts/label_page.html` and `tests/test_labels.py` are not used
for any result.

## Question and data

What does a small pilot on classroom video show about real use, and what evidence is still needed? It cannot show that the
system is accurate enough.

- **`test2.mp4`** (24.9 s, 748 frames) shows people entering through a door. It is the pilot test.
- **`test.mp4`** (24.1 s, 724 frames) shows seated people who then walk past the camera. It is reported separately as "walked past
  the camera" and is never pooled with `test2.mp4`, because both come from one session.
- Some of the 25 students appear and some do not. Other people are visible too.

## Targets, set by the user

- At most **5%** of the students who enter are missed.
- At most **1%** of the absent students are marked present.

## Model

- **LVFace-B with a frozen backbone and a trained head.** The photo comparison could not separate the two models. LVFace-B
  is chosen because it recognised every photo that SENet50 recognised, and lost fewer photos when faces were made
  smaller, which was descriptive only. Frozen, because that mode was chosen in all five folds.
- This choice was made after the photo results were known and before any result on a clip. SENet50 is not run on the clips.
- **Training:** on all 113 photos except S15_P5, where a wrong face was chosen, so 112. Learning rate and epochs are chosen by the
  rule of the evaluation plan, with each of the five folds held out once. Then the head is trained once on all 112, with seed 42.

## From faces to one decision per track

1. **Detection:** every frame, with the detector and settings used for the photos.
2. **Tracks:** a face joins the track whose last box overlaps it most, if the overlap (intersection over union) is at least 0.3.
   A track ends after 15 frames without a face, half a second. **Every detected face belongs to a track, so no face is
   chosen by size.** The settings are in `configs/video.yaml`, and the same tracks are used for the labels. They were written
   before the detector ran on the clips and were not changed after it, but they were committed only afterwards. The run gave
   42 tracks in `test2.mp4` and 66 in `test.mp4`, of which 16 and 23 have fewer than 3 faces.
3. **One embedding per track:** each face is aligned as for the photos. The embeddings are scaled to length 1, averaged, and scaled
   to length 1 again. All faces count equally.
4. **One decision per track:** the student whose weight vector has the highest cosine similarity to it, if the similarity is above
   the threshold. Otherwise the track is "unknown".
5. **Present:** a student is present in a clip if at least one track of 3 or more faces is decided as that student. Shorter
   tracks are ignored, because one or two frames may be a false detection.

## Rejecting unknown people

The threshold comes from photos only:

1. Leave out each student in turn and train the head on the other 24, with the settings chosen above.
2. Take the highest similarity of each photo of the left-out student to any of the 24. This person is a stranger to that head.
3. The threshold is the lowest value that accepts at most 1% of these photos: 1 of 112. A track must be above the second
   highest value.

The number is calculated and committed after this protocol is approved and before the model runs on a clip. The share of
correctly recognised photos that it would reject is reported with it.

**Expected weaknesses**

- Faces in the clips are probably smaller and more blurred than in the photos, so students may fall below the threshold.
- 25 left-out students are few, and all belong to the same group. Visitors may be more or less alike.
- It is set for single photos but used on averages over tracks.
- 1% of photos is not 1% of absent students. A clip has many tracks, and each is a new chance of a false match.

## Labels

- The data collector labels every track and adds people the detector missed, after watching the whole clip. The user checks the labels.
  The page uses the detector only and shows no prediction. See [`labelling_instructions.md`](labelling_instructions.md).
- Possible labels: S01 to S25, unknown person (numbered), cannot tell, not a face, more than one person.
- In `test2.mp4` every person is also labelled "entered", "only visible" or "cannot tell".
- The SHA-256 of the final label files is committed before the model runs. Labels do not change after that. A mistake found
  later is reported beside the original result.

## Scoring

Each student counts once per clip. Frames and tracks are never counted as independent.

| | `test2.mp4` | `test.mp4` |
|---|---|---|
| Missed | Students who entered but are not marked present, of all who entered | Visible students not marked present, of all visible |
| Falsely present | Students not visible at all but marked present, of all not visible | The same |
| Verdict against the targets | Yes | No, because nobody enters |

- **Students who are visible in `test2.mp4` but do not enter,** or for whom this cannot be told, are listed separately. They count
  neither as entered nor as absent.
- People the detector missed count as missed. The causes are listed: no face found, track too short, rejected, or taken for another
  person. A student who is marked present only because of another person's track counts as present, and this is reported.
- **Unknown people:** the number accepted as a student, of all numbered unknown people.
- Tracks labelled "cannot tell" are listed. If there are any, an "absent" student might be one of them, and the report says so.
- **Intervals:** exact 95% (Clopper-Pearson).
- **Verdicts:** only "not met", if the whole interval is above the target, and "not established" in every other case, also
  with no errors.
- **Evidence still needed:** even without errors, about 59 entries for the 5% target and 299 checks of absent students for the 1%
  target, and more if the same students repeat.
- Photos and clips are compared on face size, blur, pose and brightness.

## Who has already seen frames or old predictions

- **The coding assistant** viewed one sheet of 20 small frames, 10 from each clip, before these rules were written. It also
  printed text output of the old notebook, and the old attendance file without names. The file showed how many students the
  old system had marked present, but not which ones. The number is left out here, because a labeller may read this file.
- **The data collector:** not yet known. The labelling page asks.
- **The user:** not yet known. The labelling page asks.

Anyone who saw old predictions before labelling is mentioned in the paper.

## Order

1. The user approves this protocol.
2. The threshold is calculated from photos and committed.
3. The labels are finished and checked, and their SHA-256 is committed.
4. The model runs once on each clip, and the result is reported whatever it is.

If the labels are not ready, the paper names the video test as future work and gives no video result.

## Changes after approval

None.
