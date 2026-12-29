# Decision log

Important choices, with the date and the reason. Newest last.

## 2026-12-26, phase 1

- **Keras reference.** Windows Smart App Control blocks TensorFlow, so the user chose to run the old model in Ubuntu under
  WSL2. The security setting was not changed. `configs/keras_ref.lock.txt` is now the Linux lock file.

## 2026-12-26, phase 2, before any face recognition model ran on the photos

- **IDs.** Student and photo numbers were drawn from the operating system's random source, so no seed exists that could
  rebuild the order. The mapping is private and must not change.
- **Face detector.** MTCNN from facenet-pytorch 2.6.0, with the library's default thresholds, on the CPU. The settings in
  `configs/detection.yaml` were committed before the first run on student photos, and it ran once. The package asks for
  older versions of torch, numpy and Pillow. We kept ours and tested the detector on a public portrait.
- **Which face.** If a photo has several faces, the largest box is used. A wrong choice counts as a detection failure and
  is not corrected by hand.
- **Crops.** Both come from the same detection: a square 1.3 times the face box for VGGFace2, and LVFace's own five-point
  alignment for LVFace.
- **Finding duplicates.** Two perceptual hashes and general ImageNet features of the whole photo. No face model was used,
  because its similarities would hint at the test results. The review page offered the 100
  most alike pairs out of 6,328 and every pair within one student.
- **How the photos were checked.** The user looked at all the photos and reported no problems overall, without answering
  each item. At the user's request, another Claude session filled in the answer file from that statement, and a note in the
  file says so. The user was then asked about the most alike pair, S15_P3 and S15_P4, and said that it is the same shot.
  How many occasions the photos come from is unknown.
- **Rule for the coding assistant.** It is an online service, so it does not open student photos, crops, video frames or the
  review page.
- **Splits.** The rules and their tests were written before the review answers were read; a way to enter later corrections
  was added after. Folds use seed 42. A photo without a
  usable face stays in the splits as an error but is never counted as a training photo.
- **LVFace-B fine-tuning.** Five blocks, because this matches SENet50's last stage in both share of blocks and number of
  trained parameters. Backbones stay in evaluation mode during training, for the reasons in the evaluation plan.
- **Public repository.** The user decided that the GitHub repository is public and stays public. A pre-push hook checks
  every commit. The user approves each push, and accuracy results need separate approval.
- **Hidden scores.** Both models' test predictions are saved unscored, and scored together in phase 5. Validation totals are
  hidden too, because validation photos of one fold are test photos of another.
- **Two descriptive results added to the plan:** accuracy without training, and accuracy on shrunken faces. They were added
  before any face recognition model ran on the photos.
- **Practice run.** Added at the user's request, to find bugs on public faces before a model runs on student photos. The user
  approved FEI: its terms allow research use and its people are mostly students and staff. Only frontal or nearly frontal
  photos are used, chosen by number before downloading.

## Phase 3, 2026-12-26

- **SENet50 port.** Written in our own code. On 24 public faces and 4 random inputs it matches the original Keras model at
  every stage (`results/port_check.json`).
- **32-bit precision for both models.** LVFace's code uses 16 bits inside its layers. Our own forward pass repeats its
  calculation in 32 bits without editing the pinned repository.
- **Order of augmentation:** flip, then rotation, scale and shift in one step, then brightness, then contrast around
  mid-grey (127.5), then cut to 0 to 255. The values depend only on the seed, the epoch and the photo, so both models see
  the same changes, and a photo is changed in the same way whichever fold or setting is being trained.
- **Frozen blocks are calculated once** per seed and epoch, and shared by all runs. The largest change this made to a test
  score was 0.001 on the head's scale of 30.
- **Final runs always last 40 epochs,** and the weights of the chosen epoch are kept. Otherwise the running time would
  reveal the chosen number of epochs.
- **Choice files contain a random value,** so that nobody can find a choice by comparing its SHA-256 with a guess.
- **The training loss is logged in 64 bits.** LVFace's starting head fits the public photos so well that a 32-bit loss is
  only rounding. Training itself stays in 32 bits.
- **Why the loss is so small on public photos** (`scripts/explain_loss.py`, `results/small_loss.json`). The starting head
  leaves little to learn: with random heads the starting loss is 3.4 (SENet50) and 4.1 (LVFace) instead of 2e-5 and 1e-9.
  - LVFace's rising loss in frozen mode at the lower rate comes from the random image changes, which differ between epochs.
    Without any training the loss rises in all 20 validation runs, and in all 20 the trained loss ends below the untrained.
  - LVFace's gradients are so small that AdamW's fixed epsilon shrinks its steps. In the first step, 32-bit gradients
    differ from 64-bit ones by about 30%, so rounding does play a part. With shuffled labels the difference is below 0.1%.
  - SENet50's first-epoch loss of about 1.2 at the higher fine-tuning rate comes from the size of AdamW's steps in the
    backbone. One step raises the loss from 2e-5 to 3.9. This also happens with shuffled labels, whose gradients are large.
- **Practice run: 43 of 44 checks pass and one fails** (`results/practice_checks.json`). For LVFace in frozen mode with
  correct labels, the loss rose from 1.07e-7 to 1.23e-7. The cause is given above. The check and its limit were not changed.
  The user accepted this failure, because the evidence shows a starting loss close to zero and not a bug. It stays recorded
  as failed.
  - Both models get every public photo right in both modes, and also without training. The public photos are too easy to
    show whether training helps.
  - Accuracy did not notice swapped channels or a shifted crop: it stayed at 100%. Only the direct input checks did.
  - Labels moved by one photo were noticed by comparing them with the photo IDs. Accuracy alone would have missed them,
    except for SENet50 in fine-tuned mode.
  - The smaller-faces check first failed and led to the correction below. Its method and limits were then rewritten, because
    the first version also measured noise from shrinking. The new one checks the mean shift and its spread.
- **A student run** starts only from a clean, public commit, and continues only with the same code and settings. Model B
  runs only after model A's files are recorded, with the same code.
- **Smaller faces, corrected.** See the changes at the end of the evaluation plan.
- **A second experiment on SCface** is planned in `docs/scface_plan.md`: small faces from surveillance cameras, pretrained models
  only, descriptive. The user added it after the practice run showed that easy photos cannot separate the models, and before
  any face recognition model ran on student photos. The student experiment does not change.
- **Smoke run of model A on student training photos: passed.** One epoch for each setting on the 91 training photos of test
  fold 1. Only loss, memory and time were shown. The limits were set by the user beforehand.
  - Every loss is finite. In frozen mode the loss is 0.005 and 0.006, below the limit of 3.2. In fine-tuned mode it is 0.011 at
    the lower rate and 3.49 at the higher rate, the same jump as on the public photos.
  - Peak GPU memory is 428 MB, below 5 GB. The full run is estimated at about 12 minutes, below 2 hours, from the practice run
    with the same number of photos.
- **Model A is trained, and the evaluation plan is frozen.** The run used the public commit `f73d9a6`, took 11.7 minutes and was
  not interrupted. Its predictions are saved unscored, and their SHA-256 values are in `results/predictions_senet50.json`.
  At 64 pixels, 4 photos are left out of the smaller-faces test, because their faces are already smaller.

## Phase 4, 2026-12-26

- **Model B is trained** with the same code, settings and splits as model A, from the public commit `9453030`. The run took
  21.1 minutes and was not interrupted. Before it, a one-epoch smoke run passed the limits set by the user: finite losses,
  frozen losses of 0.0002 and 0.0003 (limit 3.2), and a peak of 1,077 MB (limit 5 GB).
- **Both records agree:** the same conditions, photo counts and code digest. All 110 files of each model match their SHA-256.
- **Speed:** median detection time was 104 ms with model A and 96 ms with model B. The detector is the same, and the
  difference is within the limit of 20% set by the user, so neither was measured again.

- **The scoring script was written while the student scores were still hidden** (`scripts/compare.py`). It was tested with
  hand-calculated answers, invented data and the public practice photos. It writes the conclusion itself, and only two
  conclusions are possible. `src/attendance/scoring.py` did not change.
- **SciPy has its own environment.** Adding it to the main one would have changed the lock file, and model B must run with
  exactly the code and packages of model A.
- **Details that the plan does not state,** approved by the user on 2026-12-26, before any student score existed:
  - The accuracy of a bootstrap sample is all right photos of the drawn students divided by all their photos. Students
    with more photos count more, as in the primary metric.
  - Differences are model B minus model A. An interval that ends exactly at zero does not exclude zero.
  - The exact binomial interval is Clopper-Pearson. It is always given, not only for a model without errors.
  - Percentiles use NumPy's linear interpolation, and samples come from its default random generator with seed 42.
  - "Before shrinking" uses the main predictions: seed 42, in the mode chosen for each test fold.
  - For the five seeds, results are given for both modes and for the mode chosen with seed 42.
  - Peak training memory is measured in a one-epoch run with full batches, not during the full run.

## Phase 5, 2026-12-26

- **Both models were scored once,** from the public commit `a4946c8`. The results are in `results/comparison.json`, and
  `tests/check_results.py` recalculates them without the scoring script.
- **Photos with more than one detected face, checked after the scores were known.** Both models got S14_P1 and S15_P5 wrong,
  and both photos have two detected faces. The user then looked at the chosen face in all 16 such photos and answered that
  it is the right student in all of them. This was one answer for all 16, not a record for each photo. The first review of
  the photos was also one overall answer. No label, photo, prediction or score was changed.
- **The same photos, checked with numbers** (`scripts/check_chosen_faces.py`, `results/chosen_faces.json`). LVFace without
  training compared every detected face with the student's other photos. The user fixed the rule for a doubtful photo
  before the check ran.
  - One photo is doubtful: **S15_P5**. The chosen face has a similarity of -0.07 to the student, and the other face 0.59. The
    lowest value of the 111 correctly recognised photos is 0.44. This disagrees with the user's answer, and the data
    collector is asked to look at the photo. Until then nothing changes.
  - S14_P1 is not doubtful by the rule, but neither of its faces resembles the student: 0.03 for both.
  - In the other 14 photos the chosen face is clearly the closest.
- **New answers for two photos.** The user looked at S15_P5 and S14_P1 again. These answers replace the earlier one for these
  two photos. They were given after the user had seen the scores and the similarity check, and the data collector has not
  confirmed them yet. The answers for the other 14 photos stay the same.
  - **S15_P5:** the photo shows one person, and the student's face is in the other box. The chosen box is wrong. This
    contradicts the user's earlier answer.
  - **S14_P1:** the chosen box is partly on the student's face. It is the right student, but the box is badly placed.
- **Rules for the correction,** set by the user before the corrected run:
  - S15_P5 gets the status `wrong_face`. As the evaluation plan says for a wrongly chosen face, it is not used for training
    and counts as an error for both models. It is never counted as correct because the other face would have matched.
  - S14_P1 does not change. It is reported as a badly placed face box.
  - The original result stays the main result. The corrected one is reported beside it, whether it is better or worse.
  - The rule for choosing a face stays "largest box". Changing it now would be tuning on the test photos.
- **Another rule for choosing a face, compared but not used.** In the 16 photos with several faces, "highest detector score"
  would choose another face in two. In S15_P5 it would choose the student's face (similarity 0.59 instead of -0.07). In S02_P1
  it would choose a wrong one (0.01 instead of 0.59). In the other 14 both rules choose the same face.
- **Smaller faces:** this result is descriptive. SCface was planned before it was known.
- **The corrected run** used version 2 of the photo status, from the public commit `8240c4c`. Before it, the changed code with
  version 1 reproduced all 110 files of model A's original run exactly. The SHA-256 records were committed before scoring, and
  both models were scored together once, into the files with `_v2` in their names.
  - The main comparison did not change: 109 and 111 of 113 correct, the same four counts and the same conclusion. The only main
    predictions that changed are those of S15_P5, which has none now and counts as an error for both models.
  - The most visible change in the settings: in test fold 5, model A's validation data now prefers the fine-tuned mode, 88 to
    87. In the original run frozen was preferred in all five folds. LVFace-B stays frozen in all five.
  - To score a student run, `HEAD` must be public. For version 2 it may be ahead of the public commit by the two SHA-256
    records and by nothing else.

## Phase 6, 2026-12-26: preparation of the video pilot

- The protocol is a draft in `docs/video_protocol.md`. No recognition model has run on a clip.
- The face detector ran on both clips before the tracking settings were committed, although the plan was to commit them first. The
  settings were not changed after it ran.
- "Cannot tell" was added to the labels, so that an unclear face is not called unknown.

## Phase 6, 2026-12-26: the video pilot is left out

- The user decided to leave the classroom video pilot out of this study. The clips were not labelled.
- In this study, no recognition model had run on either clip, so no result was seen or hidden.
- Only the face detector had run on them. The coding assistant had also seen 20 frames, and how many students the old system
  had marked present.
- `docs/evaluation_plan.md` mentions a video pilot. That plan is frozen and stays unedited. This entry replaces that part.
- The study therefore has no evidence from classroom video, and it does not test the rejection of unknown people.

## Phase 7, 2026-12-27: two public datasets and a third model

- **Added by the user after the student results were known,** because those could not separate the models: Pgu-Face, ChokePoint and
  AdaFace as model C. The plan is `docs/public_plan.md`, with a list of the choices that the user approved. The student results
  stay as they are. SCface is now optional.
- **The new code is separate** (`src/publicsets/`). Every file in `src/attendance/` belongs to the fingerprint of the student runs, and a test checks
  that it did not change.
- **The user approved the plan on 2026-12-27 with two changes, before any recognition model ran on the new data.** (1) "Not met" now needs the
  whole 95% interval above the target; the draft used the observed rate. (2) The main comparison of A and B on ChokePoint is the difference
  in missed passages at portal 2, with the difference in people falsely present beside it.
- **Five changes on 2026-12-28, approved by the user after looking at the Pgu-Face files and before any detection or recognition on them.** (1) Person 206
  is an exact copy of 125 and is removed: 223 people. (2) 22 spelling variants of file names are accepted. (3) The two main tests are "unshaven" and
  "unshaven with sunglasses", and no longer claim another day, because the camera dates contradict the paper for many people. (4) Added,
  descriptive: the accuracy of 39 people with a longer gap. (5) Added: a list of test photos where all three models choose the same wrong
  person, only to look at.
- **Windows began to block PyTorch** on 2026-12-27: Smart App Control refuses `torch_cuda.dll`. The file is unchanged. The security setting
  was not touched. The work moved to Ubuntu under WSL2 with the same package versions (`configs/main_linux.lock.txt`), the way that
  the user chose for TensorFlow in phase 1.
- **AdaFace weights** come from the author's Hugging Face release, which expects RGB. The older files on Google Drive expect BGR.

### Results of the public experiments, 2026-12-28

- **Scored once,** after the SHA-256 record was committed. Separate code (`tests/recount_public.py`), written before scoring, agreed on all 2,119
  comparisons.
- **Seen only after scoring, and nothing was changed because of it:** at portal 1 the right enrolled person was always the closest one, for all three
  models. So no enrolled person could be falsely present there at any threshold, and all three thresholds were set by the second limit alone,
  at most 1% of left-out people accepted. That limit was added while writing the plan. It depends on **one pair of people,** 0012 and
  0026, who look alike to all three models: every accepted left-out passage, at both portals, is one of them marking the other.
- For the same reason, "falsely present" was tested at portal 2 only by the 95 passages of the four unknown people. The left-out rate says more:
  A 6 of 586, B and C 0 of 586.
- The sentence of the script gives the p-value of the sunglasses test as 0.0000. This is rounding: the adjusted value is 0.0000000009.
- **Other repeated people (addition 5):** the list is empty. Close to it are 021 and 029 *(corrected on 2026-12-29)*. In the unshaven photos, A and C
  take 021 for 029, and B and C take 029 for 021. With sunglasses, A takes 021 for 029, and C takes 029 for 021. The cause is not known.
  Nobody was removed.

### Sensitivity analysis, added on 2026-12-29 after the results were known

- **The user approved the results of 2026-12-28 and asked for one extra analysis.** It was added after the results were known, is descriptive, and
  changes no result, threshold, verdict or conclusion. This note was committed before it was calculated.
- **Reason:** the size of model A's missed rate at ChokePoint appears to depend on the pair 0012 and 0026. The analysis removes these people,
  and then each other person in turn, and shows all thresholds. It uses only the saved scores. See the last section of `docs/public_plan.md`.
- **Result:** without 0012, A misses 7 of 564 passages (1.2%), without 0026 5 of 563 (0.9%), and without both 5 of 541 (0.9%). B and C miss none in
  these three cases. B minus A stays below zero, and its interval excludes zero. So the direction stays, but the size of the difference and A's
  "not met" depend on this pair.
- **Not expected:** when any one of the other 23 people is removed, C misses 1 passage, because its margin is very small: threshold 0.4007, lowest similarity of
  an enrolled person 0.4016. A misses 12.3 to 15.1% in these cases, and B none.
- **Checks:** with nobody removed, the script must give the official numbers, or it stops. `tests/recount_sensitivity.py` shares no code with it, was written
  before the results were seen, and agreed on all 4,268 comparisons.

### Correction about person 0002, 2026-12-29

- **Two documents described person 0002 of ChokePoint wrongly.** `docs/public_plan.md` and `docs/public_data.md` said that this unknown person was filmed at
  portal 2 only on 31 May, with 4 walks. The labels show 8 walks: 4 leaving on 14 May and 4 entering on 31 May.
- **Found after scoring,** while the numbers of the paper were checked. All 24 passages of person 0002 were already scored, so no result, threshold,
  verdict or conclusion changes. `results/public_data.json` was right. The user approved the correction.

### One figure with examples of the test data, 2026-12-29

- **The user asked for a figure that shows readers what the test data look like.** Part (a) shows one man from Pgu-Face in the four conditions. Part (b) is
  a line drawing of ChokePoint's two doorways.
- **Only photos that the dataset's article already prints are used,** from its Fig. 1, under CC BY 4.0 (`docs/licences.md`). The first man shown there was
  taken, not chosen by any result. The paper does not give his number in the dataset or say how the models did on him. The photos were only cropped.
- **Not shown:** any student photo, any frame of the student videos and any ChokePoint image. The first two protect the students' privacy. For
  ChokePoint, a drawing explains the setting without showing anyone.
- **No image is in this repository.** The article's figure was downloaded from PubMed Central's service for automated access and is kept outside it.
- **Corrected because of this:** `docs/public_data.md` said that the paper shows none of the faces. No model ran, and no result changes.

### Correction about the first recount, 2026-12-29

- `docs/public_plan.md` called the recount that led to the sensitivity analysis "independent". It was made by a second session of the same AI assistant. The
  user approved the correction. No result changes.

### More example images, a figure of the steps, and shorter statements in the paper, 2026-12-29

This replaces the entry "One figure with examples of the test data" above. No recognition model ran on these images, and no result changes.

- **The user asked for examples from each dataset.** The paper now shows both men in Fig. 1 of the Pgu-Face article, and four example frames from
  ChokePoint's own page: P1E, P1L, P2E and P2L. All were already published by the authors of the datasets, and none was chosen by a result. The paper does not say
  who the people are, give their numbers or say how a model did on them.
- **Students:** no photo and no frame of the student videos is shown. A chart made from `splits/photos_v1.csv` shows one square for each photo, with its fold.
- **If the publisher refuses the ChokePoint frames,** a switch in the paper's source puts the earlier drawing of the doorways in their place. It was tested.
- **A figure of the steps from a photo to a decision.** On 2026-12-29 the face detector ran once on two of the printed Pgu-Face photos, with the code and settings
  of the study, and found one face in each. This is an illustration and not a result, so it is not in `results/`. Embeddings and similarity are drawn as symbols.
- **No image is in this repository.**
- **The statements at the end of the paper were shortened.** These details are no longer in the paper, or only in short form:
  - The user states that the people visible in the background of the student videos also gave consent. As for the students, written confirmation by the collector of the
    data is awaited.
  - The student data that are not public are the photos, videos, face crops, embeddings and trained models.
  - The licences of the weights and datasets are in `docs/licences.md`, and the search for consent statements is in `docs/public_data.md`.
  - Use of the AI assistant (Claude Code, Anthropic): besides writing the code, running the experiments, proposing many rules and drafting the plans and the text, it
    searched the literature. The user set the targets and approved the plans, the correction after scoring and the sensitivity analysis. A second session of the same assistant made the recount
    that led to that analysis. The assistant was not shown the student photos or face crops. It was shown 20 frames of the student videos during preparation, small samples of the two
    public datasets, and the example images of the paper.

### Correction about the threshold and portal 2, 2026-12-29

- `docs/public_plan.md` said that the threshold is saved "before any image of portal 2 is used". The face detector had already run on these images, and no recognition
  model had when the plan was approved. The user approved the correction. No threshold and no result changes.
