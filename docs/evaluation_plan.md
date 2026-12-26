# Evaluation plan for the photo comparison

Status: **approved by the user on 2026-12-26,** together with `splits/photos_v1.csv`. Later changes are listed at the end.
When this was approved, no face recognition model had run on any student photo in this study. The video pilot has its own
plan, `docs/video_protocol.md`, written later and before any model runs on a clip.

## Question and data

On photos of 25 enrolled students, how does VGGFace2 SENet50 (model A) compare with LVFace-B (model B) when both are
trained and tested in the same way? Every tested person is an enrolled student, so this says nothing about strangers.

- **Photos:** all 113 rows of `splits/photos_v1.csv`. No photo was left out. See `docs/data_report.md`.
- **Detection failures:** if no face was found, or the wrong one was chosen, the photo cannot be used for training and
  counts as an error for both models when tested. A face was found in all 113 photos and none was reported as wrong, so
  accuracy on all photos and on detected faces will be the same here.
- **Folds:** 5. Known near-duplicates share a fold, and a student's other photos are in different folds. Each photo is
  tested once.

## Models

| | A: VGGFace2 SENet50 | B: LVFace-B |
|---|---|---|
| Input | 224x224, square crop 1.3 times the face box | 112x112, five-point alignment |
| Channels and values | BGR, 0 to 255, minus 91.4953, 103.8827, 131.0912 | RGB, scaled to [-1, 1] |
| Embedding | 2048 values after average pooling | 512 values after the output layers |
| Blocks | 16, in stages of 3, 4, 6 and 3 | 24 |
| Backbone parameters trained in fine-tuned mode | last stage, 3 blocks: 16,521,600 | last 5 blocks: 15,754,240 |

These differences come from the weights. Everything below is the same for both.

- **Head:** the embedding is scaled to length 1 and multiplied by 25 weight vectors, also of length 1, with no bias. The
  result is multiplied by a fixed 30 and trained with cross-entropy, without label smoothing or class weights. Each weight
  vector starts as that student's mean training embedding: the embeddings of the training photos, without augmentation,
  are scaled to length 1, averaged, and scaled to length 1 again.
- **Frozen mode:** only the head is trained.
- **Fine-tuned mode:** the head and the last blocks are trained. SENet50's last stage is 3 of 16 blocks (19%). Five LVFace-B
  blocks are 21% of its blocks and nearly the same number of parameters. LVFace-B's final normalisation and output
  layers stay frozen, because they alone hold 38 million parameters.
- **Batch normalisation** is fully frozen: statistics, scale and shift.
- **Backbones run in evaluation mode, also while training.** This turns off LVFace's random hiding of image patches, for
  which SENet50 has no equivalent, and its gradient checkpointing, which can silently stop fine-tuning.
- If LVFace-B cannot be fine-tuned in 6 GB, model B becomes AdaFace R100 with its last stage (3 of 49 blocks) trained. This
  is decided on memory alone. Everything else in this plan stays the same.

## Training

- AdamW, weight decay 0, batches of 16, constant learning rate, last incomplete batch kept. If 16 photos do not fit in
  memory, gradients are accumulated to 16. Photos are drawn in random order without replacement in each epoch.
- **Augmentation,** on the RGB crop before normalisation, with the same random values for both models: horizontal flip with
  probability 0.5; rotation up to 5 degrees; scale 0.95 to 1.05; shift up to 4% of the width and height; brightness factor
  0.8 to 1.2; contrast factor 0.8 to 1.2. Each value is drawn evenly from its range. Empty areas are black.
- **Testing** uses one crop, with no flip or augmentation.
- **Seeds:** 42 is the main seed, and only its results count. Seeds 43, 44, 45 and 46 only show spread. They reuse the
  settings chosen with seed 42 and repeat only the final training, so they show how much training varies, not how much
  the choice of settings varies.

## Choosing settings

Eight configurations per mode, the same for both models:

| Mode | Head learning rate | Backbone learning rate | Epochs |
|---|---|---|---|
| Frozen | 0.0001, 0.001 | none | 5, 10, 20, 40 |
| Fine-tuned | 0.001 | 0.00001, 0.0001 | 5, 10, 20, 40 |

For each test fold:

1. Train on three of the other four folds and validate on the fourth, for each of the four in turn, with seed 42. If this
   would leave a student with no photo to train on, that student's photos stay in training for that turn.
2. Add up the correct answers over the four turns. The highest total wins. Ties go to fewer epochs, then to the lower
   learning rate.
3. Choose the mode the same way, by comparing the best totals of the two modes. Ties go to frozen.
4. Train on all four folds with the chosen settings and test once on the held-out fold.

Because the learning rate is constant, one 40-epoch run is saved at epochs 5, 10, 20 and 40 instead of training four times.
A test shows that this gives the same result as separate runs.

Settings and mode are chosen separately for each test fold. Choosing them once from all folds would let test photos
influence the choice. Choices are saved before the test predictions are made.

## Keeping the scores hidden until both models are finished

Model A is trained in phase 3 and model B in phase 4. Neither is scored until both are finished, so that A's results
cannot influence the work on B.

- Test predictions are saved outside the repository, in `D:\attendance_work\`, and are not opened. The scripts print only
  how many were saved. The SHA-256 of each file is committed at once, so a later change would be noticed.
- The same holds for validation totals, because a photo that validates in one fold is a test photo in another. The
  scripts use them to choose settings, but save them without showing them until phase 5.
- Training may show the training loss and technical checks, but no accuracy.
- In phase 5, one script checks the SHA-256 values and scores both models together.

## Results to report

- **Primary:** top-1 accuracy over all usable photos, with detection failures as errors, seed 42.
- **Main comparison:** model A against model B, each in the mode chosen by step 3. One two-sided exact McNemar test at 0.05,
  with the counts of photos that only one model gets right. It treats photos as independent, although photos of one student
  are related, so the interval below is always reported beside it.
- **Intervals:** 95%, from 10,000 bootstrap samples of whole students (seed 42, 2.5th and 97.5th percentiles), for each
  accuracy and for the difference. The same samples are used for both models. If a model makes no errors, this interval has
  no width and means nothing, so an exact binomial interval over photos is also given, with its independence assumption.
- **Descriptive only, without tests:** all four combinations of model and mode; accuracy on detected faces; macro-F1, where
  a detection failure is a miss for its student and a false alarm for nobody; results per student; all five seeds.
- **Speed and memory:** batch of 1 on the RTX A3000, 20 warm-up runs, then the median and 95th percentile of 200 runs, for
  detection and for recognition separately. Peak GPU memory in use, for testing and for training.

A difference is claimed only if McNemar gives p < 0.05 **and** the bootstrap interval of the difference excludes zero.
Otherwise the paper says that these data cannot separate the models. That is not evidence that they are equal.

## Practice run on public faces, before any student photo is used

Student scores stay hidden until phase 5, so a bug could go unnoticed until it is too late to fix it cleanly. In phase 3,
before either model runs on student photos, the complete pipeline runs on public photos for both models, from detection to
scoring. The PyTorch port of model A is also checked on public faces.

- **Purpose:** to find bugs only. It does not change the settings, the tuning lists or the choice of models. If it shows a
  problem that is not a bug, work stops and the user decides.
- **Scores** may be viewed freely. They are not reported in the paper, because they are not results of this study.
- **Shape:** 25 people and 113 photos, as in our data: 15 people with 5 photos, 8 with 4 and 2 with 3. The same split code,
  configurations and seed are used.

**Dataset: the FEI Face Database** (https://fei.edu.br/~cet/facedatabase.html), approved by the user on 2026-12-26. It is
downloaded in phase 3, not before.

- It has 14 colour photos of each of 200 people, mostly students and staff, taken in a laboratory in Brazil in 2005 and 2006.
- **Side views are left out.** The set includes full profiles, and a low score on those would look like a bug. FEI's 2006
  report (`iniciacaocientifica_LeoOliveira_2006.pdf` on its site) lists photo 11 as frontal and not smiling, 12 as frontal
  and smiling, and 5 and 6 as turned 10 degrees to each side. It describes four frontal photos, two of them with
  changed lighting. We take those two to be 13 and 14, which the report does not state.
- **Rule for people and photos,** fixed before downloading: people 1 to 25 by number. People 1 to 15 use photos 11, 12, 5, 6
  and 13; people 16 to 23 use 11, 12, 5 and 6; people 24 and 25 use 11, 12 and 5. No photo is replaced because of its score.
- **Check before any model runs:** in each photo, the nose landmark must lie between the eyes, at 25% to 75% of the
  distance from one to the other. If more than 5% fail, or photo 13 is not frontal, the numbering above is wrong: stop
  and ask the user.
- Its terms allow research use, but not distribution or reproduction. The images therefore stay in
  `D:\attendance_work\practice\`, and are never committed or sent to an online service.
- The pretrained models have probably not seen these people. VGGFace2 was collected from web searches, mainly for
  celebrities, and Glint360K was merged from MS-Celeb-1M and Celeb-500K. We cannot rule out an overlap.
- Its plain background and even lighting make it easier than our photos. High accuracy there predicts nothing about ours.
- Not chosen: Georgia Tech (no licence stated), Caltech Faces 1999 (its page names no identity labels), and LFW (news photos
  of public figures, whom the models have probably seen).

**What would suggest a bug,** fixed in advance. The limits of 90%, 5% and 10 points are judgements.

| Check | Suggests a bug if |
|---|---|
| Training labels shuffled, 5 shuffles, each model and mode | mean accuracy is above 8% (chance is 4%) |
| Correct labels, each model and mode | accuracy on detected faces is below 90% |
| Fine-tuned against frozen | fine-tuned is more than 10 points lower |
| Face detection | no face is found in more than 5% of photos |
| Embeddings before training | photos of one person are not more alike, on average, than photos of different people |
| Layers | a trainable tensor does not change, a frozen one does, or the training loss does not fall |
| Same seed twice | the predictions differ |
| Scoring | made-up predictions, with some failed detections, do not give the scores worked out by hand |
| Smaller faces | the box or landmarks do not land on the same facial points after shrinking |

High accuracy alone does not prove that the input is right, because these models can tolerate some mistakes. So these
are also checked directly, on a test image with known colours and points: channel order, value range, crop position, and
the match with LVFace's own alignment code. Swapped channels, a shifted crop and labels moved by one are then introduced on
purpose, to show that the checks notice them.

## Two further descriptive results

Neither changes the primary metric, the main comparison or the choice of settings, and neither gets a significance test.

**No training.** Both models are scored with the head's starting weights and the original backbone, using all four training
folds. Nothing is tuned and no seed is involved. This shows whether training helps.

**Smaller faces.** This shows how recognition changes as faces get smaller. It uses the models of the main comparison,
already trained with seed 42, without retraining or retuning.

1. Shrink the whole test photo so that the longer side of the face box is 64, 32, 24 or 16 pixels, with OpenCV's
   `INTER_AREA`. The new width and height are rounded to whole pixels.
2. Move the original landmarks with it: `new = (old + 0.5) * ratio - 0.5`, where the ratio is new size over old size for
   that axis. Move the face box by `new = old * ratio`, because the square crop is cut along pixel edges. The detector does
   not run again, so this measures recognition and not detection.
3. Make both crops from this one shrunken photo with the normal cropping, which enlarges them with linear interpolation.

- A photo is left out of a size if its face is already smaller than that size. Photos without a usable face are left out
  of all sizes. The number that remain is reported for each size.
- For each size, accuracy on the same photos before shrinking is reported beside it, because the photos differ by size.
- Shrinking imitates distance only. It does not imitate motion blur, pose or lighting, so it does not predict accuracy on
  classroom video.

## Known weaknesses

- 113 photos is few. McNemar needs at least 6 disagreements, all one way, to reach p < 0.05. If both models are close
  to 100%, the comparison cannot separate them.
- The number of occasions is unknown. Test photos may come from the same occasion as training photos, so accuracy may be
  higher than on a new day.
- One person checked the photos and reported no problems overall, without a recorded answer for each. A near-duplicate or
  a wrong label could have been missed.
- With only 25 students, bootstrap intervals tend to be somewhat too narrow.
- The head's scale of 30, the learning rates and the augmentation were set by judgement, without tests on these data. They
  may suit one model better than the other. The equal budget limits this but does not remove it.
- **Training may change little.** The head starts from the mean training embeddings, so the starting loss can be close to
  zero. Training may then change little or partly follow rounding noise, and the comparison may mostly reflect the
  pretrained models. This was seen on the public photos (`results/small_loss.json`). The student photos may differ.
- Hiding the scores depends on nobody opening the saved files early. The recorded SHA-256 values show changes, not reading.

## Changes

Before the first test predictions are saved, this plan may change only to fix an error or a technical obstacle, with a
dated note here. After that, nothing changes without the user's approval and a dated note, and the paper reports it.

**2026-12-26, approved by the user before any face recognition model ran on student photos:**

- **Practice run for both models in phase 3,** not model B in phase 4. Reason: the models share the training code, and a
  bug found in phase 4 would come after this plan is frozen.
- **Extra seeds** reuse the settings chosen with seed 42. Reason: the plan did not say this. Choosing again for each seed
  would mix two kinds of variation and take five times as long.
- **Epochs** are saved from one 40-epoch run. Reason: with a constant learning rate the result is the same, in less time.

**2026-12-26, found while preparing the practice run and approved by the user the same day, before any model ran on student
photos:**

- **Smaller faces:** the face box moves by `old * ratio`. The formula for landmarks was used for the box too. It
  gives `old * ratio - (1 - ratio) / 2`, so model A's crop window moved left and up by up to half a shrunken pixel, and the
  face appeared further right and down inside it. At 16 pixels that is up to 2.4% of the crop. Model B was not affected.
  The error was found by calculating positions on public photos, not from a score.
- **Precision:** both models run and train in 32 bits. LVFace's own code switches to 16 bits inside its layers, which can
  lose small gradients in training. On 24 public faces and 8 random inputs, the lowest cosine similarity between the two
  is 0.99997 (`results/model_b_choice.json`).

**2026-12-26, added at the user's request, before any model ran on student photos:**

- **Known weaknesses** now say that training may change little when the starting loss is close to zero. Reason: seen in the
  practice run. The loss, scale, learning rates and tuning lists stay as they are.
