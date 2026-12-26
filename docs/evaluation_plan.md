# Evaluation plan for the photo comparison

Status: **draft of 2026-12-26, waiting for the user's approval.** No face recognition model has run on any student photo.
The video pilot has its own plan, `docs/video_protocol.md`, written later and before any model runs on a clip.

## Question and data

On photos of 25 enrolled students, how does VGGFace2 SENet50 (model A) compare with LVFace-B (model B) when both are
trained and tested in the same way? Every tested person is an enrolled student, so this says nothing about strangers.

- **Photos:** every row of `splits/photos_v1.csv`. Only corrupt photos and photos of the wrong student are left out.
- **Detection failures:** if no face was found, or the wrong one was chosen, the photo cannot be used for training and
  counts as an error for both models when tested.
- **Folds:** 5. Near-duplicates share a fold, and a student's other photos are in different folds. Each photo is tested once.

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
  vector starts as the mean embedding of that student's training photos, without augmentation.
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
- **Seeds:** 42 is the main seed, and only its results count. Seeds 43, 44, 45 and 46 only show spread.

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

Settings and mode are chosen separately for each test fold. Choosing them once from all folds would let test photos
influence the choice. Choices are saved before the test predictions are made.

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

## Known weaknesses

- About 113 photos is few. McNemar needs at least 6 disagreements, all one way, to reach p < 0.05. If both models are close
  to 100%, the comparison cannot separate them.
- Test photos may come from the same occasion as training photos, so accuracy may be higher than on a new day.
- With only 25 students, bootstrap intervals tend to be somewhat too narrow.
- The head's scale of 30, the learning rates and the augmentation were set by judgement, without tests on these data. They
  may suit one model better than the other. The equal budget limits this but does not remove it.
- Model A's test results will exist before model B is trained. Model B's settings are therefore fixed here in advance.

## Changes

Before the first test score exists, this plan may change only to fix an error or a technical obstacle, with a dated note
here. After that, nothing changes without the user's approval and a dated note, and the paper reports the change.
