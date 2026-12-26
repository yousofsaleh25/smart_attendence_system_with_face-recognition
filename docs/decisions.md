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
  approved FEI: its terms allow research use and its people are mostly students and staff. Only frontal or nearly frontal photos are
  used, chosen by number before downloading.
