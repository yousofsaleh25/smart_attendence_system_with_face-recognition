# Phase 1 audit

Checked on 2026-12-26. **Phase 1 is not complete: the old Keras model has not been run**, because Windows blocks
TensorFlow. Every other check passed. The scripts below can be run again, and `docs/setup.md` says how.

## Failed: the Keras reference model does not run

- `import tensorflow` stops with "An Application Control policy has blocked this file". Windows Smart App Control is on,
  and the Windows Code Integrity log names it as the reason (events 3033 and 3077).
- TensorFlow's Windows files are not digitally signed. All 60 of its binary files match the hashes published in the
  package, so the download is intact. A newer TensorFlow already on this machine is blocked too.
- We did not change or work around the security setting.
- Not checked as a result: loading SENet50 into the old `models.py`, running it, and comparing its embeddings with
  those of `Final_Model/model.h5`. The PyTorch port in phase 3 needs a reference to be compared with, so it is blocked
  until there is another way to run this model.

## Inputs: passed

`scripts/audit_inputs.py`, evidence in `results/audit_inputs.json`. Hashes of every photo are in `private/`.

| Checked | How | Result |
|---|---|---|
| Photos are readable | All pixels decoded by two libraries, JPEG end marker present | 113 of 113 |
| Photo counts | Counted per student | 25 students: 15 with 5 photos, 8 with 4, 2 with 3 |
| Photo details | File headers | All RGB JPEG, 20 image sizes, shorter side 344 to 1090 pixels, no EXIF |
| Dates in filenames | Counted | 91 photos on 2022-03-23, 22 on 2022-04-01, no student has both |
| Identical files | SHA-256 | None. Near-duplicates are checked in phase 2 |
| `test.mp4` | Every frame decoded | 724 of 724 frames, 352x640, 30 fps, 24.13 s |
| `test2.mp4` | Every frame decoded | 748 of 748 frames, 352x640, 30 fps, 24.93 s |

## Old model: file checks passed

`scripts/check_env.py keras_ref`, evidence in `results/env.json`. These checks read files and do not need TensorFlow.

- All 329 backbone tensors in `Final_Model/model.h5` are identical to the original VGGFace2 SENet50 release. The old
  training therefore did not change the backbone, and the downloaded file is the one the old system used.
- The added layers are dense layers of 512, 128 and 25 units, with dropout of 0.4 and 0.1.
- It was trained on 112 faces of 25 students, so one photo was lost. The training code watches training accuracy and
  has no validation data.

## Main environment and LVFace-B: passed

`scripts/check_env.py main`, evidence in `results/env.json`.

- Python 3.11.9 and torch 2.6.0+cu124 on an RTX A3000 Laptop GPU with 6 GB. A small forward and backward pass gives the
  same loss and gradients on the GPU and the CPU.
- The LVFace code is at the pinned commit. The weights match the published SHA-256, load with `weights_only=True`, and
  leave no weights missing or unexpected.
- LVFace-B has 113,833,472 parameters. On random input it gives repeatable embeddings of 512 values, using 475 MB of
  GPU memory for 4 images without gradients.
- The SENet50 weights have no published hash. The size matches the release page, and the contents match as above.

## Privacy protection: passed

`scripts/check_private.py` runs before every commit. `tests/test_check_private.py` shows that it blocks bad commits and
allows clean ones, using invented names. It detected all 50 real folder names (25 Arabic and 25 English) in a local test.
It ignores complete SHA hashes, because their letters can match a short name by chance.
It does not know other spellings of a name, and `git commit --no-verify` skips it.

## For later phases

1. **LVFace fine-tuning can fail silently (phase 4).** The LVFace-B configuration turns on gradient checkpointing in
   PyTorch's older, re-entrant mode. If the early blocks are frozen, the trainable blocks get no gradients, and PyTorch
   only gives a warning. In a small random model, 0 of 22 trainable tensors had a gradient with checkpointing on, and
   22 of 22 with it off. Use `use_reentrant=False` or turn it off, and test that every trainable tensor changes.
2. **LVFace hides patches during training (phase 4).** In training mode it replaces 10% of image patches with a mask
   token. Its configuration says 5%, but the code ignores that value. Model A has nothing similar, so decide in the
   evaluation plan whether to turn it off for a fair comparison.
3. **The VGGFace2 weights have no licence that we could find (paper).** Its dataset has two conflicting ones, and
   Oxford no longer offers the dataset. See `docs/licences.md`.
4. **Smart App Control may block other unsigned packages.** Test each new package before relying on it.
