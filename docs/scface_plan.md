# Plan for a second experiment: SCface

**Optional since 2026-12-27.** `docs/public_plan.md` now comes first.

Status: **planned on 2026-12-26, before any face recognition model ran on student photos.** The data have not been requested
or downloaded, and no code exists. The student experiment in `docs/evaluation_plan.md` does not change.

Facts about SCface were read on 2026-12-26 on [its website](https://www.scface.org/), in its release agreement and in its
paper: M. Grgic, K. Delac, S. Grgic, SCface - surveillance cameras face database, Multimedia Tools and Applications, 51(3),
863-879, 2011.

## Question

How do the two pretrained models compare on small, low-quality faces from surveillance cameras, at each distance?

This experiment is secondary and descriptive. It was added after the practice run on public photos, where both models got
every photo right. Easy photos cannot separate the models.

## Data

- **People:** all 130.
- **Enrolment:** the one visible-light frontal mugshot of each person (`subjectID_frontal.jpg`).
- **Test images:** visible cameras 1 to 5 at 4.20, 2.60 and 1.00 m. That is 650 images per distance and 1,950 in total.
- **Left out:** all infrared images (cameras 6, 7 and 8) and the images of rotated heads.
- The owners already cropped the camera images around the face, to 100x75, 144x108 and 224x168 pixels from far to near.
  The mugshots are 1,600x1,200 pixels.

This matches the "DayTime" test that the owners propose.

## Method

- No training and no tuning. Both models use their original pretrained weights, in 32 bits.
- The detector, its settings, the choice of the largest face, and the crop method of each model are those of the student
  experiment. The owners' hand-marked face points are not used.
- Each test image goes to the person whose mugshot embedding has the highest cosine similarity to it. A tie goes to the
  lower ID.
- This compares pretrained models only. One mugshot per person is too little to repeat the student training.

## Results

For each distance and model:

- **Top-1 accuracy** over all 650 images, and the difference between the models. The 95% intervals come from 10,000 bootstrap
  samples of whole people (seed 42), with the same samples for both models.
- **An image without a detected face is an error for both models.** If no face is found in a mugshot, all test images of that
  person are errors for both. The number of images without a detected face is reported at each distance, and so is the
  number of such mugshots.
- **Accuracy on detected faces** is reported beside it.

There is no significance test. These results are never pooled with the student results.

## Order

1. The code is written after phase 4 and tested on the public FEI photos.
2. Both models are run and scored together, once, after phase 5.
3. The result is reported whatever it shows.

If access is refused, or has not arrived when the paper is otherwise ready, SCface is left out and `docs/decisions.md`
records why.

## Limits

- **People:** students, professors and employees of one faculty in Zagreb, Croatia, aged 20 to 75. The source describes all of
  them as "Caucasians". The website counts 115 men and 15 women, and the paper 114 and 16. They do not represent Iraqi
  students.
- **Age of the data:** the images were taken from 16 to 20 January 2006, with cameras of that time.
- **One session:** all images were collected over five days, so changes in appearance over time are not tested.
- **Distance is not the only difference.** The paper notes that images at 1.00 m show more of the top of the head. A lower
  score there would not be caused by image size alone.
- **Tight cropping:** the detector may miss faces in images this small, and model A's square crop may reach beyond the image,
  where it is filled with black.
- **The pretrained models may have been developed with similar data,** including surveillance images. We cannot rule it out.
- It tests single images of people who stopped at marked positions. It does not show how well attendance would work.

## Access and rules

- The website requires a cover letter on the institution's letterhead and an agreement signed by a full-time staff member.
  A student may not sign. **Neither has been sent.** The user arranges both. The coding assistant never signs or sends them.
- The agreement has one signature, of "the researcher", and forbids passing the images on, also within the same
  university. It does not say whether someone else may use the images under a staff member's signature. The owner,
  Prof. Mislav Grgic, decides how it is read, so **the owner must be asked before anyone but the signer uses the data.**
- Images stay in `D:\attendance_work\scface\`. They are never committed, shared or uploaded, and neither is anything made from
  them that shows a face. The downloaded files are not modified.
- The coding assistant is an online service, so it does not open the images.
- Only persons 001, 002, 045 and 102 may appear in a paper.
- The birth dates that come with the database are not used.
- The paper includes the required acknowledgement and citation (`docs/licences.md`), and the published paper is sent to the
  owner.
