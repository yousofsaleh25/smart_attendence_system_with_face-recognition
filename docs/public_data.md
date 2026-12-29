# The two public datasets

Checked on 2026-12-27 and, for Pgu-Face, 2026-12-28. Numbers come from `scripts/prepare_public.py` and are in `results/public_data.json`. All files stay in
`D:\attendance_work\public\`, outside the repository. Exact licence texts are in `docs/licences.md`.

| | ChokePoint | Pgu-Face |
|---|---|---|
| Source | Zenodo record 815657 | Mendeley Data |
| DOI | 10.5281/zenodo.815657 | 10.17632/znpyrgbfdr.1 |
| Licence | CC BY-NC 4.0 (Zenodo); own non-commercial terms on the dataset's site | CC BY 4.0 |
| Required citation | Wong et al., CVPR Workshops, 2011, and a reference to NICTA | Salari and Rostami, Data in Brief 9, 288-291, 2016 |
| Content | Video frames of people walking through two doorways, eye positions, still photos | Four photos of each person |
| People | 29: 23 men, 6 women | 223 Iranian men, aged 16 to 82 (the paper says 224; one is in it twice) |
| Statement of consent | **None found** | **None found** |

**Consent.** We read the Zenodo record, the README, the dataset's site and the arXiv version of the paper for ChokePoint, and the Mendeley
record and the full paper for Pgu-Face. None mentions consent or ethics approval. The ChokePoint paper thanks "all the volunteers who
participated in the recording". The paper must say that no consent statement was found.

Nobody tries to find out who the people are.

**Images in the paper.** *(Corrected twice on 2026-12-29.)* The paper shows only images that the authors of the datasets had already published as examples:

- **Pgu-Face:** the eight photos in Fig. 1 of the dataset's article, two men in four conditions, cropped, CC BY 4.0. Two of these photos also
  appear in the figure of the steps, with the face box, the five points and the face crops that our code made.
- **ChokePoint:** four example frames from the [dataset's own page](https://arma.sourceforge.net/chokepoint/), not cropped, for non-commercial use.

It does not say who these people are, give their numbers or say how a model did on them. Sources and terms are in `docs/licences.md`. The images are not in
this repository. Earlier versions of this file said first that the paper shows none of the faces, and then that it shows one man and no ChokePoint image.

## ChokePoint

**Checksums:** all 25 files of the record, 24 archives and the README, match their MD5 values. The record has no stronger checksum.

**Counted from the 72 label files,** which agrees with the user's count:

| | Portal 1 | Portal 2 | Both |
|---|---|---|---|
| People | 25 | 29: the same 25 and 4 more | 29 |
| Walks: person, sequence and take | 200 | 232 | 432 |
| Passages: one walk seen by one camera | 600 | 681 | 1,281 |
| Labelled frames | 31,714 | 40,577 | 72,291 |

- **Dates, from the README:** portal 1 on 16 April 2010; portal 2 on 14 May (take 1) and 31 May (take 2). The dataset's page only says "one
  month apart".
- **Still photos** (`Still.tar.xz`): 58 photos, a neutral and a smiling one of each of the 29 people, from the front, 4000 x 2672 pixels.
  The camera dates are 16 April 2010 for all 25 people of portal 1, and 14 May for the four others. A sample of three people was
  compared by eye with the labelled faces, and the numbers matched.
- **Eye distance in the labels:** median 27 pixels. 5% are below 16 and 5% above 58.

**Unusual things in the labels**

- **The people of 31 May are 0002, 0003, 0015, 0021 and 0022.** *(Corrected on 2026-12-29.)* The four enrolled people, 0003,
  0015, 0021 and 0022, were filmed at portal 2 only on that day. Person 0002, one of the four unknown people, was filmed there on both days:
  4 walks leaving on 14 May and 4 entering on 31 May. An earlier version said that 0002 was filmed only on 31 May and never leaving. This was
  found after scoring. All 24 passages of 0002 were already scored, and no result changes.
- **15 passages have no label.** 14 are in one place: camera 1 of P2E_S1, take 1. That folder also holds fewer images than the other
  two cameras. The last is person 0012 in P2E_S2, camera 1.
- **A stray label:** person 0004 is labelled in frame 0 of P1L_S1_C3, about 3,600 frames before the walk. Person 0025 has a gap of about 100
  frames in P1L_S1_C2. Neither is corrected.
- **Two labels have only one eye:** frames 2119 and 2557 of P2E_S3_C1.1.
- The number of labelled frames, 72,291, is higher than the 64,204 face images that the dataset's page states. The page does not say why.
- There is never more than one labelled person in a frame.
- **Two labelled images are damaged in the published archive:** frames 211 and 399 of P2E_S1_C3.2 end too early and cannot be read. The
  archive has the right checksum, and the unpacked files equal its content. All other labelled images are complete.
- P2E_S5 and P2L_S5, the crowded sequences, have no labels.

**Missed faces.** The detector ran on 2026-12-27 with the settings of the student photos, after they were committed. No recognition model ran.
All numbers are in `results/public/faces_chokepoint.json`.

| | Images | No face found | Largest box is not the labelled person's | Missed |
|---|---|---|---|---|
| Still photos | 58 | 0 | not checked, no labels | 0 |
| Portal 1 | 31,714 | 16 | 77 | 93 (0.3%) |
| Portal 2 | 40,577 | 223 | 565 | 788 (1.9%) |

- **Every passage has at least 7 usable frames.** So no person will be missed only because no face was found.
- In 539 of the 565 wrong boxes at portal 2, a smaller box does hold the labelled eyes. The plan does not use it.
- At portal 2 the share of missed frames is 2.6% below 30 pixels of eye distance and 0.6% above.
- The two damaged images are among the 223.

## Pgu-Face

**Checksums:** all six files match their SHA-256 values. The user downloaded them by hand on 2026-12-28.

What the paper says:

- Each person has four photos, `img01` to `img04`: session 1 nearly clean-shaven, the same with sunglasses, session 2 unshaven, the same
  with sunglasses.
- The sessions are at least six days apart (the camera dates disagree, see below). All photos are frontal, from 50 to 100 cm, mostly with mobile phones and mostly at night.
- The abstract says "up to two recording sessions", and the rest of the paper says two for everyone.

What we counted, before any detection or recognition:

- **223 people with four photos each, 892 photos.** There are 224 numbered folders, but all four photos of 206 are byte-for-byte those of 125. 206
  is removed. A comparison of small versions of all pictures found no other copies. It would miss one person in two different sets of photos.
- **22 file names are spelled differently,** such as `img 01`, `image 01` and `im01`. Their numbers are clear. Any other name stops the script.
- In a sample of 7 folders, all 28 photos matched the condition in their names.
- **The camera dates do not fit "at least six days" for many people.** 138 of the 223 people have an original capture date for both photos without
  sunglasses:

| Time between the clean-shaven and the unshaven photo | People |
|---|---|
| Under 1 hour | 35 |
| Under 1 day (includes the row above) | 62 |
| Under 6 days (includes both rows above) | 99 |
| 6 days or more | 39 |

  For 121 of the 138, the clean-shaven photo was taken later. Clocks can be wrong, but in the sample some people wear the same clothes in both
  sessions. **So this dataset tests beards and sunglasses, and not another day.** No date of a single person is published.

**Missed faces.** The detector ran on 2026-12-28 with the settings of the student photos, after the corrected plan was committed. All numbers are in
`results/public/faces_pguface.json`.

- **No face was found in 4 of the 892 photos: one in each condition.** All four belong to person 086. Their files are marked as rotated although the
  pictures are upright, so they are read lying on their side. This is not repaired. By the plan, person 086 is an error for all models in every test.
- In 59 photos the detector found more than one box, and the largest one is used. Face positions are not labelled in this dataset, so nobody can count how
  often the largest box is wrong. The zeros for this in the results file mean "not checked".

## Running the models

**Windows blocks PyTorch since 2026-12-27.** Smart App Control refuses `torch_cuda.dll`, a file of PyTorch that is not digitally signed. It worked the
day before, and the file still has its published checksum. The security setting was not changed. As with TensorFlow in phase 1,
the work moved to Ubuntu under WSL2 on the same computer: `configs/main_linux.lock.txt` has the same version of every package as
`configs/main.lock.txt`. The original environment was not touched.

**Check on public FEI photos** (`results/public/model_check.json`): without training, A and B gave the same closest person for all 113 photos as in the
practice run on Windows, and the similarities differed by less than 0.00000001. The detector's boxes moved by at most 0.005 pixels on 19 photos. All existing
tests pass in Ubuntu.
