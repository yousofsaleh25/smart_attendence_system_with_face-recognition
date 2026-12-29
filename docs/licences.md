# Licences

Read on 2026-12-26. Quotes are exact. This is a record of what the sources say, not legal advice.

| Item | Code | Weights | Clear? |
|---|---|---|---|
| LVFace | MIT | Non-commercial research (README) or MIT (model card) | No, the sources disagree |
| AdaFace | MIT | Non-commercial research | Yes |
| keras-vggface | MIT | Refers to the Oxford web page | No, that page has no weights licence |
| facenet-pytorch (MTCNN) | MIT | No separate licence stated | Mostly |
| AdaFace IR-101, WebFace12M (model C) | MIT | Non-commercial research, and the terms of its training photos | Mostly |
| VGGFace2 | none found | No licence found for the models; the dataset has two conflicting ones | No |

What this means for the paper: research use of both model families is supported by what the sources say, but
neither LVFace nor AdaFace weights are clearly free for a university to deploy, and the VGGFace2 weights have no
licence of their own that we could find.

## LVFace

Code, [`LICENSE_CODE.txt`](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/LICENSE_CODE.txt)
at the pinned commit. The copy on Hugging Face is the same.

> MIT License
>
> Copyright (c) 2025 ByteDance Ltd. and/or its affiliates

The rest is the MIT text given at the end of this file.

Weights, [`README.md`](https://github.com/bytedance/LVFace/blob/80bd20c8bb78e56eb708941180d800a27c396a6b/README.md)
at the same commit:

> The code of LVFace is released under the MIT License. There is no limitation for both academic and commercial usage.
>
> The models downloaded from our repo follow the above license policy (which is for non-commercial research purposes only).

**The sources disagree.** The second sentence contradicts the first, and the
[model card](https://huggingface.co/bytedance-research/LVFace/blob/b12702ab1f5c721748e054a66dc90e1edd1f0724/README.md)
that hosts the weights declares `license: mit` while repeating the same README text. We follow the stricter
reading: the weights are for non-commercial research only.

## AdaFace

[`LICENSE`](https://github.com/mk-minchul/AdaFace/blob/e4c9042d4e144dc7f48596697e0894be42fa6bc1/LICENSE), which covers
both parts:

> Pretrained models
>
> The pretrained AdaFace models are free to use for non-commercial research.
>
> Commercial use of the models requires a license from Michigan State University.

> Code
>
> The source code in this repository is released under the MIT License below.
>
> MIT License
>
> Copyright (c) 2022 Minchul Kim

The rest is the MIT text given at the end of this file. The README says the same about the weights.

## AdaFace IR-101 trained on WebFace12M (model C)

Added on 2026-12-27. The weights come from the author's
[Hugging Face release](https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/tree/54f602a0737bd1ee4a4e7e9fd089a485f397fefd).
The AdaFace README calls CVLFace, to which this release belongs, "the **new official repository** for AdaFace". The
[CVLFace code](https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE) is under the MIT licence, "Copyright (c) 2022
Minchul Kim". The model card names no licence for the weights and says:

> Please cite the orignal paper and follow the license of the training dataset.

We follow the stricter reading: the AdaFace terms above, non-commercial research only. The training photos are part of WebFace260M, whose
[paper](https://arxiv.org/abs/2103.04098) says that access is given to applicants who sign a licence, "for research purposes only".

## keras-vggface

This project published the Keras SENet50 weights that the old system uses.

Code, [`LICENSE.txt`](https://github.com/rcmalli/keras-vggface/blob/bee35376e76e35d00aeec503f2f242611a97b38a/LICENSE.txt):

> MIT License
>
> Copyright (c) 2016 Refikcanmalli

The rest is the MIT text given at the end of this file.

Weights, [`README.md`](https://github.com/rcmalli/keras-vggface/blob/bee35376e76e35d00aeec503f2f242611a97b38a/README.md):

> Check Oxford Webpage for the license of the original models.
>
> The code that provided in this project is under MIT License.

The release page that hosts the weight files gives no licence for them.

## VGGFace2

**Models: no licence found.** We checked the current
[Oxford page](https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/), its archived 2018 and 2020 versions, and the
[ox-vgg/vgg_face2](https://github.com/ox-vgg/vgg_face2/tree/921df0a400f599d0b1a201fbfbb9117e6d794e0d) repository, which
has no licence file. None states terms for the trained models.

**Dataset: the sources disagree.** The
[2020 page](http://web.archive.org/web/20200815200244/http://www.robots.ox.ac.uk/~vgg/data/vgg_face2/) says
ShareAlike:

> The VGGFace2 dataset is available to download for commercial/research purposes under a Creative Commons
> Attribution-ShareAlike 4.0 International License. The copyright remains with the original owners of the image.

The [licence file](http://web.archive.org/web/20191017051555/http://www.robots.ox.ac.uk/~vgg/data/vgg_face2/files/licence_vggface2.txt)
from the same site, archived in 2019, does not:

> The dataset is covered under a Creative Commons Attribution 4.0 International license.

The current page has no licence text and says:

> The download links for the VGGFace2 dataset are no longer available from this website.

Whether a dataset licence extends to a model trained on it is not stated by any of these sources.

The 2020 page also carries a caution that belongs in the paper's limitations:

> Caution: We note that the distribution of identities in the VGGFace2 dataset may not be representative of the global
> human population. Please be careful of unintended societal, gender, racial and other biases when training or deploying
> models trained on this data.

## facenet-pytorch

We use only its MTCNN face detector, with the weights inside the package.

Code, [`LICENSE.md`](https://github.com/timesler/facenet-pytorch/blob/787da06156087cd6b616fe6608213722bddc30cd/LICENSE.md):

> MIT License
>
> Copyright (c) 2019 Timothy Esler

The rest is the MIT text given at the end of this file. The project states no separate licence for the detector weights,
which it says were ported from David Sandberg's facenet project.

## torchvision ResNet-50

Used only to look for duplicate photos, never to recognise faces. The code is under the BSD 3-Clause licence. The weights
(`IMAGENET1K_V2`, file `resnet50-11ad3fa6.pth`) were trained on ImageNet. The package's own notice says:

> The pre-trained models provided in this library may have their own licenses or terms and conditions derived from the
> dataset used for training. It is your responsibility to determine whether you have permission to use the models for your
> use case.

We found no separate licence for these weights, could not retrieve ImageNet's terms on 2026-12-26, and do not
redistribute the weights.

## FEI Face Database (for the practice run, downloaded in phase 3)

The [dataset page](https://fei.edu.br/~cet/facedatabase.html), read on 2026-12-26, says:

> The FEI face database is available for research purposes only. Permission to use but not distribute or reproduce this
> database is granted to all researchers.

It asks users to cite C. E. Thomaz and G. A. Giraldi, Image and Vision Computing, 28(6), 902-913, 2010.

## SCface (planned second experiment, not requested or downloaded)

The [release agreement](https://www.scface.org/SCface_release_agreement.pdf), read on 2026-12-26, says among other things:

> The SCface database will not be further distributed, published, copied, or further disseminated in any way or form
> whatsoever, whether for profit or not. This includes further distributing, copying or disseminating to a facility or
> organization unit in the requesting university, organization, or company. SCface images may be used to create new images
> but the downloaded images will not be modified.

> For legal reasons and for the privacy of the database participants, images that can appear in reports, papers, and other
> documents published or released are those with subjectID: 001, 002, 045 or 102 in the SCface database.

> All the images will be used for the purpose of academic or scientific research only.

- The website says that the agreement "should be signed by a full-time staff member (that is, student is not acceptable)".
- Required acknowledgement: "Portions of the research in this paper use the SCface database of facial images. Credit is hereby
  given to the University of Zagreb, Faculty of Electrical Engineering and Computing for providing the database of facial
  images."
- Required citation: Mislav Grgic, Kresimir Delac, Sonja Grgic, SCface - surveillance cameras face database, Multimedia Tools
  and Applications Journal, Vol. 51, No. 3, February 2011, pp. 863-879.
- A copy of every published paper that uses the database must be sent to Prof. Mislav Grgic, who also has the final say on
  what the agreement means.

## ChokePoint (public experiment 2)

Read on 2026-12-27. The [Zenodo record](https://zenodo.org/records/815657) states the licence `cc-by-nc-4.0`, Creative Commons
Attribution-NonCommercial 4.0 International. The [dataset's own site](https://arma.sourceforge.net/chokepoint/) has other terms and names no
Creative Commons licence:

> This dataset ('Licensed Material') is made available to the scientific community for non-commercial research purposes such as academic
> research, teaching, scientific publications or personal experimentation.

> Licensee must include a reference to NICTA and the following publication in any published work that makes use of the Licensed Material: Y.
> Wong, S. Chen, S. Mau, C. Sanderson, B.C. Lovell Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved
> Video-based Face Recognition IEEE Biometrics Workshop, Computer Vision and Pattern Recognition (CVPR) Workshops , pages 81-88. IEEE, June 2011.

> Licensee may not use or distribute the Licensed Material or any derivative work for commercial purposes

> If Licensee alters the content of the Licensed Material or creates any derivative work, Licensee must include in the altered Licensed Material or
> derivative work prominent notices to ensure that any recipients know that they are not receiving the original Licensed Material.

> This original license notice must be retained in all copies or derivatives of the Licensed Material.

> All rights not expressly granted to the Licensee are reserved by NICTA.

We follow both: non-commercial research, with the citation and a reference to NICTA. The dataset is not redistributed. The arXiv version of the paper gives
the pages as 74-81.

**Four example frames in the paper.** *(Added on 2026-12-29. An earlier version of this section said that no image is redistributed.)* They come from the
section "Example" of the dataset's own page, not from the dataset. Each has 240 x 180 pixels and is shown whole and unchanged.

| Label on the page | File, under `https://arma.sourceforge.net/chokepoint/figures/` | SHA-256, first 16 digits |
|---|---|---|
| P1E - Camera 1 | `00000500.jpg` | `827299cbe66c8418` |
| P1L - Camera 1 | `00003627.jpg` | `01f937c6aa7df62d` |
| P2E - Camera 2 | `00001167.jpg` | `a6994449ee0d4104` |
| P2L - Camera 2 | `00002875.jpg` | `cea2b4fbc762711b` |

The page gives no separate terms for these frames, so we apply the terms above. The caption names NICTA and the publication, says "non-commercial use only" and
links to the terms. **Open points:** the terms do not say whether a commercial publisher may print a frame, or whether a link is enough
to retain the licence notice. If the frames may not be printed, or the publisher refuses, one switch
in the paper's source puts a drawing in their place.

## Pgu-Face (public experiment 1)

Read on 2026-12-27. The [Mendeley Data record](https://data.mendeley.com/datasets/znpyrgbfdr/1) states CC BY 4.0:

> You can share, copy and modify this dataset so long as you give appropriate credit, provide a link to the CC BY license, and indicate if changes
> were made, but you may not do so in a way that suggests the rights holder has endorsed you or your use of the dataset. Note that further
> permission may be required for any content within the dataset that is identified as belonging to a third party.

Citations: the dataset, S. R. Salari and H. Rostami, Pgu-Face: a dataset of partially covered facial images, Mendeley Data, V1, 2016,
doi 10.17632/znpyrgbfdr.1; and the paper, S. R. Salari and H. Rostami, Pgu-Face: A dataset of partially covered facial images, Data in Brief 9,
288-291, 2016, doi 10.1016/j.dib.2016.09.002.

**The article,** read on 2026-12-29 in PubMed Central (PMC5024140). Its licence is printed on the first page, with "© 2016 The Authors. Published by
Elsevier Inc.":

> This is an open access article under the CC BY license (http://creativecommons.org/licenses/by/4.0/).

Its Fig. 1 shows two men in the four conditions ("Example image's of two subject's in the four different countenance"). Our paper reproduces
all eight photos *(updated on 2026-12-29: first only the four of the first man)*, cropped and not changed in any other way, with credit, the licence and a link to
it. The figure of the steps repeats two of them, with the face box and points drawn on them and with the face crops. The file is `gr1.jpg` of PMC5024140, SHA-256
`c83be25e76eb4f00...`. We found no statement on consent in the
article or in its two supplementary files, which are conflict-of-interest forms. The licence covers copyright, not consent.

## MIT text shared by LVFace, AdaFace, keras-vggface and facenet-pytorch

The wording after the copyright line is identical in all four files.

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
