# Licences

Read on 2026-12-26. Quotes are exact. This is a record of what the sources say, not legal advice.

| Item | Code | Weights | Clear? |
|---|---|---|---|
| LVFace | MIT | Non-commercial research (README) or MIT (model card) | No, the sources disagree |
| AdaFace | MIT | Non-commercial research | Yes |
| keras-vggface | MIT | Refers to the Oxford web page | No, that page has no weights licence |
| facenet-pytorch (MTCNN) | MIT | No separate licence stated | Mostly |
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
