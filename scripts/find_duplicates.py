"""Rank every pair of photos by how alike the whole pictures are, so that a person can judge the top ones.

Three general measures, none of them a face model:
  * pHash: 63 bits of the low image frequencies, which survive resizing and recompression;
  * dHash: 64 bits of left-to-right brightness changes;
  * cosine similarity of ResNet-50 ImageNet features of the whole picture.
Each pair is also compared with one photo mirrored, and the closer result is kept.

Every measure ranks all pairs, and a pair's position is its best rank in any of them, so a pair that only
one measure finds still comes near the top. Writes private/pairs.csv with all pairs. Prints counts only.
"""

import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance.photos import PRIVATE, load_photo_map, read_rgb, run_safely, write_csv


def phash(gray):
    low = cv2.dct(np.float32(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)))[:8, :8].ravel()[1:]
    return low > np.median(low)


def dhash(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(int)
    return (small[:, 1:] > small[:, :-1]).ravel()


def features(images):
    """ImageNet features of the whole picture, resized without cropping so that nothing is left out."""
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (weights.transforms().mean, weights.transforms().std))
    batch = torch.stack([torch.from_numpy(cv2.resize(i, (224, 224), interpolation=cv2.INTER_AREA).copy()) for i in images])
    batch = (batch.permute(0, 3, 1, 2).float() / 255 - mean) / std
    with torch.inference_mode():
        out = torch.cat([model(part) for part in batch.split(16)])
    return torch.nn.functional.normalize(out).numpy()


def rank_pairs(ids, images):
    """Return one row per pair, most alike first."""
    mirrored = [i[:, ::-1] for i in images]
    grays = [[cv2.cvtColor(np.ascontiguousarray(i), cv2.COLOR_RGB2GRAY) for i in group] for group in (images, mirrored)]
    p, d = (np.array([[h(g) for g in group] for group in grays]) for h in (phash, dhash))
    f = np.stack([features(images), features(mirrored)])
    pairs = np.array(list(combinations(range(len(ids)), 2)))
    a, b = pairs.T
    bits = lambda h: np.minimum((h[0, a] != h[0, b]).sum(1), (h[0, a] != h[1, b]).sum(1))
    measures = {"phash": bits(p), "dhash": bits(d),
                "cosine": np.maximum((f[0, a] * f[0, b]).sum(1), (f[0, a] * f[1, b]).sum(1))}
    # Rank 1 is the most alike. Tied pairs share the better rank.
    ranks = np.stack([np.searchsorted(np.sort(v), v) + 1 for v in (measures["phash"], measures["dhash"], -measures["cosine"])])
    best, total = ranks.min(0), ranks.sum(0)
    rows = [{"photo_a": ids[a[k]], "photo_b": ids[b[k]], "same_student": int(ids[a[k]][:3] == ids[b[k]][:3]),
             "phash": int(measures["phash"][k]), "dhash": int(measures["dhash"][k]),
             "cosine": round(float(measures["cosine"][k]), 4), "best_rank": int(best[k])}
            for k in np.lexsort((total, best))]
    return [{"position": n} | row for n, row in enumerate(rows, 1)]


def main():
    photos = load_photo_map()
    rows = rank_pairs([p["photo_id"] for p in photos], [read_rgb(p) for p in photos])
    write_csv(PRIVATE / "pairs.csv", rows, list(rows[0]))
    print(f"{len(rows)} pairs ranked, {sum(r['same_student'] for r in rows)} of them within one student")
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
