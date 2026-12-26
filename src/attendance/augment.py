"""Random changes to training crops. The values depend only on the seed, the epoch and the photo.

They do not depend on the model, the fold or the settings, so both models see each photo changed in the same way.
"""

import zlib

import cv2
import numpy as np


def _generator(*parts):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([p if isinstance(p, int) else zlib.crc32(p.encode()) for p in parts])))


def draw(settings, seed, epoch, photo):
    """Draw the values for one photo in one epoch."""
    g = _generator(seed, epoch, photo, "augment")
    return {"flip": bool(g.random() < settings["flip_probability"]), "rotation": g.uniform(*settings["rotation_degrees"]),
            "scale": g.uniform(*settings["scale"]), "shift": (g.uniform(*settings["shift_fraction"]), g.uniform(*settings["shift_fraction"])),
            "brightness": g.uniform(*settings["brightness"]), "contrast": g.uniform(*settings["contrast"])}


def order(seed, epoch, photos):
    """The order in which an epoch goes through the training photos."""
    photos = sorted(photos)
    return [photos[i] for i in _generator(seed, epoch, "order").permutation(len(photos))]


def apply(crop, v):
    """Change one RGB crop: flip, then rotate, scale and shift in one step, then brightness, then contrast around 127.5."""
    size = crop.shape[0]
    if v["flip"]:
        crop = crop[:, ::-1]
    matrix = cv2.getRotationMatrix2D(((size - 1) / 2, (size - 1) / 2), v["rotation"], v["scale"])
    matrix[:, 2] += np.array(v["shift"]) * size
    crop = cv2.warpAffine(np.ascontiguousarray(crop), matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=0.0)
    out = (crop.astype(np.float32) * v["brightness"] - 127.5) * v["contrast"] + 127.5
    return np.clip(out, 0, 255).astype(np.float32)
