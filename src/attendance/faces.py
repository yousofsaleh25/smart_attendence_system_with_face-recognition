"""Detect one face per photo and make the two crops described in configs/detection.yaml."""

import cv2
import numpy as np


def build_detector(settings):
    from facenet_pytorch import MTCNN  # Imported here because the crop code does not need torch.

    return MTCNN(keep_all=True, min_face_size=settings["min_face_size"], thresholds=settings["thresholds"],
                 factor=settings["factor"], device=settings["device"])


def detect(detector, image):
    """Return every face as {box, score, landmarks}, largest box first. An empty list means none was found."""
    boxes, scores, landmarks = detector.detect(image, landmarks=True)
    if boxes is None:
        return []
    faces = [{"box": np.asarray(b, float), "score": float(s), "landmarks": np.asarray(p, float)}
             for b, s, p in zip(boxes, scores, landmarks)]
    area = lambda face: (face["box"][2] - face["box"][0]) * (face["box"][3] - face["box"][1])
    return sorted(faces, key=area, reverse=True)


def square_crop(image, box, scale, size):
    """Cut a square around the box, padding with black where it leaves the image."""
    centre = np.array([box[0] + box[2], box[1] + box[3]]) / 2
    side = max(1, round(scale * max(box[2] - box[0], box[3] - box[1])))
    left, top = np.round(centre - side / 2).astype(int)
    height, width = image.shape[:2]
    canvas = np.zeros((side, side, 3), np.uint8)
    x0, y0, x1, y1 = max(left, 0), max(top, 0), min(left + side, width), min(top + side, height)
    if x1 > x0 and y1 > y0:
        canvas[y0 - top : y1 - top, x0 - left : x1 - left] = image[y0:y1, x0:x1]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


def similarity_transform(source, target):
    """Least-squares rotation, uniform scale and shift from source points to target points, as a 2x3 matrix.

    This is the transform that skimage's SimilarityTransform estimates in LVFace's code.
    """
    x, y = np.asarray(source, float).T
    one, zero = np.ones_like(x), np.zeros_like(x)
    equations = np.concatenate([np.stack([x, -y, one, zero], 1), np.stack([y, x, zero, one], 1)])
    a, b, tx, ty = np.linalg.lstsq(equations, np.asarray(target, float).T.ravel(), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


def aligned_crop(image, landmarks, template, size):
    return cv2.warpAffine(image, similarity_transform(landmarks, template), (size, size), borderValue=0.0)


def make_crops(image, face, settings):
    vgg, lv = settings["vggface2_224"], settings["lvface_112"]
    return {
        "vggface2_224": square_crop(image, face["box"], vgg["box_scale"], vgg["size"]),
        "lvface_112": aligned_crop(image, face["landmarks"], lv["template"], lv["size"]),
    }
