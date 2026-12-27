"""Calculate and save similarity scores. Nothing here counts right or wrong answers, except to set the threshold at portal 1.

    pguface/<condition>.csv      one row per photo with a face, one column per enrolled person
    chokepoint/portal1.csv       one row per passage with a usable face
    chokepoint/threshold.json    the threshold, set on portal1.csv and saved before any image of portal 2 is used
    chokepoint/portal2.csv       one row per passage
    chokepoint/frames.csv        one row per usable frame of an enrolled person at portal 2
"""

import json
import secrets
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from attendance.experiment import read_scores, write_scores, write_whole
from attendance.photos import read_csv
from publicsets.chokepoint import people
from publicsets.data import CONFIG, Faces, labels
from publicsets.decide import average, choose_threshold

CHUNK = 25  # Passages whose crops are in memory at once


def embed_faces(embedder, faces, keys):
    """{key: embedding} for the images that have a usable face."""
    keys = [k for k in keys if k in faces]
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(keys, embedder(pool.map(lambda k: faces.crop(k, embedder.backbone.crop), keys))))


def pguface(root, embedder, folder):
    faces, rows = Faces(root, "photos"), read_csv(root / "index.csv")
    enrolled = embed_faces(embedder, faces, [r["photo_id"] for r in rows if r["condition"] == CONFIG["pguface"]["enrol"]])
    who = {r["photo_id"]: r["person"] for r in rows}
    gallery, names = np.array([enrolled[k] for k in sorted(enrolled)]), [who[k] for k in sorted(enrolled)]
    for condition in CONFIG["pguface"]["main_tests"] + CONFIG["pguface"]["descriptive"]:
        path = folder / "pguface" / f"{condition}.csv"
        if not path.exists():
            tested = embed_faces(embedder, faces, [r["photo_id"] for r in rows if r["condition"] == condition])
            write_scores(path, names, sorted(tested), np.array([tested[k] for k in sorted(tested)]) @ gallery.T)


def enrol(root, embedder, enrolled):
    """One embedding per enrolled person: the mean of the still photos."""
    faces, rows = Faces(root, "stills"), []
    for person in enrolled:
        mine = embed_faces(embedder, faces, [f"{person}_{kind}" for kind in CONFIG["chokepoint"]["enrol"]])
        if not mine:
            raise ValueError(f"no still photo of person {person} has a usable face")
        rows.append(average(list(mine.values())))
    return np.array(rows)


def passages_with_scores(faces, embedder, passages, gallery):
    """Yield (passage, frame keys, frame scores, passage scores) for the passages with a usable face."""
    for i in range(0, len(passages), CHUNK):
        chunk = passages[i : i + CHUNK]
        found = embed_faces(embedder, faces, [f.key for p in chunk for f in p.frames])
        for p in chunk:
            keys = [f.key for f in p.frames if f.key in found]
            if keys:
                mine = np.array([found[k] for k in keys])
                yield p, keys, mine @ gallery.T, average(mine) @ gallery.T


def table(path, passages, columns):
    """(scores with NaN rows for passages without a face, walkers, sessions) as publicsets/decide.py expects them.

    Unknown walkers get the numbers -1, -2 and so on, in the order of their IDs.
    """
    found, enrolled = read_scores(path), list(columns)
    unknown = sorted({p.person for p in passages} - set(enrolled))
    if not found.keys() <= {p.key for p in passages}:
        raise ValueError("the scores contain an unexpected passage")
    scores = np.array([found.get(p.key, [np.nan] * len(enrolled)) for p in passages])
    walkers = np.array([enrolled.index(p.person) if p.person in enrolled else -1 - unknown.index(p.person) for p in passages])
    names = sorted({p.session for p in passages})
    return scores, walkers, np.array([names.index(p.session) for p in passages])


def threshold_from(path, passages, enrolled):
    scores, walkers, sessions = table(path, passages, enrolled)
    return choose_threshold(scores, walkers, sessions, len(enrolled), CONFIG["chokepoint"]["threshold_limit"])


def chokepoint(root, embedder, folder):
    folder, passages = folder / "chokepoint", labels(root)
    enrolled, _ = people(passages)
    gallery = enrol(root, embedder, enrolled)
    first, second = ([p for p in passages if p.portal == portal] for portal in "12")
    if not (folder / "threshold.json").exists():
        if (folder / "portal2.csv").exists():
            raise ValueError("portal 2 was used before the threshold was saved")
        found = [(p.key, s) for p, _, _, s in passages_with_scores(Faces(root, "portal1"), embedder, first, gallery)]
        write_scores(folder / "portal1.csv", enrolled, [k for k, _ in found], [s for _, s in found])
        chosen = threshold_from(folder / "portal1.csv", first, enrolled)
        # The random value keeps anyone from guessing the threshold from the published SHA-256.
        write_whole(folder / "threshold.json", json.dumps({"threshold": chosen, "salt": secrets.token_hex(32)}).encode())
    if not (folder / "portal2.csv").exists():
        walks, frames = [], []
        for p, keys, by_frame, whole in passages_with_scores(Faces(root, "portal2"), embedder, second, gallery):
            walks.append((p.key, whole))
            if p.person in enrolled:
                frames += zip(keys, by_frame)
        write_scores(folder / "frames.csv", enrolled, [k for k, _ in frames], [s for _, s in frames])
        write_scores(folder / "portal2.csv", enrolled, [k for k, _ in walks], [s for _, s in walks])
