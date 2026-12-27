"""ChokePoint: read the labels, and name the walks, sessions and image files.

A walk is one person in one sequence and one take. A passage is one walk past one camera, and gives one decision. A session is
one sequence seen by one camera, with both takes together: everyone who walks in it could be marked present in it.
"""

import re
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field

import numpy as np

NAME = re.compile(r"P([12])([EL])_S([1-4])_C([123])(?:\.([12]))?")


@dataclass
class Frame:
    video: str  # Folder of the images, for example P2E_S1_C1.1
    number: str
    person: str
    eyes: np.ndarray  # Labelled eye centres, one row per eye. Two labels in the dataset have only one eye.

    @property
    def key(self):
        return f"{self.video}/{self.number}"

    @property
    def eye_distance(self):
        return float(np.linalg.norm(self.eyes[0] - self.eyes[1])) if len(self.eyes) == 2 else None


@dataclass
class Passage:
    person: str
    portal: str
    direction: str
    sequence: str
    camera: str
    take: str  # Portal 2 was recorded on two days. Portal 1 has one take, "1".
    frames: list = field(default_factory=list)

    @property
    def key(self):
        return f"{self.person}@P{self.portal}{self.direction}_S{self.sequence}_C{self.camera}.{self.take}"

    @property
    def session(self):
        return f"P{self.portal}{self.direction}_S{self.sequence}_C{self.camera}"

    @property
    def walk(self):
        return f"{self.person}@P{self.portal}{self.direction}_S{self.sequence}.{self.take}"


def read_labels(folder):
    """Every passage of the labelled sequences with its frames, in a fixed order."""
    passages = {}
    for file in sorted(folder.glob("*.xml")):
        match = NAME.fullmatch(file.stem)
        if not match:
            raise ValueError(f"unexpected label file {file.stem}")
        portal, direction, sequence, camera, take = match.groups()
        for frame in ElementTree.parse(file).getroot().iter("frame"):
            people = frame.findall("person")
            if len(people) > 1:
                raise ValueError(f"{file.stem}: more than one person is labelled in a frame")
            for person in people:
                passage = Passage(person.attrib["id"], portal, direction, sequence, camera, take or "1")
                eyes = [[float(e.attrib["x"]), float(e.attrib["y"])] for tag in ("leftEye", "rightEye") if (e := person.find(tag)) is not None]
                passages.setdefault(passage.key, passage).frames.append(
                    Frame(file.stem, frame.attrib["number"], passage.person, np.array(eyes)))
    return [passages[k] for k in sorted(passages)]


def people(passages):
    """(people at portal 1, who are enrolled; people seen only at portal 2, who are unknown)."""
    first, second = ({p.person for p in passages if p.portal == portal} for portal in "12")
    if not first <= second:
        raise ValueError("someone at portal 1 is not at portal 2")
    return sorted(first), sorted(second - first)


def is_labelled_person(box, eyes):
    """The chosen face counts as the labelled person's if every labelled eye lies inside its box."""
    return bool(len(eyes)) and all(box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in eyes)
