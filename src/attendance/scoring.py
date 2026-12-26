"""Turn saved predictions into scores. Refuses to do so for photos whose scores are hidden."""


class ScoresHidden(Exception):
    """Raised instead of calculating a score for student photos before phase 5."""


def require_visible(photos):
    if photos.scores_hidden:
        raise ScoresHidden("scores on student photos stay hidden until phase 5")


def top_people(predictions):
    """{photo: position of the highest score}. A tie goes to the lower ID."""
    return {photo: max(range(len(scores)), key=lambda k: (scores[k], -k)) for photo, scores in predictions.items()}


def score(photos, predictions):
    """Accuracy, macro-F1 and results per person over every usable photo.

    A photo without a detected face has no prediction. It is an error: a miss for its person, a false alarm for nobody.
    """
    require_visible(photos)
    if set(predictions) != photos.detected:
        raise ValueError("there must be one prediction for each photo with a detected face, and no other")
    guess = top_people(predictions)
    people = range(len(photos.people))
    right = {p: guess.get(p) == label for p, label in photos.label.items()}
    f1 = []
    for person in people:
        hits = sum(right[p] for p, label in photos.label.items() if label == person)
        photos_of = sum(label == person for label in photos.label.values())
        named = sum(g == person for g in guess.values())
        f1.append(2 * hits / (photos_of + named) if photos_of + named else 0.0)
    return {
        "photos": len(right), "correct": sum(right.values()), "accuracy": sum(right.values()) / len(right),
        "accuracy_on_detected_faces": sum(right[p] for p in photos.detected) / len(photos.detected), "macro_f1": sum(f1) / len(f1),
        "correct_per_person": {photos.people[k]: sum(right[p] for p, label in photos.label.items() if label == k) for k in people},
    }
