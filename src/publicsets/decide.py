"""Decisions and error counts of docs/public_plan.md, on plain arrays. No model and no file is used here.

`scores` holds one row per passage and one column per enrolled person: cosine similarities. A passage without a usable
face has a row of NaN and leads to no decision.
"""

import numpy as np


def average(embeddings):
    """The mean of embeddings of length 1, scaled to length 1 again: one enrolled person, or one passage."""
    mean = np.asarray(embeddings).mean(0)
    return mean / np.linalg.norm(mean)


def best(scores):
    """(position of the highest score, that score) for each row. A tie goes to the lower ID. No face: (-1, -inf)."""
    scores = np.asarray(scores, float)
    seen = ~np.isnan(scores).any(1)
    filled = np.where(seen[:, None], scores, -np.inf)
    return np.where(seen, filled.argmax(1), -1), np.where(seen, filled.max(1), -np.inf)


def marked(scores, threshold):
    """The person each passage marks as present, or -1. The score must be higher than the threshold."""
    person, score = best(scores)
    return np.where(score > threshold, person, -1)


def without_own_column(scores, walker):
    """Scores of enrolled walkers after each has been removed from the list of enrolled people."""
    scores = np.array(scores, float)
    seen = ~np.isnan(scores).any(1)
    scores[np.arange(len(scores)), walker] = -np.inf
    scores[~seen] = np.nan
    return scores


def count(scores, walker, session, people, threshold):
    """Every error, as whole numbers per person.

    `walker` is the position of the person who walks, or -1 - n for unknown person n. `session` numbers the sessions.
        missed          passages of an enrolled person that do not mark this person
        falsely_present sessions in which someone else's passage marks this enrolled person, whose own passages are ignored
        left_out        passages of an enrolled person that mark anyone after this person is removed from the enrolled people
        unknown         passages of an unknown person that mark anyone
    """
    walker, session = np.asarray(walker), np.asarray(session)
    who, known, sessions = marked(scores, threshold), walker >= 0, len(set(session.tolist()))
    left = np.full(len(walker), -1)
    left[known] = marked(without_own_column(np.asarray(scores)[known], walker[known]), threshold)
    false = {(p, s) for p, s, w in zip(who.tolist(), session.tolist(), walker.tolist()) if p >= 0 and p != w}
    false_by_known = {(p, s) for p, s, w in zip(who.tolist(), session.tolist(), walker.tolist()) if p >= 0 and p != w and w >= 0}
    right = best(scores)[0] == walker
    unknown = sorted({-1 - w for w in walker[~known].tolist()})
    per = lambda flags: [int(np.sum(flags & (walker == p))) for p in range(people)]
    return {
        "passages": per(known), "right_person_is_closest": per(right & known), "missed": per((who != walker) & known), "left_out": per((left >= 0) & known),
        "sessions": [sessions] * people, "falsely_present": [sum(p == q for q, _ in false) for p in range(people)],
        "falsely_present_by_enrolled_walkers_only": [sum(p == q for q, _ in false_by_known) for p in range(people)],
        "unknown_passages": [int(np.sum(walker == -1 - n)) for n in unknown], "unknown": [int(np.sum((walker == -1 - n) & (who >= 0))) for n in unknown],
    }


def choose_threshold(scores, walker, session, people, limit):
    """The lowest threshold at which both kinds of false marks stay within `limit` on these passages.

    Both fall as the threshold rises, and they change only at scores that would cause a false mark. So it is enough to try
    those scores: at a threshold equal to a score, this score is no longer accepted.
    """
    scores, walker = np.asarray(scores, float), np.asarray(walker)
    if (walker < 0).any():
        raise ValueError("the threshold is set with enrolled people only")
    person, score = best(scores)
    candidates = sorted({-1.0, *score[(person >= 0) & (person != walker)].tolist(), *(s for s in best(without_own_column(scores, walker))[1].tolist() if s > -np.inf)})
    for threshold in candidates:
        errors = count(scores, walker, session, people, threshold)
        if (sum(errors["left_out"]) <= limit * sum(errors["passages"]) and sum(errors["falsely_present"]) <= limit * sum(errors["sessions"])):
            return threshold
    raise ValueError("no threshold keeps the limit")


TINY = 1e-9  # An interval end this close to a limit lies on it. Rounding in the last digit must not decide.


def verdict(rate, interval, target):
    """The only two verdicts of the plan. "Not met" needs the whole interval above the target."""
    return {"verdict": "not met" if interval[0] > target + TINY else "not established", "observed_rate_is_above_target": bool(rate > target + TINY)}


def excludes_zero(interval):
    """An interval that ends at zero does not exclude it."""
    return bool(interval[0] > TINY or interval[1] < -TINY)


def holm(p_values):
    """Holm's adjusted p-values, in the order given."""
    order, adjusted, highest = np.argsort(p_values, kind="stable"), [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        highest = max(highest, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = highest
    return adjusted
