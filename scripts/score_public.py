"""Count the errors of all three models together, once, as docs/public_plan.md says.

    python scripts/score_public.py practice           imitation datasets, any time; prints only
    python scripts/score_public.py public --score     after approval; writes results/public/

With --score it refuses unless the plan is approved, everything is committed and public, the SHA-256 record is committed, and
every saved file matches it. The student results are only read, and results of different datasets are never pooled.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.experiment import read_scores, write_whole
from attendance.photos import ROOT, WORK, read_csv, run_safely
from attendance.scoring import top_people
from paired_stats import ALPHA, binomial_interval, bootstrap_interval, draw_people, mcnemar
from publicsets.chokepoint import people
from publicsets.data import CONFIG, ROOTS, labels
from publicsets.decide import best, count, excludes_zero, holm, verdict
from publicsets.predict import table, threshold_from
from run_experiment import git
from run_public import RECORD, RUNS, approved_commit, digest_of

LETTERS = "ABC"
PAIRS = [("B", "A"), ("C", "A"), ("C", "B")]  # Differences are the first minus the second.


def share(errors, total, draws):
    return {"count": sum(errors), "of": sum(total), "rate": sum(errors) / sum(total), "people_with_any": sum(e > 0 for e in errors), "people": len(errors),
            "bootstrap_95": bootstrap_interval(errors, total, draws),
            "people_with_any_exact_95": binomial_interval(sum(e > 0 for e in errors), len(errors))}


def difference(first, second, total, draws):
    change = [a - b for a, b in zip(first, second)]
    return {"difference": sum(change) / sum(total), "bootstrap_95": bootstrap_interval(change, total, draws)}


# Pgu-Face

def conclusion(only_a, only_b, adjusted, change):
    """The only two conclusions the plan allows for a main test."""
    low, high = change["bootstrap_95"]
    numbers = (f"Holm-adjusted exact McNemar p = {adjusted:.4f}, difference B minus A = {100 * change['difference']:+.1f} points, "
               f"95% bootstrap interval {100 * low:+.1f} to {100 * high:+.1f} points")
    if adjusted < ALPHA and excludes_zero((low, high)):
        better, worse = ("B", "A") if change["difference"] > 0 else ("A", "B")
        return {"difference_claimed": True, "text": f"Model {better} recognised more of these photos than model {worse} ({numbers}). This applies to these people and photos only."}
    return {"difference_claimed": False, "text": f"These photos cannot separate the two models ({numbers}). This does not show that the models are equal."}


def longer_gap_people(root):
    """The list that was fixed before the run. Its SHA-256 is in the settings; the imitation dataset has an invented list."""
    data, wanted = (root / "longer_gap.txt").read_bytes(), CONFIG["pguface"]["longer_gap"]
    people_listed = data.decode().split()
    if root == ROOTS["pguface"] and (hashlib.sha256(data).hexdigest() != wanted["sha256"] or len(people_listed) != wanted["people"]):
        raise ValueError("the list of people with a longer gap is not the one in the settings")
    return people_listed


def longer_gap(right, persons, listed):
    """The accuracy of each model on the listed people only. No difference, no test."""
    keep = [persons.index(p) for p in listed]
    draws, ones = draw_people(len(keep)), [1] * len(keep)
    chosen = {m: [r[i] for i in keep] for m, r in right.items()}
    return {m: {"correct": sum(r), "of": len(r), "accuracy": sum(r) / len(r), "bootstrap_95": bootstrap_interval(r, ones, draws), "exact_binomial_95": binomial_interval(sum(r), len(r))}
            for m, r in chosen.items()}


def same_wrong_person(photos):
    """Test photos where all three models choose the same wrong person: perhaps one person under two numbers. Only listed."""
    chosen = {}
    for photo, condition, model, person, right in photos:
        chosen.setdefault((photo, condition), {})[model] = (person, right)
    return [{"photo": photo, "condition": condition, "person": photo.split("_")[0], "all_models_chose": c["A"][0]}
            for (photo, condition), c in chosen.items() if c["A"][0] and not c["A"][1] and len({person for person, _ in c.values()}) == 1]


def score_pguface(root, folders):
    settings, rows, report, photos = CONFIG["pguface"], read_csv(root / "index.csv"), {}, []
    persons = sorted({r["person"] for r in rows})
    faces = {r["key"]: r for r in read_csv(root / "detections/photos.csv")}
    of = {c: {r["person"]: r["photo_id"] for r in rows if r["condition"] == c} for c in {r["condition"] for r in rows}}
    no_face = lambda condition: sum(faces[k]["usable"] != "yes" for k in of[condition].values())
    draws, tests, gap, listed = draw_people(len(persons)), {}, {}, longer_gap_people(root)
    for condition in settings["main_tests"] + settings["descriptive"]:
        mine, right = of[condition], {}
        if sorted(mine) != persons:
            raise ValueError(f"{condition}: not every person has a photo")
        for m in LETTERS:
            path = folders[m] / "pguface" / f"{condition}.csv"
            scores = read_scores(path)
            with open(path, encoding="utf-8") as stream:
                names = next(csv.reader(stream))[1:]
            if set(scores) != {k for k in mine.values() if faces[k]["usable"] == "yes"}:
                raise ValueError(f"{condition} {m}: photos are missing or unexpected")
            guess = {k: names[i] for k, i in top_people(scores).items()}
            right[m] = [int(guess.get(mine[p]) == p) for p in persons]
            photos += [[mine[p], condition, m, guess.get(mine[p], ""), right[m][i]] for i, p in enumerate(persons)]
        ones, seen = [1] * len(persons), [faces[mine[p]]["usable"] == "yes" for p in persons]
        counts = {"both right": sum(a and b for a, b in zip(right["A"], right["B"])), "only A right": sum(a > b for a, b in zip(right["A"], right["B"])),
                  "only B right": sum(b > a for a, b in zip(right["A"], right["B"])), "both wrong": sum(not a and not b for a, b in zip(right["A"], right["B"]))}
        report[condition] = {
            "photos": len(persons), "photos_without_a_detected_face": no_face(condition),
            "models": {m: {"correct": sum(r), "accuracy": sum(r) / len(r), "bootstrap_95": bootstrap_interval(r, ones, draws), "exact_binomial_95": binomial_interval(sum(r), len(r)),
                           "accuracy_on_detected_faces": sum(r) / sum(seen)} for m, r in right.items()},
            "differences": {f"{x} minus {y}": difference(right[x], right[y], ones, draws) for x, y in PAIRS}, "counts_A_and_B": counts}
        if condition in settings["main_tests"]:
            gap[condition] = longer_gap(right, persons, listed)
            tests[condition] = mcnemar(counts["only A right"], counts["only B right"])
    for (condition, p), adjusted in zip(tests.items(), holm(list(tests.values()))):
        entry = report[condition]
        entry["main_test"] = {"exact_mcnemar_p": p, "holm_adjusted_p": adjusted,
                              **conclusion(entry["counts_A_and_B"]["only A right"], entry["counts_A_and_B"]["only B right"], adjusted, entry["differences"]["B minus A"])}
    enrolled_without_face = no_face(settings["enrol"])
    return {"people": len(persons), "enrolled_photos_without_a_detected_face": enrolled_without_face, **report,
            "longer_gap": {"what": "descriptive, no test and no claim: the dates may be wrong", "people": len(listed), **gap},
            "same_wrong_person_in_all_models": same_wrong_person(photos)}, photos


# ChokePoint

def judge(kind, result, target):
    """One verdict on one target, as a sentence."""
    entry, (low, high) = verdict(result["rate"], result["bootstrap_95"], target), result["bootstrap_95"]
    caution = " This interval is too narrow, because it draws only the absent people, so the verdict needs caution." if kind == "falsely_present" else ""
    entry["text"] = (f"Target of at most {100 * target:g}% {kind.replace('_', ' ')}: {entry['verdict']}. The observed rate, {100 * result['rate']:.1f}% ({result['count']} of {result['of']}), "
                     f"was {'above' if entry['observed_rate_is_above_target'] else 'not above'} the target; 95% bootstrap interval {100 * low:.1f} to {100 * high:.1f}%.{caution}")
    return entry


def main_comparison(missed, present):
    """The only two conclusions the plan allows about A and B at ChokePoint. Both differences are B minus A."""
    show = lambda d: f"{100 * d['difference']:+.1f} points, 95% bootstrap interval {100 * d['bootstrap_95'][0]:+.1f} to {100 * d['bootstrap_95'][1]:+.1f} points"
    differ = excludes_zero(missed["bootstrap_95"])
    if differ:
        fewer, more = ("B", "A") if missed["difference"] < 0 else ("A", "B")
        text = f"Model {fewer} missed fewer passages of enrolled people than model {more} (B minus A: {show(missed)})."
    else:
        text = f"These recordings do not show that the models differ in missed passages (B minus A: {show(missed)}). This does not show that they are equal."
    text += f" The difference in people falsely present was {show(present)}; that interval is too narrow. A model can miss fewer people by accepting more. This applies to these people and doorways only."
    return {"measure": "missed, B minus A, portal 2, all cameras", "missed": missed, "falsely_present": present, "difference_claimed": differ, "text": text}


KINDS = {"missed": "passages", "falsely_present": "sessions", "left_out": "passages"}


def summary(errors, draws):
    """All error counts of one model on one set of passages, with intervals over whole people."""
    result = {kind: share(errors[kind], errors[total], draws) for kind, total in KINDS.items()}
    result["right_person_is_closest"] = share(errors["right_person_is_closest"], errors["passages"], draws)
    result["falsely_present_by_enrolled_walkers_only"] = sum(errors["falsely_present_by_enrolled_walkers_only"])
    result["unknown_accepted"] = {"count": sum(errors["unknown"]), "of": sum(errors["unknown_passages"]), "per_person": [f"{a} of {b}" for a, b in zip(errors["unknown"], errors["unknown_passages"])]}
    return result


def by_size(root, folder, passages, enrolled, draws):
    """Single frames of enrolled people at portal 2: is the right person closest? A frame without a usable face is an error."""
    edges, scores = CONFIG["chokepoint"]["eye_distance_edges"], read_scores(folder / "chokepoint/frames.csv")
    guess = top_people(scores)
    names = [f"below {edges[0]}", *(f"{a} to {b}" for a, b in zip(edges, edges[1:])), f"{edges[-1]} and more"]
    right, found, total = (np.zeros((len(names), len(enrolled)), int) for _ in range(3))
    for p in passages:
        for f in p.frames if p.person in enrolled else ():
            if f.eye_distance is not None:
                group, k = int(np.searchsorted(edges, f.eye_distance, side="right")), enrolled.index(p.person)
                right[group, k] += guess.get(f.key) == k
                found[group, k] += f.key in guess
                total[group, k] += 1
    return {n: {"frames": int(t.sum()), "people": int((t > 0).sum()), "frames_without_a_usable_face": int((t - d).sum()), "right_person_is_closest": int(r.sum()) / int(t.sum()),
                "bootstrap_95": bootstrap_interval(r, t, draws)} for n, r, d, t in zip(names, right, found, total) if t.sum()}


def score_chokepoint(root, folders):
    settings, passages = CONFIG["chokepoint"], labels(root)
    enrolled, unknown = people(passages)
    first, second = ([p for p in passages if p.portal == portal] for portal in "12")
    draws, size = draw_people(len(enrolled)), len(enrolled)
    frontal = lambda p: settings["frontal"][p.session.rsplit("_C", 1)[0]] == int(p.camera)
    groups = {"portal 2, all cameras": second, "portal 2, most frontal camera": [p for p in second if frontal(p)],
              **{f"portal 2, camera {c}": [p for p in second if p.camera == c] for c in "123"},
              "portal 2, entering": [p for p in second if p.direction == "E"], "portal 2, leaving": [p for p in second if p.direction == "L"]}
    report, errors, lines = {"people_enrolled": size, "people_unknown": len(unknown), "models": {}}, {}, []
    for m in LETTERS:
        folder = folders[m] / "chokepoint"
        threshold = json.loads((folder / "threshold.json").read_text("utf-8"))["threshold"]
        if threshold != threshold_from(folder / "portal1.csv", first, enrolled):
            raise ValueError(f"{m}: the saved threshold does not follow from portal 1")
        calibration = count(*table(folder / "portal1.csv", first, enrolled), size, threshold)
        scores, walkers, sessions = table(folder / "portal2.csv", second, enrolled)
        entry = {"threshold": threshold, "portal 1, where the threshold was set": summary(calibration, draws)}
        for name, chosen in groups.items():
            keep = np.array([p in chosen for p in second]) if len(chosen) < len(second) else np.ones(len(second), bool)
            errors[m, name] = count(scores[keep], walkers[keep], sessions[keep], size, threshold)
            entry[name] = summary(errors[m, name], draws)
        main = entry["portal 2, all cameras"]
        entry["verdicts"] = {k: judge(k, main[k], target) for k, target in settings["targets"].items()}
        known = np.array([p.person in enrolled for p in second])
        for day, take in (("2010-05-14", "1"), ("2010-05-31", "2")):
            keep = known & np.array([p.take == take for p in second])
            if keep.any():
                part = count(scores[keep], walkers[keep], sessions[keep], size, threshold)
                entry[f"missed on {day}"] = {"count": sum(part["missed"]), "of": sum(part["passages"])}
        entry["single_frames_by_eye_distance"] = by_size(root, folders[m], second, enrolled, draws)
        report["models"][m] = entry
        person, top = best(scores)
        lines += [[p.key, m, p.person in enrolled, enrolled[q] if q >= 0 else "", format(s, ".6f") if q >= 0 else "", s > threshold] for p, q, s in zip(second, person, top)]
    name = "portal 2, all cameras"
    report["passages_without_a_usable_face"] = {f"portal {n}": len(ps) - len(read_scores(folders["A"] / f"chokepoint/portal{n}.csv")) for n, ps in (("1", first), ("2", second))}
    report["differences"] = {f"{x} minus {y}": {k: difference(errors[x, name][k], errors[y, name][k], errors[x, name][total], draws)
                                                for k, total in {**KINDS, "right_person_is_closest": "passages"}.items()} for x, y in PAIRS}
    main = report["differences"]["B minus A"]
    report["main_comparison_of_A_and_B"] = main_comparison(main["missed"], main["falsely_present"])
    return report, lines


# Model C on the student photos

def score_students(folder):
    from attendance.dataset import open_photos
    from compare import Released, accuracy, right_photos

    report = {"what": "added after the student results were known; descriptive, no test"}
    for name, version in (("students", ""), ("students_v2", "_v2")):
        photos = Released(open_photos(name))
        draws, right = draw_people(len(photos.people)), {"C": right_photos(photos, read_scores(folder / f"{name}.csv"))}
        for r in read_csv(ROOT / f"results/per_photo{version}.csv"):
            for m in "AB":
                right.setdefault(m, set())
                if r[f"{m}_no_training"] == r["student_id"]:
                    right[m].add(r["photo_id"])
        report["original" if name == "students" else "corrected"] = {m: accuracy(photos, right[m], draws) for m in LETTERS}
    return report


def committed(folders):
    """Check every saved file against the committed SHA-256 record."""
    approved_commit()
    record = json.loads(git("show", f"HEAD:{RECORD}"))["runs"]
    for name, folder in folders.items():
        kind, _ = name.split("_")
        found = {f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.rglob("*") if f.is_file() and f.name != "run.json"}
        if record[name]["code_sha256"] != digest_of(kind):
            raise ValueError(f"{name} ran with other code, settings or detections")
        if record[name]["sha256"] != found:
            raise ValueError(f"files of {name} changed since they were recorded")


def write_table(path, header, rows):
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows([header, *rows])
    write_whole(path, text.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", choices=["practice", "public"])
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.data == "practice":
        digest = digest_of("practice")
        folders = {m: WORK / "runs/public_practice" / f"{m}_{digest[:12]}" for m in LETTERS}
        print(json.dumps({"data": "PRACTICE: imitation made from public FEI photos. Not a result.", "pguface": score_pguface(ROOTS["practice_pguface"], folders)[0],
                          "chokepoint": score_chokepoint(ROOTS["practice_chokepoint"], folders)[0]}, indent=1))
        return 0
    if not args.score:
        raise ValueError("the public datasets are scored only with --score, after all three models are finished")
    runs = {f"{kind}_{m}": WORK / "runs" / f"public_{kind}" / m for kind, letters in RUNS.items() for m in letters}
    committed(runs)
    folders, output = {m: runs[f"public_{m}"] for m in LETTERS}, ROOT / "results/public"
    pguface, photos = score_pguface(ROOTS["pguface"], folders)
    chokepoint, lines = score_chokepoint(ROOTS["chokepoint"], folders)
    write_table(output / "pguface_per_photo.csv", ["photo_id", "condition", "model", "closest_person", "right"], photos)
    write_table(output / "chokepoint_per_passage.csv", ["passage", "model", "enrolled", "closest_person", "similarity", "accepted"], lines)
    for name, report in (("pguface", pguface), ("chokepoint", chokepoint), ("students_model_c", score_students(runs["students_C"]))):
        write_whole(output / f"{name}.json", (json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps({c: pguface[c]["main_test"] for c in CONFIG["pguface"]["main_tests"]}, indent=1))
    print(json.dumps({**{m: e["verdicts"] for m, e in chokepoint["models"].items()}, "main": chokepoint["main_comparison_of_A_and_B"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
