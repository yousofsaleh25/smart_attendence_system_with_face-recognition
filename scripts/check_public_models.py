"""Check model C and the new pipeline on public FEI photos. Writes results/public/model_check.json.

    python scripts/check_public_models.py input       model C: loading, colour order, scaling, alignment
    python scripts/check_public_models.py same        the new code against the saved practice run of models A and B
    python scripts/check_public_models.py pipeline    after run_public.py practice A, B and C: scores of the imitation datasets
    python scripts/check_public_models.py report

No student photo and no Pgu-Face or ChokePoint image is used. FEI scores only test the code and are not results.
"""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from attendance.dataset import PRACTICE, open_photos
from attendance.experiment import read_scores, write_whole
from attendance.faces import build_detector, detect
from attendance.photos import ROOT, WORK, read_csv, run_safely
from attendance.scoring import top_people
from publicsets.data import CROPS, ROOTS, labels
from publicsets.models import MODELS, Embedder

PARTS = WORK / "runs/public_practice/checks"
# AdaFace repository at e4c9042d, face_alignment/mtcnn_pytorch/src/align_trans.py: points for a 96x112 crop, moved right by
# 8 pixels for the square crop that the models take.
ADAFACE_POINTS = np.array([[30.29459953, 51.69630051], [65.53179932, 51.50139999], [48.02519989, 71.73660278], [33.54930115, 92.3655014], [62.72990036, 92.20410156]]) + [8, 0]


def separation(photos, names, embeddings):
    """How far apart photos of one person and of different people are, and how often the nearest other photo is the same person."""
    who = np.array([photos.label[n] for n in names])
    cosine, same = embeddings @ embeddings.T, who[:, None] == who[None]
    np.fill_diagonal(same, False)
    other = who[:, None] != who[None]
    d_prime = (cosine[same].mean() - cosine[other].mean()) / np.sqrt((cosine[same].var() + cosine[other].var()) / 2)
    np.fill_diagonal(cosine, -1)
    return {"same_person": round(float(cosine[same].mean()), 4), "different_people": round(float(cosine[other].mean()), 4), "separation": round(float(d_prime), 2),
            "nearest_is_same_person": round(float((who[cosine.argmax(1)] == who).mean()), 4)}


def check_input():
    photos, embedder = open_photos("practice"), Embedder("C")
    names, model, device = sorted(photos.detected), embedder.model, embedder.device
    crops = [photos.crop(n, "lvface_112") for n in names]
    prepared = embedder.backbone.prepare(crops[:4])
    hand = torch.tensor(np.stack([(c.astype(np.float64) / 255 - 0.5) / 0.5 for c in crops[:4]]).transpose(0, 3, 1, 2))
    with torch.no_grad():
        few = prepared.to(device)
        whole, split = model(few), model.late(model.early(few))
        single = torch.cat([model(x[None]) for x in few])
    kinds = {
        "RGB in [-1, 1], as planned": crops,
        "colours swapped (BGR)": [c[..., ::-1] for c in crops],
        "crop moved by 12 pixels": [np.roll(c, 12, 1) for c in crops],
        "not aligned: upside down": [c[::-1] for c in crops],
    }
    results = {k: separation(photos, names, embedder(v)) for k, v in kinds.items()}
    prepare = embedder.backbone.prepare
    for name, change in (("values in [0, 1]", lambda x: (x + 1) / 2), ("values in [0, 255]", lambda x: (x + 1) * 127.5)):
        embedder.backbone.prepare = lambda images: change(prepare(images))
        results[name] = separation(photos, names, embedder(crops))
    embedder.backbone.prepare = prepare
    planned = results["RGB in [-1, 1], as planned"]["separation"]
    return {"photos": len(names), "embedding_size": int(whole.shape[1]), "parameters": sum(p.numel() for p in model.parameters()), "input_variants": results,
            "checks": {
                "every weight has a place in the model and none is left over": True,  # load_state_dict(strict=True) has passed.
                "the prepared input equals (x / 255 - 0.5) / 0.5 in RGB order": bool(torch.allclose(prepared.double(), hand, atol=1e-6)),
                "the two parts together equal the whole model": bool(torch.equal(whole, split)),
                "a photo gives the same embedding alone and in a batch (cosine above 0.99999)": bool(torch.nn.functional.cosine_similarity(whole.double(), single.double()).min() > 0.99999),
                "the crop uses AdaFace's own five points (0.001 pixel)": bool(np.abs(ADAFACE_POINTS - CROPS["lvface_112"]["template"]).max() < 1e-3),
                "every changed input separates people worse than the planned one": all(v["separation"] < planned for k, v in results.items() if "planned" not in k)}}


def check_same():
    """The new embedder, and the 'no training' path that model C will use, must repeat the practice run made with the old code."""
    from run_public import without_training

    photos, report = open_photos("practice"), {}
    for letter in "AB":
        name = MODELS[letter].name
        folder, = (WORK / "runs/practice").glob(f"{name}_*")
        old, new = read_scores(folder / "predictions/no_training.csv"), without_training(photos, letter)
        largest = max(abs(a - b) for p in old for a, b in zip(old[p], new[p])) / 30
        report[letter] = {"photos": len(new), "same_closest_person": sum(top_people(old)[p] == g for p, g in top_people(new).items()), "largest_difference_in_cosine": largest}
    scores = without_training(photos, "C")
    right = sum(g == photos.label[p] for p, g in top_people(scores).items())
    settings = yaml.safe_load((ROOT / "configs/detection.yaml").read_text("utf-8"))["detector"]
    detector, moved = build_detector(settings), []
    torch.set_num_threads(1)  # As in detect_public.py
    for row in read_csv(PRACTICE / "detections.csv")[::6]:
        box = detect(detector, photos.original(row["photo_id"]))[0]["box"]
        moved.append(float(np.abs(box - [float(row[k]) for k in ("x1", "y1", "x2", "y2")]).max()))
    return {"no_training_A_and_B": report, "model_C": {"photos": len(scores), "right": right}, "detector": {"photos": len(moved), "largest_move_in_pixels": round(max(moved), 3)},
            "checks": {"A and B repeat the earlier practice run (cosine within 0.001, same people)": all(r["largest_difference_in_cosine"] < 1e-3 and r["same_closest_person"] == r["photos"] for r in report.values()),
                       "model C is right on at least 90% of the practice photos": right >= 0.9 * len(scores),
                       "the detector finds the same boxes as before (0.1 pixel)": max(moved) < 0.1}}


def check_pipeline():
    from run_public import digest_of
    from score_public import LETTERS, score_chokepoint, score_pguface

    folders = {m: WORK / "runs/public_practice" / f"{m}_{digest_of('practice')[:12]}" for m in LETTERS}
    pguface, chokepoint = score_pguface(ROOTS["practice_pguface"], folders)[0], score_chokepoint(ROOTS["practice_chokepoint"], folders)[0]
    bare = {m: pguface["session2_bare"]["models"][m]["accuracy"] for m in LETTERS}
    main = {m: chokepoint["models"][m]["portal 2, all cameras"] for m in LETTERS}
    first = {m: chokepoint["models"][m]["portal 1, where the threshold was set"] for m in LETTERS}
    rng, chance = np.random.default_rng(0), {}
    for m in LETTERS:  # With the enrolled people's names shuffled, the scores must fall to chance.
        scores = np.array(list(read_scores(folders[m] / "chokepoint/portal1.csv").values()))
        names = [k.split("@")[0] for k in read_scores(folders[m] / "chokepoint/portal1.csv")]
        people = sorted(set(names))
        chance[m] = float(np.mean([np.mean([people[order[i]] == n for i, n in zip(scores.argmax(1), names)]) for order in (rng.permutation(len(people)) for _ in range(200))]))
    return {"people": {"pguface": pguface["people"], "chokepoint": chokepoint["people_enrolled"] + chokepoint["people_unknown"]}, "passages": len(labels(ROOTS["practice_chokepoint"])),
            "pguface_accuracy": {c: {m: round(v["accuracy"], 3) for m, v in pguface[c]["models"].items()} for c in ("session2_bare", "session2_sunglasses", "session1_sunglasses")},
            "chokepoint_portal_2": {m: {"closest_right": round(e["right_person_is_closest"]["rate"], 3), **{k: round(e[k]["rate"], 3) for k in ("missed", "falsely_present", "left_out")}, "unknown_accepted": e["unknown_accepted"]["per_person"]} for m, e in main.items()},
            "shuffled_names": {m: round(v, 3) for m, v in chance.items()},
            "checks": {"at least 90% right without a bar over the eyes": min(bare.values()) >= 0.9,
                       "the right person is closest in at least 90% of passages": min(e["right_person_is_closest"]["rate"] for e in main.values()) >= 0.9,
                       "at portal 1 the threshold keeps both kinds of false marks at 1%": all(e[k]["rate"] <= 0.01 for e in first.values() for k in ("left_out", "falsely_present")),
                       "with shuffled names at most 8% are right (chance is 4%)": max(chance.values()) <= 0.08}}


def main():
    task, folder = sys.argv[1], PARTS
    if task != "report":
        result = {"input": check_input, "same": check_same, "pipeline": check_pipeline}[task]()
        write_whole(folder / f"{task}.json", json.dumps({"system": platform.system(), "torch": torch.__version__, **result}).encode())
        print(json.dumps(result, indent=1))
        return 0 if all(result["checks"].values()) else 1
    report = {"data": "Public FEI photos. These numbers test the code and are not results of the study.",
              **{t: json.loads((folder / f"{t}.json").read_text("utf-8")) for t in ("input", "same", "pipeline")}}
    write_whole(ROOT / "results/public/model_check.json", (json.dumps(report, indent=2) + "\n").encode())
    flags = [c for t in ("input", "same", "pipeline") for c in report[t]["checks"].values()]
    print(f"{sum(flags)} of {len(flags)} checks pass")
    return 0 if all(flags) else 1


if __name__ == "__main__":
    sys.exit(run_safely(main))
