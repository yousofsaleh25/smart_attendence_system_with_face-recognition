"""Why the training loss on the public practice photos is so small, and what training does then.

    python scripts/explain_loss.py senet50     adds to results/small_loss.json

Nothing here changes a setting. Other optimisers appear only as controls, to find the cause. Public photos only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attendance import augment
from attendance.photos import ROOT, run_safely
from attendance.splits import inner_splits, outer_split
from practice_checks import folder, shuffled
from run_experiment import prepare

SEED, EPOCHS = 42, 40


def loss_of(trainer, embeddings, head, photos, labels):
    target = torch.tensor([labels[p] for p in photos], device=trainer.device)
    return F.cross_entropy(trainer.logits(embeddings, head).double(), target).item()


def starting_loss(trainer, train):
    """The loss before any step, with the planned head and with random heads."""
    index, plain = trainer.plain()
    rows, labels = [index[p] for p in train], trainer.photos.label
    head = trainer.first_head(train, labels)
    noise = torch.Generator().manual_seed(0)
    random = [loss_of(trainer, plain[rows], torch.randn(head.shape, generator=noise).cuda(), train, labels) for _ in range(5)]
    return {"mean-embedding head": loss_of(trainer, plain[rows], head, train, labels), "random heads, mean of 5": float(np.mean(random))}


def without_training(trainer, base):
    """The loss of the untouched starting head in each epoch. It changes only because the random image changes differ.

    Compared with the saved losses of the 20 frozen validation runs with the lower rate.
    """
    names, index = sorted(trainer.crops), trainer.plain()[0]
    epochs = [trainer.embed([trainer.changed(SEED, e, p) for p in names]) for e in range(1, EPOCHS + 1)]
    rose, rose_untrained, lower, ratio = 0, 0, 0, []
    for t in range(1, 6):
        for v, train, _ in inner_splits(trainer.photos.rows, t, trainer.photos.detected):
            head = trainer.first_head(train, trainer.photos.label)
            rows = [index[p] for p in train]
            untouched = [loss_of(trainer, e[rows], head, train, trainer.photos.label) for e in (epochs[0], epochs[-1])]
            saved = json.loads((base / "losses" / f"test{t}_val{v}_frozen_0.json").read_text())
            rose += saved[-1] > saved[0]
            rose_untrained += untouched[1] > untouched[0]
            lower += saved[-1] < untouched[1]
            ratio.append(saved[-1] / untouched[1])
    train = outer_split(trainer.photos.rows, 1)[0]
    head, rows = trainer.first_head(train, trainer.photos.label), [index[p] for p in train]
    spread = [loss_of(trainer, e[rows], head, train, trainer.photos.label) for e in epochs]
    return {"runs": 20, "loss rose from first to last epoch, trained": rose, "the same without any training": rose_untrained,
            "trained loss below untrained loss in the last epoch": lower, "trained / untrained in the last epoch, median": float(np.median(ratio)),
            "untrained loss over 40 epochs, lowest and highest": [min(spread), max(spread)]}


def gradients(trainer, train, labels):
    """Gradient sizes in the first step, how far AdamW moves each weight, and how exact 32-bit gradients are."""
    photos = augment.order(SEED, 1, train)[:16]
    x = trainer.tensor([trainer.changed(SEED, 1, p) for p in photos])
    target = torch.tensor([labels[p] for p in photos], device=trainer.device)
    start = trainer.first_head(train, labels)
    trainer.reset()
    found = {}
    for bits, kind in ((32, torch.float32), (64, torch.float64)):
        trainer.model.to(kind)
        head = start.detach().clone().to(kind).requires_grad_(True)
        for p in trainer.late.values():
            p.requires_grad_(True)
            p.grad = None
        with torch.no_grad():
            early = trainer.model.early(x.to(kind))
        F.cross_entropy(trainer.logits(trainer.model.late(early), head), target).backward()
        found[bits] = {"head": head.grad.flatten().double(), "backbone": torch.cat([p.grad.flatten().double() for p in trainer.late.values()])}
        for p in trainer.late.values():
            p.requires_grad_(False)
            p.grad = None
    trainer.model.to(torch.float32)
    trainer.reset()
    result = {}
    for part in ("head", "backbone"):
        g, exact = found[32][part].abs(), found[64][part]
        step = g / (g + 1e-8)  # AdamW's first step as a share of the learning rate, with its default epsilon.
        some = step[:: max(1, len(step) // 1_000_000)]
        result[part] = {"median gradient": float(g[:: max(1, len(g) // 1_000_000)].median()), "largest gradient": float(g.max()),
                        "median first step / learning rate": float(some.median()), "weights moved by over half the learning rate": float((some > 0.5).double().mean()),
                        "error of 32-bit gradient / its size": float((found[32][part] - exact).norm() / exact.norm())}
    return result


def first_steps(trainer, train, labels, kind, parts=("head", "backbone")):
    """Loss on the unchanged training photos after 0 to 6 steps with the higher fine-tuning rates."""
    trainer.reset()
    head = trainer.first_head(train, labels).clone().requires_grad_("head" in parts)
    for p in trainer.late.values():
        p.requires_grad_("backbone" in parts)
    groups = [{"params": [head], "lr": 1e-3}] * ("head" in parts) + [{"params": list(trainer.late.values()), "lr": 1e-4}] * ("backbone" in parts)
    optimizer = {"AdamW": lambda: torch.optim.AdamW(groups, weight_decay=0), "SGD": lambda: torch.optim.SGD(groups),
                 "AdamW with a large epsilon": lambda: torch.optim.AdamW(groups, weight_decay=0, eps=1e-2)}[kind]()
    order, path = augment.order(SEED, 1, train), []
    images = [trainer.crops[p] for p in train]
    for step in range(7):
        path.append(loss_of(trainer, trainer.embed(images), head.detach(), train, labels))
        few = order[16 * step : 16 * step + 16]
        if not few:
            break
        optimizer.zero_grad()
        with torch.no_grad():
            early = trainer.model.early(trainer.tensor([trainer.changed(SEED, 1, p) for p in few]))
        F.cross_entropy(trainer.logits(trainer.model.late(early), head), torch.tensor([labels[p] for p in few], device=trainer.device)).backward()
        optimizer.step()
    for p in trainer.late.values():
        p.requires_grad_(False)
    trainer.reset()
    return path


def main():
    model = sys.argv[1]
    trainer, _ = prepare("practice", model)
    train, mixed = sorted(outer_split(trainer.photos.rows, 1)[0]), shuffled(trainer.photos, 1)(1)
    true = trainer.photos.label
    report = {
        "starting loss": starting_loss(trainer, train),
        "frozen, lower rate": without_training(trainer, folder(trainer.photos, model)),
        "first step": {"correct labels": gradients(trainer, train, true), "shuffled labels": gradients(trainer, train, mixed)},
        "loss after 0 to 6 steps, higher fine-tuning rate": {
            "AdamW, as planned": first_steps(trainer, train, true, "AdamW"),
            "AdamW, head only": first_steps(trainer, train, true, "AdamW", ("head",)),
            "AdamW, backbone only": first_steps(trainer, train, true, "AdamW", ("backbone",)),
            "control: AdamW with epsilon 0.01": first_steps(trainer, train, true, "AdamW with a large epsilon"),
            "control: SGD": first_steps(trainer, train, true, "SGD"),
            "AdamW, as planned, shuffled labels": first_steps(trainer, train, mixed, "AdamW"),
        },
    }
    path = ROOT / "results/small_loss.json"
    whole = json.loads(path.read_text("utf-8")) if path.exists() else {"photos": "public practice photos (FEI), not results of the study"}
    whole[model] = report
    path.write_text(json.dumps(whole, indent=2) + "\n", "utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(run_safely(main))
