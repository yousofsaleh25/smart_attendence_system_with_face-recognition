"""Train the head, with or without the last blocks of a backbone. The same code serves both models.

Nothing here knows which photos are tested, and nothing calculates accuracy.
"""

import torch
from torch.nn import functional as F

from attendance import augment
from attendance.repeatable import make_repeatable


class Trainer:
    def __init__(self, backbone, photos, config, device="cuda"):
        make_repeatable()
        self.backbone, self.photos, self.config, self.device = backbone, photos, config, device
        self.model = backbone.build(device)
        self.late = backbone.late_parameters(self.model)
        self.start = {k: p.detach().cpu().clone() for k, p in self.late.items()}
        self.crops = {p: photos.crop(p, backbone.crop) for p in sorted(photos.detected)}
        self._plain, self._changed, self._early, self._early_seed = None, {}, {}, None

    # Images and embeddings

    def tensor(self, images):
        return self.backbone.prepare(images).to(self.device)

    def changed(self, seed, epoch, photo):
        return augment.apply(self.crops[photo], augment.draw(self.config["augmentation"], seed, epoch, photo))

    def embed(self, images):
        """Embeddings with the current weights, in batches, without gradients."""
        size = self.config["training"]["batch"]
        with torch.no_grad():
            return torch.cat([self.model.late(self.model.early(self.tensor(images[i : i + size])))
                              for i in range(0, len(images), size)])

    def plain(self):
        """Original embeddings of all photos without augmentation: {photo: row}, matrix."""
        if self._plain is None:
            self.reset()
            names = sorted(self.crops)
            self._plain = {p: i for i, p in enumerate(names)}, self.embed([self.crops[p] for p in names])
        return self._plain

    def early_epoch(self, seed, epoch):
        """Output of the frozen early blocks for all photos, augmented for one epoch.

        These blocks never change, so every run with this seed shares the output. It is kept in main memory, for one
        seed at a time. In evaluation mode no photo influences the output of another.
        """
        if seed != self._early_seed:
            self._early, self._early_seed = {}, seed
        if epoch not in self._early:
            names, size, parts = sorted(self.crops), self.config["training"]["batch"], []
            with torch.no_grad():
                for i in range(0, len(names), size):
                    parts.append(self.model.early(self.tensor([self.changed(seed, epoch, p) for p in names[i : i + size]])).cpu())
            self._early[epoch] = torch.cat(parts)
        return self._early[epoch]

    def frozen_epoch(self, seed, epoch):
        """Original embeddings of all photos, augmented for one epoch. Kept, because frozen runs share them."""
        if (seed, epoch) not in self._changed:
            self.reset()
            with torch.no_grad():
                self._changed[seed, epoch] = torch.cat([self.model.late(x.to(self.device)) for x in
                                                        self.early_epoch(seed, epoch).split(self.config["training"]["batch"])])
        return self._changed[seed, epoch]

    # Weights

    def reset(self):
        self.load_late(self.start)

    def load_late(self, tensors):
        with torch.no_grad():
            for name, parameter in self.late.items():
                parameter.copy_(tensors[name])

    def first_head(self, train, labels):
        """Each person's mean training embedding, from the original backbone and photos without augmentation."""
        index, embeddings = self.plain()
        units = F.normalize(embeddings)
        rows = []
        for person in range(len(self.photos.people)):
            mine = [index[p] for p in train if labels[p] == person]
            if not mine:
                raise ValueError(f"{self.photos.people[person]} has no training photo")
            rows.append(F.normalize(units[mine].mean(0), dim=0))
        return torch.stack(rows)

    def logits(self, embeddings, head):
        return self.config["head"]["scale"] * F.normalize(embeddings) @ F.normalize(head).T

    # Training

    def train(self, mode, setting, train, labels, seed, epochs, at_checkpoint=None):
        """Train to the last of `epochs`, calling at_checkpoint(epoch, head) at each one. Returns the mean loss per epoch.

        Photos without a usable face are left out here, whatever the caller passes.
        """
        train = sorted(p for p in train if p in self.photos.detected)
        batch, micro = self.config["training"]["batch"], self.config["training"]["micro_batch"]
        tuned = mode == "fine_tuned"
        head = self.first_head(train, labels).clone().requires_grad_(True)
        self.reset()
        groups = [{"params": [head], "lr": setting["head_lr"]}]
        if tuned:
            groups.append({"params": list(self.late.values()), "lr": setting["backbone_lr"]})
        for parameter in self.late.values():
            parameter.requires_grad_(tuned)
        optimizer = torch.optim.AdamW(groups, weight_decay=self.config["training"]["weight_decay"])
        index, losses = self.plain()[0], []
        try:
            for epoch in range(1, max(epochs) + 1):
                photos, total = augment.order(seed, epoch, train), 0.0
                for i in range(0, len(photos), batch):
                    part = photos[i : i + batch]
                    optimizer.zero_grad(set_to_none=True)
                    for j in range(0, len(part), micro if tuned else batch):
                        few = part[j : j + (micro if tuned else batch)]
                        rows = [index[p] for p in few]
                        if tuned:
                            embeddings = self.model.late(self.early_epoch(seed, epoch)[rows].to(self.device))
                        else:
                            embeddings = self.frozen_epoch(seed, epoch)[rows]
                        target = torch.tensor([labels[p] for p in few], device=self.device)
                        logits = self.logits(embeddings, head)
                        (F.cross_entropy(logits, target, reduction="sum") / len(part)).backward()
                        # Logged in 64 bits: in 32 bits a loss below about 1e-7 is only rounding.
                        total += F.cross_entropy(logits.detach().double(), target, reduction="sum").item()
                    optimizer.step()
                losses.append(total / len(photos))
                if not losses[-1] < float("inf"):
                    raise ValueError("the training loss is not a finite number")
                if epoch in epochs and at_checkpoint:
                    at_checkpoint(epoch, head.detach())
        finally:
            for parameter in self.late.values():
                parameter.requires_grad_(False)
        return losses

    def predict(self, mode, photos, head, images=None):
        """Scores of every person for each photo, with the current weights. Photos without a face are left out."""
        photos = [p for p in photos if p in self.photos.detected]
        with torch.no_grad():
            if images is None and mode == "frozen":
                index, embeddings = self.plain()
                embeddings = embeddings[[index[p] for p in photos]]
            else:
                embeddings = self.embed(images or [self.crops[p] for p in photos])
            return photos, self.logits(embeddings, head).cpu()
