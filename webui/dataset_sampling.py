"""Seeded sampling of converted examples without retaining their text."""
from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from decimal import Decimal
from random import Random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Sampling(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["random", "balanced", "coverage"]
    unit: Literal["percent", "count"] = "percent"
    percent: float = Field(default=1, gt=0, le=100)
    count: int = Field(default=128000, ge=1)
    seed: int = Field(default=3407, ge=0, le=4294967295)
    tag_goal: int = Field(default=20, ge=1, le=100)


def _allocate(sizes: dict, total: int, rng: Random) -> dict:
    """Even quotas, redistributing the shortfall of small groups to larger ones."""
    keys = sorted(sizes, key=sizes.get)
    quotas = {}
    for i, key in enumerate(keys):
        share, extra = divmod(total, len(keys) - i)
        if sizes[key] <= share:
            quotas[key] = sizes[key]
            total -= sizes[key]
            continue
        # All remaining groups have space. Randomize who gets rounding extras.
        peers = keys[i:]
        rng.shuffle(peers)
        quotas.update((peer, share + (j < extra)) for j, peer in enumerate(peers))
        break
    return quotas


def _quotas(sizes: Counter, total: int, rng: Random) -> dict:
    # Allocate languages first so a language missing from a shard still gets its share.
    languages = Counter()
    shards = defaultdict(dict)
    for (field, name), size in sizes.items():
        languages[field] += size
        shards[field][name] = size
    quotas = {}
    for field, amount in _allocate(languages, total, rng).items():
        for name, quota in _allocate(shards[field], amount, rng).items():
            quotas[field, name] = quota
    return quotas


class SamplingPlan:
    """Count eligible examples, then draw exact quotas in a second streaming pass."""

    def __init__(self, settings: Sampling):
        self.settings = settings
        self.sizes = {"train": Counter(), "validation": Counter()}
        self.rng = {split: Random(f"{settings.seed}:{split}") for split in self.sizes}
        self.priority_rng = Random(settings.seed)
        self.frequencies = Counter()
        self.pools = defaultdict(list)
        self.reserved = defaultdict(set)
        self.positions = {"train": Counter(), "validation": Counter()}

    def _key(self, name, field):
        return ("", "") if self.settings.mode == "random" else (field, name)

    def observe(self, name, number, split, field, tags):
        key = self._key(name, field)
        self.sizes[split][key] += 1
        if split == "train" and self.settings.mode == "coverage":
            # One uniform priority per example. Each tag retains at most tag_goal
            # coordinates, even for tags that occur millions of times.
            entry = (-self.priority_rng.getrandbits(64), key, self.sizes[split][key], number)
            for tag in dict.fromkeys(tags):
                if not tag:
                    continue
                self.frequencies[tag] += 1
                pool = self.pools[tag]
                if len(pool) < self.settings.tag_goal:
                    heapq.heappush(pool, entry)
                elif entry[0] > pool[0][0]:
                    heapq.heapreplace(pool, entry)

    def _prioritize_rare(self, train_size, target):
        # Spend at most half of each stratum (rounded up) on rare tags.
        # Leave the rest to the unbiased draw. Never learn from validation tags.
        goal = self.settings.tag_goal
        rare = [tag for tag, n in self.frequencies.items() if n * target < goal * train_size]
        self.priority_rng.shuffle(rare)
        rare.sort(key=self.frequencies.get)
        # Multilingual expansion gives each description the same tags. Spend
        # only one priority slot per source row, leaving other versions eligible
        # for the ordinary draw. Random priorities break ties between languages.
        scenes = set()
        for tag in rare:
            for _, key, index, number in sorted(self.pools[tag], reverse=True):
                scene = (key[1], number)
                if scene not in scenes and len(self.reserved[key]) < (self.needed["train"][key] + 1) // 2:
                    self.reserved[key].add(index)
                    scenes.add(scene)
        for key, indices in self.reserved.items():
            self.needed["train"][key] -= len(indices)
            self.remaining["train"][key] -= len(indices)
        self.frequencies.clear()
        self.pools.clear()

    def prepare(self) -> dict:
        available = {split: sum(sizes.values()) for split, sizes in self.sizes.items()}
        train = available["train"]
        if self.settings.unit == "percent":
            numerator, denominator = (Decimal(str(self.settings.percent)) / 100).as_integer_ratio()
        else:
            numerator, denominator = min(train, self.settings.count), max(1, train)
        # Round half up once per split, never once per language or source file.
        targets = {
            split: max(1, (2 * size * numerator + denominator) // (2 * denominator)) if size else 0
            for split, size in available.items()
        }
        self.needed = {split: _quotas(sizes, targets[split], self.rng[split]) for split, sizes in self.sizes.items()}
        self.remaining = {split: sizes.copy() for split, sizes in self.sizes.items()}
        if self.pools:
            self._prioritize_rare(train, targets["train"])
        return {"available": available, "targets": targets}

    def accept(self, name, split, field):
        """Uniform draw without replacement among unreserved positions."""
        key = self._key(name, field)
        self.positions[split][key] += 1
        if split == "train" and self.positions[split][key] in self.reserved.get(key, ()):
            return True
        remaining = self.remaining[split][key]
        self.remaining[split][key] -= 1
        needed = self.needed[split].get(key, 0)
        if needed and (needed == remaining or self.rng[split].randrange(remaining) < needed):
            self.needed[split][key] -= 1
            return True
        return False
