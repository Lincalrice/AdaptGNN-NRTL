"""System-level minibatch sampling and task scheduling."""

from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import Hashable, Mapping

from torch.utils.data import Sampler


def _validate_system_keys(system_keys: Sequence[str]) -> list[str]:
    keys = [str(value).strip() for value in system_keys]
    if not keys:
        raise ValueError("system_keys is empty")
    if any(not key for key in keys):
        raise ValueError("system_key is empty")
    return keys


def allocate_task_steps(
    total_steps: int,
    task_fractions: Mapping[str, float],
    task_step_caps: Mapping[str, int] | None = None,
) -> dict[str, int]:
    total_steps = int(total_steps)
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not task_fractions:
        raise ValueError("task_fractions is empty")
    fractions = {str(task): float(value) for task, value in task_fractions.items()}
    if any(value < 0.0 for value in fractions.values()):
        raise ValueError("Task fractions must be nonnegative")
    if abs(sum(fractions.values()) - 1.0) > 1e-8:
        raise ValueError("Task fractions must sum to one")
    active = [task for task, value in fractions.items() if value > 0.0]
    if not active:
        raise ValueError("At least one task fraction must be positive")
    if total_steps < len(active):
        raise ValueError("Each task with a positive weight requires at least one step")

    caps: dict[str, int] | None = None
    if task_step_caps is not None:
        caps = {
            task: int(task_step_caps.get(task, total_steps))
            for task in fractions
        }
        invalid_caps = [task for task in active if caps[task] < 1]
        if invalid_caps:
            raise ValueError(
                "The step cap for a positive-weight task must be at least one: "
                + ", ".join(invalid_caps)
            )
        total_capacity = sum(caps[task] for task in active)
        if total_capacity < total_steps:
            raise ValueError(
                "Total task step capacity is below the requested budget: "
                f"capacity={total_capacity}, requested={total_steps}"
            )

    raw = {task: total_steps * fractions[task] for task in active}
    allocated = {task: max(1, int(raw[task])) for task in active}
    while sum(allocated.values()) < total_steps:
        candidates = sorted(
            active,
            key=lambda task: (raw[task] - int(raw[task]), fractions[task]),
            reverse=True,
        )
        for task in candidates:
            if sum(allocated.values()) >= total_steps:
                break
            allocated[task] += 1
    while sum(allocated.values()) > total_steps:
        candidates = sorted(
            (task for task in active if allocated[task] > 1),
            key=lambda task: (raw[task] - int(raw[task]), fractions[task]),
        )
        if not candidates:
            raise RuntimeError("Cannot allocate at least one step to every task within the budget")
        allocated[candidates[0]] -= 1

    if caps is not None:
        overflow = 0
        for task in active:
            if allocated[task] > caps[task]:
                overflow += allocated[task] - caps[task]
                allocated[task] = caps[task]
        while overflow > 0:
            candidates = [
                task for task in active if allocated[task] < caps[task]
            ]
            if not candidates:
                raise RuntimeError("Remaining steps exceed the available task capacity")
            # Weighted round-robin keeps the requested ratio among tasks that
            # still have capacity, while deterministically filling integer steps.
            task = max(
                candidates,
                key=lambda name: fractions[name] / (allocated[name] + 1),
            )
            allocated[task] += 1
            overflow -= 1
    return {
        task: allocated.get(task, 0)
        for task in fractions
    }


def build_task_schedule(
    task_steps: Mapping[str, int],
    *,
    shuffle: bool,
    seed: int,
    epoch: int,
) -> list[str]:
    schedule: list[str] = []
    for task, raw_count in task_steps.items():
        count = int(raw_count)
        if count < 0:
            raise ValueError("Task step counts must be nonnegative")
        schedule.extend([str(task)] * count)
    if not schedule:
        raise ValueError("Task schedule is empty")
    if shuffle:
        random.Random(int(seed) + 1_000_003 * int(epoch)).shuffle(schedule)
    return schedule


class TemperedSystemBatchSampler(Sampler[list[int]]):

    def __init__(
        self,
        system_keys: Sequence[str],
        batch_size: int,
        points_per_system: int,
        system_weight_power: float,
        system_count_cap: int,
        steps_per_epoch: int,
        shuffle: bool,
        seed: int,
    ) -> None:
        self.system_keys = _validate_system_keys(system_keys)
        self.batch_size = int(batch_size)
        self.points_per_system = int(points_per_system)
        self.system_weight_power = float(system_weight_power)
        self.system_count_cap = int(system_count_cap)
        self.steps_per_epoch = int(steps_per_epoch)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.points_per_system <= 0:
            raise ValueError("points_per_system must be positive")
        if not 0.0 <= self.system_weight_power <= 1.0:
            raise ValueError("system_weight_power must be in [0, 1]")
        if self.system_count_cap <= 0:
            raise ValueError("system_count_cap must be positive")
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")

        self._indices_by_group: dict[Hashable, list[int]] = defaultdict(list)
        for index, system_key in enumerate(self.system_keys):
            self._indices_by_group[system_key].append(index)
        self._groups = list(self._indices_by_group)
        self._group_weights = {
            group: float(
                min(len(indices), self.system_count_cap) ** self.system_weight_power
            )
            for group, indices in self._indices_by_group.items()
        }

    def __len__(self) -> int:
        return self.steps_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @staticmethod
    def _weighted_choice(
        groups: list[Hashable],
        weights: dict[Hashable, float],
        rng: random.Random,
    ) -> Hashable:
        total = sum(weights[group] for group in groups)
        threshold = rng.random() * total
        cumulative = 0.0
        for group in groups:
            cumulative += weights[group]
            if threshold <= cumulative:
                return group
        return groups[-1]

    def _weighted_groups_without_replacement(
        self,
        groups: list[Hashable],
        count: int,
        rng: random.Random,
    ) -> list[Hashable]:
        count = min(max(int(count), 0), len(groups))
        if count == 0:
            return []
        if count == 1:
            return [self._weighted_choice(groups, self._group_weights, rng)]

        # Exponential-race keys implement weighted sampling without replacement.
        # Only group keys are ranked; row-index lists are never copied wholesale.
        return heapq.nlargest(
            count,
            groups,
            key=lambda group: math.log(max(rng.random(), 1e-300))
            / self._group_weights[group],
        )

    @staticmethod
    def _sample_unused_indices(
        indices: list[int],
        used: set[int],
        count: int,
        rng: random.Random,
    ) -> list[int]:
        count = min(int(count), len(indices) - len(used))
        if count <= 0:
            return []
        if not used:
            return rng.sample(indices, count)

        # Rejection sampling avoids copying a long system row list while only a
        # small fraction has already been used in the current batch.
        if len(used) + count <= len(indices) // 2:
            chosen: set[int] = set()
            while len(chosen) < count:
                candidate = indices[rng.randrange(len(indices))]
                if candidate not in used:
                    chosen.add(candidate)
            return list(chosen)

        remaining = [index for index in indices if index not in used]
        return rng.sample(remaining, count)

    def _random_batch(self, rng: random.Random) -> list[int]:
        target_size = min(self.batch_size, len(self.system_keys))
        selected: list[int] = []
        used_by_group: dict[Hashable, set[int]] = {}

        while len(selected) < target_size:
            available_groups = [
                group
                for group in self._groups
                if len(used_by_group.get(group, ()))
                < len(self._indices_by_group[group])
            ]
            if not available_groups:
                raise RuntimeError("The system sampler has too few unique observations to fill a batch")

            remaining_slots = target_size - len(selected)
            groups_needed = math.ceil(remaining_slots / self.points_per_system)
            chosen_groups = self._weighted_groups_without_replacement(
                available_groups,
                groups_needed,
                rng,
            )
            for group in chosen_groups:
                used = used_by_group.setdefault(group, set())
                take = min(
                    self.points_per_system,
                    len(self._indices_by_group[group]) - len(used),
                    target_size - len(selected),
                )
                chosen_indices = self._sample_unused_indices(
                    self._indices_by_group[group],
                    used,
                    take,
                    rng,
                )
                selected.extend(chosen_indices)
                used.update(chosen_indices)
                if len(selected) == target_size:
                    break
        rng.shuffle(selected)
        return selected

    def __iter__(self) -> Iterator[list[int]]:
        target_size = min(self.batch_size, len(self.system_keys))
        if not self.shuffle:
            for step in range(self.steps_per_epoch):
                start = (step * target_size) % len(self.system_keys)
                yield [
                    (start + offset) % len(self.system_keys)
                    for offset in range(target_size)
                ]
            return

        rng = random.Random(self.seed + 1_000_003 * self.epoch)
        for _ in range(self.steps_per_epoch):
            yield self._random_batch(rng)
