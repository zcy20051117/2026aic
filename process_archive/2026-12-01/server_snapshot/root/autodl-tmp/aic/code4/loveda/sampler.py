"""Mix four sources in each eight-image gradient accumulation window."""
from collections import Counter, deque
import math
import random

SOURCES = ('train_no_car', 'train_car', 'trainadd', 'loveda')


def epoch_targets(counts, window_size=8):
    if set(counts) != set(SOURCES) or any(n <= 0 for n in counts.values()):
        raise ValueError('All four sources must be nonempty')
    if window_size <= len(SOURCES):
        raise ValueError('Window size must exceed the number of sources')
    steps = math.ceil(sum(counts.values()) / window_size)
    while sum(max(n, steps) for n in counts.values()) > steps * window_size:
        steps = math.ceil(sum(max(n, steps) for n in counts.values()) / window_size)
    target = {s: max(counts[s], steps) for s in SOURCES}
    for _ in range(steps * window_size - sum(target.values())):
        source = max(SOURCES, key=lambda s: counts[s] * steps * window_size / sum(counts.values()) - target[s])
        target[source] += 1
    return steps, target


class FourSourceSampler:
    """An index sampler; DataLoader must use batch_size=2 and shuffle=False.

    Each source is shuffled independently. Its entire first permutation is used
    before extra visits are taken from another permutation. The loss weights do
    not enter this sampler. No original record is dropped in a full epoch.
    """
    def __init__(self, sources, *, seed, window_size=8, limit_steps=None):
        self.sources = tuple(sources)
        self.window_size = window_size
        groups = {s: [i for i, value in enumerate(self.sources) if value == s] for s in SOURCES}
        if sum(map(len, groups.values())) != len(self.sources):
            raise ValueError('Unknown data source')
        self.original_counts = {s: len(v) for s, v in groups.items()}
        full_steps, targets = epoch_targets(self.original_counts, window_size)
        extras = {s: targets[s] - full_steps for s in SOURCES}
        used = Counter()
        compositions = []
        for step in range(full_steps):
            composition = dict.fromkeys(SOURCES, 1)
            for _ in range(window_size - len(SOURCES)):
                available = [s for s in SOURCES if used[s] < extras[s]]
                source = max(available, key=lambda s: (step + 1) * extras[s] - used[s] * full_steps)
                composition[source] += 1
                used[source] += 1
            compositions.append(composition)
        rng = random.Random(seed)
        rng.shuffle(compositions)
        queues = {}
        for source, items in groups.items():
            values = list(items)
            rng.shuffle(values)
            queues[source] = deque(values)
        windows = []
        for composition in compositions:
            window = []
            for source, count in composition.items():
                chosen = set()
                for _ in range(count):
                    if not queues[source]:
                        values = list(groups[source])
                        rng.shuffle(values)
                        queues[source].extend(values)
                    for _ in range(len(queues[source])):
                        if queues[source][0] not in chosen:
                            break
                        queues[source].rotate(-1)
                    index = queues[source].popleft()
                    if index in chosen:
                        raise ValueError('Too few distinct records for a source within one window')
                    chosen.add(index)
                    window.append(index)
            rng.shuffle(window)
            windows.append(window)
        full_indices = [i for window in windows for i in window]
        if set(full_indices) != set(range(len(self.sources))):
            raise RuntimeError('Sampling failed to cover all original records')
        if dict(Counter(self.sources[i] for i in full_indices)) != targets:
            raise RuntimeError('Sampling totals differ from the planned counts')
        if limit_steps is not None:
            if not 1 <= int(limit_steps) <= full_steps:
                raise ValueError('Invalid diagnostic step limit')
            windows = windows[:int(limit_steps)]
        self.windows = windows
        self.indices = [i for window in windows for i in window]
        self.source_counts = dict(Counter(self.sources[i] for i in self.indices))
        self.steps = len(windows)
        self.full_steps = full_steps

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)

    def normalizer(self, weights):
        return sum(self.source_counts[s] * weights[s] for s in SOURCES) / len(self)

    def report(self):
        composition_counts = Counter(tuple(Counter(self.sources[i] for i in w)[s] for s in SOURCES)
                                     for w in self.windows)
        return {
            'unique_source_counts': self.original_counts,
            'visited_source_counts': self.source_counts,
            'samples': len(self), 'steps': self.steps, 'full_steps': self.full_steps,
            'unique_records_visited': len(set(self.indices)),
            'composition_order': list(SOURCES),
            'compositions': [{'counts': list(k), 'windows': v} for k, v in sorted(composition_counts.items())],
        }
