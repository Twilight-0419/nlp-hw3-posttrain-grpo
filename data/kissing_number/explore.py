from collections import Counter
from itertools import combinations, product
from random import Random
from statistics import median

import numpy as np

from program import DIMENSION, PERMUTATION, SEEDS, check_lemma, expand, orbit, supports


QUADS = tuple(combinations(range(DIMENSION), 4))
LIMIT = 35


def greedy(pool, conflicts, rng):
    while pool:
        remaining = pool
        for _ in range(rng.randrange(pool.bit_count())):
            remaining &= remaining - 1
        index = (remaining & -remaining).bit_length() - 1
        yield index
        pool &= ~conflicts[index]


def local_search(seed=42, rounds=3000):
    triples = [set(combinations(q, 3)) for q in QUADS]
    conflicts = [sum(1 << j for j, v in enumerate(triples) if t & v) for t in triples]
    rng = Random(seed)
    pool = (1 << len(QUADS)) - 1
    chosen = list(greedy(pool, conflicts, rng))
    best = chosen
    history = [(0, len(chosen))]
    for step in range(1, rounds + 1):
        trial = rng.sample(chosen, len(chosen) - rng.randint(2, 9))
        free = pool
        for i in trial:
            free &= ~conflicts[i]
        trial.extend(greedy(free, conflicts, rng))
        if len(trial) >= len(chosen) or rng.random() < 0.015:
            chosen = trial
        if len(trial) > len(best):
            best = trial
            history.append((step, len(best)))
            if len(best) == LIMIT:
                break
    return [QUADS[i] for i in best], history


def cycle_permutation(lengths):
    p = []
    for size in lengths:
        start = len(p)
        p.extend(range(start + 1, start + size))
        p.append(start)
    return tuple(p + list(range(len(p), DIMENSION)))


def orbit_search(permutation):
    seen = set()
    families = []
    for block in QUADS:
        if block in seen:
            continue
        group = tuple(orbit(block, permutation))
        seen.update(group)
        triples = {t for b in group for t in combinations(b, 3)}
        if len(triples) == 4 * len(group):
            families.append((group, triples))
    families.sort(key=lambda pair: -len(pair[0]))
    successors = [
        sum(1 << j for j, (_, right) in enumerate(families) if i < j and left.isdisjoint(right))
        for i, (_, left) in enumerate(families)
    ]
    best = ()
    score = 0

    def visit(pool, seeds, count):
        nonlocal best, score
        if count > score:
            best, score = seeds, count
        while pool and score < LIMIT:
            i = (pool & -pool).bit_length() - 1
            group = families[i][0]
            if count + len(group) * pool.bit_count() <= score:
                break
            visit(pool & successors[i], seeds + (group[0],), count + len(group))
            pool &= pool - 1

    visit((1 << len(families)) - 1, (), 0)
    return best, score, len(families)


def certify_no_insertion(blocks, scale=64):
    incident = [[b for b in blocks if i in b] for i in range(DIMENSION)]
    count = 0
    depth_max = 0
    largest_bound = 0

    def visit(low, high, depth):
        nonlocal count, depth_max, largest_bound
        count += 1
        depth_max = max(depth_max, depth)
        bound = sum(v * v for v in high)
        if bound < 4 * scale * scale:
            largest_bound = max(largest_bound, bound)
            return
        j = max(range(DIMENSION), key=lambda i: high[i] ** 2 - low[i] ** 2)
        if high[j] - low[j] <= 1:
            raise RuntimeError("Inconclusive box, increase the scale")
        mid = (low[j] + high[j]) // 2
        raised = low.copy()
        raised[j] = mid
        capped = high.copy()
        for block in incident[j]:
            slack = 2 * scale - sum(raised[i] for i in block)
            if slack < 0:
                break
            for i in block:
                capped[i] = min(capped[i], raised[i] + slack)
        else:
            visit(raised, capped, depth + 1)
        high[j] = mid
        visit(low, high, depth + 1)

    visit([0] * DIMENSION, [scale] * DIMENSION, 0)
    return count, depth_max, largest_bound, scale ** 2


def main():
    for blocks in [(), QUADS[:2]]:
        points = expand(blocks)
        print("Initial check", len(points), check_lemma(points))
    chosen, history = local_search()
    print("Local search (iteration, blocks)", history)
    print("Local result", len(expand(chosen)), check_lemma(expand(chosen)))
    starts, hits = [], []
    for seed in range(32):
        sample, steps = local_search(seed)
        if not check_lemma(expand(sample)):
            raise ValueError(f"Invalid local solution for seed {seed}")
        starts.append(steps[0][1])
        if len(sample) == LIMIT:
            hits.append(steps[-1][0])
    print("Initial block counts", sorted(Counter(starts).items()))
    print("Successful seeds, median iterations", len(hits), median(hits) if hits else None)
    for lengths in [(11,), (5, 5), (7,), (8, 2), (9,), (6, 3, 2)]:
        permutation = cycle_permutation(lengths)
        seeds, score, candidates = orbit_search(permutation)
        blocks = [b for s in seeds for b in orbit(s, permutation)]
        points = expand(blocks)
        if not check_lemma(points) or score != len(blocks):
            raise ValueError("Invalid orbit solution")
        print("Cycles, candidates, blocks, points", lengths, candidates, score, len(points))
        if permutation == PERMUTATION and seeds != SEEDS:
            raise ValueError("Search did not reproduce the submitted seeds")
    print("Seeds", seeds)
    points = expand(supports())
    sparse = points[np.count_nonzero(points, axis=1) == 4]
    signs = np.array(list(product((-1, 1), repeat=DIMENSION)), dtype=np.int64)
    matches = signs @ sparse.T == 4
    if not (np.all(matches.sum(axis=1) == LIMIT) and np.all(matches.sum(axis=0) == 128)):
        raise ValueError("Unexpected sign counts")
    print("Sign patterns, matches per pattern, matches per vector", len(signs), LIMIT, 128)
    distances = Counter()
    for i, row in enumerate(points):
        distances.update(np.sum((points[i + 1:] - row) ** 2, axis=1).tolist())
    print("Squared distance frequencies", sorted(distances.items()))
    print("Boxes, depth, upper bound numerator and denominator", certify_no_insertion(supports()))


if __name__ == "__main__":
    main()
