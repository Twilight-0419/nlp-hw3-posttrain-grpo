from itertools import combinations, product

import numpy as np


DIMENSION = 11
PERMUTATION = (1, 2, 3, 4, 5, 0, 7, 8, 6, 10, 9)
SEEDS = (
    (0, 1, 2, 6),
    (0, 1, 7, 9),
    (0, 2, 7, 10),
    (0, 6, 8, 9),
    (0, 1, 3, 4),
    (0, 3, 6, 7),
    (0, 3, 9, 10),
    (0, 2, 4, 9),
)


def orbit(block, permutation):
    first = tuple(sorted(block))
    current = first
    while True:
        yield current
        current = tuple(sorted(permutation[i] for i in current))
        if current == first:
            return


def supports():
    blocks = tuple(b for seed in SEEDS for b in orbit(seed, PERMUTATION))
    triples = {t for b in blocks for t in combinations(b, 3)}
    if len(blocks) != 35 or len(triples) != 4 * len(blocks):
        raise ValueError("Invalid packing of triples")
    return blocks


def expand(blocks):
    axes = 2 * np.eye(DIMENSION, dtype=np.int64)
    rows = [axes, -axes]
    signs = np.array(list(product((-1, 1), repeat=4)), dtype=np.int64)
    for block in blocks:
        group = np.zeros((len(signs), DIMENSION), dtype=np.int64)
        group[:, block] = signs
        rows.append(group)
    return np.vstack(rows)


def construct_centers(d=11):
    if d != DIMENSION:
        raise ValueError("This construction requires dimension 11")
    return expand(supports())


def check_lemma(points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != DIMENSION or len(points) < 2:
        return False
    if not np.issubdtype(points.dtype, np.integer):
        return False
    points = points.astype(np.int64, copy=False)
    gram = points @ points.T
    norms = gram.diagonal()
    if norms.min() <= 0:
        return False
    distances = norms[:, None] + norms[None, :] - 2 * gram
    return bool(distances[np.triu_indices(len(points), 1)].min() >= norms.max())


def run_code():
    points = construct_centers()
    if not check_lemma(points):
        raise ValueError("Invalid center configuration")
    return (points,)


if __name__ == "__main__":
    points, = run_code()
    print(f"Constructed d={points.shape[1]} centers with |C|={len(points)}")
