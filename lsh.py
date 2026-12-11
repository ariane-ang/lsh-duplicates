# locality sensitive hashing on the minhash signatures
# cut every signature into b bands of r rows, put products with an identical band in the same bucket,
# and every two products that share a bucket in at least one band become a candidate pair

from collections import defaultdict
from itertools import combinations

from evaluate import make_pair


# every (b, r) with b * r = n
def band_settings(n):
    return [(n // r, r) for r in range(n, 0, -1) if n % r == 0]


# only the (b, r) whose threshold t is between 0.05 and 0.95
def chosen_band_settings(n, t_min=0.05, t_max=0.95):
    return [(b, r) for b, r in band_settings(n) if t_min <= threshold(b, r) <= t_max]


# rough similarity where pairs start becoming candidates: (1/b)^(1/r)
def threshold(b, r):
    return (1 / b) ** (1 / r)


# returns the set of candidate pairs (i, j) with i < j
def lsh_candidates(ids, signatures, b, r):
    n = signatures.shape[0]
    if b * r != n:
        raise ValueError(f"b * r must equal the signature length {n}")

    candidates = set()
    for band in range(b):
        rows = signatures[band * r:(band + 1) * r, :]  # this band for all products
        buckets = defaultdict(list)
        for k, pid in enumerate(ids):
            # the band itself (as a tuple) is the bucket key: identical band -> same bucket
            buckets[tuple(rows[:, k])].append(pid)
        for members in buckets.values():
            for i, j in combinations(members, 2):
                candidates.add(make_pair(i, j))
    return candidates
