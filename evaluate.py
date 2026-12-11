# bootstrapping + all the evaluation measures from the assignment
# a product has an int "id", a pair is always (small id, big id)

import random
from itertools import combinations
from collections import defaultdict


# always store a pair as (smallest id, largest id)
def make_pair(i, j):
    return (i, j) if i < j else (j, i)


# ---------------------------------------------------------------------------
# Bootstrapping
# ---------------------------------------------------------------------------

# draw n products with replacement. the ones that got drawn (about 63%) are training,
# the rest is the test set. a fixed seed makes it reproducible
def bootstrap_split(products, seed):
    rng = random.Random(seed)
    n = len(products)
    drawn_ids = {rng.randrange(n) for _ in range(n)}

    train = [p for p in products if p["id"] in drawn_ids]
    test = [p for p in products if p["id"] not in drawn_ids]
    return train, test


# ---------------------------------------------------------------------------
# Gold standard
# ---------------------------------------------------------------------------

# same idea but drawn separately for offers that have a duplicate and offers that dont,
# so the number of duplicates stays more stable (only used for the robustness check)
def bootstrap_split_stratified(products, seed):
    count = defaultdict(int)
    for p in products:
        count[p["model_id"]] += 1
    rng = random.Random(seed)
    drawn_ids = set()
    for stratum in (True, False):
        ids = [p["id"] for p in products if (count[p["model_id"]] > 1) == stratum]
        drawn_ids |= {ids[rng.randrange(len(ids))] for _ in range(len(ids))}
    train = [p for p in products if p["id"] in drawn_ids]
    test = [p for p in products if p["id"] not in drawn_ids]
    return train, test


# all pairs inside this set of products with the same model id (the answer key)
# only pairs where both offers are in the set count
def true_duplicate_pairs(products):
    by_model = defaultdict(list)
    for p in products:
        by_model[p["model_id"]].append(p["id"])

    pairs = set()
    for ids in by_model.values():
        for i, j in combinations(ids, 2):
            pairs.add(make_pair(i, j))
    return pairs


# number of pairs if you compare everything with everything
def number_of_possible_comparisons(products):
    n = len(products)
    return n * (n - 1) // 2


# ---------------------------------------------------------------------------
# Measures for the LSH step (candidate pairs)
# ---------------------------------------------------------------------------

# PQ, PC and F1* of the LSH candidates, plus the fraction of comparisons
def lsh_measures(candidate_pairs, true_pairs, products):
    n_comparisons = len(candidate_pairs)
    duplicates_found = len(candidate_pairs & true_pairs)

    pq = duplicates_found / n_comparisons if n_comparisons else 0.0
    pc = duplicates_found / len(true_pairs) if true_pairs else 0.0
    f1_star = 2 * pq * pc / (pq + pc) if (pq + pc) else 0.0
    fraction = n_comparisons / number_of_possible_comparisons(products)

    return {"PQ": pq, "PC": pc, "F1*": f1_star, "fraction": fraction,
            "comparisons": n_comparisons, "found": duplicates_found}


# ---------------------------------------------------------------------------
# Measures for the final duplicate decision
# ---------------------------------------------------------------------------

# precision, recall and F1 of the final predicted duplicate pairs
def final_measures(predicted_pairs, true_pairs):
    tp = len(predicted_pairs & true_pairs)
    fp = len(predicted_pairs - true_pairs)
    fn = len(true_pairs - predicted_pairs)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "F1": f1,
            "TP": tp, "FP": fp, "FN": fn}


# best F1 you could ever get with these candidates if the similarity was never wrong: 2PC/(1+PC)
def perfect_similarity_measures(candidate_pairs, true_pairs):
    return final_measures(candidate_pairs & true_pairs, true_pairs)


# ---------------------------------------------------------------------------
# Comparing curves at equal fractions of comparisons
# ---------------------------------------------------------------------------

# value of a measure at an exact fraction (like 5%), straight line between the two points around it
# gives None if the fraction is outside the measured range
def value_at_fraction(fractions, values, target):
    points = sorted(zip(fractions, values))
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= target <= x1:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (target - x0) / (x1 - x0)
    return None


# turn clusters into pairs, e.g. [a, b, c] -> (a,b), (a,c), (b,c)
def clusters_to_pairs(clusters):
    pairs = set()
    for cluster in clusters:
        for i, j in combinations(cluster, 2):
            pairs.add(make_pair(i, j))
    return pairs
