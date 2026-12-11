# clustering step (the adapted single linkage from the MSM paper)
# distance between two products = 1 - hSim from msm.py
# a pair gets distance infinity (= can never be merged) if LSH didnt pick it, if both offers are
# from the same shop, or if the brands are known and different
# we keep merging the closest clusters until the smallest distance is bigger than epsilon

import numpy as np

from evaluate import clusters_to_pairs, final_measures
from msm import msm_components, combine, ALPHA, GAMMA, MU
from represent import load_wikipedia_brands, find_brand

EPSILON_GRID = [round(e, 2) for e in np.arange(0.05, 1.0, 0.05)]
ALPHA_GRID = [round(a, 2) for a in np.arange(0.50, 1.0, 0.05)]


# works out the MSM distances and remembers them, so every pair is only computed once per bootstrap
# (the similarity of a pair doesnt depend on the lsh setting)
class PairDistances:

    def __init__(self, products, brands=None, same_shop_rule=True, gamma=None):
        self.by_id = {p["id"]: p for p in products}
        # default: the generic wikipedia brand list
        self.brands = brands if brands is not None else load_wikipedia_brands()
        self.brand_of = {p["id"]: find_brand(p, self.brands) for p in products}
        self.same_shop_rule = same_shop_rule
        self.gamma = gamma if gamma is not None else GAMMA
        self.cache = {}

    # true if the pair is always infinity, no matter what LSH says (same shop or different brand)
    def blocked(self, i, j):
        p, q = self.by_id[i], self.by_id[j]
        if p["shop"] == q["shop"]:
            rule = self.same_shop_rule
            if rule is True or rule == "strict":
                return True
            if rule == "identical" and p["title"] != q["title"]:
                return True
        bi, bj = self.brand_of[i], self.brand_of[j]
        return bi is not None and bj is not None and bi != bj

    # gives {pair: distance} for the candidate pairs that arent blocked
    def distances(self, candidate_pairs, alpha=ALPHA, mu=MU):
        result = {}
        for pair in candidate_pairs:
            if self.blocked(*pair):
                continue
            if pair not in self.cache:  # the expensive part, done once per pair
                self.cache[pair] = msm_components(self.by_id[pair[0]], self.by_id[pair[1]], self.gamma)
            result[pair] = 1 - combine(self.cache[pair], alpha, mu)
        return result


# the actual clustering. distances only has the finite pairs, everything else counts as infinity
# returns the clusters with 2 or more products
def cluster(distances, epsilon):
    members = {}   # cluster label -> set of product ids
    label = {}     # product id -> cluster label

    def find(i):
        if i not in label:
            label[i] = i
            members[i] = {i}
        return label[i]

    for (i, j), d in sorted(distances.items(), key=lambda item: (item[1], item[0])):
        if d > epsilon:
            break  # all remaining distances are larger: stop merging
        a, b = find(i), find(j)
        if a == b:
            continue
        # adapted single linkage: never merge if ANY pair between the clusters is infinity
        if any((min(x, y), max(x, y)) not in distances for x in members[a] for y in members[b]):
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for x in members[b]:
            label[x] = a
        members[a] |= members.pop(b)

    return [sorted(m) for m in members.values() if len(m) > 1]


# pick the epsilon with the best F1 on the training set, reading F1 for every epsilon in one go
def tune_epsilon(distances, true_pairs, grid=EPSILON_GRID):
    # One pass instead of one clustering per epsilon: the clusters at epsilon e are exactly
    # the state of the sorted-edge merging after all edges with distance <= e. So we merge
    # once, from small to large, and read off F1 every time we pass a grid value.
    # F1 = 2 TP / (predicted pairs + true pairs), since precision = TP / predicted and
    # recall = TP / true pairs.
    members, label = {}, {}

    def find(i):
        if i not in label:
            label[i] = i
            members[i] = {i}
        return label[i]

    n_true = len(true_pairs)
    tp, predicted = 0, 0
    scores = []
    g = 0
    for (i, j), d in sorted(distances.items(), key=lambda item: (item[1], item[0])):
        while g < len(grid) and d > grid[g]:
            scores.append((grid[g], 2 * tp / (predicted + n_true) if n_true else 0.0))
            g += 1
        if g == len(grid):
            break
        a, b = find(i), find(j)
        if a == b:
            continue
        if any((min(x, y), max(x, y)) not in distances for x in members[a] for y in members[b]):
            continue
        tp += sum((min(x, y), max(x, y)) in true_pairs for x in members[a] for y in members[b])
        predicted += len(members[a]) * len(members[b])
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for x in members[b]:
            label[x] = a
        members[a] |= members.pop(b)
    while g < len(grid):
        scores.append((grid[g], 2 * tp / (predicted + n_true) if n_true else 0.0))
        g += 1

    best_eps, best_f1 = grid[0], -1.0
    for eps, f1 in scores:
        if f1 > best_f1:
            best_eps, best_f1 = eps, f1
    return best_eps, best_f1

