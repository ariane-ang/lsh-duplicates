# faster version of the parameter tuning, for the big grid of the replications
# gives exactly the same answer as final.tune_on_training (same order, same ties), just quicker:
# hSim for all pairs at once with numpy, the epsilon search compiled with numba,
# and it stops early once a parameter combo cant beat the best one anymore

import itertools

import numpy as np

from cluster import EPSILON_GRID


def _arrays(D, pairs):
    D.distances(pairs, 0.5, 0.5)                         # fills D.cache for every unblocked pair
    cs = [D.cache[p] for p in pairs]
    return (np.array([c["avg_sim"] for c in cs]), np.array([c["mw_perc"] for c in cs]),
            np.array([c["share_matched"] for c in cs]), np.array([c["cosine"] for c in cs]),
            np.array([c["title_rest"] for c in cs], dtype=float))


def _hsim(avg, mw, share, cos, rest, alpha, mu):
    title = np.where(cos > alpha, 1.0, rest)
    no_title = share * avg + (1 - share) * mw
    t1 = (1 - mu) * share
    t2 = 1 - mu - t1
    with_title = t1 * avg + t2 * mw + mu * title
    return np.where(title == -1, no_title, with_title)


# plain python version of the epsilon search with early stopping (backup if numba isnt used)
def _tune_eps(I, J, d, finite, true_pairs, threshold, grid=EPSILON_GRID):
    order = np.lexsort((J, I, d))
    members, label = {}, {}

    def find(i):
        if i not in label:
            label[i] = i
            members[i] = {i}
        return label[i]

    n_true = len(true_pairs)
    tp = predicted = 0
    best_eps, best_f1 = grid[0], -1.0
    g = 0
    for k in order:
        dk = d[k]
        while g < len(grid) and dk > grid[g]:
            f1 = 2 * tp / (predicted + n_true) if n_true else 0.0
            if f1 > best_f1:
                best_eps, best_f1 = grid[g], f1
            g += 1
        if g == len(grid):
            break
        i, j = int(I[k]), int(J[k])
        a, b = find(i), find(j)
        if a == b:
            continue
        if any((min(x, y), max(x, y)) not in finite for x in members[a] for y in members[b]):
            continue
        tp += sum((min(x, y), max(x, y)) in true_pairs for x in members[a] for y in members[b])
        predicted += len(members[a]) * len(members[b])
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for x in members[b]:
            label[x] = a
        members[a] |= members.pop(b)
        if n_true and 2 * n_true / (predicted + n_true) <= max(threshold, best_f1):
            return best_eps, best_f1                     # nothing later can win (exact)
    while g < len(grid):
        f1 = 2 * tp / (predicted + n_true) if n_true else 0.0
        if f1 > best_f1:
            best_eps, best_f1 = grid[g], f1
        g += 1
    return best_eps, best_f1


from numba import njit


@njit(cache=True)
def _contains(sorted_keys, key):
    i = np.searchsorted(sorted_keys, key)
    return i < len(sorted_keys) and sorted_keys[i] == key


# same as _tune_eps but compiled with numba. clusters are linked lists here,
# and a pair (x, y) is looked up as the number x * N + y
@njit(cache=True)
def _tune_eps_nb(order, I, J, d, finite_keys, true_keys, N, n_true, threshold, grid):
    label = np.arange(N)
    head = np.arange(N)
    nxt = -np.ones(N, dtype=np.int64)
    size = np.ones(N, dtype=np.int64)
    tp = 0
    predicted = 0
    best_eps = grid[0]
    best_f1 = -1.0
    g = 0
    G = len(grid)
    for idx in range(len(order)):
        k = order[idx]
        dk = d[k]
        while g < G and dk > grid[g]:
            f1 = 2 * tp / (predicted + n_true) if n_true > 0 else 0.0
            if f1 > best_f1:
                best_eps = grid[g]
                best_f1 = f1
            g += 1
        if g == G:
            break
        a = label[I[k]]
        b = label[J[k]]
        if a == b:
            continue
        ok = True
        t = 0
        x = head[a]
        while x != -1 and ok:
            y = head[b]
            while y != -1:
                key = min(x, y) * N + max(x, y)
                if not _contains(finite_keys, key):
                    ok = False
                    break
                if _contains(true_keys, key):
                    t += 1
                y = nxt[y]
            x = nxt[x]
        if not ok:
            continue
        tp += t
        predicted += size[a] * size[b]
        if size[a] < size[b]:
            a, b = b, a
        y = head[b]
        last = -1
        while y != -1:
            label[y] = a
            last = y
            y = nxt[y]
        nxt[last] = head[a]
        head[a] = head[b]
        size[a] += size[b]
        if n_true > 0 and 2 * n_true / (predicted + n_true) <= max(threshold, best_f1):
            return best_eps, best_f1
    while g < G:
        f1 = 2 * tp / (predicted + n_true) if n_true > 0 else 0.0
        if f1 > best_f1:
            best_eps = grid[g]
            best_f1 = f1
        g += 1
    return best_eps, best_f1


USE_NUMBA = True


def make_fast_tune(MUS, ALPHAS):
    grid = np.array(EPSILON_GRID, dtype=float)

    def tune_on_training(train_distances, pairs, true_pairs):
        best = None
        if not pairs:
            for gamma in train_distances:
                return {"gamma": gamma, "mu": MUS[0], "alpha": ALPHAS[0], "epsilon": EPSILON_GRID[0],
                        "train_F1": 0.0}
        I = np.array([p[0] for p in pairs], dtype=np.int64)
        J = np.array([p[1] for p in pairs], dtype=np.int64)
        finite = set(pairs)
        N = int(max(max(I.max(), J.max()), max((max(p) for p in true_pairs), default=0))) + 1
        finite_keys = np.unique(I * N + J)
        true_keys = np.unique(np.array([min(p) * N + max(p) for p in true_pairs], dtype=np.int64))
        import msm
        if msm.KEY_MATCH == "all":
            fill_all_gammas(train_distances, pairs)
        seen = {}          # same distances give the same result, so skip repeats
        for gamma, D in train_distances.items():
            arr = _arrays(D, pairs)
            for mu, alpha in itertools.product(MUS, ALPHAS):
                d = 1 - _hsim(*arr, alpha, mu)
                h = d.tobytes()
                threshold = best["train_F1"] if best else -1.0
                if h in seen:
                    eps, f1 = seen[h]
                elif USE_NUMBA:
                    order = np.lexsort((J, I, d))
                    eps, f1 = _tune_eps_nb(order, I, J, d, finite_keys, true_keys, N,
                                           len(true_pairs), threshold, grid)
                    eps = EPSILON_GRID[int(np.argmin(np.abs(grid - eps)))]
                else:
                    eps, f1 = _tune_eps(I, J, d, finite, true_pairs, threshold)
                seen[h] = (eps, f1)
                if best is None or f1 > best["train_F1"]:
                    best = {"gamma": gamma, "mu": mu, "alpha": alpha, "epsilon": eps, "train_F1": f1}
        return best
    return tune_on_training


from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=None)
def _grams(s, q=3):
    s = "#" * (q - 1) + s + "#" * (q - 1)
    return Counter(s[i:i + q] for i in range(len(s) - q + 1))


# same result as msm.qgram_similarity but it caches the q-grams of each string
@lru_cache(maxsize=None)
def qgram_similarity(s1, s2):
    g1, g2 = _grams(s1), _grams(s2)
    n1, n2 = sum(g1.values()), sum(g2.values())
    distance = sum(abs(g1[g] - g2[g]) for g in g1.keys() | g2.keys())
    return (n1 + n2 - distance) / (n1 + n2)


@lru_cache(maxsize=None)
def _value_mw(value):
    import msm
    return frozenset(msm.value_model_words([value]))


# compute the MSM pieces for every gamma in one pass (key and value similarities dont depend on gamma)
def fill_all_gammas(train_distances, pairs):
    import msm
    assert msm.KEY_MATCH == "all"
    gammas = list(train_distances)
    any_D = train_distances[gammas[0]]
    todo = [p for p in pairs if p not in any_D.cache and not any_D.blocked(*p)]
    for pair in todo:
        p, q = any_D.by_id[pair[0]], any_D.by_id[pair[1]]
        fp, fq = p["features"], q["features"]
        hits = []                                        # (index of key_p, key_q, key_sim, value_sim)
        for a, (key_p, value_p) in enumerate(fp.items()):
            for key_q, value_q in fq.items():
                ks = msm.qgram_similarity(key_p, key_q)
                hits.append((a, key_p, key_q, ks, value_p, value_q))
        cosine = msm.title_cosine(p["title"], q["title"])
        rest = msm.title_similarity_without_shortcut(p["title"], q["title"])
        min_features = min(len(fp), len(fq))
        for gamma in gammas:
            weighted_sum = weight_total = 0.0
            m = 0
            matched_p, matched_q = set(), set()
            for a, key_p, key_q, ks, value_p, value_q in hits:
                if ks > gamma:
                    weighted_sum += ks * msm.qgram_similarity(value_p, value_q)
                    weight_total += ks
                    m += 1
                    matched_p.add(key_p)
                    matched_q.add(key_q)
            unmatched_p = set(fp) - matched_p
            unmatched_q = set(fq) - matched_q
            train_distances[gamma].cache[pair] = {
                "avg_sim": weighted_sum / weight_total if weight_total > 0 else 0.0,
                "mw_perc": msm.jaccard(set().union(*[_value_mw(fp[k]) for k in unmatched_p]),
                                       set().union(*[_value_mw(fq[k]) for k in unmatched_q])),
                "share_matched": min(1.0, m / min_features) if min_features > 0 else 0.0,
                "cosine": cosine,
                "title_rest": rest,
            }
