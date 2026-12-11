# minhash: squeeze every token set into a short signature
# each hash function acts like a random order of the tokens; for each product we keep the smallest
# hash value of its tokens. two products get the same value with chance (about) their jaccard similarity

import numpy as np

PRIME = 2_147_483_647  # 2^31 - 1, a prime much larger than the number of tokens


# give every different token a row number
def token_index(sets):
    # sorted, so every token gets the same row number in every run
    # (Python shuffles the order of sets between runs, which would change the results)
    all_tokens = sorted(set().union(*sets.values()))
    return {token: row for row, token in enumerate(all_tokens)}


# returns (ids, signatures), column k of signatures belongs to product ids[k]
# hash i is (a*x + b) mod p with random a and b
def minhash_signatures(sets, n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=n, dtype=np.int64)  # a must not be 0
    b = rng.integers(0, PRIME, size=n, dtype=np.int64)

    index = token_index(sets)
    ids = [pid for pid, tokens in sets.items() if tokens]  # an empty set has no minhash
    signatures = np.empty((n, len(ids)), dtype=np.int64)

    for k, pid in enumerate(ids):
        rows = np.array([index[t] for t in sets[pid]], dtype=np.int64)
        # hash values of all rows under all n functions at once: shape (n, number of rows)
        hashed = (a[:, None] * rows[None, :] + b[:, None]) % PRIME
        signatures[:, k] = hashed.min(axis=1)  # keep the smallest per hash function

    return ids, signatures
