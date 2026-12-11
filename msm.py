# the MSM similarity (van Bezu et al. 2015)
# hSim for a pair combines three things:
#   1. matching key-value pairs (q-gram similarity of keys and values)
#   2. model words in the values that didnt get matched
#   3. the title similarity
# our final version uses an IDF weighted cosine of the title words for part 3

import math
import re
from collections import Counter
from functools import lru_cache

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
GAMMA = 0.756       # key names this similar (q-grams) count as the same key   (MSM paper)
MU = 0.650          # weight of the title similarity                          (MSM paper)
ALPHA = 0.602       # title cosine above this -> titleSim = 1                 (MSM paper)
BETA = 0.0          # title similarity must exceed this, otherwise -1         (MSM paper)
# TMWM weights: we use 0.5 / 0.5 (the TMWM paper had 0.10 / 0.40, the replications use those)
BETA_W = 0.5        # weight of the cosine similarity inside TMWM             (was 0.10, Vandic 2012)
DELTA = 0.5         # weight of the model-word similarity inside TMWM         (was 0.40, Vandic 2012)
APPROX = 0.5        # 'approximately the same': normalized Levenshtein < 0.5  (MSM paper)
Q = 3               # q-gram size                                             (MSM paper)

TITLE_MODEL_WORD = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
NUMBER = re.compile(r"^\d+(\.\d+)?$")


# ---------------------------------------------------------------------------
# String similarities
# ---------------------------------------------------------------------------

# q-gram similarity: (n1 + n2 - distance) / (n1 + n2), strings padded with #
@lru_cache(maxsize=None)
def qgram_similarity(s1, s2):
    def grams(s):
        s = "#" * (Q - 1) + s + "#" * (Q - 1)
        return Counter(s[i:i + Q] for i in range(len(s) - Q + 1))
    g1, g2 = grams(s1), grams(s2)
    n1, n2 = sum(g1.values()), sum(g2.values())
    distance = sum(abs(g1[g] - g2[g]) for g in g1.keys() | g2.keys())
    return (n1 + n2 - distance) / (n1 + n2)


# levenshtein distance divided by the length of the longest string
@lru_cache(maxsize=None)
def normalized_levenshtein(x, y):
    if x == y:
        return 0.0
    if not x or not y:
        return 1.0
    previous = list(range(len(y) + 1))
    for i, cx in enumerate(x, 1):
        current = [i]
        for j, cy in enumerate(y, 1):
            current.append(min(previous[j] + 1,                 # deletion
                               current[j - 1] + 1,              # insertion
                               previous[j - 1] + (cx != cy)))   # substitution
        previous = current
    return previous[-1] / max(len(x), len(y))


# average levenshtein similarity over word pairs, longer words count more
def avg_lv_similarity(pairs):
    total_weight = sum(len(x) + len(y) for x, y in pairs)
    if total_weight == 0:
        return 0.0
    return sum((1 - normalized_levenshtein(x, y)) * (len(x) + len(y))
               for x, y in pairs) / total_weight


# ---------------------------------------------------------------------------
# Piece 3: the titles (TMWM, Vandic et al. 2012, Algorithm 1)
# ---------------------------------------------------------------------------

# '32inch' -> ('inch', '32'), so the letter part and the number part
def split_model_word(word):
    letters = "".join(c for c in word if not c.isdigit())
    digits = "".join(c for c in word if c.isdigit())
    return letters, digits


# switches (defaults = our version, replicate.py sets the paper versions):
#   KEY_MATCH: "one_to_one" = every key matched at most once, "all" = every key pair above gamma counts
#   VALUE_MW: "with_numbers" = plain numbers count as model words, "mixed_only" = letters and digits needed
KEY_MATCH = "one_to_one"
TITLE_STRICT = False      # if True: titleSim -1 also when no model-word pair matches (not used)
VALUE_MW = "with_numbers"

# title part: "tmwm" = MSM paper's TMWM, "idf_cosine" = IDF weighted cosine of the title words (our version)
TITLE_MODE = "tmwm"

# IDF weights of the title words (None = plain cosine), set with set_title_idf(training products)
TITLE_IDF = None


# IDF of every title word, counted on the training products only: ln((1 + N) / (1 + df)) + 1
def set_title_idf(training_products):
    global TITLE_IDF, _IDF_UNSEEN
    df = Counter(w for p in training_products for w in set(p["title"].split()))
    n = len(training_products)
    TITLE_IDF = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
    _IDF_UNSEEN = math.log(1 + n) + 1          # a word never seen in training (df = 0)


def clear_title_idf():
    global TITLE_IDF
    TITLE_IDF = None


# cosine similarity of the two word sets, IDF weighted if the IDF is set
def title_cosine(title_a, title_b):
    words_a, words_b = set(title_a.split()), set(title_b.split())
    if not words_a or not words_b:
        return 0.0
    if TITLE_IDF is None:
        return len(words_a & words_b) / math.sqrt(len(words_a) * len(words_b))
    w = lambda x: TITLE_IDF.get(x, _IDF_UNSEEN) ** 2          # noqa: E731
    return (sum(w(x) for x in words_a & words_b)
            / math.sqrt(sum(w(x) for x in words_a) * sum(w(x) for x in words_b)))


# TMWM title similarity: 1 if the cosine is above alpha, -1 if the titles clash, else a mix
def title_similarity(title_a, title_b, alpha=ALPHA):
    if title_cosine(title_a, title_b) > alpha:
        return 1.0
    return title_similarity_without_shortcut(title_a, title_b)


# TMWM without the alpha shortcut (so alpha can be tuned later without redoing this)
def title_similarity_without_shortcut(title_a, title_b):
    words_a, words_b = set(title_a.split()), set(title_b.split())
    if not words_a or not words_b:
        return -1
    cosine = title_cosine(title_a, title_b)

    # 2. conflict check on model words
    mw_a = {m.group(0) for m in TITLE_MODEL_WORD.finditer(title_a)}
    mw_b = {m.group(0) for m in TITLE_MODEL_WORD.finditer(title_b)}
    matching_pairs = []
    for x in mw_a:
        letters_x, digits_x = split_model_word(x)
        for y in mw_b:
            letters_y, digits_y = split_model_word(y)
            if normalized_levenshtein(letters_x, letters_y) < APPROX:   # letters approx. the same
                if digits_x != digits_y:
                    return -1                                           # e.g. 32inch vs 40inch
                matching_pairs.append((x, y))

    if TITLE_STRICT and not matching_pairs:
        return -1

    # 3. initial similarity
    all_pairs = [(x, y) for x in words_a for y in words_b]
    similarity = BETA_W * cosine + (1 - BETA_W) * avg_lv_similarity(all_pairs)

    # 4. update with the matching model words
    if matching_pairs:
        similarity = DELTA * avg_lv_similarity(matching_pairs) + (1 - DELTA) * similarity

    # 5. threshold
    return similarity if similarity > BETA else -1


# ---------------------------------------------------------------------------
# Piece 2: model words of the left-over key-value pairs (HSM)
# ---------------------------------------------------------------------------

# model words from the attribute values (also plain numbers like '46')
def value_model_words(values):
    words = set()
    for value in values:
        for word in value.split():
            if TITLE_MODEL_WORD.fullmatch(word) or (VALUE_MW == "with_numbers" and NUMBER.match(word)):
                words.add(word)
    return words


# jaccard: |A and B| / |A or B|
def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


# ---------------------------------------------------------------------------
# The full MSM similarity
# ---------------------------------------------------------------------------

# all the pieces MSM needs for one pair, computed once. combine() turns them into hSim
def msm_components(p, q, gamma=GAMMA):
    features_p, features_q = p["features"], q["features"]

    # --- piece 1: matching key-value pairs ---
    weighted_sum, weight_total, m = 0.0, 0.0, 0
    unmatched_q = set(features_q)
    unmatched_p = set()
    if KEY_MATCH == "all":                      # like the MSM paper's pseudo-code
        matched_q = set()
        for key_p, value_p in features_p.items():
            hit = False
            for key_q, value_q in features_q.items():
                key_sim = qgram_similarity(key_p, key_q)
                if key_sim > gamma:
                    weighted_sum += key_sim * qgram_similarity(value_p, value_q)
                    weight_total += key_sim
                    m += 1
                    hit = True
                    matched_q.add(key_q)
            if not hit:
                unmatched_p.add(key_p)
        unmatched_q = set(features_q) - matched_q
    for key_p, value_p in (features_p.items() if KEY_MATCH == "one_to_one" else []):
        # every key is matched at most once: take the best unmatched key above gamma
        best_key, best_sim = None, gamma
        for key_q in unmatched_q:
            key_sim = qgram_similarity(key_p, key_q)
            if key_sim > best_sim:
                best_key, best_sim = key_q, key_sim
        if best_key is None:
            unmatched_p.add(key_p)
            continue
        value_sim = qgram_similarity(value_p, features_q[best_key])
        weighted_sum += best_sim * value_sim
        weight_total += best_sim
        m += 1
        unmatched_q.discard(best_key)

    min_features = min(len(features_p), len(features_q))
    return {
        "avg_sim": weighted_sum / weight_total if weight_total > 0 else 0.0,
        "mw_perc": jaccard(value_model_words(features_p[k] for k in unmatched_p),
                           value_model_words(features_q[k] for k in unmatched_q)),
        "share_matched": min(1.0, m / min_features) if min_features > 0 else 0.0,
        "cosine": title_cosine(p["title"], q["title"]),
        # TMWM is only needed in "tmwm" mode (it is the most expensive part)
        "title_rest": (title_similarity_without_shortcut(p["title"], q["title"])
                       if TITLE_MODE == "tmwm" else None),
    }


# hSim from the stored pieces for a given alpha and mu
def combine(c, alpha=ALPHA, mu=MU):
    if TITLE_MODE == "idf_cosine":                     # our version: title = IDF cosine, always used
        theta1 = (1 - mu) * c["share_matched"]
        theta2 = 1 - mu - theta1
        return theta1 * c["avg_sim"] + theta2 * c["mw_perc"] + mu * c["cosine"]
    title_sim = 1.0 if c["cosine"] > alpha else c["title_rest"]
    if title_sim == -1:
        theta1 = c["share_matched"]
        theta2 = 1 - theta1
        return theta1 * c["avg_sim"] + theta2 * c["mw_perc"]
    theta1 = (1 - mu) * c["share_matched"]
    theta2 = 1 - mu - theta1
    return theta1 * c["avg_sim"] + theta2 * c["mw_perc"] + mu * title_sim

