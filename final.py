# the final evaluation. for every seed (0-19) each run is tuned on the training set
# and scored on the test set:
#   msmp_plus   benchmark: MSMP+ model words
#   attr_mw     our method: attribute tokens + all title model words
#   attr        only the attribute tokens (ablation)
#   attr_words  attribute tokens + all title words (robustness check)
#   msm_all     no LSH, MSM on all pairs
# output: results/final/raw/<run>_seed<seed>.json, then run report.py

import argparse
import itertools
import json
import sys
import random
import time
from itertools import combinations
from pathlib import Path

from data import load_products
from evaluate import (bootstrap_split, true_duplicate_pairs, lsh_measures,
                      perfect_similarity_measures, final_measures, clusters_to_pairs, make_pair)
from minhash import minhash_signatures
from lsh import chosen_band_settings, lsh_candidates, threshold
from cluster import PairDistances, tune_epsilon, cluster
import msm
from represent import load_wikipedia_brands
import representations
from representations import REPRESENTATIONS

DATA_PATH = Path(__file__).parent / "TVs-all-merged.json"
OUT_DIR = Path(__file__).parent / "results" / "final" / "raw"

FINAL_SEEDS = list(range(0, 20))                 # 20 bootstraps
SIGNATURE_LENGTH = 720                           # same signature length for every representation
SETTINGS = chosen_band_settings(SIGNATURE_LENGTH)   # the 19 (b, r) settings
# small MSM grid, tuned on training (kept small so it runs in a reasonable time)
GAMMAS = [0.7]
MUS = [0.5, 0.65, 0.8]
ALPHAS = [None]          # no alpha needed, the IDF cosine has no title shortcut
# the data file lists offers of the same model next to each other and the clustering breaks ties
# by id, so after the split every product gets a new id from one fixed random order
TIE_ORDER_SEED = 1
# our MSM version: title part = IDF weighted cosine of the title words (instead of TMWM)
MSM_VERSION = "T+IDF+V1"
msm.TITLE_MODE = "idf_cosine"
USE_IDF = True
# ablations (--ablation): switch a part off to see what it adds
ABLATIONS = {
    "no_idf": "title = plain cosine of the word sets (V1 without IDF)",
    "tmwm_no_idf": "title = TMWM as in MSM, no IDF (grid with alpha 0.55 / 0.7 / 0.8)",
}

# run name -> (representation, or None for MSM on all pairs; cleaning)
RUNS = {
    "msmp_plus": ("msmp_plus", "ours"),
    "attr_code": ("attr_code", "ours"),     # not used (gave model ids a special status)
    "attr_mw": ("attr_mw", "ours"),         # our method
    "attr": ("attr", "ours"),
    "attr_words": ("attr_words", "ours"),   # robustness run (all title words)
    "msmp_plus_origclean": ("msmp_plus", "msmp_plus"),
    "msm_all": (None, "ours"),
    "msm_all_origclean": (None, "msmp_plus"),
}
# the runs that final.py does by default
DEFAULT_RUNS = ["msmp_plus", "attr_mw", "attr", "attr_words", "msm_all"]


# ---------------------------------------------------------------------------
# Tuning on training, scoring on test
# ---------------------------------------------------------------------------

# drop pairs that are infinity anyway (same shop / different brand), done once instead of for every combo
def unblocked(distance_object, pairs):
    return [pair for pair in pairs if not distance_object.blocked(*pair)]


# try every parameter combo on the training set and keep the best F1 (first one wins a tie)
def tune_on_training(train_distances, pairs, true_pairs):
    best = None
    for gamma, D in train_distances.items():
        for mu, alpha in itertools.product(MUS, ALPHAS):
            eps, f1 = tune_epsilon(D.distances(pairs, alpha, mu), true_pairs)
            if best is None or f1 > best["train_F1"]:
                best = {"gamma": gamma, "mu": mu, "alpha": alpha, "epsilon": eps, "train_F1": f1}
    return best


# use the parameters from training on the test set and get the test F1
def score_on_test(test_distance_for, pairs, params, true_pairs):
    D = test_distance_for(params["gamma"])
    distances = D.distances(pairs, params["alpha"], params["mu"])
    predicted = clusters_to_pairs(cluster(distances, params["epsilon"]))
    return final_measures(predicted, true_pairs)


# give products new ids from one fixed random order, so ties in the clustering
# dont accidentally follow the order of the data file
def shuffled_ids(products, part):
    permutation = list(range(len(products)))
    random.Random(TIE_ORDER_SEED).shuffle(permutation)
    return sorted((dict(p, id=permutation[p["id"]]) for p in part), key=lambda p: p["id"])


def setup(products, brands, seed):
    train, test = bootstrap_split(products, seed)
    train, test = shuffled_ids(products, train), shuffled_ids(products, test)
    # IDF of the title words comes from this bootstrap's training products only
    if USE_IDF:
        msm.set_title_idf(train)
    else:
        msm.clear_title_idf()
    train_distances = {g: PairDistances(train, brands=brands, gamma=g) for g in GAMMAS}
    test_cache = {}

    def test_distance_for(gamma):
        if gamma not in test_cache:
            test_cache[gamma] = PairDistances(test, brands=brands, gamma=gamma)
        return test_cache[gamma]

    return train, test, train_distances, test_distance_for


def run_lsh(representation, products, brands, seed):
    train, test, train_distances, test_distance_for = setup(products, brands, seed)
    true_train, true_test = true_duplicate_pairs(train), true_duplicate_pairs(test)
    make_sets = REPRESENTATIONS[representation][0]
    train_ids, train_sig = minhash_signatures(make_sets(train), SIGNATURE_LENGTH, seed=seed)
    test_ids, test_sig = minhash_signatures(make_sets(test), SIGNATURE_LENGTH, seed=seed)
    blocker_train = train_distances[GAMMAS[0]]
    blocker_test = test_distance_for(GAMMAS[0])

    rows = []
    for b, r in SETTINGS:
        train_cand = lsh_candidates(train_ids, train_sig, b, r)
        params = tune_on_training(train_distances, unblocked(blocker_train, sorted(train_cand)),
                                  true_train)
        test_cand = lsh_candidates(test_ids, test_sig, b, r)
        lsh = lsh_measures(test_cand, true_test, test)
        msm = score_on_test(test_distance_for, unblocked(blocker_test, sorted(test_cand)),
                            params, true_test)
        rows.append({
            "b": b, "r": r, "t": threshold(b, r),
            "train_fraction": lsh_measures(train_cand, true_train, train)["fraction"],
            "params": params,
            "fraction": lsh["fraction"], "comparisons": lsh["comparisons"], "found": lsh["found"],
            "PC": lsh["PC"], "PQ": lsh["PQ"], "F1*": lsh["F1*"],
            "F1_perfect": perfect_similarity_measures(test_cand, true_test)["F1"],
            "precision": msm["precision"], "recall": msm["recall"], "F1": msm["F1"],
        })
    return {"n_train": len(train), "n_test": len(test), "true_train": len(true_train),
            "true_test": len(true_test), "settings": rows}


def run_all_pairs(products, brands, seed):
    train, test, train_distances, test_distance_for = setup(products, brands, seed)
    true_train, true_test = true_duplicate_pairs(train), true_duplicate_pairs(test)
    all_train = [make_pair(p["id"], q["id"]) for p, q in combinations(train, 2)]
    all_test = [make_pair(p["id"], q["id"]) for p, q in combinations(test, 2)]
    params = tune_on_training(train_distances, unblocked(train_distances[GAMMAS[0]], all_train),
                              true_train)
    lsh = lsh_measures(set(all_test), true_test, test)
    msm = score_on_test(test_distance_for, unblocked(test_distance_for(GAMMAS[0]), all_test),
                        params, true_test)
    row = {"b": None, "r": None, "t": None, "train_fraction": 1.0, "params": params,
           "fraction": lsh["fraction"], "comparisons": lsh["comparisons"], "found": lsh["found"],
           "PC": lsh["PC"], "PQ": lsh["PQ"], "F1*": lsh["F1*"], "F1_perfect": 1.0,
           "precision": msm["precision"], "recall": msm["recall"], "F1": msm["F1"]}
    return {"n_train": len(train), "n_test": len(test), "true_train": len(true_train),
            "true_test": len(true_test), "settings": [row]}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_seeds(text):
    if "-" in text:
        start, end = text.split("-")
        return list(range(int(start), int(end) + 1))
    return [int(s) for s in text.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=",".join(DEFAULT_RUNS), help="comma-separated run names")
    parser.add_argument("--seeds", default="0-19", help="e.g. 0-19, 3 or 0,5,7")
    parser.add_argument("--out", default=str(OUT_DIR), help="output folder")
    parser.add_argument("--force", action="store_true", help="redo (run, seed) already saved")
    parser.add_argument("--ablation", choices=sorted(ABLATIONS), help="switch a part off")
    parser.add_argument("--stratified", action="store_true", help="stratified bootstrap (robustness check)")
    args = parser.parse_args()

    global bootstrap_split
    if args.stratified:
        assert not args.ablation
        from evaluate import bootstrap_split_stratified
        bootstrap_split = bootstrap_split_stratified
        if args.out == str(OUT_DIR):
            args.out = str(Path(__file__).parent / "results" / "stratified" / "raw")

    global USE_IDF, MSM_VERSION, ALPHAS
    if args.ablation:
        USE_IDF = False
        MSM_VERSION = "ablation:" + args.ablation
        if args.ablation == "tmwm_no_idf":
            msm.TITLE_MODE = "tmwm"
            ALPHAS = [0.55, 0.7, 0.8]
        if args.out == str(OUT_DIR):
            args.out = str(Path(__file__).parent / "results" / f"ablation_{args.ablation}" / "raw")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # one brand list for everything: the generic wikipedia list
    products_by_cleaning = {"ours": load_products(DATA_PATH)}
    brands = load_wikipedia_brands()
    representations.set_brand_list(brands)

    for seed in parse_seeds(args.seeds):
        for name in args.runs.split(","):
            path = out_dir / f"{name}_seed{seed}.json"
            if path.exists() and not args.force:
                with open(path) as f:
                    old = json.load(f)
                if old.get("msm_version") != MSM_VERSION:
                    sys.exit(f"{path} was made with an older MSM version. Move the old results folder "
                             f"first, then run final.py again.")
                continue
            representation, cleaning = RUNS[name]
            if cleaning not in products_by_cleaning:
                products_by_cleaning[cleaning] = load_products(DATA_PATH, cleaning=cleaning)
            products = products_by_cleaning[cleaning]
            t0 = time.time()
            if representation is None:
                result = run_all_pairs(products, brands, seed)
            else:
                result = run_lsh(representation, products, brands, seed)
            result.update({"msm_version": MSM_VERSION, "run": name, "representation": representation, "cleaning": cleaning,
                           "seed": seed, "seconds": round(time.time() - t0, 1)})
            with open(path, "w") as f:
                json.dump(result, f)
            # progress only, no scores (results are looked at once everything is done)
            print(f"{name:20s} seed {seed:2d} done in {time.time() - t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
