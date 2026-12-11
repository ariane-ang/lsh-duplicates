# optimistic (oracle) numbers for the replications: here the parameters are picked on the TEST set itself
# so this is not a held-out result, only the most optimistic case
# usage: python oracle.py --cleaning paper|ours --seeds 0-19
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import final
import replicate
from data import load_products
from evaluate import true_duplicate_pairs, lsh_measures, make_pair
from minhash import minhash_signatures
from lsh import lsh_candidates
from represent import load_wikipedia_brands
import representations
from representations import REPRESENTATIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cleaning", choices=["paper", "ours"], default="paper")
    ap.add_argument("--runs", default="msm_all,msmp,msmp_plus")
    ap.add_argument("--seeds", default="0-19")
    args = ap.parse_args()
    replicate.configure()
    tune = final.tune_on_training                 # fast, exact grid search (fasttune)
    out = Path(__file__).parent / "results" / f"oracle_{args.cleaning}" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    brands = load_wikipedia_brands()
    representations.set_brand_list(brands)
    cache = {}
    for seed in final.parse_seeds(args.seeds):
        for run in args.runs.split(","):
            path = out / f"{run}_seed{seed}.json"
            if path.exists():
                continue
            cleaning = replicate.PAPER_CLEANING[run] if args.cleaning == "paper" else "ours"
            if cleaning not in cache:
                cache[cleaning] = load_products(final.DATA_PATH, cleaning=cleaning)
            products = cache[cleaning]
            t0 = time.time()
            _, test, _, test_distance_for = final.setup(products, brands, seed)
            tte = true_duplicate_pairs(test)
            Dte = {g: test_distance_for(g) for g in final.GAMMAS}
            block = Dte[final.GAMMAS[0]]
            rows = []
            if run == "msm_all":
                pairs = final.unblocked(block, [make_pair(p["id"], q["id"]) for p, q in combinations(test, 2)])
                best = tune(Dte, pairs, tte)
                rows.append({"b": None, "r": None, "fraction": 1.0, "params": best, "F1": best["train_F1"]})
            else:
                ids, sig = minhash_signatures(REPRESENTATIONS[run][0](test), final.SIGNATURE_LENGTH, seed=seed)
                for b, r in final.SETTINGS:
                    cand = lsh_candidates(ids, sig, b, r)
                    best = tune(Dte, final.unblocked(block, sorted(cand)), tte)
                    rows.append({"b": b, "r": r, "fraction": lsh_measures(cand, tte, test)["fraction"],
                                 "params": best, "F1": best["train_F1"]})
            json.dump({"run": run, "seed": seed, "cleaning": cleaning, "kind": "ORACLE (chosen on test)",
                       "settings": rows, "seconds": round(time.time() - t0, 1)}, open(path, "w"))
            print(f"oracle {run:10s} seed {seed:3d} done in {time.time() - t0:6.0f}s", flush=True)


if __name__ == "__main__":
    main()
