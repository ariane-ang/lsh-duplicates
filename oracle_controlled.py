# optimistic (oracle) numbers for attr_mw, msmp_plus and msm_all, with and without IDF:
# parameters picked on the test set itself, same grids as the normal runs
# usage: python oracle_controlled.py --version frozen|tmwm_no_idf --seeds 0-19
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import final
import msm
from data import load_products
from evaluate import true_duplicate_pairs, lsh_measures, make_pair
from minhash import minhash_signatures
from lsh import lsh_candidates
from represent import load_wikipedia_brands
import representations
from representations import REPRESENTATIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["frozen", "tmwm_no_idf"], required=True)
    ap.add_argument("--runs", default="attr_mw,msmp_plus,msm_all")
    ap.add_argument("--seeds", default="0-19")
    args = ap.parse_args()
    if args.version == "tmwm_no_idf":                    # exactly as final.py --ablation tmwm_no_idf
        final.USE_IDF = False
        msm.TITLE_MODE = "tmwm"
        final.ALPHAS = [0.55, 0.7, 0.8]
    out = Path(__file__).parent / "results" / f"oracle_controlled_{args.version}" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    brands = load_wikipedia_brands()
    representations.set_brand_list(brands)
    products = load_products(final.DATA_PATH)
    for seed in final.parse_seeds(args.seeds):
        for run in args.runs.split(","):
            path = out / f"{run}_seed{seed}.json"
            if path.exists():
                continue
            t0 = time.time()
            _, test, _, test_distance_for = final.setup(products, brands, seed)   # IDF from training
            tte = true_duplicate_pairs(test)
            Dte = {g: test_distance_for(g) for g in final.GAMMAS}
            block = Dte[final.GAMMAS[0]]
            rows = []
            if run == "msm_all":
                pairs = final.unblocked(block, [make_pair(p["id"], q["id"]) for p, q in combinations(test, 2)])
                best = final.tune_on_training(Dte, pairs, tte)
                rows.append({"b": None, "r": None, "fraction": 1.0, "params": best, "F1": best["train_F1"]})
            else:
                ids, sig = minhash_signatures(REPRESENTATIONS[run][0](test), final.SIGNATURE_LENGTH, seed=seed)
                for b, r in final.SETTINGS:
                    cand = lsh_candidates(ids, sig, b, r)
                    best = final.tune_on_training(Dte, final.unblocked(block, sorted(cand)), tte)
                    rows.append({"b": b, "r": r, "fraction": lsh_measures(cand, tte, test)["fraction"],
                                 "params": best, "F1": best["train_F1"]})
            json.dump({"run": run, "seed": seed, "version": args.version, "kind": "ORACLE (chosen on test)",
                       "settings": rows, "seconds": round(time.time() - t0, 1)}, open(path, "w"))
            print(f"{args.version} {run:10s} seed {seed:3d} done in {time.time() - t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
