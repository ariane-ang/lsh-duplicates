# side check: MSMP+ with a signature length of about half the vocabulary instead of 720
# usage: python sig_length.py --variant test|all --pipeline frozen|replication --seeds 0-19
import argparse
import json
import time
from pathlib import Path

import final
import lsh
from data import load_products
from evaluate import bootstrap_split
from represent import load_wikipedia_brands
import representations
from representations import REPRESENTATIONS


def best_n(V):
    cand = range(round(0.48 * V), round(0.52 * V) + 1)
    return max(cand, key=lambda n: (len(lsh.chosen_band_settings(n)), -abs(n - 0.5 * V), -n))


def vocab(make_sets, products):
    return len(set().union(*make_sets(products).values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["test", "all"], required=True)
    ap.add_argument("--pipeline", choices=["frozen", "replication"], required=True)
    ap.add_argument("--seeds", default="0-19")
    args = ap.parse_args()
    if args.pipeline == "replication":
        import replicate
        replicate.configure()
    out = Path(__file__).parent / "results" / f"siglen_{args.variant}_{args.pipeline}" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    brands = load_wikipedia_brands()
    representations.set_brand_list(brands)
    products = load_products(final.DATA_PATH)            # our cleaning (as the n = 720 runs compared)
    make_sets = REPRESENTATIONS["msmp_plus"][0]
    for seed in final.parse_seeds(args.seeds):
        path = out / f"msmp_plus_seed{seed}.json"
        if path.exists():
            continue
        V = vocab(make_sets, products if args.variant == "all" else bootstrap_split(products, seed)[1])
        n = best_n(V)
        final.SIGNATURE_LENGTH = n
        final.SETTINGS = lsh.chosen_band_settings(n)
        t0 = time.time()
        res = final.run_lsh("msmp_plus", products, brands, seed)
        res.update({"run": "msmp_plus", "seed": seed, "vocabulary": V, "signature_length": n,
                    "n_settings": len(final.SETTINGS), "variant": args.variant, "pipeline": args.pipeline,
                    "seconds": round(time.time() - t0, 1)})
        json.dump(res, open(path, "w"))
        print(f"{args.variant}/{args.pipeline} seed {seed:3d} V={V} n={n} done in {time.time() - t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
