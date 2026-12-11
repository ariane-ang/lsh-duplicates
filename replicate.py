# replications of MSM, MSMP and MSMP+ as described in the papers:
# TMWM title similarity (weights 0.10 / 0.40), every key pair above gamma counts,
# value model words = tokens with letters and digits, full grid 0.0-1.0 for alpha, gamma and mu,
# tuned on training and scored on test
# usage: python replicate.py --cleaning paper|new --runs msm_all,msmp,msmp_plus --seeds 0-19

import argparse
import json
import time
from pathlib import Path

from functools import lru_cache

import fasttune
import final
import msm
from data import load_products
from represent import load_wikipedia_brands
import representations

GRID = [round(0.1 * k, 1) for k in range(11)]
PAPER_CLEANING = {"msm_all": "msm", "msmp": "msm", "msmp_plus": "msmp_plus"}


def configure():
    msm.TITLE_MODE = "tmwm"
    msm.clear_title_idf()
    msm.BETA_W, msm.DELTA = 0.10, 0.40
    msm.KEY_MATCH, msm.VALUE_MW = "all", "mixed_only"
    final.USE_IDF = False
    final.GAMMAS, final.MUS, final.ALPHAS = GRID, GRID, GRID
    final.MSM_VERSION = "replication"
    # only for speed, gives exactly the same results:
    final.tune_on_training = fasttune.make_fast_tune(GRID, GRID)
    msm.title_similarity_without_shortcut = lru_cache(maxsize=None)(msm.title_similarity_without_shortcut)
    msm.title_cosine = lru_cache(maxsize=None)(msm.title_cosine)
    assert msm.Q == 3
    msm.qgram_similarity = fasttune.qgram_similarity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cleaning", choices=["paper", "new"], default="paper")
    ap.add_argument("--runs", default="msm_all,msmp,msmp_plus")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    configure()
    out = Path(__file__).parent / "results" / f"replication_{args.cleaning}" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    brands = load_wikipedia_brands()
    representations.set_brand_list(brands)
    cache = {}
    for seed in final.parse_seeds(args.seeds):
        for run in args.runs.split(","):
            path = out / f"{run}_seed{seed}.json"
            if path.exists() and not args.force:
                continue
            cleaning = PAPER_CLEANING[run] if args.cleaning == "paper" else "new"
            if cleaning not in cache:
                cache[cleaning] = load_products(final.DATA_PATH, cleaning=cleaning)
            products = cache[cleaning]
            t0 = time.time()
            result = (final.run_all_pairs(products, brands, seed) if run == "msm_all"
                      else final.run_lsh(run, products, brands, seed))
            result.update({"msm_version": "replication", "run": run, "cleaning": cleaning,
                           "seed": seed, "linkage": "single", "seconds": round(time.time() - t0, 1)})
            json.dump(result, open(path, "w"))
            print(f"{run:10s} seed {seed:3d} done in {time.time() - t0:6.0f}s", flush=True)


if __name__ == "__main__":
    main()
