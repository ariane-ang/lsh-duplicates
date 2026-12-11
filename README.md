# Duplicate detection for TV offers with LSH and attribute tokens

Text Mining course assignment. The goal is to find which TV offers from four web shops describe the same product, without comparing every pair of products.

The pipeline follows MSMP+ (Hartveld et al., 2018): data cleaning, MinHash, LSH to select candidate pairs, and MSM similarity with adapted single-linkage clustering. Two changes are made:

1. **A new LSH representation, `attr_mw` (main contribution).** Each product is represented by
   - up to 7 attribute tokens, such as `brand:lg`, `size:47`, `refresh:120hz`, `res:1080p`, `panel:led`, `3d:yes` and `smart:yes`. These are read from whichever key a shop uses, or from the title. Brands are taken from Wikipedia's list of TV manufacturers, not from the data.
   - all title model words (MSMP regex, hyphens removed). Model numbers receive no special treatment.
2. **IDF title similarity in MSM (secondary).** The TMWM title component is replaced by an IDF-weighted cosine of the title words. IDF is computed on the training products of each bootstrap.

## Results (test sets, average of 20 bootstraps)

| | F1 at 0.1% | F1 at 5% | PC at 0.1% | PC at 5% |
|---|---|---|---|---|
| attr_mw | 0.473 | 0.553 | 0.492 | 0.968 |
| MSMP+ (same MSM) | 0.032 | 0.446 | 0.047 | 0.563 |
| MSM on all pairs (no LSH) | | 0.542 | | |

Without IDF (original TMWM), attr_mw still outperforms MSMP+ at 5%: 0.374 vs 0.314.

Replications without IDF: MSM 0.389 (all pairs), MSMP 0.385 and MSMP+ 0.307 (at 5%).

More tables are in `results/final/`, `results/stratified/`, `results/replication_summary.md` and `results/siglen_summary.md`.

## Data

`TVs-all-merged.json` (the course dataset): 1,624 offers of 1,262 TVs from Best Buy, Newegg, Amazon and TheNerds, with 399 duplicate pairs. The file is not included in the repository and should be placed in the main folder. The model ID is only used for evaluation (`evaluate.py`).

## Files

| File | What it does |
|---|---|
| `data.py` | loads and cleans the data |
| `represent.py`, `brands_wikipedia_raw.txt` | attribute extraction and the brand list |
| `reference.py` | MSMP and MSMP+ model words (benchmarks) |
| `representations.py` | all representations in one place |
| `minhash.py` | MinHash (signature length 720) |
| `lsh.py` | LSH: bands, buckets, candidate pairs, the 19 (b, r) settings |
| `msm.py` | MSM similarity with TMWM or the IDF cosine |
| `cluster.py` | adapted single-linkage clustering with shop and brand blocking |
| `evaluate.py` | bootstraps and the measures (PQ, PC, F1*, F1) |
| `final.py` | main evaluation (tuned on training, scored on test) |
| `report.py` | curves, tables, AUC and Wilcoxon tests |
| `fixed_budget.py` | values at 0.1% and 5% of comparisons |
| `replicate.py`, `fasttune.py`, `report_replication.py` | replications of MSM, MSMP and MSMP+ |
| `sig_length.py`, `siglen_summary.py` | check: MSMP+ with its own signature-length rule |
| `figures/make_fig.py` | draws the 2x2 figure (PC, PQ, F1*, F1) |
| `results/` | all results; per-run files are in the `raw/` folders |

## How to run

Tested with Python 3.13, numpy 2.5.3, matplotlib 3.11.2 and numba 0.68.1 (numba is only needed for the replications).

```bash
pip install numpy matplotlib numba

# main results (runs that are already done are skipped)
python final.py
python report.py
python fixed_budget.py

# without IDF, and stratified bootstrap
python final.py --ablation tmwm_no_idf --runs msmp_plus,attr_mw,msm_all
python report.py --raw results/ablation_tmwm_no_idf/raw --out results/ablation_tmwm_no_idf
python final.py --ablation no_idf --runs msmp_plus,attr_mw,msm_all
python report.py --raw results/ablation_no_idf/raw --out results/ablation_no_idf
python final.py --stratified
python report.py --raw results/stratified/raw --out results/stratified

# replications
python replicate.py --cleaning new
python replicate.py --cleaning paper
python report_replication.py

# signature length check
python sig_length.py --variant test --pipeline frozen
python siglen_summary.py

# figure
python figures/make_fig.py
```

## Evaluation

- 20 bootstraps (seeds 0-19): the drawn offers form the training set, and the remaining offers form the test set.
- MSM parameters are tuned on the training set for each LSH setting and then applied to the test set.
- Signature length 720 for all representations, with 19 settings where b*r = 720 and the threshold t = (1/b)^(1/r) is between 0.05 and 0.95.
- Reported measures: PC, PQ, F1* and F1 against the fraction of comparisons, values at 0.1% and 5%, area under the curves, and paired one-sided Wilcoxon tests.

## References

- Hartveld, A., et al. (2018). An LSH-based model-words-driven product duplicate detection method. CAiSE 2018, LNCS 10816.
- van Dam, I., et al. (2016). Duplicate detection in web shops using LSH to reduce the number of computations. ACM SAC 2016.
- van Bezu, R., et al. (2015). Multi-component similarity method for web product duplicate detection. ACM SAC 2015.
- Vandic, D., van Dam, J.-W., Frasincar, F. (2012). Faceted product search powered by the Semantic Web. Decision Support Systems 53(3).