# Scalable product duplicate detection with LSH and attribute tokens

Course assignment (Text Mining): find which TV offers from four web shops describe the same
product, while comparing only a small fraction of all product pairs.

The pipeline follows MSMP+ (Hartveld et al., 2018): cleaning, MinHash, LSH as a pre-selection
step, and the Multi-component Similarity Method (MSM) with adapted single-linkage clustering.
There are two contributions:

1. **A new LSH representation, `attr_mw`** (main contribution). Every product becomes
   - up to seven normalized *attribute tokens* (`brand:lg`, `size:47`, `refresh:120hz`,
     `res:1080p`, `panel:led`, `3d:yes`, `smart:yes`), read from whichever specification key a
     shop uses (or from the title). The brand comes from a generic list (Wikipedia, "List of
     television manufacturers"), not from the data;
   - plus all *title model words* (the general MSMP title regex, hyphens removed). Model numbers
     get no special status.

   Compared with MSMP+ model words inside the *same* pipeline, LSH finds far more cross-shop
   duplicates at very small numbers of comparisons.
2. **An IDF-weighted title similarity in MSM** (secondary). The TMWM title part is replaced by an
   IDF-weighted cosine of the title words, with IDF counted on each bootstrap's training products.
   It is used for every run, the benchmark included.

## Main results (test sets, mean of 20 bootstraps)

Values at a fixed budget are estimated per bootstrap by interpolating between the two measured
LSH settings (`fixed_budget.py`).

| | F1 at 0.1% of comparisons | F1 at 5% | PC at 0.1% | PC at 5% |
|---|---|---|---|---|
| attr_mw (ours) | 0.473 | 0.553 | 0.492 | 0.968 |
| MSMP+ model words (benchmark, same MSM) | 0.032 | 0.446 | 0.047 | 0.563 |
| MSM on all pairs (no LSH) | | 0.542 | | |

Tests (one-sided Wilcoxon, paired over the bootstraps): area under the F1 curve attr_mw >
benchmark, p = 0.0014 (higher in 17 of 20); F1 at 5% attr_mw vs MSM on all pairs: comparable
(p = 0.018 here, not significant with stratified bootstrapping).
Our replications of MSM / MSMP / MSMP+ without IDF: test F1 0.389 (MSM, all pairs) / 0.385 /
0.303 (at 5%).

Tables: `results/final/summary.md` (curves, AUC, tests), `results/final/fixed_budget.md`
(values at 0.1% and 5%), `results/stratified/`, `results/replication_summary.md`,
`results/oracle_summary.md` (optimistic numbers), `results/siglen_summary.md`.

## Data

`TVs-all-merged.json`: 1,624 offers of 1,262 TVs from bestbuy.com, newegg.com, amazon.com and
thenerds.net; 399 duplicate pairs. Put it in the repository root (it is git-ignored). The model
ID is only used for evaluation (`evaluate.py`).

## Files

| File | What it does |
|---|---|
| `data.py` | Load and clean the data (our cleaning; options for the papers' cleaning) |
| `represent.py`, `brands_wikipedia_raw.txt` | Attribute extraction and the Wikipedia brand list |
| `reference.py` | Benchmark representations: MSMP+ and MSMP model words |
| `representations.py` | All representations: `msmp_plus`, `msmp`, `attr`, `attr_mw`, `attr_words`, `attr_code` (not used) |
| `minhash.py` | Own MinHash, signature length 720 |
| `lsh.py` | Own LSH: bands, buckets, candidate pairs, the 19 (b, r) settings |
| `msm.py` | MSM similarity (van Bezu et al., 2015) with TMWM and the IDF title cosine |
| `cluster.py` | Adapted single-linkage clustering with same-shop / brand blocking |
| `evaluate.py` | Bootstrapping, true pairs, PQ, PC, F1*, F1 |
| `final.py` | Main evaluation (seeds 0-19, tuned on training, scored on test); `--ablation`, `--stratified` |
| `report.py` | Curves, tables, AUC and the Wilcoxon tests |
| `fixed_budget.py` | Values at 0.1% and 5% of comparisons, per bootstrap from counts |
| `replicate.py`, `fasttune.py`, `report_replication.py` | Our replications of MSM, MSMP, MSMP+ (no IDF, full paper grid) |
| `oracle.py`, `oracle_controlled.py`, `oracle_summary.py` | Optimistic numbers: parameters picked on the test set (not held-out) |
| `sig_length.py`, `siglen_summary.py` | Side check: MSMP+ with a signature length of about half the vocabulary |
| `figures/make_fig.py` | The 2x2 figure (PC, PQ, F1*, F1) used in the paper |
| `paper/` | The paper (LaTeX, PDF, figure) |
| `results/` | All results; raw per-(run, seed) files are in each `raw/` folder |

## How to run

Tested with Python 3.13, numpy 2.5.3, matplotlib 3.11.2, numba 0.68.1 (numba is only needed
for the replication scripts).

```bash
pip install numpy matplotlib numba

# main evaluation (finished (run, seed) files are skipped, so it can be resumed)
python final.py                                  # msmp_plus, attr_mw, attr, attr_words, msm_all
python report.py                                 # -> results/final/
python fixed_budget.py                           # values at 0.1% and 5%

# IDF ablation and stratified bootstrap
python final.py --ablation tmwm_no_idf --runs msmp_plus,attr_mw,msm_all
python report.py --raw results/ablation_tmwm_no_idf/raw --out results/ablation_tmwm_no_idf
python final.py --ablation no_idf --runs msmp_plus,attr_mw,msm_all
python report.py --raw results/ablation_no_idf/raw --out results/ablation_no_idf
python final.py --stratified
python report.py --raw results/stratified/raw --out results/stratified

# replications of MSM / MSMP / MSMP+ (no IDF)
python replicate.py --cleaning ours
python replicate.py --cleaning paper
python report_replication.py

# optimistic (oracle) numbers
python oracle.py --cleaning ours
python oracle.py --cleaning paper
python oracle_controlled.py --version frozen
python oracle_controlled.py --version tmwm_no_idf
python oracle_summary.py

# signature length side check
python sig_length.py --variant test --pipeline frozen      # also: --variant all, --pipeline replication
python siglen_summary.py

# figure
python figures/make_fig.py
```

## Evaluation protocol

- 20 bootstraps (seeds 0-19): drawn offers = training, the rest = test.
- MSM parameters are tuned per LSH setting on the training set and applied to the test set.
- Signature length 720 for every representation; 19 LSH settings with b*r = 720 and threshold
  t = (1/b)^(1/r) between 0.05 and 0.95.
- Reported: PC, PQ, F1*, F1 against the fraction of comparisons, values at 0.1% and 5%, area
  under the curves, and paired one-sided Wilcoxon tests over the bootstraps.

## References

- Hartveld, A., et al. (2018). An LSH-based model-words-driven product duplicate detection method. CAiSE 2018, LNCS 10816.
- van Dam, I., et al. (2016). Duplicate detection in web shops using LSH to reduce the number of computations. ACM SAC 2016.
- van Bezu, R., et al. (2015). Multi-component similarity method for web product duplicate detection. ACM SAC 2015.
- Vandic, D., van Dam, J.-W., Frasincar, F. (2012). Faceted product search powered by the Semantic Web. Decision Support Systems 53(3).
