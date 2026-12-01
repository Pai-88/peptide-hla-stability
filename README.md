# Peptide-HLA class I stability: do protein foundation models help?

Short answer: no. On held-out binding grooves a conventional supervised network beats every protein-language-model configuration we tested, across three encoder families.

By Paing Hein Htet, Radin Moradi, Sina Ahani and Andy Kaça (team Fridaymerchants), for the Serova "drug and protein design" track at the London AI x Science Hackathon, 3 to 4 October 2026.

![Median per-allele Spearman for each model arm, conventional net highest](figures/headline.png)

## At a glance

| | |
|---|---|
| Data | NetMHCstabpan stability set: 28,166 measurements, 75 HLA alleles, 5,633 distinct 9-mers |
| Splits | 21 leave-one-groove-cluster-out folds, clustered at 80% identity over the 34-residue peptide-contact pseudo-sequence |
| Best arm | Conventional net (BLOSUM62 + one-hot, tuned MLP): median per-allele Spearman **0.265**, 61.5% pairwise concordance |
| Best foundation-model arm | ESM-2 150M un-pooled, tuned head: **0.164**. Off the shelf, mean-pooled: **0.092**; a per-allele lookup table: 0.130 |
| Models compared | Ten arms over ESM-2 (150M, 650M), ESM-C 600M, ProtT5 1.2B and SaProt 650M, plus peptide-only and constant-per-allele controls |
| Live site | [peptidehla.com](https://peptidehla.com): all ten models, per-allele peptide lookup, 3D structures, anchor scan, abacavir / HLA-B\*57:01 case study |

**Status:** complete as a two-day hackathon study; results, corrections and audit trail are in [docs/RESULTS.md](docs/RESULTS.md).

## How it works

- The task is ranking peptides by measured half-life for an HLA allele, scored as per-allele Spearman: per-fold mean, then median across folds.
- Leave-one-allele-out is not informative here, because every allele has a near-twin. Folds are clusters of similar grooves instead, and `supertypes.py` recovers the published A24, B58 and B7 supertypes from the data as a check that the clustering does real work.
- 5,679 measurements (20.2%) sit at exactly 0 h and are left-censored, not zero. Headline numbers use `censored='tied'`; under `censored='drop'` the ranking does not change.
- Three independent lines point the same way: matched-head feature swaps, rank-average blending, and the controls (detail below).
- `anchors.py` recovers P2 and P9, the two anchors, and their residue preferences from (allele, peptide, half-life) triples alone, matching the published motif at 11 of 13 strictly-scored positions.
- `design.py` enumerates single mutants rather than searching sequence space; `ood.py` declines to rank alleles with no measured stability.

<details>
<summary>Full result table, estimator convention and the three diagnostics</summary>

Median per-allele Spearman across 21 leave-one-groove-cluster-out folds. Higher is better; 0 is no skill, 1 is a perfect ordering.

| | Spearman |
|---|---|
| **Conventional supervised net** (BLOSUM62 + one-hot, tuned MLP, no foundation model) | **0.265** |
| ESM-2 150M un-pooled, tuned head (best foundation-model arm) | 0.164 |
| ESM-2 150M fine-tuned end to end | 0.127 |
| ESM-2 650M, mean-pooled (4x the parameters) | 0.122 |
| ESM-C 600M un-pooled (EvolutionaryScale) | 0.119 |
| SaProt 650M (structure-aware vocabulary, run without structure tokens) | 0.115 |
| ProtT5 1.2B un-pooled (Rostlab) | 0.098 |
| ESM-2 150M off the shelf, mean-pooled (how most people use it) | 0.092 |
| CONTROL: peptide only, never told which allele | 0.056 |
| NULL: one constant per allele | 0.000 |

As pairwise concordance, the conventional net orders a random pair of peptides correctly 61.5% of the time; off-the-shelf ESM-2 manages 54.1%; a coin is 50%.

**Which estimator.** Spearman can be aggregated several ways and the numbers differ, so we fix one and say so. Every figure above is per-fold mean, then median across folds. `results/RECONCILED_TABLE.csv` gives both conventions side by side for the ESM-2 and control arms. The three later encoder families (ESM-C, ProtT5, SaProt) landed after that table was built and are reported in `results/results_I_summary.csv` and on the live site instead. Mixing them was the single easiest way to produce a misleading table, and it caught us more than once.

**Censoring.** Per-fold numbers under both policies are in `results/results_M_per_fold_drop.csv` and `results/results_M_per_fold_tied.csv`; the per-arm sweeps are reported under `tied` only.

**Three independent lines.**

1. *Features.* Swapping the conventional features for ESM embeddings under a matched tuned head loses most of the signal (p = 1.00 for the foundation-model advantage).
2. *Predictions.* Rank-averaging the conventional net with the strongest foundation-model arm makes it worse, 0.307 to 0.257 (the arm alone is 0.207). They are not contributing independent signal. All three figures are 5-seed ensembles, a different convention from the table above; reproduce with `python src/blend_check.py`, which writes `results/blend_conventional_plus_esm.csv`.
3. *Controls.* Off-the-shelf ESM-2 is statistically indistinguishable from a control that is never told which allele it is predicting for.

**A correction.** An earlier version of this work claimed no ESM arm beat a three-line lookup table. That became false once un-pooling and fine-tuning landed, and it was corrected. What survives is narrower and still true: off-the-shelf mean-pooled ESM-2 (0.092) loses to a lookup table (0.130).

**Anchor recovery.** `anchors.py` scores all 171 single-point mutants of measured peptides and asks which positions move the prediction, with no pocket definitions, structures or motif tables. It reproduces B\*08:01 as the known flat exception.

</details>

## Repository layout

| | |
|---|---|
| `src/` | every script that produced a number: `data.py` loads, `splits.py` builds the folds, `metrics.py` scores, `run_experiment.py` runs the arms |
| `results/` | headline tables, both estimator conventions and both censoring policies |
| `figures/` | `headline.png` is the ladder; `diagnose_why_*.png` the diagnostics |
| `site/` | the live page, deployed to peptidehla.com by GitHub Actions |
| `docs/` | [RESULTS.md](docs/RESULTS.md) (write-up and audit trail, corrections marked), [BASELINE.md](docs/BASELINE.md) (comparators, and why NetMHCstabpan is not one), FIGURES.md, MERGED_CHECK.md |
| `CITATIONS.md` | every DOI, each resolved against Crossref, plus what we chose not to cite |

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/data.py              # dataset summary and censoring counts
python src/supertypes.py        # groove clusters, and the supertype recovery check
python src/run_experiment.py    # the arms; writes results/
python src/anchors.py           # anchor recovery against the published motifs
python -m http.server 8000 --directory site   # the interactive site locally
```

Embedding caches (`*.npy`, several GB) are not committed; `embed.py` and `hf_gpu_embed.py` regenerate them. GPU arms were run on Hugging Face Jobs.

## Data and citation

`data/stability.txt` is the NetMHCstabpan stability dataset, **Rasmussen et al., *J Immunol* 2016**, mandatory for the track. NetMHCstabpan itself is not used as a comparator: it trained on the entirety of this dataset, so the brief calls it unfair as a direct baseline. Every number here is scored against the measured half-life.

Every DOI in [CITATIONS.md](CITATIONS.md) was resolved against Crossref, with the returned title, first author and year compared against what we were calling it; that check caught one wrong first author in our own draft. References that failed to resolve are listed separately and are cited nowhere.

## Licence

Code is MIT, see [LICENSE](LICENSE). The stability dataset is redistributed under the terms of its original publication and belongs to Rasmussen et al.; the PDB coordinates belong to their depositors. Neither is ours to relicense.
