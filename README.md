# UNCORE: universal core removal for community recovery in bipartite networks

Code and results for the master's thesis *UNCORE: Universal Core Removal for Effective
Community Recovery in Bipartite Networks* (Bart Holterman, LIACS, Leiden University, 2026).

This repository holds the code used to create the results in the thesis: the pipelines behind every figure and
table, the result files those pipelines wrote, and the scripts that plot the figures from them.

## Layout

| path | contents |
|---|---|
| `utils/load_*.py` | one loader per network, all return the same dictionary (`incidence`, `set_list`, `part_list`, `set_theme_labels`, ...) |
| `community_detection/methods/` | Barber-LV (`bipartide_cd/barber.py`: Louvain-seeded BRIM, `barber_modularity`), Louvain on the projection (`projection.py`) |
| `coreness/pipelines/local_centralization.py` | the peer-ratio and nestedness core scores |
| `core_removal/pipelines/` | removal sweeps, cut-off criterion, structural measures, decision rule, detector comparison, label analyses |
| `mtg/`, `newsgroups/`, `recipes/`, `coauthorship/`, `protein/`, `corporate/` | the first removal sweep of each network |
| `synthetic/` | the synthetic affiliation generator (`generators/affiliation_core.py`) and its experiments; the bipartite LFR generator is `data_collection/generate_synthetic_lfr.py` |
| `figures/` | one script per thesis figure, `figures/final/` the PDFs used in the thesis |
| `plots/`, `dashboard/backend/precompute.py` | Figure A.1 and the tables |
| `*/output/` | committed result files (CSV); every figure script reads only these |

## Setup

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The two stochastic block models of Section 5.3.3 need graph-tool, which is not on PyPI.
They were run in a separate micromamba environment named `gt` (graph-tool 2.98, numpy,
scikit-learn):

```
micromamba create -n gt -c conda-forge graph-tool scikit-learn
micromamba run -n gt python core_removal/pipelines/sbm_variants.py --help
```

## Data

Raw data is not committed (`data/` is ignored, except `data/part_categories.csv`).

| network | files under `data/` | source |
|---|---|---|
| LEGO | `sets.csv`, `parts.csv`, `inventories.csv`, `inventory_parts.csv`, `inventory_minifigs.csv`, `themes.csv`, `part_categories.csv` | Rebrickable downloads, https://rebrickable.com/downloads/ (May 2026) |
| 20 Newsgroups | none | fetched and cached by scikit-learn on first use |
| MTG | `mtg/decks/*.json`, `mtg/AtomicCards.json`, `mtg/DeckList.json` | MTGJSON 5.3.0 (build 2026-06-22), https://mtgjson.com: `AllDeckFiles.zip` unpacked into `decks/` |
| Recipes | `recipes/train.json` | https://raw.githubusercontent.com/rafaelcgama/Whats-Cooking/master/dataset/train.json |
| Co-authorship | `arxiv/papers.jsonl` | `data_collection/fetch_arxiv.py` (arXiv API). The API returns the most recent submissions at the time of the call, so a new fetch gives a different network than the thesis one |
| Protein | `protein/allComplexes.txt`, `protein/go-basic.obo` | `data_collection/fetch_protein.py` (CORUM, Gene Ontology) |
| Corporate | `corporate/infile`, `corporate/infilenodes` | ORBIS-based data of Heemskerk and Takes (2016); not public |
| MovieLens, Pollinators, SIDER, Debian, Airports | `heldout/...` | `utils/load_heldout.py --fetch` (Debian `Packages.gz` is the current stable release, the thesis used the one of 2026-10-13) |

`./.venv/bin/python core_removal/pipelines/dataset_table.py` loads all twelve networks and
prints the sizes of Tables 5.1 and 5.2; use it to check a fresh download. The LEGO graph
is always the filtered one (`exclude_nonbuilding=True`): 13,934 sets, 38,620 parts,
876,061 edges, 130 themes. The loaders default to the unfiltered graph; every pipeline in
this repository passes the flag.

## Where every figure and table comes from

`./.venv/bin/python figures/make_all.py` redraws the figures of `figures/final/` from the
committed result files in under a minute; Figure A.1 and Tables 5.3 and 5.5 are written by
their own scripts under `plots/`.

| thesis | drawn by | reads | computed by |
|---|---|---|---|
| Table 5.1, 5.2, percentages in 5.1.1 | `core_removal/pipelines/dataset_table.py` | raw data | (same) |
| Fig 5.1 | `figures/fig_lfr_core_hides_structure.py` | `synthetic/output/core_sweep_baseline_fine/baseline*.csv` | `synthetic/pipelines/core_sweep_baseline_fine.py` |
| Fig 5.2 | `figures/fig_lego_removal_curves.py` | `core_removal/output/lego_core_removal_filtered_lwcc_barber_lv/{results,results_fine,random_results}.csv` | `core_removal_nmi.py`, `lego_fine_grid.py`, `lego_random_removal.py` |
| Table 5.3 | `plots/removed_parts_table.py` | `dashboard/output/parts_rankers_filtered.csv` | `dashboard/backend/precompute.py` |
| Fig 5.3 | `figures/fig_seven_networks_delta_ari.py` | `<network>/output/*_barber_lv/results{,_fine}.csv`, `corporate/output/degree_vs_bridge/results_barber_lv.csv` | `<network>/pipelines/core_removal_*.py`, `datasets_fine_grid.py`, `corporate/pipelines/degree_vs_bridge_barberlv.py`, `extend_to_20pct.py` |
| Fig 5.4 | `figures/fig_detector_comparison.py` | `core_removal/output/sbm_headtohead/detector_comparison.csv`, `core_removal/output/cutoff/criteria_real.csv` | `export_for_sbm.py`, `infomap_removal.py`, `sbm_variants.py`, `projection_removal.py`, `detector_comparison.py` |
| Fig 5.5 | `figures/fig_synthetic_cutoff_bridge_hub.py` | `synthetic/output/cutoff/synthetic_curves{,_hub}.csv` | `synthetic/pipelines/cutoff_criteria_synthetic.py` |
| Fig 5.6 | `figures/fig_rank_correlation_modularity_ari.py` | `core_removal/output/qb_sweep/<network>.csv` | `qb_sweep.py` |
| Table 5.4, regret numbers of 5.4.2 | `cutoff_criteria.py` (`criteria_real_summary.txt`, `criteria_synthetic*_summary.txt`) | `core_removal/output/cutoff/<network>.csv`, `synthetic/output/cutoff/synthetic_curves*.csv` | `cutoff_sweep.py`, `cutoff_criteria_synthetic.py` |
| Table 5.5 | `plots/portfolio_table.py` | the sweeps of Fig 5.3, `core_removal/output/qb_sweep/corporate.csv`, `plots/output/{benefit_features/features,participation_labelfree/results}.csv` | `participation_labelfree.py`, `benefit_features.py` |
| Fig 5.7 | `figures/fig_hub_to_bridge_twoconfig.py` | `synthetic/output/phase_diagram/participation_steepness{_om40,8}.csv` | `synthetic/pipelines/participation_steepness_scan.py` (two calls) |
| Fig 5.8 | `figures/fig_heatmaps_bundle_mixing_participation_concentration.py` | `synthetic/output/phase_diagram/{concentration_participation_hi,bundle_overlap}.csv` | `concentration_participation_grid.py`, `bundle_overlap_grid.py` |
| Decision rule (5.5.3), Table 5.6 | `heldout_summary.py` (`core_removal/output/heldout/heldout_summary.*`) | `core_removal/output/heldout/preregistration.txt`, `core_removal/output/cutoff/<held-out network>.csv` | `should_i_remove.py`, `cutoff_sweep.py` |
| Table 5.7, A.1 | `label_support.py --summary` (`core_removal/output/label_support/label_support_table.{csv,md}`) | `core_removal/output/label_support/<network>[_<label>].csv` | `label_support.py` |
| Fig 5.9 | `figures/fig_two_groupings_mtg_lego.py` | `core_removal/output/cutoff/{mtg,mtg_color,lego,lego_decade}.csv` | `cutoff_sweep.py [--label ...]` |
| Fig 5.10, core-only / periphery-only numbers of 5.6.2 | `figures/fig_core_vs_periphery_scatter.py` | `core_removal/output/core_vs_periphery/core_vs_periphery_{labels,agreement}.csv`, `core_removal/output/cutoff/<network>[_<label>].csv` | `core_vs_periphery.py`, `cutoff_sweep.py --label ...` |
| Fig A.1 | `plots/removal_curve_lego_metrics.py` | `.../lego_core_removal_filtered_lwcc_barber_lv/results_degree_perseed.csv` | `lego_degree_perseed.py` |
| Fig A.2 | `figures/fig_appendix_removal_curves.py` | `<network>/output/*_barber_lv/results{,_fine,_labelaware,_random}.csv`, `corporate/output/degree_vs_bridge/results_*.csv` | sweeps of Fig 5.3, `datasets_label_aware.py`, `datasets_random_removal.py`, `corporate/pipelines/rankers_sweep_*.py` |
| Fig A.3 | `figures/fig_appendix_ari_and_corrected_modularity.py` | `core_removal/output/cutoff/<network>.csv` | `cutoff_sweep.py` |

Scripts without a directory are in `core_removal/pipelines/`. `figures/style.py` holds the
figure style (colours, rcParams, widths).

Method components (Chapter 4) in the code:

| thesis | code |
|---|---|
| Algorithm 1 (UNCORE), cut-off selection | `core_removal/pipelines/cutoff_sweep.py` (curve of `Q_B - Q_config`), `cutoff_criteria.py` (`absQ_max` = the selected fraction) |
| Algorithm 2 (Barber-LV) | `community_detection/methods/bipartide_cd/barber.py`, `louvain_brim` |
| core scores (4.2) | `core_removal/pipelines/core_removal_nmi.py`, `compute_part_rankers`; peer ratio and nestedness in `coreness/pipelines/local_centralization.py` |
| degree-preserving randomization | `core_removal/pipelines/null_baseline.py`, `rewire_bipartite` |
| concentration, participation, bundle size (4.7) | `core_removal/pipelines/rewiring_lib.py`, `benefit_features.py`, `participation_labelfree.py` |
| decision rule (5.5.3) | `core_removal/pipelines/should_i_remove.py` |
| Algorithm 3 (synthetic generator) | `synthetic/generators/affiliation_core.py` |

## Running the experiments

Every pipeline is a script that is run from the repository root with `./.venv/bin/python`;
`--help` lists its options. Rough run times on the machine used for the thesis (6 cores, one
job at a time, 2 threads): the synthetic experiments 1 h, the LEGO sweeps 4 h, the sweeps of
the five other non-corporate networks 6 h, corporate 1 day (most of it the betweenness
ranking, which is cached in `corporate/output/degree_vs_bridge/betw_rank_country.csv`), the
cut-off sweeps 1 day, the structural measures 30 min, the held-out networks 2.5 h, the
detector comparison 1 day, the label analyses 5 h. Peak memory stays under about 3 GB per
job.

Order matters in three places: the cut-off sweeps (`cutoff_sweep.py`, `cutoff_criteria.py`)
before the detector comparison, the held-out networks and the label analyses (they read the
selected cut-off fractions from `core_removal/output/cutoff/criteria_real.csv`); the
held-out networks before the label analyses; the first sweep of a network before `datasets_fine_grid.py`,
`datasets_label_aware.py` and `datasets_random_removal.py`.

Reproducibility of the numbers. Detector seeds are fixed (42..46; corporate 0..4), and so
are the generator seeds and the seeds of the randomizations. The synthetic experiments
reproduce exactly. On the real networks a re-run in a new process can differ from the
committed value in the third decimal of ARI at the same seeds (set and dictionary order
inside networkx is not fixed across processes), so compare with a tolerance.

