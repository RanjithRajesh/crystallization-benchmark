# Predicting Crystallinity of Small Organic Molecules Using Machine Learning: A Scaffold-Stratified Comparative Study

Code, data, splits and results for the manuscript by R. Rajesh, D. D, G. R and K. Padmakumar (submitted to the *Journal of Chemical Information and Modeling*).

## Data
`data/raw/pillong2017_crystallization.csv` holds the crystallization screen published by
Pillong *et al.*, *CrystEngComm* 2017, 19, 3737 (333 molecules, 18 solvents, 15 structural clusters).
Please cite that paper when using the data. Molecules with no tested solvent are dropped (319 remain).

Label: a trial succeeds when the outcome is `XX` or `YX` (single crystals), following the original screen.

* **T1 (primary):** molecule × solvent trial outcome (5,710 trials, 44.8 % positive).
* **T2:** molecule-level, success fraction ≥ median.

## Evaluation protocol
Scaffold-grouped 5-fold CV over 10 seeds, leave-one-cluster-out (15 clusters), random CV and leave-solvent-out.
Hyperparameters are tuned by nested grouped CV. The headline metric is the per-fold mean ROC-AUC.
Statistics: Friedman / Nemenyi with critical difference diagrams, the Nadeau–Bengio corrected t-test with Holm correction, Wilcoxon, and Kendall's W.
All splits are fixed in `data/splits.json`.

## Reproduce (run from the repository root)
```bash
pip install -r requirements.txt
python src/wp1_benchmark.py        # labels, features, splits -> data/
python src/wp2_molecule.py         # T2 models (nested CV)
python src/wp3_trials.py           # T1 models, seeds 0-4
python src/wp3_trials.py ext       # T1 models, seeds 5-9
python src/analyze.py; python src/analyze_wp3.py
python src/wp_pillong_replay.py    # comparison with the original 50 % random-split protocol
python src/learning_curves.py
python src/wp6_review.py           # applicability domain, conformal prediction, purity, noise ceiling
python src/run_pretrained.py       # TabPFN v2, Chemprop, CheMeleon, MiniMol, MolFormer, COD-vs-ZINC proxy (GPU/Apple-silicon recommended)
python src/wp7_merge.py            # merge pretrained-model results
python src/wp8_importance.py       # descriptor-group ablation, permutation importance, SHAP
python src/wp10_extend.py          # extend 5-seed feature ablations to all 10 seeds (T1 and T2)
python src/wp11_merge_t2.py        # merge all T2 predictions into summary tables
python src/wp12_within_molecule.py # trial-level vs within-molecule (solvent-ranking) AUC, incl. no-ML priors
python src/wp13_purity_regression_perfold.py # purity sensitivity and continuous target, per-fold metrics
python src/wp14_label_agreement.py # label agreement between similar molecule pairs
python src/wp9_savings.py          # experiment-saving simulation incl. no-ML solvent and solubility-class priors
python src/figures.py; python src/figures2.py; python src/figures3.py; python src/figures4.py; python src/figures5.py; python src/figures6.py
```
Precomputed outputs are in `results/`, `pretrained_out/` and `figures/`, so every figure and table can be checked without re-running the models.
`src/wp1_benchmark.py` reproduces `data/` byte for byte.

## Layout
| folder | contents |
|---|---|
| `data/` | raw screen, processed molecules/trials, solvent descriptors (sources in `solvents_README.txt`), features, splits |
| `src/` | all scripts |
| `results/` | per-fold predictions, summaries, statistical tests |
| `pretrained_out/` | outputs of `run_pretrained.py` |
| `figures/` | all manuscript and SI figures |

## Citation
If you use this benchmark, please cite the manuscript above (full reference to be added on publication) and the original screen:
Pillong, M. et al. A Publicly Available Crystallisation Data Set and Its Application in Machine Learning. *CrystEngComm* **2017**, 19, 3737–3745. https://doi.org/10.1039/C7CE00738H

## License
- **Code** (`src/`): MIT License, see [`LICENSE`](LICENSE).
- **Data** (processed data, splits, features, results and figures in `data/`, `results/`, `pretrained_out/` and `figures/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see [`LICENSE-DATA`](LICENSE-DATA).
- **Raw screen** (`data/raw/`): from Pillong *et al.*, *CrystEngComm* 2017, 19, 3737; redistributed under the terms of that publication. Please cite it.
